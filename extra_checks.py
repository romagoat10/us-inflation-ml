"""Experiment 14: extra checks on the saved forecasts; no model is refit.

1. Multiple testing across all cells. Holm correction across every horizon, period and model
   of a comparison at once (instead of across models within each cell):
     direct      the 8 models of the pre-specified run (Table 3) vs RW-B: 96 tests
     monthly     the 4 monthly-rate models (Table 4) vs RW-B: 48 tests
     real time   the 9 real-time models (Table 5) vs RW-B: 108 tests
2. Per-horizon tuning. How much better on 1985-99 a setting chosen separately for each horizon
   would have been than the one setting chosen by the average over horizons.
3. First-release outcomes. The real-time forecasts scored against 12-month inflation as first
   published (vintage dated target month + 1) instead of the October 2026 vintage.
4. Size of the base-effect approximation. pi12 uses percent changes, so it is only
   approximately the sum of 12 monthly rates. RW-B with the true future monthly rates
   (an oracle) shows how much error the approximation alone causes.

    python extra_checks.py   -> results/extra_checks/
"""
import re
import sys

import numpy as np
import pandas as pd

import forecast as fc
from base_effect import holm
from forecast import PERIODS, dm_test

RES = fc.ROOT / "results"
OUT = RES / "extra_checks"
HORIZONS = (1, 3, 6, 12)


def read(d: str, h: int) -> pd.DataFrame:
    return pd.read_csv(RES / d / f"forecasts_h{h}.csv", index_col=0, parse_dates=True)


def direct(h):
    f = read("fredmd_change", h)
    m = read("fredmd_monthly_em", h)
    return f.join(m[["RW-B", "AR12"]], how="inner").dropna()


def monthly(h):
    return read("fredmd_monthly_em", h).dropna()


def realtime(h):
    return read("realtime", h).dropna()


SETS = {"direct": (direct, ["AR", "AR12", "FAAR", "GB", "GB+X", "GB+F", "RF+F", "AVG"]),
        "monthly": (monthly, ["AR-m", "GB-m", "GB-m+F", "RF-m+F"]),
        "real time": (realtime, ["AR12", "FAAR", "GB", "GB+F", "RF+F", "AR-m", "GB-m", "GB-m+F", "RF-m+F"])}


def tests(load, models, actual=None):
    """Relative RMSE and raw DM p against RW-B for every horizon, period and model."""
    rows = []
    for h in HORIZONS:
        f = load(h)
        if actual is not None:
            f = f.assign(actual=actual(h).reindex(f.index)).dropna()
        for per, a, b in PERIODS:
            g = f.loc[a:b]
            eb = (g["RW-B"] - g.actual).values
            for m in models:
                em = (g[m] - g.actual).values
                rows.append({"horizon": h, "period": per, "model": m, "n": len(g),
                             "rel": np.sqrt(np.mean(em ** 2) / np.mean(eb ** 2)),
                             "p": dm_test(em, eb, h)})
    t = pd.DataFrame(rows)
    within = {}
    for _, g in t.groupby(["horizon", "period"]):
        within.update(holm(dict(zip(g.index, g.p))))
    t["p_within"] = t.index.map(within)
    t["p_all"] = t.index.map(holm(dict(zip(t.index, t.p))))
    return t


def first_release() -> pd.Series:
    """12-month CPI inflation for month T as published in the vintage dated T + 1."""
    out = {}
    for f in (fc.ROOT / "data" / "vintages").rglob("*.csv"):
        m = (re.match(r"(\d{4})-(\d{2})\.csv$", f.name)
             or re.match(r"FRED-MD[-_](\d{4})m(\d{1,2})\.csv$", f.name))
        if not m:
            continue
        v = pd.Timestamp(f"{m.group(1)}-{int(m.group(2)):02d}-01")
        raw = pd.read_csv(f, usecols=lambda c: c in ("sasdate", "CPIAUCSL") or c.startswith("sas"))
        first = raw.columns[0]
        raw = raw[~raw[first].astype(str).str.contains("Transform", case=False) & raw[first].notna()]
        cpi = pd.Series(pd.to_numeric(raw["CPIAUCSL"], errors="coerce").values,
                        index=pd.to_datetime(raw[first], format="%m/%d/%Y"))
        pi12 = 100 * (cpi / cpi.shift(12) - 1)
        T = v - pd.DateOffset(months=1)
        if T in pi12.index and not np.isnan(pi12[T]):
            out[T] = pi12[T]
    return pd.Series(out).sort_index()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)

    # 1. multiple testing
    summ = []
    for name, (load, models) in SETS.items():
        t = tests(load, models)
        t.round(4).to_csv(OUT / f"holm_all_{name.replace(' ', '_')}.csv", index=False)
        better = t.rel < 1
        w, a = t[better & (t.p_within < 0.05)], t[better & (t.p_all < 0.05)]
        summ.append({"set": name, "tests": len(t), "sig_within_cell": len(w), "sig_all_cells": len(a),
                     "survivors": "; ".join(f"{r.model} h{r.horizon} {r.period} ({r.rel:.2f}, p={r.p_all:.3f})"
                                           for r in a.itertuples())})
    s1 = pd.DataFrame(summ)
    s1.to_csv(OUT / "holm_all_summary.csv", index=False)
    print("1. Holm across all cells (significantly better than RW-B)\n" + s1.to_string(index=False))

    # 2. per-horizon tuning
    tu = pd.read_csv(RES / "fredmd_tuned_em" / "tuning_1985_1999.csv")
    rows = []
    for fam, g in tu.groupby("family", sort=False):
        chosen = g.loc[g.score.idxmin()]
        for h in HORIZONS:
            best = g.loc[g[f"h{h}"].idxmin()]
            rows.append({"family": fam, "horizon": h, "chosen": chosen[f"h{h}"], "best_for_h": best[f"h{h}"],
                         "gain_pct": round(100 * (1 - best[f"h{h}"] / chosen[f"h{h}"]), 1),
                         "best_setting": best.setting})
    s2 = pd.DataFrame(rows)
    s2.to_csv(OUT / "tuning_per_horizon.csv", index=False)
    print("\n2. Validation RMSE / RW-B, 1985-99: chosen setting vs best setting for each horizon\n"
          + s2.to_string(index=False))

    # 3. first-release outcomes
    fr = first_release()
    fr.rename("pi12_first").to_csv(OUT / "first_release_pi12.csv")
    def actual_fr(h):
        return fr
    load, models = SETS["real time"]
    t = tests(load, models + ["RW"], actual=actual_fr)
    t.round(4).to_csv(OUT / "realtime_first_release.csv", index=False)
    rwb = t[t.model == "RW"][["horizon", "period", "n", "rel", "p"]].copy()
    rwb["rel"] = 1 / rwb.rel                                   # RW-B relative to RW
    t = t[t.model != "RW"]
    t["p_within"] = np.nan
    for _, g in t.groupby(["horizon", "period"]):
        for k, v in holm(dict(zip(g.index, g.p))).items():
            t.loc[k, "p_within"] = v
    sig = t[(t.rel < 1) & (t.p_within < 0.05)]
    mon = t[t.model.isin(["GB-m", "GB-m+F", "RF-m+F", "AR-m"])]
    print(f"\n3. Real-time forecasts scored on first releases ({len(fr)} months, "
          f"{fr.index.min():%Y-%m} to {fr.index.max():%Y-%m})")
    print("RW-B relative to RW:\n" + rwb.round(3).to_string(index=False))
    print(f"Significantly better than RW-B (Holm within cell): {len(sig)} of {len(t)}: "
          + "; ".join(f"{r.model} h{r.horizon} {r.period} {r.rel:.2f}" for r in sig.itertuples()))
    piv = t.pivot_table(index=["horizon", "period"], columns="model", values="rel", sort=False).round(2)
    print(piv[models].to_string())
    piv.to_csv(OUT / "realtime_first_release_rel.csv")
    rwb.round(3).to_csv(OUT / "realtime_first_release_rwb.csv", index=False)

    # 4. base-effect approximation
    df, tcodes = fc.load_panel()
    pi12, *_ = fc.build(df, tcodes)
    cpi = df["CPI"]
    pim = 100 * (cpi / cpi.shift(1) - 1)
    rows = []
    for h in HORIZONS[:-1]:
        B = sum(pim.shift(12 - j) for j in range(1, h + 1))
        fut = sum(pim.shift(-j) for j in range(1, h + 1))
        oracle = (pi12 - B + fut).shift(h)                      # indexed by target month
        f = monthly(h)
        e_or = (f.actual - oracle.reindex(f.index)).dropna()
        e_b = (f.actual - f["RW-B"]).reindex(e_or.index)
        rows.append({"horizon": h, "rmse_approx": round(float(np.sqrt((e_or ** 2).mean())), 3),
                     "max_abs_approx": round(float(e_or.abs().max()), 3),
                     "rmse_RWB": round(float(np.sqrt((e_b ** 2).mean())), 3),
                     "share_of_RWB_mse_pct": round(float(100 * (e_or ** 2).mean() / (e_b ** 2).mean()), 2)})
    s4 = pd.DataFrame(rows)
    s4.to_csv(OUT / "approximation.csv", index=False)
    print("\n4. Error from the approximation pi12 = sum of monthly rates (oracle RW-B), 2000-2026\n"
          + s4.to_string(index=False))


if __name__ == "__main__":
    main()
