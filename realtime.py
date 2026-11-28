"""Experiment 8: real-time forecasts with historical FRED-MD vintages.

All earlier experiments use one FRED-MD file (October 2026), so every forecast sees data as
revised up to 2026. Here each forecast uses only the data that were published at the time:

    the forecast made at origin t (data through month t) uses the FRED-MD vintage dated t+1,
    which contains data through month t.

Every 3 months the models are refit on the vintage of that date (training window from 1962,
as before). For the other origins in the block, the same fitted models are applied to the
inputs from each origin's own vintage. Factors use the FRED-MD factor step (outliers + EM):
the loadings are estimated on the refit vintage and applied to each origin's vintage, so the
factors keep the same meaning within a block. The benchmarks RW and RW-B also use real-time
CPI. Outcomes are 12-month inflation from the latest vintage (data/2026-10-MD.csv).

Models (settings unchanged; GB+X is left out because several named drivers end a month early
in real time):
    direct, as in experiments 5-6:  AR12, FAAR, GB, GB+F, RF+F
    monthly rates, as in experiment 7:  AR-m, GB-m, GB-m+F, RF-m+F

Vintages: put the two zip files from the FRED-MD page, unzipped, anywhere under
data/vintages/ (files named 2005-06.csv, FRED-MD_2016m3.csv or FRED-MD-2025m05.csv).

    set US_DATA=fredmd, then
    python forecast.py, ar12_check.py, monthly.py with US_FACTORS=em (for the comparison), then
    python realtime.py        -> results/realtime/
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import base_effect as be
import forecast as fc
import monthly as mo

VINT = fc.ROOT / "data" / "vintages"
OUT = fc.ROOT / "results" / "realtime"
OUT.mkdir(parents=True, exist_ok=True)
REVISED_DIRECT = fc.ROOT / "results" / "fredmd_change_em" / "base_effect.csv"
REVISED_MONTHLY = fc.ROOT / "results" / "fredmd_monthly_em" / "monthly_results.csv"

LR = LinearRegression
DIRECT = {"AR12": (LR, "L", True), "FAAR": (LR, "ARF", False),
          "GB": (fc.gb, "L", True), "GB+F": (fc.gb, "LF", True), "RF+F": (fc.rf, "LF", True)}
MONTHLY = {"AR-m": (LR, "L"), "GB-m": (fc.gb, "L"), "GB-m+F": (fc.gb, "LF"), "RF-m+F": (fc.rf, "LF")}
ALL = list(DIRECT) + list(MONTHLY)
END = None    # last origin; None = as late as the outcomes allow (set earlier for a quick test)


def vintage_files() -> dict:
    files = {}
    for f in VINT.rglob("*.csv"):
        m = (re.match(r"(\d{4})-(\d{2})\.csv$", f.name)
             or re.match(r"FRED-MD[-_](\d{4})m(\d{1,2})\.csv$", f.name))
        if m:
            files[pd.Timestamp(f"{m.group(1)}-{int(m.group(2)):02d}-01")] = f
    return files


class Vintage:
    """One FRED-MD vintage: levels, transformed panel and model inputs."""

    def __init__(self, path: Path):
        raw = pd.read_csv(path)
        first = raw.columns[0]
        is_t = raw[first].astype(str).str.contains("Transform", case=False)
        tcodes = raw[is_t].iloc[0, 1:].astype(float).astype(int).rename(index=fc.FREDMD_NAMES)
        df = raw[~is_t & raw[first].notna()].copy()
        df.index = pd.to_datetime(df[first], format="%m/%d/%Y")
        df = df.drop(columns=first).apply(pd.to_numeric, errors="coerce").rename(columns=fc.FREDMD_NAMES)
        df = df.loc[:df["CPI"].last_valid_index()]
        self.pi12, self.panel, self.lags, self.ar, _ = fc.build(df, tcodes)
        self.pim = 100 * (df["CPI"] / df["CPI"].shift(1) - 1)
        self.last = df.index[-1]

    def inputs(self, F: pd.DataFrame) -> dict:
        L = self.lags.join(self.pi12.rename("pi12"))
        return {"L": L, "LF": L.join(F), "ARF": self.ar.join(F)}


def fit(model, X: pd.DataFrame, y: pd.Series, train_end, h: int, base=None):
    """Training step of forecast.fit_predict: pairs (X at t, y at t+h) with t+h <= train_end."""
    yt = y.shift(-h) if base is None else y.shift(-h) - base
    tr = X.loc[fc.TRAIN_FROM:train_end].join(yt.rename("y")).dropna()
    tr = tr[tr.index + pd.DateOffset(months=h) <= train_end]
    model.fit(tr.drop(columns="y"), tr["y"])
    return model


def predict(model, X: pd.DataFrame, t) -> float:
    x = X.loc[[t]]
    return float(model.predict(x)[0]) if x.notna().all(axis=1).iloc[0] else np.nan


def main():
    files = vintage_files()
    final, _ = fc.load_fred_md()
    actual = 100 * (final["CPI"] / final["CPI"].shift(12) - 1)
    last_actual = actual.dropna().index[-1]
    vint_of = lambda t: t + pd.DateOffset(months=1)
    origins = [t for t in pd.date_range(fc.START, END or last_actual, freq="MS") if vint_of(t) in files]
    print(f"{len(files)} vintages, {files and min(files):%Y-%m} to {max(files):%Y-%m}; "
          f"{len(origins)} real-time origins, {origins[0]:%Y-%m} to {origins[-1]:%Y-%m}", flush=True)
    rec = {h: {} for h in fc.HORIZONS}
    blocks = {}
    for t in origins:          # refit blocks of 3 calendar months, as in forecast.py
        k = (t.year - fc.START.year) * 12 + t.month - fc.START.month
        blocks.setdefault(k // fc.REFIT_EVERY, []).append(t)
    skipped = []
    for n, block in enumerate(blocks.values()):
        # an origin is usable only if its vintage has CPI for that month (October 2025 CPI
        # was never published, so the 2025-11 vintage ends in September)
        loaded = {}
        for t in block:
            v = Vintage(files[vint_of(t)])
            if v.last == t:
                loaded[t] = v
            else:
                skipped.append(t)
        if not loaded:
            continue
        block = list(loaded)
        t0 = block[0]
        v0 = loaded[t0]
        efit = fc.em_fit(v0.panel, t0, fc.N_FACTORS)
        X0 = v0.inputs(fc.em_project(efit, v0.panel))
        direct = {h: {m: fit(make(), X0[inp], v0.pi12, t0, h, v0.pi12 if chg else None)
                      for m, (make, inp, chg) in DIRECT.items()} for h in fc.HORIZONS}
        monthly = {j: {m: fit(make(), X0[inp], v0.pim, t0, j)
                       for m, (make, inp) in MONTHLY.items()} for j in range(1, mo.MAX_J + 1)}
        for t in block:
            v = loaded[t]
            X = v.inputs(fc.em_project(efit, v.panel))
            mhat = {m: pd.DataFrame({j: [predict(monthly[j][m], X[MONTHLY[m][1]], t)]
                                     for j in range(1, mo.MAX_J + 1)}, index=[t]) for m in MONTHLY}
            for h in fc.HORIZONS:
                target = t + pd.DateOffset(months=h)
                if target > last_actual:
                    continue
                row = {"actual": actual.get(target, np.nan), "RW": v.pi12[t],
                       "RW-B": be.rw_b(v.pi12, v.pim, h)[t]}
                for m, (make, inp, chg) in DIRECT.items():
                    p = predict(direct[h][m], X[inp], t)
                    row[m] = p + (v.pi12[t] if chg else 0.0)
                for m in MONTHLY:
                    row[m] = float(mo.combine(mhat[m], v.pim, h).iloc[0])
                rec[h][target] = row
        if n % 10 == 0:
            print(f"  refit {t0:%Y-%m} (vintage {vint_of(t0):%Y-%m})", flush=True)
            pd.to_pickle(rec, OUT / "partial_forecasts.pkl")      # progress, in case of a crash
    print("origins skipped (CPI for that month missing from its vintage):",
          [f"{t:%Y-%m}" for t in skipped], flush=True)

    rows = []
    for h in fc.HORIZONS:
        f = pd.DataFrame.from_dict(rec[h], orient="index").sort_index().dropna()
        f.index.name = "target_month"
        f.round(4).to_csv(OUT / f"forecasts_h{h}.csv")
        for name, a, b in fc.PERIODS:
            g = f.loc[a:b]
            e = {c: (g[c] - g.actual).values for c in g.columns if c != "actual"}
            r = {c: float(np.sqrt(np.mean(x ** 2))) for c, x in e.items()}
            p = be.holm({m: fc.dm_test(e[m], e["RW-B"], h) for m in ALL})
            row = {"horizon": h, "period": name, "n": len(g),
                   "RWB_vs_RW": round(r["RW-B"] / r["RW"], 2),
                   "p_RWB_vs_RW": round(fc.dm_test(e["RW-B"], e["RW"], h), 3)}
            for m in ALL:
                row[m] = round(r[m] / r["RW-B"], 2)
                row[m + "_p"] = round(p[m], 3)
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "realtime_results.csv", index=False)

    pd.set_option("display.width", 250)
    print("\nREAL TIME: RW-B relative to RW")
    print(t[["horizon", "period", "n", "RWB_vs_RW", "p_RWB_vs_RW"]].to_string(index=False))
    print("\nREAL TIME: RMSE relative to RW-B (Holm across all 9 models; * = significantly better)")
    show = t[["horizon", "period"]].copy()
    for m in ALL:
        show[m] = [f"{x:.2f}{'*' if (x < 1 and q < 0.05) else ''}" for x, q in zip(t[m], t[m + "_p"])]
    print(show.to_string(index=False))

    # same numbers with revised data (experiments 6 and 7), for comparison
    if REVISED_DIRECT.exists() and REVISED_MONTHLY.exists():
        d = pd.read_csv(REVISED_DIRECT).pivot_table(index=["horizon", "period"], columns="model",
                                                    values="rel_RWB", sort=False)
        mres = pd.read_csv(REVISED_MONTHLY).set_index(["horizon", "period"])
        comp = t.set_index(["horizon", "period"])[ALL].add_suffix(" rt")
        for m in DIRECT:
            comp[m + " rev"] = d[m]
        for m in MONTHLY:
            comp[m + " rev"] = mres[f"{m}_vs_RWB"]
        comp = comp[[c for m in ALL for c in (m + " rev", m + " rt")]]
        comp.to_csv(OUT / "realtime_vs_revised.csv")
        print("\nRelative to RW-B: revised data (rev) vs real time (rt)")
        print(comp.round(2).to_string())
    (OUT / "run_log.txt").write_text(t.to_string(index=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
