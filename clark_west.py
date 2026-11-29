"""Experiment 10: tests for nested models (Clark-West), for every saved run.

The Diebold-Mariano test used in the paper is two-sided and does not allow for nested models.
When the benchmark is nested in the larger model, the larger model's error is inflated by noise
from estimating parameters that are zero under the null, so DM rejects too rarely (Clark and
West, 2007). RW-B is a fixed linear combination of the last 12 monthly rates, so the linear AR12
and AR-m nest it exactly; for the tree models the nesting is only approximate, and the test is
then a less conservative check.

Clark-West statistic, with e = actual - forecast, b = RW-B and m = the model:
    f_t = e_b^2 - (e_m^2 - (fc_b - fc_m)^2)
One-sided test of mean(f) > 0 (the model is better), Newey-West variance with h-1 lags.
Holm correction over the same model groups as the paper. Also reported: the two-sided DM test
of the paper and the one-sided DM test, which separates the effect of the one-sided alternative
from the Clark-West adjustment.

Second question: do the tree models beat the LINEAR model with the same inputs? The trees do not
nest AR-m, so this uses the two-sided DM test, Holm across the three monthly-rate tree models.

Reads only saved forecasts; no model is refit.

    python clark_west.py   -> results/clark_west/clark_west.csv, trees_vs_ARm.csv, summary.csv
"""
import math
import sys

import numpy as np
import pandas as pd

from base_effect import holm
from forecast import PERIODS, ROOT, dm_test

RES = ROOT / "results"
OUT = RES / "clark_west"
HORIZONS = (1, 3, 6, 12)
DIRECT = ["AR", "FAAR", "AR12", "GB", "GB+X", "GB+F", "RF+F", "AVG"]
MONTHLY = ["AR-m", "GB-m", "GB-m+F", "RF-m+F"]
REALTIME = ["AR12", "FAAR", "GB", "GB+F", "RF+F", "AR-m", "GB-m", "GB-m+F", "RF-m+F"]
LINEAR = {"AR12", "AR-m"}  # linear models that use the last 12 monthly rates, so nest RW-B
TREES = {"GB", "GB+X", "GB+F", "RF+F", "GB-m", "GB-m+F", "RF-m+F"}
TREES_M = ["GB-m", "GB-m+F", "RF-m+F"]
TARGETS = {"": "CPI", "_PCEPI": "PCE", "_CPIULFSL": "CPI less food"}


def nw_t(d: np.ndarray, h: int) -> float:
    """t-statistic of mean(d) with a Newey-West variance (h-1 lags, Bartlett weights)."""
    n = len(d)
    dc = d - d.mean()
    v = dc @ dc / n
    for L in range(1, h):
        v += 2 * (1 - L / h) * (dc[L:] @ dc[:-L]) / n
    return float(d.mean() / np.sqrt(v / n)) if v > 0 else np.nan


def p_upper(t: float) -> float:
    """One-sided p-value, H1: t > 0."""
    return 0.5 * math.erfc(t / math.sqrt(2)) if t == t else np.nan


def tests(g: pd.DataFrame, m: str, h: int) -> tuple:
    """Relative RMSE and p-values (Clark-West, one-sided DM, two-sided DM) of m against RW-B."""
    eb, em = g.actual - g["RW-B"], g.actual - g[m]
    rel = float(np.sqrt((em ** 2).mean() / (eb ** 2).mean()))
    d = (eb ** 2 - em ** 2).values
    cw = d + ((g["RW-B"] - g[m]) ** 2).values
    return rel, p_upper(nw_t(cw, h)), p_upper(nw_t(d, h)), dm_test(em.values, eb.values, h)


def load(run: str, tag: str, h: int) -> pd.DataFrame:
    """Forecasts of one run with RW-B (and AR12 for direct runs) attached."""
    f = pd.read_csv(RES / run / f"forecasts_h{h}.csv", index_col=0, parse_dates=True)
    if "RW-B" not in f:  # direct runs: RW-B depends only on the price index; take it from the monthly run
        mo = pd.read_csv(RES / f"fredmd_monthly_em{tag}" / f"forecasts_h{h}.csv",
                         index_col=0, parse_dates=True)
        common = mo.index.intersection(f.index)
        assert np.allclose(mo.actual.loc[common], f.actual.loc[common])
        f["RW-B"] = mo["RW-B"].reindex(f.index)
        a = pd.read_csv(RES / run / "ar12_forecasts.csv", index_col=0, parse_dates=True)
        f["AR12"] = a[f"h{h}"].reindex(f.index)
    return f.dropna()


def run_rows(label: str, target: str, run: str, tag: str, models: list) -> list:
    rows = []
    for h in HORIZONS:
        f = load(run, tag, h)
        for per, a, b in PERIODS:
            g = f.loc[a:b]
            r = {m: tests(g, m, h) for m in models if m in g}
            cw = holm({m: v[1] for m, v in r.items()})
            dm1 = holm({m: v[2] for m, v in r.items()})
            dm2 = holm({m: v[3] for m, v in r.items()})
            for m, v in r.items():
                rows.append({"run": label, "target": target, "horizon": h, "period": per,
                             "n": len(g), "model": m, "rel_RWB": round(v[0], 2),
                             "p_dm2_holm": round(dm2[m], 3), "p_dm1_holm": round(dm1[m], 3),
                             "p_cw_holm": round(cw[m], 3)})
    return rows


def trees_vs_arm(label: str, run: str) -> list:
    rows = []
    for h in HORIZONS:
        f = pd.read_csv(RES / run / f"forecasts_h{h}.csv", index_col=0, parse_dates=True).dropna()
        for per, a, b in PERIODS:
            g = f.loc[a:b]
            e = {m: (g[m] - g.actual).values for m in TREES_M + ["AR-m"]}
            p = holm({m: dm_test(e[m], e["AR-m"], h) for m in TREES_M})
            for m in TREES_M:
                rel = float(np.sqrt(np.mean(e[m] ** 2) / np.mean(e["AR-m"] ** 2)))
                rows.append({"run": label, "horizon": h, "period": per, "model": m,
                             "rel_ARm": round(rel, 2), "p_holm": round(p[m], 3)})
    return rows


def main():
    rows = run_rows("direct, revised", "CPI", "fredmd_change", "", DIRECT)
    for tag, name in TARGETS.items():
        rows += run_rows("direct, revised, EM factors", name, f"fredmd_change_em{tag}", tag, DIRECT)
        rows += run_rows("monthly, revised", name, f"fredmd_monthly_em{tag}", tag, MONTHLY)
    rows += run_rows("real time", "CPI", "realtime", "", REALTIME)
    t = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    t.to_csv(OUT / "clark_west.csv", index=False)

    better = t.rel_RWB < 1
    t["kind"] = np.where(t.model.isin(LINEAR), "linear", np.where(t.model.isin(TREES), "trees", "other"))
    t["dm2"] = better & (t.p_dm2_holm < 0.05)
    t["dm1"] = better & (t.p_dm1_holm < 0.05)
    t["cw"] = better & (t.p_cw_holm < 0.05)
    summ = []
    for (run, target), g in t.groupby(["run", "target"], sort=False):
        row = {"run": run, "target": target}
        for k in ("linear", "trees"):
            q = g[g.kind == k]
            row.update({f"{k}_cells": len(q), f"{k}_dm2": int(q.dm2.sum()),
                        f"{k}_dm1": int(q.dm1.sum()), f"{k}_cw": int(q.cw.sum())})
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "summary.csv", index=False)

    tv = pd.DataFrame(sum((trees_vs_arm(f"monthly, revised, {n}", f"fredmd_monthly_em{tag}")
                           for tag, n in TARGETS.items()), [])
                      + trees_vs_arm("monthly, real time, CPI", "realtime"))
    tv.to_csv(OUT / "trees_vs_ARm.csv", index=False)
    tv["sig"] = (tv.p_holm < 0.05) & (tv.rel_ARm < 1)

    print("Significant wins over RW-B (Holm, 5%): two-sided DM (paper), one-sided DM, Clark-West")
    print(summ.to_string(index=False))
    print("\nTree models significantly better than the linear AR-m (two-sided DM, Holm)")
    print(tv.groupby("run", sort=False).agg(cells=("sig", "size"), trees_beat_ARm=("sig", "sum")).to_string())
    print(tv[tv.sig].to_string(index=False))
    print("\nClark-West significant cells per model")
    print(t[t.cw].groupby(["run", "target", "model"], sort=False).size().to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
