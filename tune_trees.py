"""Experiment 13: tuned tree models, with settings chosen only on data before 2000.

Step 1 (tuning, 1985-1999). Each tree family tries a grid of settings:
    gradient boosting   learning rate {0.01, 0.03, 0.1} x depth {2, 3, 4} x trees {300, 800}  (18)
    random forest       min leaf size {1, 5, 20} x share of inputs per split {0.33, 0.5, 1.0}   (9)
Forecasts are made for origins 1985-01 .. 1999-12 whose target month is no later than 1999-12,
with the same expanding window from 1962, refit every 12 months (to save time), FRED-MD factor
step. The score is the average over h = 1, 3, 6, 12 of RMSE relative to RW-B. Four settings
are chosen, one per family:
    GB     direct gradient boosting (also used for GB+F)
    RF+F   direct random forest
    GB-m   monthly-rate gradient boosting (also used for GB-m+F)
    RF-m+F monthly-rate random forest
No forecast for 2000 or later is used to choose anything.

Step 2 (2000-2026). The tuned models are run once with the same design as before (refit every
3 months): GB-t, GB+F-t, RF+F-t, GB-m-t, GB-m+F-t, RF-m+F-t. They are compared with RW-B
(DM and Clark-West, Holm across the six), with the untuned versions, and with AR12 / AR-m /
Ridge-m from the saved runs.

    set US_DATA=fredmd and US_FACTORS=em, then python tune_trees.py   (several hours)
    set TT_QUICK=1 for a smoke test (2 settings per family, 2 refits)
        -> results/fredmd_tuned_em/
"""
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

import base_effect as be
import clark_west as cw
import forecast as fc
import monthly as mo

OUT = fc.ROOT / "results" / ("fredmd_tuned" + ("_em" if fc.FACTORS == "em" else ""))
OUT.mkdir(parents=True, exist_ok=True)
QUICK = os.environ.get("TT_QUICK") == "1"
VAL_START, VAL_END = pd.Timestamp("1985-01-01"), pd.Timestamp("1999-12-01")
VAL_REFIT = 12

GB_GRID = [dict(learning_rate=lr, max_depth=d, n_estimators=n)
           for lr, d, n in itertools.product((0.01, 0.03, 0.1), (2, 3, 4), (300, 800))]
RF_GRID = [dict(min_samples_leaf=l, max_features=f)
           for l, f in itertools.product((1, 5, 20), (0.33, 0.5, 1.0))]
if QUICK:
    GB_GRID, RF_GRID = GB_GRID[:2], RF_GRID[:2]


def make_gb(cfg):
    return GradientBoostingRegressor(subsample=0.8, random_state=fc.SEED, **cfg)


def make_rf(cfg):
    return RandomForestRegressor(n_estimators=300, random_state=fc.SEED, n_jobs=-1, **cfg)


def name(cfg):
    return ",".join(f"{k}={v}" for k, v in cfg.items())


def log(msg):
    print(msg, flush=True)
    with open(OUT / "progress.txt", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


# ------------------------------------------------------------------ step 1: tuning
def tune(pi12, pim, panel, lags):
    L = lags.join(pi12.rename("pi12"))
    origins = list(pi12.loc[VAL_START:VAL_END].index)
    blocks = [origins[b:b + VAL_REFIT] for b in range(0, len(origins), VAL_REFIT)]
    if QUICK:
        blocks = blocks[:2]
    direct = {(fam, i, h): [] for fam, grid in (("GB", GB_GRID), ("RF+F", RF_GRID))
              for i in range(len(grid)) for h in fc.HORIZONS}
    mhat = {(fam, i): pd.DataFrame(np.nan, index=pd.DatetimeIndex(origins), columns=range(1, 13))
            for fam, grid in (("GB-m", GB_GRID), ("RF-m+F", RF_GRID)) for i in range(len(grid))}
    t_start = time.time()
    for k, block in enumerate(blocks):
        t0 = block[0]
        LF = L.join(fc.factors(panel, t0, fc.N_FACTORS))
        for h in fc.HORIZONS:
            ok = [t for t in block if t + pd.DateOffset(months=h) <= VAL_END]
            if not ok:
                continue
            for i, c in enumerate(GB_GRID):
                direct[("GB", i, h)].append(fc.fit_predict(make_gb(c), L, pi12, t0, h, ok, pi12))
            for i, c in enumerate(RF_GRID):
                direct[("RF+F", i, h)].append(fc.fit_predict(make_rf(c), LF, pi12, t0, h, ok, pi12))
        for j in range(1, 13):
            for i, c in enumerate(GB_GRID):
                mhat[("GB-m", i)].loc[block, j] = fc.fit_predict(make_gb(c), L, pim, t0, j, block).values
            for i, c in enumerate(RF_GRID):
                mhat[("RF-m+F", i)].loc[block, j] = fc.fit_predict(make_rf(c), LF, pim, t0, j, block).values
        log(f"  tuning refit {t0:%Y-%m} ({k + 1}/{len(blocks)}, {time.time() - t_start:.0f}s)")

    rows = []
    for fam, grid in (("GB", GB_GRID), ("RF+F", RF_GRID), ("GB-m", GB_GRID), ("RF-m+F", RF_GRID)):
        for i, c in enumerate(grid):
            rel = {}
            for h in fc.HORIZONS:
                if fam in ("GB", "RF+F"):
                    p = pd.concat(direct[(fam, i, h)])
                    p.index = p.index + pd.DateOffset(months=h)
                else:
                    p = mo.combine(mhat[(fam, i)].dropna(), pim, h)
                p = p[p.index <= VAL_END]
                rwb = be.rw_b(pi12, pim, h).reindex(p.index - pd.DateOffset(months=h)).values
                act = pi12.reindex(p.index).values
                rel[h] = float(np.sqrt(np.nanmean((p.values - act) ** 2) / np.nanmean((rwb - act) ** 2)))
            rows.append({"family": fam, "setting": name(c), **{f"h{h}": round(v, 3) for h, v in rel.items()},
                         "score": round(float(np.mean(list(rel.values()))), 4), "n_val": len(p)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "tuning_1985_1999.csv", index=False)
    best = {}
    for fam, grid in (("GB", GB_GRID), ("RF+F", RF_GRID), ("GB-m", GB_GRID), ("RF-m+F", RF_GRID)):
        g = t[t.family == fam].reset_index(drop=True)
        best[fam] = grid[int(g.score.idxmin())]
    log("Chosen settings: " + "; ".join(f"{f}: {name(c)}" for f, c in best.items()))
    return t, best


# ------------------------------------------------------------------ step 2: 2000-2026
def final(pi12, pim, panel, lags, best):
    L = lags.join(pi12.rename("pi12"))
    last = pi12.dropna().index[-1]
    origins = [t for t in pi12.loc[fc.START:].index if t < last]
    blocks = [origins[b:b + fc.REFIT_EVERY] for b in range(0, len(origins), fc.REFIT_EVERY)]
    if QUICK:
        blocks = blocks[:2]
    direct = {m: {h: [] for h in fc.HORIZONS} for m in ("GB-t", "GB+F-t", "RF+F-t")}
    mhat = {m: pd.DataFrame(np.nan, index=pd.DatetimeIndex(origins), columns=range(1, 13))
            for m in ("GB-m-t", "GB-m+F-t", "RF-m+F-t")}
    t_start = time.time()
    for k, block in enumerate(blocks):
        t0 = block[0]
        LF = L.join(fc.factors(panel, t0, fc.N_FACTORS))
        for h in fc.HORIZONS:
            ok = [t for t in block if t + pd.DateOffset(months=h) <= last]
            if not ok:
                continue
            direct["GB-t"][h].append(fc.fit_predict(make_gb(best["GB"]), L, pi12, t0, h, ok, pi12))
            direct["GB+F-t"][h].append(fc.fit_predict(make_gb(best["GB"]), LF, pi12, t0, h, ok, pi12))
            direct["RF+F-t"][h].append(fc.fit_predict(make_rf(best["RF+F"]), LF, pi12, t0, h, ok, pi12))
        for j in range(1, 13):
            mhat["GB-m-t"].loc[block, j] = fc.fit_predict(make_gb(best["GB-m"]), L, pim, t0, j, block).values
            mhat["GB-m+F-t"].loc[block, j] = fc.fit_predict(make_gb(best["GB-m"]), LF, pim, t0, j, block).values
            mhat["RF-m+F-t"].loc[block, j] = fc.fit_predict(make_rf(best["RF-m+F"]), LF, pim, t0, j, block).values
        if k % 8 == 0:
            log(f"  final refit {t0:%Y-%m} ({k + 1}/{len(blocks)}, {time.time() - t_start:.0f}s)")
    for m, d in mhat.items():
        d.round(5).to_csv(OUT / f"monthly_{m}.csv", index_label="origin")
    return direct, mhat


def evaluate(pim, direct, mhat):
    TUNED = ["GB-t", "GB+F-t", "RF+F-t", "GB-m-t", "GB-m+F-t", "RF-m+F-t"]
    PAIRS = {"GB-t": "GB", "GB+F-t": "GB+F", "RF+F-t": "RF+F",
             "GB-m-t": "GB-m", "GB-m+F-t": "GB-m+F", "RF-m+F-t": "RF-m+F"}
    rows = []
    for h in fc.HORIZONS:
        f = pd.read_csv(fc.ROOT / "results/fredmd_lasso_ridge_em" / f"forecasts_h{h}.csv", index_col=0, parse_dates=True)
        d = pd.read_csv(fc.OUT / f"forecasts_h{h}.csv", index_col=0, parse_dates=True)
        m = pd.read_csv(mo.OUT / f"forecasts_h{h}.csv", index_col=0, parse_dates=True)
        f = f[["actual", "RW", "RW-B", "AR12", "GB", "AR-m", "GB-m", "RF-m+F", "Ridge-m"]] \
            .join(d[["GB+F", "RF+F"]]).join(m[["GB-m+F"]])
        for k in ("GB-t", "GB+F-t", "RF+F-t"):
            p = pd.concat(direct[k][h])
            p.index = p.index + pd.DateOffset(months=h)
            f[k] = p.reindex(f.index)
        for k, dd in mhat.items():
            f[k] = mo.combine(dd.dropna(), pim, h).reindex(f.index)
        f = f.dropna()
        f.round(4).to_csv(OUT / f"forecasts_h{h}.csv")
        for per, a, b in fc.PERIODS:
            g = f.loc[a:b]
            if len(g) < 12:
                continue
            e = {c: (g[c] - g.actual).values for c in g.columns if c != "actual"}
            r = {c: float(np.sqrt(np.mean(v ** 2))) for c, v in e.items()}
            p_dm = be.holm({k: fc.dm_test(e[k], e["RW-B"], h) for k in TUNED})
            p_cw = be.holm({k: cw.tests(g, k, h)[1] for k in TUNED})
            row = {"horizon": h, "period": per, "n": len(g)}
            for k in TUNED:
                row[f"{k}_vs_RWB"] = round(r[k] / r["RW-B"], 2)
                row[f"{k}_p_dm"] = round(p_dm[k], 3)
                row[f"{k}_p_cw"] = round(p_cw[k], 3)
                u = PAIRS[k]
                row[f"{k}_vs_untuned"] = round(r[k] / r[u], 2)
                row[f"p_{k}_vs_untuned"] = round(fc.dm_test(e[k], e[u], h), 3)
            for u in ("AR12", "GB", "AR-m", "GB-m", "RF-m+F", "Ridge-m"):
                row[f"{u}_vs_RWB"] = round(r[u] / r["RW-B"], 2)
            for k, lin in (("GB-t", "AR12"), ("GB-m-t", "AR-m"), ("RF-m+F-t", "AR-m"),
                           ("GB-m-t", "Ridge-m"), ("RF-m+F-t", "Ridge-m")):
                row[f"{k}_vs_{lin}"] = round(r[k] / r[lin], 2)
                row[f"p_{k}_vs_{lin}"] = round(fc.dm_test(e[k], e[lin], h), 3)
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "tuned_results.csv", index=False)
    return t, TUNED


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df, tcodes = fc.load_panel()
    pi12, panel, lags, ar, named = fc.build(df, tcodes)
    pim = 100 * (df["CPI"] / df["CPI"].shift(1) - 1)
    log(f"Tuned trees: data {fc.DATASET}, factors {fc.FACTORS} -> {OUT}; "
        f"{len(GB_GRID)} GB and {len(RF_GRID)} RF settings")
    tt, best = tune(pi12, pim, panel, lags)
    pd.set_option("display.width", 250)
    log("\nTuning results (RMSE relative to RW-B, 1985-1999), best 5 per family")
    for fam, g in tt.groupby("family", sort=False):
        log(g.nsmallest(5, "score").to_string(index=False))
    direct, mhat = final(pi12, pim, panel, lags, best)
    t, TUNED = evaluate(pim, direct, mhat)
    log("\n2000-2026: tuned models relative to RW-B; Holm-adjusted DM and Clark-West p")
    log(t[["horizon", "period", "n"] + [c for c in t.columns if any(c.startswith(k + "_") for k in TUNED)
                                       and ("RWB" in c or "_p_" in c)]].to_string(index=False))
    log("\nTuned relative to untuned (two-sided DM p)")
    log(t[["horizon", "period"] + [c for c in t.columns if "untuned" in c]].to_string(index=False))
    log("\nTuned trees relative to linear models (two-sided DM p)")
    log(t[["horizon", "period"] + [c for c in t.columns if ("_vs_AR" in c or "_vs_Ridge" in c) and c.startswith(("GB", "RF", "p_"))
                                   and "untuned" not in c]].to_string(index=False))
    log("ALL DONE")


if __name__ == "__main__":
    main()
