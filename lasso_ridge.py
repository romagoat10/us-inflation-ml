"""Experiment 11: regularized linear models (LASSO and ridge) on the full FRED-MD panel.

The trees see the whole panel (through factors) and the last 12 monthly rates. Is their edge
over the linear AR12 / AR-m about nonlinearity, or just about using many predictors? LASSO
and ridge are linear but use all predictors at once with a penalty (Medeiros et al., 2021).

Inputs at origin t, all standardized with training-window statistics:
    every FRED-MD series after its stationarity transform (outliers more than 10 IQRs from the
    training median set to missing, as in the FRED-MD factor step; series with more than 10%
    missing in the window dropped; remaining gaps filled with the training mean)
    the last 12 monthly inflation rates and 12-month inflation pi12(t)

Models (same expanding window from 1962, refit every 3 months, forecasts from 2000):
    LASSO, Ridge      direct: predict pi12(t+h) - pi12(t), as the trees do
    LASSO-m, Ridge-m  monthly-rate: predict m(t+j), j = 1..12, combined as in monthly.py
The penalty is chosen at each refit by 5-fold time-series cross-validation on the training
window only (folds separated by a gap of h or j months), so no choice uses later data.

Compared with RW-B (two-sided DM and Clark-West, Holm across the four new models), and with
the linear AR12 / AR-m and the trees GB / GB-m from the saved monthly-rate run.

    set US_DATA=fredmd and US_FACTORS=em, then python lasso_ridge.py
        -> results/fredmd_lasso_ridge_em/
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.model_selection import TimeSeriesSplit

import base_effect as be
import clark_west as cw
import forecast as fc
import monthly as mo

warnings.filterwarnings("ignore", category=ConvergenceWarning)
OUT = fc.ROOT / "results" / (("fredmd_lasso_ridge" if fc.DATASET == "fredmd" else "lasso_ridge")
                             + ("_em" if fc.FACTORS == "em" else "")
                             + ("" if fc.PRICE == "CPIAUCSL" else f"_{fc.PRICE}"))
OUT.mkdir(parents=True, exist_ok=True)
QUICK = os.environ.get("LR_QUICK") == "1"     # smoke test: first 2 refits only
NEW = ["LASSO", "Ridge", "LASSO-m", "Ridge-m"]
SAVED = ["AR12", "GB", "AR-m", "GB-m", "RF-m+F"]
RIDGE_ALPHAS = np.logspace(-1, 5, 25)


def lasso(gap):
    return LassoCV(alphas=40, cv=TimeSeriesSplit(5, gap=gap), max_iter=5000, tol=1e-3)


def ridge(gap):
    # RidgeCV with a cv splitter refits on the full window with the best alpha
    return RidgeCV(alphas=RIDGE_ALPHAS, cv=TimeSeriesSplit(5, gap=gap))


def design(panel: pd.DataFrame, lags: pd.DataFrame, pi12: pd.Series, upto: pd.Timestamp) -> pd.DataFrame:
    """Standardized inputs for all months, using statistics from TRAIN_FROM..upto only."""
    w0 = panel.loc[fc.TRAIN_FROM:upto]
    w = fc.remove_outliers(w0, w0)
    keep = (w.isna().mean() <= 0.10) & (w.std() > 0)
    x = fc.remove_outliers(panel.loc[:, keep], w0.loc[:, keep])
    x = x.join(lags).join(pi12.rename("pi12"))
    win = x.loc[fc.TRAIN_FROM:upto]
    z = (x - win.mean()) / win.std()
    return z.fillna(0.0)


def run(pi12, pim, panel, lags):
    last = pi12.dropna().index[-1]
    origins = [t for t in pi12.loc[fc.START:].index if t < last]
    blocks = [origins[b:b + fc.REFIT_EVERY] for b in range(0, len(origins), fc.REFIT_EVERY)]
    if QUICK:
        blocks = blocks[:2]
    direct = {m: {h: [] for h in fc.HORIZONS} for m in ("LASSO", "Ridge")}
    mhat = {m: pd.DataFrame(np.nan, index=pd.DatetimeIndex(origins), columns=range(1, 13))
            for m in ("LASSO-m", "Ridge-m")}
    nonzero = []
    t_start = time.time()
    for i, block in enumerate(blocks):
        t0 = block[0]
        X = design(panel, lags, pi12, t0)
        for h in fc.HORIZONS:
            ok = [t for t in block if t + pd.DateOffset(months=h) <= last]
            if not ok:
                continue
            la = lasso(h)
            direct["LASSO"][h].append(fc.fit_predict(la, X, pi12, t0, h, ok, pi12))
            direct["Ridge"][h].append(fc.fit_predict(ridge(h), X, pi12, t0, h, ok, pi12))
            nonzero.append({"origin": t0, "model": "LASSO", "h": h, "nonzero": int((la.coef_ != 0).sum()),
                            "inputs": X.shape[1], "alpha": la.alpha_})
        for j in range(1, 13):
            la = lasso(j)
            mhat["LASSO-m"].loc[block, j] = fc.fit_predict(la, X, pim, t0, j, block).values
            mhat["Ridge-m"].loc[block, j] = fc.fit_predict(ridge(j), X, pim, t0, j, block).values
            nonzero.append({"origin": t0, "model": "LASSO-m", "h": j, "nonzero": int((la.coef_ != 0).sum()),
                            "inputs": X.shape[1], "alpha": la.alpha_})
        if i % 8 == 0:
            print(f"  refit {t0:%Y-%m}  ({i + 1}/{len(blocks)}, {time.time() - t_start:.0f}s)", flush=True)
    return direct, mhat, pd.DataFrame(nonzero)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df, tcodes = fc.load_panel()
    pi12, panel, lags, ar, named = fc.build(df, tcodes)
    pim = 100 * (df["CPI"] / df["CPI"].shift(1) - 1)
    print(f"LASSO / ridge: data {fc.DATASET}, factors {fc.FACTORS} -> {OUT}", flush=True)
    direct, mhat, nz = run(pi12, pim, panel, lags)
    nz.to_csv(OUT / "lasso_nonzero.csv", index=False)
    for m, d in mhat.items():
        d.round(5).to_csv(OUT / f"monthly_{m}.csv", index_label="origin")

    rows, cw_rows = [], []
    for h in fc.HORIZONS:
        f = pd.read_csv(mo.OUT / f"forecasts_h{h}.csv", index_col=0, parse_dates=True)
        f = f[["actual", "RW", "RW-B"] + SAVED]
        for m in ("LASSO", "Ridge"):
            p = pd.concat(direct[m][h])
            p.index = p.index + pd.DateOffset(months=h)
            f[m] = p.reindex(f.index)
        for m, d in mhat.items():
            f[m] = mo.combine(d.dropna(), pim, h).reindex(f.index)
        f = f.dropna()
        f.round(4).to_csv(OUT / f"forecasts_h{h}.csv")
        for per, a, b in fc.PERIODS:
            g = f.loc[a:b]
            if len(g) < 12:
                continue
            e = {c: (g[c] - g.actual).values for c in g.columns if c != "actual"}
            r = {c: float(np.sqrt(np.mean(v ** 2))) for c, v in e.items()}
            p_dm = be.holm({m: fc.dm_test(e[m], e["RW-B"], h) for m in NEW})
            p_cw = be.holm({m: cw.tests(g, m, h)[1] for m in NEW})
            row = {"horizon": h, "period": per, "n": len(g)}
            for m in NEW:
                row[f"{m}_vs_RWB"] = round(r[m] / r["RW-B"], 2)
                row[f"{m}_p_dm"] = round(p_dm[m], 3)
                row[f"{m}_p_cw"] = round(p_cw[m], 3)
            for m in SAVED:
                row[f"{m}_vs_RWB"] = round(r[m] / r["RW-B"], 2)
            # linear-with-many-predictors vs linear-with-few, and vs the trees (two-sided DM)
            for a_, b_ in (("LASSO", "AR12"), ("Ridge", "AR12"), ("LASSO-m", "AR-m"), ("Ridge-m", "AR-m"),
                           ("GB", "LASSO"), ("GB-m", "LASSO-m"), ("GB-m", "Ridge-m"), ("RF-m+F", "Ridge-m")):
                row[f"{a_}_vs_{b_}"] = round(r[a_] / r[b_], 2)
                row[f"p_{a_}_vs_{b_}"] = round(fc.dm_test(e[a_], e[b_], h), 3)
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "lasso_ridge_results.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nRMSE relative to RW-B (below 1 = better); Holm-adjusted DM and Clark-West p-values")
    print(t[["horizon", "period", "n"] + [c for c in t.columns if any(c.startswith(m + "_") for m in NEW)
                                         and ("RWB" in c or "_p_" in c)]].to_string(index=False))
    print("\nSaved models relative to RW-B, same months")
    print(t[["horizon", "period"] + [f"{m}_vs_RWB" for m in SAVED]].to_string(index=False))
    print("\nPairwise (two-sided DM p)")
    print(t[["horizon", "period"] + [c for c in t.columns if "_vs_" in c and "RWB" not in c]].to_string(index=False))
    print("\nLASSO: average number of inputs kept")
    print(nz.groupby(["model", "h"]).agg(nonzero=("nonzero", "mean"), inputs=("inputs", "mean")).round(1).to_string())
    (OUT / "run_log.txt").write_text(t.to_string(index=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
