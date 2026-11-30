"""Experiment 15: two explanations, tested.

1. Why FAAR does badly. AR and FAAR see 12-month inflation and only the last 3 monthly rates,
   so they cannot compute the base effect, which needs the monthly rates from up to 11 months
   back. AR12 sees all 12. If that is the reason, adding the 12 lags to FAAR (FAAR12) should
   bring it close to AR12, and the remaining gap is what the factors cost or add.
   Variants (all linear, same refits and data as the pre-specified run, simple factor step):
     AR, AR12, FAAR (3 lags + 5 factors), FAAR12 (12 lags + 5 factors), FAAR12-1, FAAR12-2
     (12 lags + 1 or 2 factors).
2. What drives the gains in 2008-09. RW-B assumes the coming monthly rates equal the average
   of the last 12. The models instead react to the most recent rates. The gain over RW-B
   should then come from months in which the recent rates differ most from the 12-month
   average. For the saved monthly-rate forecasts, the squared-error gain over RW-B,
   d = e(RW-B)^2 - e(model)^2, is split by target month and by the gap at the origin between
   the last 3 monthly rates and the 12-month average.

    US_DATA=fredmd python explain.py   -> results/explain/
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import forecast as fc
from base_effect import rw_b
from forecast import PERIODS, dm_test

OUT = fc.ROOT / "results" / "explain"
HORIZONS = (1, 3, 6, 12)


def faar_variants(pi12, pim, panel, lags):
    ar3 = pd.DataFrame({"pi12": pi12, **{f"pim_l{k}": pim.shift(k) for k in range(3)}})
    ar12 = lags.join(pi12.rename("pi12"))
    out = {}
    for h in HORIZONS:
        last = pi12.dropna().index[-1]
        origins = [t for t in pi12.loc[fc.START:].index if t + pd.DateOffset(months=h) <= last]
        preds = {k: [] for k in ("AR", "AR12", "FAAR", "FAAR12", "FAAR12-1", "FAAR12-2")}
        for b in range(0, len(origins), fc.REFIT_EVERY):
            block = origins[b:b + fc.REFIT_EVERY]
            t0 = block[0]
            F = fc.factors(panel, t0, fc.N_FACTORS)
            for name, X in (("AR", ar3), ("AR12", ar12), ("FAAR", ar3.join(F)), ("FAAR12", ar12.join(F)),
                            ("FAAR12-1", ar12.join(F[["F1"]])), ("FAAR12-2", ar12.join(F[["F1", "F2"]]))):
                preds[name].append(fc.fit_predict(LinearRegression(), X, pi12, t0, h, block))
        origin = pd.DatetimeIndex(origins)
        target = origin + pd.DateOffset(months=h)
        r = pd.DataFrame({k: pd.concat(v).values for k, v in preds.items()}, index=target)
        r.insert(0, "RW-B", rw_b(pi12, pim, h).reindex(origin).values)
        r.insert(0, "actual", pi12.reindex(target).values)
        out[h] = r.dropna()
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)
    assert fc.DATASET == "fredmd" and fc.FACTORS == "simple"
    df, tcodes = fc.load_panel()
    pi12, panel, lags, _, _ = fc.build(df, tcodes)
    pim = 100 * (df["CPI"] / df["CPI"].shift(1) - 1)

    # 1. FAAR
    res = faar_variants(pi12, pim, panel, lags)
    saved = {h: pd.read_csv(fc.ROOT / "results/fredmd_change" / f"forecasts_h{h}.csv", index_col=0, parse_dates=True)
             for h in HORIZONS}
    for h in HORIZONS:          # the AR and FAAR here must equal the pre-specified run
        s = saved[h].reindex(res[h].index)
        assert np.allclose(s.AR, res[h].AR, atol=1e-4) and np.allclose(s.FAAR, res[h].FAAR, atol=1e-4), h  # saved to 4 decimals
    rows = []
    models = ["AR", "FAAR", "AR12", "FAAR12", "FAAR12-1", "FAAR12-2"]
    for h, f in res.items():
        f.round(4).to_csv(OUT / f"faar_forecasts_h{h}.csv")
        for per, a, b in PERIODS:
            g = f.loc[a:b]
            eb = (g["RW-B"] - g.actual).values
            row = {"horizon": h, "period": per, "n": len(g)}
            praw = {}
            for m in models:
                em = (g[m] - g.actual).values
                row[m] = round(float(np.sqrt(np.mean(em ** 2) / np.mean(eb ** 2))), 2)
                praw[m] = dm_test(em, eb, h)
            ef12, e12 = (g.FAAR12 - g.actual).values, (g.AR12 - g.actual).values
            row["FAAR12_vs_AR12"] = round(float(np.sqrt(np.mean(ef12 ** 2) / np.mean(e12 ** 2))), 2)
            row["p_FAAR12_vs_AR12"] = round(dm_test(ef12, e12, h), 3)
            rows.append(row)
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "faar.csv", index=False)
    print("1. Linear models relative to RW-B (simple factor step)\n" + t1.to_string(index=False))

    # 2. 2008-09
    m = {h: pd.read_csv(fc.ROOT / "results/fredmd_lasso_ridge_em" / f"forecasts_h{h}.csv", index_col=0, parse_dates=True)
         for h in (1, 3, 6)}
    m3 = pim.rolling(3).mean()
    m12 = pim.rolling(12).mean()
    gap = (m3 - m12).abs()                       # at the origin
    mods = ["AR-m", "GB-m", "RF-m+F", "Ridge-m"]
    rows, months = [], []
    for h, f in m.items():
        f = f.dropna()
        origin = f.index - pd.DateOffset(months=h)
        gp = gap.reindex(origin).values
        top = gp >= np.nanquantile(gp, 0.9)
        crisis = (f.index >= "2008-07-01") & (f.index <= "2009-12-01")
        eb2 = (f["RW-B"] - f.actual) ** 2
        for mo in mods:
            d = eb2 - (f[mo] - f.actual) ** 2
            rows.append({"horizon": h, "model": mo, "total_gain": round(d.sum(), 2),
                         "share_2008_09_pct": round(100 * d[crisis].sum() / d.sum(), 0),
                         "share_top10pct_gap_pct": round(100 * d[top].sum() / d.sum(), 0),
                         "share_top10pct_gap_excl_2008_09_pct": round(100 * d[top & ~crisis].sum() / d.sum(), 0),
                         "rel_rmse_top_gap": round(float(np.sqrt((f[mo] - f.actual)[top].pow(2).mean() / eb2[top].mean())), 2),
                         "rel_rmse_other": round(float(np.sqrt((f[mo] - f.actual)[~top].pow(2).mean() / eb2[~top].mean())), 2)})
        if h == 1:
            c = f.loc["2008-07-01":"2009-12-01"]
            months = pd.DataFrame({"actual": c.actual, "RW-B": c["RW-B"], **{mo: c[mo] for mo in mods},
                                   "pim_origin": pim.reindex(c.index - pd.DateOffset(months=1)).values,
                                   "m12_origin": m12.reindex(c.index - pd.DateOffset(months=1)).values}).round(2)
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "gain_by_gap.csv", index=False)
    months.to_csv(OUT / "crisis_months_h1.csv")
    top_months = gap.loc["2000":"2025"].sort_values(ascending=False).head(12)
    print("\n2. Squared-error gain over RW-B, 2000-2026: share from target months Jul 2008-Dec 2009, and from"
          " origins in the top 10% of |mean of last 3 monthly rates - mean of last 12|\n" + t2.to_string(index=False))
    print("\nLargest gaps (origin month, percentage points):\n" + top_months.round(2).to_string())
    print("\n1-month forecasts, Jul 2008-Dec 2009\n" + months.to_string())


if __name__ == "__main__":
    main()
