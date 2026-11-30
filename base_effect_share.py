"""Experiment 16: how much of each model's gain over the random walk RW-B already has.

For a model m that beats the random walk, the gain in mean squared error is MSE(RW) - MSE(m).
RW-B, which has no parameters, gains MSE(RW) - MSE(RW-B). The share of the model's gain that
RW-B already captures is

    share = [MSE(RW) - MSE(RW-B)] / [MSE(RW) - MSE(m)].

A share of 100% means the model gains exactly what the arithmetic gives; above 100% means the
model is less accurate than RW-B. Computed on saved forecasts for 2000-2026 and by period,
horizons 1, 3 and 6 months (at 12 months RW-B equals RW).

    python base_effect_share.py   -> results/base_effect_share/
"""
import sys

import numpy as np
import pandas as pd

from forecast import PERIODS, ROOT

RES = ROOT / "results"
OUT = RES / "base_effect_share"
HORIZONS = (1, 3, 6)


def read(d, h):
    return pd.read_csv(RES / d / f"forecasts_h{h}.csv", index_col=0, parse_dates=True)


def revised(h):
    d = read("fredmd_change", h)
    m = read("fredmd_monthly_em", h)
    return d[["actual", "RW", "GB", "GB+F", "RF+F"]].join(m[["RW-B", "AR12", "AR-m", "GB-m", "GB-m+F", "RF-m+F"]],
                                                          how="inner").dropna()


def realtime(h):
    return read("realtime", h)[["actual", "RW", "RW-B", "AR12", "GB", "GB+F", "RF+F", "AR-m", "GB-m", "GB-m+F",
                                "RF-m+F"]].dropna()


MODELS = ["AR12", "GB", "GB+F", "RF+F", "AR-m", "GB-m", "GB-m+F", "RF-m+F"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    rows = []
    for data, load in (("revised", revised), ("real time", realtime)):
        for h in HORIZONS:
            f = load(h)
            for per, a, b in [("2000-2026", "2000-01-01", "2100-01-01")] + PERIODS:
                g = f.loc[a:b]
                mse = {c: float(((g[c] - g.actual) ** 2).mean()) for c in ["RW", "RW-B"] + MODELS}
                for m in MODELS:
                    gain_m = mse["RW"] - mse[m]
                    rows.append({"data": data, "horizon": h, "period": per, "model": m, "n": len(g),
                                 "rel_rmse_vs_RW": np.sqrt(mse[m] / mse["RW"]),
                                 "rwb_rel_rmse_vs_RW": np.sqrt(mse["RW-B"] / mse["RW"]),
                                 "share_pct": 100 * (mse["RW"] - mse["RW-B"]) / gain_m if gain_m > 0 else np.nan})
    t = pd.DataFrame(rows)
    t.round(3).to_csv(OUT / "share.csv", index=False)
    full = t[t.period == "2000-2026"].pivot_table(index=["data", "horizon"], columns="model", values="share_pct",
                                                    sort=False)[MODELS]
    full.round(0).to_csv(OUT / "share_2000_2026.csv")
    print("Share of each model's MSE gain over RW that RW-B already captures, 2000-2026 (%)")
    print(full.round(0).to_string())
    rel = t[t.period == "2000-2026"].pivot_table(index=["data", "horizon"], columns="model",
                                                 values="rel_rmse_vs_RW", sort=False)[MODELS]
    rel["RW-B"] = t[t.period == "2000-2026"].groupby(["data", "horizon"], sort=False).rwb_rel_rmse_vs_RW.first()
    rel.round(2).to_csv(OUT / "rel_rmse_vs_RW_2000_2026.csv")
    print("\nRMSE relative to RW, 2000-2026\n" + rel.round(2).to_string())
    print("\nBy period (revised):")
    print(t[(t.data == "revised") & (t.period != "2000-2026")].pivot_table(
        index=["horizon", "period"], columns="model", values="share_pct", sort=False)[MODELS].round(0).to_string())


if __name__ == "__main__":
    main()
