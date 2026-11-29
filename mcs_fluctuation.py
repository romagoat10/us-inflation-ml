"""Experiment 12: model confidence set and fluctuation test, on the saved forecasts.

1. Model confidence set (Hansen, Lunde and Nason, 2011). For each horizon and period, the set of
   models that cannot be distinguished from the best one at the 10% level (squared loss, Tmax
   statistic, moving-block bootstrap with blocks of 12 months, 2000 draws). Models are removed one
   at a time; a model's MCS p-value is the largest bootstrap p-value up to its removal.
   Two sets of models:
     revised   all 18 models on revised FRED-MD data (CPI, FRED-MD factor step), incl. RW and RW-B
     real time the 11 models of the real-time run (Section 5.4), incl. RW and RW-B

2. Fluctuation test (Giacomini and Rossi, 2010). The Diebold-Mariano statistic against RW-B in a
   rolling 60-month window over 2000-2026, scaled by the full-sample Newey-West variance
   (h-1 lags). Two-sided 5% critical values for the window share mu = 60 / P are simulated from
   the limiting distribution sup_r |B(r + mu) - B(r)| / sqrt(mu). Positive = better than RW-B.
   With an expanding estimation window and nested models the test is an approximation.

Reads only saved forecasts; no model is refit.

    python mcs_fluctuation.py   -> results/mcs_fluctuation/
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecast import PERIODS, ROOT

RES = ROOT / "results"
OUT = RES / "mcs_fluctuation"
HORIZONS = (1, 3, 6, 12)
ALPHA = 0.10
B = 2000
BLOCK = 12
WINDOW = 60
SEED = 0
FLUCT_MODELS = ["AR12", "GB", "AR-m", "GB-m", "RF-m+F", "Ridge-m"]
# categorical slots of the reference palette, plus a marker shape per model
STYLE = {"AR12": ("#2a78d6", "-"), "GB": ("#eb6834", "-"), "AR-m": ("#1baf7a", "--"),
         "GB-m": ("#eda100", "--"), "RF-m+F": ("#e87ba4", "--"), "Ridge-m": ("#6250d6", ":")}


def revised(h: int) -> pd.DataFrame:
    """All revised-data forecasts for one horizon, aligned on target month."""
    f = pd.read_csv(RES / "fredmd_lasso_ridge_em" / f"forecasts_h{h}.csv", index_col=0, parse_dates=True)
    d = pd.read_csv(RES / "fredmd_change_em" / f"forecasts_h{h}.csv", index_col=0, parse_dates=True)
    m = pd.read_csv(RES / "fredmd_monthly_em" / f"forecasts_h{h}.csv", index_col=0, parse_dates=True)
    assert np.allclose(d.GB.reindex(f.index), f.GB) and np.allclose(m["GB-m"].reindex(f.index), f["GB-m"])
    f = f.join(d[["AR", "FAAR", "GB+X", "GB+F", "RF+F", "AVG"]]).join(m[["GB-m+F"]])
    return f.dropna()


def realtime(h: int) -> pd.DataFrame:
    return pd.read_csv(RES / "realtime" / f"forecasts_h{h}.csv", index_col=0, parse_dates=True).dropna()


def block_indices(n: int, rng) -> np.ndarray:
    """B x n moving-block bootstrap index draws."""
    k = int(np.ceil(n / BLOCK))
    starts = rng.integers(0, n - BLOCK + 1, size=(B, k))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(B, -1)[:, :n]
    return idx


def mcs(loss: pd.DataFrame, rng) -> pd.Series:
    """MCS p-values (Tmax statistic) for the columns of `loss`."""
    L = loss.values
    n = len(L)
    idx = block_indices(n, rng)
    boot_means = L[idx].mean(axis=1)            # B x m
    means = L.mean(axis=0)                      # m
    alive = list(range(L.shape[1]))
    pvals, running = {}, 0.0
    while len(alive) > 1:
        a = np.array(alive)
        dbar = means[a] - means[a].mean()                       # loss relative to the set average
        dstar = boot_means[:, a] - boot_means[:, a].mean(axis=1, keepdims=True)
        var = ((dstar - dbar) ** 2).mean(axis=0)
        t = dbar / np.sqrt(var)
        tstar = ((dstar - dbar) / np.sqrt(var)).max(axis=1)
        p = float((tstar >= t.max()).mean())
        running = max(running, p)
        worst = a[int(np.argmax(t))]
        pvals[loss.columns[worst]] = running
        alive.remove(worst)
    pvals[loss.columns[alive[0]]] = 1.0
    return pd.Series(pvals)[loss.columns]


def nw_var(d: np.ndarray, h: int) -> float:
    dc = d - d.mean()
    n = len(d)
    v = dc @ dc / n
    for L in range(1, h):
        v += 2 * (1 - L / h) * (dc[L:] @ dc[:-L]) / n
    return v


def fluct_critical(mu: float, rng, paths: int = 20000, steps: int = 1000) -> float:
    """5% two-sided critical value of sup_r |B(r+mu) - B(r)| / sqrt(mu), simulated in chunks."""
    w = max(1, int(round(mu * steps)))
    sups = []
    for _ in range(paths // 2000):
        bm = np.cumsum(rng.standard_normal((2000, steps)) / np.sqrt(steps), axis=1)
        bm = np.hstack([np.zeros((2000, 1)), bm])
        diff = (bm[:, w:] - bm[:, :-w]) / np.sqrt(w / steps)
        sups.append(np.abs(diff).max(axis=1))
    return float(np.quantile(np.concatenate(sups), 0.95))


def fluctuation(f: pd.DataFrame, h: int, crit_cache: dict, rng) -> pd.DataFrame:
    P = len(f)
    mu = WINDOW / P
    key = round(mu, 3)
    if key not in crit_cache:
        crit_cache[key] = fluct_critical(mu, rng)
    out = {}
    eb = (f.actual - f["RW-B"]) ** 2
    for m in FLUCT_MODELS:
        d = (eb - (f.actual - f[m]) ** 2).values           # positive = model better than RW-B
        s = np.sqrt(nw_var(d, h))
        stat = pd.Series(d, index=f.index).rolling(WINDOW).sum() / (np.sqrt(WINDOW) * s)
        out[m] = stat
    r = pd.DataFrame(out).dropna()
    r.attrs["crit"] = crit_cache[key]
    return r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    rows = []
    for label, load in (("revised", revised), ("real time", realtime)):
        for h in HORIZONS:
            f = load(h)
            models = [c for c in f.columns if c != "actual"]
            for per, a, b in PERIODS:
                g = f.loc[a:b]
                loss = pd.DataFrame({m: (g[m] - g.actual) ** 2 for m in models})
                p = mcs(loss, rng)
                for m in models:
                    rows.append({"data": label, "horizon": h, "period": per, "n": len(g), "model": m,
                                 "mcs_p": round(p[m], 3), "in_mcs": bool(p[m] >= ALPHA)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "mcs.csv", index=False)

    pd.set_option("display.width", 250)
    print(f"Model confidence set at {int(100 * (1 - ALPHA))}%: models kept (MCS p-value >= {ALPHA})")
    for (label, h, per), g in t.groupby(["data", "horizon", "period"], sort=False):
        kept = g[g.in_mcs].sort_values("mcs_p", ascending=False)
        print(f"{label:9s} h{h:<2d} {per:9s} n={g.n.iloc[0]:3d} kept {len(kept):2d}/{len(g)}: "
              + ", ".join(f"{m}({p:.2f})" for m, p in zip(kept.model, kept.mcs_p)))
    share = t.groupby(["data", "model"]).in_mcs.agg(["sum", "size"])
    print("\nNumber of the 12 cells in which each model is in the MCS")
    print(share.unstack(0).to_string())

    crit, frows, curves = {}, [], {}
    for h in HORIZONS:
        f = revised(h)
        r = fluctuation(f, h, crit, rng)
        curves[h] = r
        c = r.attrs["crit"]
        for m in FLUCT_MODELS:
            s = r[m]
            frows.append({"horizon": h, "model": m, "P": len(f), "crit_5pct": round(c, 2),
                          "max": round(s.max(), 2), "min": round(s.min(), 2),
                          "better_months": int((s > c).sum()), "worse_months": int((s < -c).sum()),
                          "first_better": s[s > c].index.min(), "last_better": s[s > c].index.max()})
        r.round(3).to_csv(OUT / f"fluctuation_h{h}.csv")
    ft = pd.DataFrame(frows)
    ft.to_csv(OUT / "fluctuation_summary.csv", index=False)
    print(f"\nFluctuation test against RW-B, rolling {WINDOW}-month window (window end months shown)")
    print(ft.to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
    for ax, h in zip(axes.ravel(), HORIZONS):
        r, c = curves[h], curves[h].attrs["crit"]
        ax.axhspan(-c, c, color="#f0efec", zorder=0)
        for lev in (c, -c):
            ax.axhline(lev, color="#52514e", lw=0.8, ls="--")
        ax.axhline(0, color="#52514e", lw=0.6)
        for m in FLUCT_MODELS:
            col, ls = STYLE[m]
            ax.plot(r.index, r[m], color=col, lw=1.6, ls=ls, label=m)
        ax.set_title(f"{h} month{'s' if h > 1 else ''} ahead", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].set_ylabel("Fluctuation statistic")
    axes[1, 0].set_ylabel("Fluctuation statistic")
    for ax in axes[1]:
        ax.set_xlabel("End of 60-month window")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8.5)
    fig.suptitle("Rolling accuracy against RW-B (above the dashed band = significantly better at 5%)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "figure_fluctuation.png", dpi=160)
    plt.close(fig)
    print("saved", OUT / "figure_fluctuation.png")


if __name__ == "__main__":
    main()
