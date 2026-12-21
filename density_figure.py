"""
Predictive densities of model D at two forecast origins (Section 6.2, fig:res-density).

The script reruns forecast_origin (forecast.py) at two origins with the same seed as the main runs and keeps the
predictive mixture of model D in both versions. For the 1- and 10-year yields it draws the Gaussian density without
truncation, the same density truncated at zero, the shadow density (change of variables, eq:shadow-density) and the
realised yield. forecast.py is not changed: its two scoring functions are wrapped for the duration of each call so
that the mixture they receive is kept.

Origins: two of the five fixed for the profile likelihoods (Appendix), chosen before the densities were computed:
December 2014, whose target month is at the bound, and December 2018, whose target month is away from it.

Check: the log densities at the realised yields must equal the log scores of model D in
results/v2/forecasts_qml.csv and forecasts_qml_shadow.csv (to 1e-6). The script stops if they do not.

Usage:  python density_figure.py      (about a minute)
Output: thesis/figures/fig_res_density.pdf, results/exhibits/numbers_density.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import forecast as fc
import shadow
from shadow import g, g_inv, g_prime

ROOT = Path(__file__).parent
FIGDIR = ROOT / "thesis" / "figures"
OUT = ROOT / "results" / "exhibits"
ORIGINS = [("2014-12-31", "at the bound"), ("2018-12-31", "away from the bound")]
MATS = [("y1", "1-year yield"), ("y10", "10-year yield")]

# the style of the other thesis figures (exhibits.py)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
GAUSS_C = "#8a8984"
REAL_C = "#1c5cab"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})

LINES = []


def note(s=""):
    print(s)
    LINES.append(s)


def mixture_D(df, t, shadow_version):
    """Rerun forecast_origin at origin index t as forecast.py main() does; return model D's mixture
    (location mu (8,), component standard deviations sd (N_PRED x 8)) and its result row."""
    kept = []
    mix, sha = fc.mixture_scores, fc.shadow_scores

    def keep(score):
        def wrapped(y, mu, covs, rng):
            kept.append((mu.copy(), covs.copy()))
            return score(y, mu, covs, rng)
        return wrapped

    fc.mixture_scores, fc.shadow_scores = keep(mix), keep(sha)
    try:
        rng = np.random.default_rng(1000 + t)            # the seed of forecast.py main()
        rows = fc.forecast_origin(df, t, "var", "qml", rng, shadow=shadow_version)
    finally:
        fc.mixture_scores, fc.shadow_scores = mix, sha
    assert len(kept) == len(rows), "one scoring call per model expected"
    k = [r["model"] for r in rows].index("D")
    mu, covs = kept[k]
    return mu, np.sqrt(np.einsum("mjj->mj", covs)), rows[k]


def gauss_pdf(x, m, sd):
    """Equal-weight mixture of N(m, sd_k^2) at the points x."""
    return (norm.pdf((np.asarray(x)[:, None] - m) / sd) / sd).mean(1)


def check_saved(origin, row, csv, col):
    """The rerun must reproduce the saved log scores of model D."""
    path = ROOT / "results" / "v2" / csv
    if not path.exists():
        note(f"  (no {csv}: saved scores not checked)")
        return
    s = pd.read_csv(path, parse_dates=["origin"])
    s = s[(s.origin == pd.Timestamp(origin)) & (s.model == "D")].iloc[0]
    d = max(abs(s[f"{col}_{c}"] - row[f"{col}_{c}"]) for c, _ in MATS)
    if d > 1e-6:                                         # as in tools/compare_results.py: below 1e-6 is rounding
        raise SystemExit(f"rerun differs from the saved log scores in {csv} at {origin}: {d:.2e}")
    note(f"  matches the saved log scores in {csv} (largest difference {d:.0e})")


def main():
    shadow.set_gamma(1.0)
    dg = pd.read_csv(fc.DATA / "monthly.csv", index_col="month", parse_dates=True)
    ds = pd.read_csv(fc.DATA / "monthly_shadow.csv", index_col="month", parse_dates=True)

    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.4))
    note("PREDICTIVE DENSITIES OF MODEL D (yields in percent, widths in basis points)")
    for col, (origin, regime) in enumerate(ORIGINS):
        t = dg.index.get_loc(pd.Timestamp(origin))
        assert ds.index[t] == dg.index[t]
        target = dg.index[t + 1]
        mu_g, sd_g, row_g = mixture_D(dg, t, False)
        mu_s, sd_s, row_s = mixture_D(ds, t, True)
        note(f"\norigin {origin}, target {target:%B %Y} ({regime})")
        check_saved(origin, row_g, "forecasts_qml.csv", "logsT")
        check_saved(origin, row_s, "forecasts_qml_shadow.csv", "logs")
        for r, (c, label) in enumerate(MATS):
            j = fc.YCOLS.index(c)
            y = dg[c].values[t + 1]
            mg, sg, ms, ss = mu_g[j], sd_g[:, j], mu_s[j], sd_s[:, j]
            p_pos = norm.cdf(mg / sg).mean()

            # log densities at the outcome: they are the log scores of the main runs
            lu = np.log(gauss_pdf([y], mg, sg)[0])
            lt = lu - np.log(p_pos)
            yb = g_inv(np.array([y]))[0]
            ls = np.log(gauss_pdf([yb], ms, ss)[0] / g_prime(np.array([yb]))[0])
            assert abs(lt - row_g[f"logsT_{c}"]) < 1e-9 and abs(ls - row_s[f"logs_{c}"]) < 1e-9

            # central 90% intervals (as in forecast.py)
            qu = [fc.mixture_quantile(mg, sg, p) for p in (0.05, 0.95)]
            qt = [fc.mixture_quantile(mg, sg, 1 - p_pos + p * p_pos) for p in (0.05, 0.95)]
            qs = [float(g(fc.mixture_quantile(ms, ss, p))) for p in (0.05, 0.95)]
            note(f"  {label}: outcome {y:.3f}; P(y<0) untruncated {1 - p_pos:.3f}")
            note(f"    log density at the outcome: untruncated {lu:.3f}, truncated {lt:.3f}, shadow {ls:.3f}")
            for name, q in (("untruncated", qu), ("truncated", qt), ("shadow", qs)):
                note(f"    90% interval {name:11s} [{q[0]:.3f}, {q[1]:.3f}], width {100 * (q[1] - q[0]):.0f}")

            # plotting range: the central 99.6% of the untruncated and shadow forecasts, and the outcome
            lo = min(fc.mixture_quantile(mg, sg, 0.002), float(g(fc.mixture_quantile(ms, ss, 0.002))), y)
            hi = max(fc.mixture_quantile(mg, sg, 0.998), float(g(fc.mixture_quantile(ms, ss, 0.998))), y)
            pad = 0.06 * (hi - lo)
            lo, hi = lo - pad, hi + pad
            x = np.linspace(lo, hi, 600)
            ax = axes[r, col]
            du = gauss_pdf(x, mg, sg)
            ax.plot(x, du, color=GAUSS_C, lw=1.0, ls=":", label="Gaussian, untruncated")
            if lo < 0:
                neg = x <= 0
                ax.fill_between(x[neg], 0, du[neg], color=GAUSS_C, alpha=0.25, lw=0)
            xp = np.r_[0.0, 0.0, x[x > 0]] if lo < 0 else x
            dt = gauss_pdf(xp, mg, sg) / p_pos
            if lo < 0:
                dt[0] = 0.0                               # the jump at zero
            ax.plot(xp, dt, color=GAUSS_C, lw=1.2, ls="--", label="Gaussian, truncated")
            yb_grid = np.linspace(fc.mixture_quantile(ms, ss, 1e-6), fc.mixture_quantile(ms, ss, 1 - 1e-6), 2000)
            xs, dsh = g(yb_grid), gauss_pdf(yb_grid, ms, ss) / g_prime(yb_grid)
            keep = (xs >= lo) & (xs <= hi)
            ax.plot(xs[keep], dsh[keep], color=INK, lw=1.2, label="Shadow")
            ax.axvline(y, color=REAL_C, lw=1.0, label="Realised yield")
            ax.set_xlim(lo, hi)
            ax.set_ylim(0, None)
            ax.margins(y=0.04)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"({'abcd'[2 * r + col]}) {label}, {target:%B %Y}", fontsize=9, loc="left")
            if col == 0:
                ax.set_ylabel("Density")
            if r == 1:
                ax.set_xlabel("Yield (percent)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    for col, (_, regime) in enumerate(ORIGINS):           # one header per column
        pos = axes[0, col].get_position()
        fig.text((pos.x0 + pos.x1) / 2, 0.895, f"Target month {regime}", ha="center", va="bottom", fontsize=9,
                 style="italic")
    return fig


if __name__ == "__main__":
    fig = main()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / "fig_res_density.pdf")
    fig.savefig(OUT / "fig_res_density_check.png", dpi=140)
    (OUT / "numbers_density.txt").write_text("\n".join(LINES) + "\n")
    print("wrote thesis/figures/fig_res_density.pdf and results/exhibits/numbers_density.txt")
