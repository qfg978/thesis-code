"""
Exhibits for Chapter 6 and the appendix, computed from the saved forecasts. Nothing is re-estimated.

Conventions (Chapter 4):
  - headline log score: average truncated log score over 1, 2, 3, 5, 7, 10y; higher is better
  - CRPS: average truncated CRPS over the same maturities, reported in basis points; lower is better
  - differences are first model minus second model, e.g. D-B: positive log score / negative CRPS favours D
  - bound: target month at the bound by the month-end target range (95 months), away 105
  - means, contrasts and t-statistics from regressions on the full chronological series,
    Newey-West with 3 lags (evaluate.hac_ols / evaluate.group_stats)
  - coverage and width of the central 90% interval of the forecast that is scored (q05_/q95_ columns)

Sources: results/v2/<run>.csv (q05/q95 quantiles are read from results/v3/<run>.csv instead if that folder exists).
Usage:  python exhibits.py tables       -> main-text tables and their appendix companions
        python exhibits.py figures      -> thesis/figures/fig_res_*.pdf
        python exhibits.py diagnostics  -> VAR stability, profile likelihoods (results/exhibits/profile_beta.csv)
        python exhibits.py appendix     -> remaining appendix tables (run after diagnostics)
Every mode writes the numbers behind its exhibits to results/exhibits/numbers_<mode>.txt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as ev

ROOT = Path(__file__).parent
V2, V3 = ROOT / "results" / "v2", ROOT / "results" / "v3"
TABLES = ROOT / "thesis" / "tables"
OUT = ROOT / "results" / "exhibits"
H = ["y1", "y2", "y3", "y5", "y7", "y10"]
ALL = H + ["y20", "y30"]
MAT_LABEL = {c: c[1:] + "y" for c in ALL}
MODELS = ["RW", "M0", "A", "B", "C", "D"]
MARCH_2020 = pd.Timestamp("2020-03-31")
INCLUDE_BAYES = False   # the Bayesian estimation is not part of the thesis; True would add its rows to res_calib,
                        # app_calib_cov and res_robust (needs results/v2/forecasts_bayes.csv)
LOG = []


def note(s=""):
    LOG.append(str(s))


def load(name):
    """Forecasts of one run, by model, indexed by target month, with the headline series added."""
    f = pd.read_csv(V2 / f"{name}.csv", parse_dates=["origin", "target"])
    q = V3 / f"{name}.csv"
    if q.exists():
        qq = pd.read_csv(q, parse_dates=["origin"])
        qc = [c for c in qq.columns if c.startswith(("q05_", "q95_"))]
        f = f.merge(qq[["origin", "model"] + qc], on=["origin", "model"], how="left")
        assert not f[qc].isna().any().any(), f"incomplete quantiles in {q}"
    new = {}
    for c in ALL:
        new[f"pneg_{c}"] = 1 - np.exp(f[f"logs_{c}"] - f[f"logsT_{c}"])
        new[f"pitT_{c}"] = (f[f"pit_{c}"] - new[f"pneg_{c}"]) / (1 - new[f"pneg_{c}"])
    new["ls"] = f[[f"logsT_{c}" for c in H]].mean(axis=1)
    new["ls_raw"] = f[[f"logs_{c}" for c in H]].mean(axis=1)                # untruncated densities
    new["ls8"] = f[[f"logsT_{c}" for c in ALL]].mean(axis=1)                # supplement: all eight maturities
    new["crps"] = 100 * f[[f"crpsT_{c}" for c in H]].mean(axis=1)          # basis points
    f = pd.concat([f, pd.DataFrame(new)], axis=1)
    w = {m: g.set_index("target").sort_index() for m, g in f.groupby("model")}
    assert all(len(w[m]) == 200 for m in MODELS), name
    return w


def load_srw():
    """The shadow random walk (tools/shadow_rw.py), with the same derived columns as load(); None if not run."""
    fp = V2 / "forecasts_shadow_rw.csv"
    if not fp.exists():
        return None
    f = pd.read_csv(fp, parse_dates=["origin", "target"]).set_index("target").sort_index()
    for c in ALL:
        f[f"pitT_{c}"] = f[f"pit_{c}"]                                  # no mass below the bound
    f["ls"] = f[[f"logsT_{c}" for c in H]].mean(axis=1)
    f["ls_raw"] = f["ls"]
    f["ls8"] = f[[f"logsT_{c}" for c in ALL]].mean(axis=1)
    f["crps"] = 100 * f[[f"crpsT_{c}" for c in H]].mean(axis=1)
    assert len(f) == 200
    return f


def lab_m(vname, m):
    return m if m in ("RW", "SRW") else f"{vname} {m}"


def diff_stats(d, ranges=None, lags=3):
    """Full-sample mean and t, and away / bound / contrast from the regressions on the full series."""
    d = d.dropna()
    g = ev.group_stats(d, lags, ranges)
    return {"full": ev.nw_t(d, lags), "away": g["away"], "bound": g["bound"], "contrast": g["contrast"],
            "n": g["n"]}


ORIGIN_BOUND = [("2008-12-01", "2015-11-30"), ("2020-03-01", "2022-02-28")]   # origin month-end in 0-0.25%


def diff_stats_origin(d, origins, lags=3):
    """Away / bound / contrast with the bound dummy dated at the forecast origin (96 bound, 104 away)."""
    keep = d.notna().values
    d, origins = d[keep], pd.DatetimeIndex(origins[keep])
    B = ev.bound_dummy(origins, ORIGIN_BOUND)
    (a, c), (ta, tc) = ev.hac_ols(d.values, np.column_stack([1 - B, B]), lags)
    (_, b), (_, tb) = ev.hac_ols(d.values, np.column_stack([np.ones(len(B)), B]), lags)
    return {"full": ev.nw_t(d, lags), "away": (a, ta), "bound": (c, tc), "contrast": (b, tb),
            "n": (int((1 - B).sum()), int(B.sum()))}


def level_stats(x):
    B = ev.bound_dummy(x.index).astype(bool)
    return {"full": x.mean(), "bound": x[B].mean(), "away": x[~B].mean()}


def mt(v, dec=3):
    """'mean [t]' cell."""
    m, t = v
    return f"${m:.{dec}f}$ [${t:.2f}$]"


def fm(v):
    """mean [t] for the plain-text log"""
    return f"{v[0]:+.4f} [{v[1]:+.2f}]"


def lv(x, dec=3):
    return f"${x:.{dec}f}$"


def write(name, body):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text(body)
    note(f"wrote thesis/tables/{name}.tex")


def table(label, caption, colspec, header, rows, notes, size=r"\small", sep=None):
    """A booktabs table in threeparttable; rows are lists of strings or a panel title string."""
    lines = [r"\begin{table}[tbp]", r"\centering", r"\begin{threeparttable}",
             rf"\caption{{{caption}}}\label{{{label}}}", size] + ([rf"\setlength{{\tabcolsep}}{{{sep}}}"] if sep else []) + [
             rf"\begin{{tabular}}{{{colspec}}}",
             r"\toprule"] + header + [r"\midrule"]
    ncol = colspec.count("c") + colspec.count("l") + colspec.count("r")
    first = True
    k = 0
    for r in rows:
        if isinstance(r, str) and r.startswith("Panel:"):
            r = f"Panel {chr(65 + k)}:" + r[len("Panel:"):]
        if isinstance(r, str) and r.startswith("Panel"):
            k += 1
        if isinstance(r, str):
            if not first:
                lines.append(r"\addlinespace")
            lines.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{r}}}}} \\")
        else:
            lines.append(" & ".join(r) + r" \\")
        first = False
    lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}\footnotesize",
              rf"\item \emph{{Notes:}} {notes}", r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
DESC_T = r"Bracketed $t$-statistics are descriptive (\cref{sec:design-scores})."
SH = r"shadow ($\gamma=1$)"


def tab_rank(G, S):
    """Score levels by model, Gaussian and shadow, and shadow minus Gaussian in both scores."""
    srw = "SRW" in S
    rows = ["Panel A: headline log score (higher is better)"]
    for m in MODELS:
        g, s = level_stats(G[m]["ls"]), level_stats(S[m]["ls"])
        rows.append([m] + [lv(g[k]) for k in ("full", "bound", "away")] + [lv(s[k]) for k in ("full", "bound", "away")])
    if srw:
        s = level_stats(S["SRW"]["ls"])
        rows.append(["SRW", "--", "--", "--"] + [lv(s[k]) for k in ("full", "bound", "away")])
        note(f"\nSRW levels: ls {s['full']:.4f} {s['bound']:.4f} {s['away']:.4f}")
    rows.append("Panel B: CRPS in basis points (lower is better)")
    for m in MODELS:
        g, s = level_stats(G[m]["crps"]), level_stats(S[m]["crps"])
        rows.append([m] + [lv(g[k], 2) for k in ("full", "bound", "away")] + [lv(s[k], 2) for k in ("full", "bound", "away")])
    if srw:
        s = level_stats(S["SRW"]["crps"])
        rows.append(["SRW", "--", "--", "--"] + [lv(s[k], 2) for k in ("full", "bound", "away")])
        note(f"SRW levels: crps {s['full']:.4f} {s['bound']:.4f} {s['away']:.4f}")
    rows.append("Panel C: shadow minus Gaussian, mean difference [$t$]")
    rows.append(["", r"\multicolumn{3}{c}{Log score}", r"\multicolumn{3}{c}{CRPS (bp)}", "", "", "", ""][:3])
    rows.append(["", "Full", "Bound", "Away", "Full", "Bound", "Away"])
    note("\nSHADOW MINUS GAUSSIAN (log score / CRPS bp): full, bound, away, contrast")
    for m in (["RW"] if srw else []) + MODELS[1:]:
        sm = "SRW" if m == "RW" else m
        d = diff_stats(S[sm]["ls"] - G[m]["ls"])
        dc = diff_stats(S[sm]["crps"] - G[m]["crps"])
        rows.append(["SRW$-$RW" if m == "RW" else m] + [f"${d[k][0]:.3f}$" for k in ("full", "bound", "away")]
                    + [f"${dc[k][0]:.3f}$" for k in ("full", "bound", "away")])
        rows.append([""] + [f"[${d[k][1]:.2f}$]" for k in ("full", "bound", "away")]
                    + [f"[${dc[k][1]:.2f}$]" for k in ("full", "bound", "away")])
        note(f"  {m}: ls {fm(d['full'])} {fm(d['bound'])} {fm(d['away'])} {fm(d['contrast'])} | "
             f"crps {fm(dc['full'])} {fm(dc['bound'])} {fm(dc['away'])} {fm(dc['contrast'])}")
    rw_same = np.allclose(G["RW"]["ls"], S["RW"]["ls"]) and np.allclose(G["RW"]["crps"], S["RW"]["crps"])
    note(f"  RW identical in the Gaussian and shadow runs: {rw_same}")
    hdr = [r" & \multicolumn{3}{c}{Gaussian (truncated)} & \multicolumn{3}{c}{Shadow ($\gamma=1$)} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r"Model & Full & Bound & Away & Full & Bound & Away \\"]
    notes = (r"Averages over the 200 target months (Full), the 95 target months at the lower bound (Bound) and the "
             r"105 months away from it (Away). Headline log score: average of the marginal log scores of the 1-, 2-, "
             r"3-, 5-, 7- and 10-year yields, with the Gaussian forecasts truncated at zero and the shadow forecasts "
             r"evaluated by the change of variables in \cref{eq:shadow-density}. CRPS: average over the same "
             r"maturities, in basis points. The random walk (RW) forecasts observed yields directly, is truncated at "
             r"zero and is the same in both versions. SRW: random walk in shadow yields (\cref{sec:model-bound}). "
             r"Panel C: mean monthly difference, shadow "
             r"minus Gaussian (for the random walk, SRW minus RW), with "
             r"Newey--West $t$-statistics (3 lags) in brackets; bound and away means from one regression on the full "
             r"series. A positive log-score difference and a negative CRPS difference favour the shadow version. "
             + DESC_T)
    write("res_rank", table("tab:res-rank", "Forecast accuracy by model and treatment of the lower bound",
                            "@{}lcccccc@{}", hdr, rows, notes))


PAIRS4 = [("D", "B", "D$-$B: MOVE beyond RV"), ("C", "A", "C$-$A: MOVE beyond SV"),
          ("B", "A", "B$-$A: RV beyond SV"), ("D", "C", "D$-$C: RV beyond MOVE")]


def tab_2x2(G, S):
    """Main text: log-score contrasts, plus D-B in CRPS."""
    rows = []
    note("\n2x2 CONTRASTS (ls): full, bound, away, contrast")
    for lab, W in [("Panel A: Gaussian (truncated), log score", G), (f"Panel B: {SH}, log score", S)]:
        rows.append(lab)
        for a, b, name in PAIRS4:
            d = diff_stats(W[a]["ls"] - W[b]["ls"])
            rows.append([name] + [mt(d[k]) for k in ("full", "bound", "away", "contrast")])
            note(f"  {lab[:8]} {a}-{b}: {fm(d['full'])} {fm(d['bound'])} {fm(d['away'])} {fm(d['contrast'])} n={d['n']}")
    rows.append("Panel C: D$-$B in CRPS (bp)")
    for vname, W in [("Gaussian (truncated)", G), ("Shadow ($\\gamma=1$)", S)]:
        d = diff_stats(W["D"]["crps"] - W["B"]["crps"])
        rows.append([vname] + [mt(d[k]) for k in ("full", "bound", "away", "contrast")])
        note(f"  CRPS D-B {vname[:8]}: {fm(d['full'])} {fm(d['bound'])} {fm(d['away'])} {fm(d['contrast'])}")
    hdr = [r"Contrast & Full (200) & Bound (95) & Away (105) & Bound $-$ away \\"]
    notes = (r"Mean monthly difference with Newey--West $t$-statistics (3 lags) in brackets; number of months in "
             r"parentheses. Bound, away and their contrast come from one regression of the monthly difference on a "
             r"constant and a dummy for target months at the bound, estimated on the full chronological series. "
             r"Panels A and B: headline log score, where a positive difference favours the first model. Panel C: "
             r"CRPS in basis points, where a negative difference favours D. " + DESC_T)
    write("res_2x2", table("tab:res-2x2", "Volatility information: log-score differences in the $2\\times2$ design",
                           "@{}lcccc@{}", hdr, rows, notes))


def tab_2x2_crps(G, S):
    """Appendix: all four contrasts in CRPS."""
    rows = []
    note("\n2x2 CONTRASTS (crps): full, bound, away, contrast")
    for lab, W in [("Panel A: Gaussian (truncated)", G), (f"Panel B: {SH}", S)]:
        rows.append(lab)
        for a, b, name in PAIRS4:
            d = diff_stats(W[a]["crps"] - W[b]["crps"])
            rows.append([name] + [mt(d[k]) for k in ("full", "bound", "away", "contrast")])
            note(f"  {lab[:8]} {a}-{b}: {fm(d['full'])} {fm(d['bound'])} {fm(d['away'])} {fm(d['contrast'])}")
    hdr = [r"Contrast & Full (200) & Bound (95) & Away (105) & Bound $-$ away \\"]
    notes = (r"Mean monthly difference in the CRPS, in basis points, with Newey--West $t$-statistics (3 lags) in "
             r"brackets; a negative difference favours the first model. Bound, away and their contrast from one "
             r"regression on the full chronological series. " + DESC_T)
    write("app_2x2_crps", table("tab:app-2x2-crps", "CRPS differences in the $2\\times2$ design",
                                "@{}lcccc@{}", hdr, rows, notes))


def cov_cell(w, c, mask):
    x = w[f"pitT_{c}"]
    return ((x >= 0.05) & (x <= 0.95))[mask].mean()


def wid_cell(w, c, mask):
    return (100 * (w[f"q95_{c}"] - w[f"q05_{c}"]))[mask].mean()


def calib_rows(sets_cov, sets_wid, B, note_tag):
    rows = []
    for lab, mask in [("Panel A: coverage, at the bound", B), ("Panel B: coverage, away from the bound", ~B)]:
        if not sets_cov:
            break
        rows.append(lab)
        for vname, W, ms in sets_cov:
            for m in ms:
                vals = [cov_cell(W[m], c, mask) for c in ALL]
                rows.append([lab_m(vname, m)] + [f"{v:.2f}" for v in vals])
                note(f"  {note_tag} cov {lab[-6:]} {vname} {m}: " + " ".join(f"{v:.2f}" for v in vals))
    for lab, mask in [("Panel C: width in basis points, at the bound", B),
                      ("Panel D: width in basis points, away from the bound", ~B)]:
        if not sets_wid:
            break
        rows.append(lab)
        for vname, W, ms in sets_wid:
            for m in ms:
                vals = [wid_cell(W[m], c, mask) for c in ALL]
                rows.append([lab_m(vname, m)] + [f"{v:.0f}" for v in vals])
                note(f"  {note_tag} wid {lab[-6:]} {vname} {m}: " + " ".join(f"{v:.0f}" for v in vals))
    return rows


def tab_calib(G, S, Bay):
    B = ev.bound_dummy(G["D"].index).astype(bool)
    note("\nCALIBRATION (main table)")
    sets = [("Gaussian", G, ["RW", "B", "C", "D"]), ("Shadow", S, ["B", "C", "D"] + (["SRW"] if "SRW" in S else []))]
    if INCLUDE_BAYES:
        sets.append(("Bayes", Bay, ["B", "C", "D"]))
    rows = calib_rows(sets, sets[:2], B, "main")
    hdr = [r" & " + " & ".join(MAT_LABEL[c] for c in ALL) + r" \\"]
    notes = (r"Coverage: share of target months in which the outcome lies inside the central 90\% interval of the "
             r"forecast that is scored; 95 months at the bound, 105 away. Width: $F_T^{-1}(0.95)-F_T^{-1}(0.05)$, "
             r"averaged over months. Gaussian: truncated at zero. Shadow: $\gamma=1$, change of variables. SRW: random walk in shadow yields. "
             + (r"Bayes: Gaussian version estimated with the Gibbs sampler; widths are not available for it. "
                if INCLUDE_BAYES else "")
             + (r"RW is the same in all versions." if INCLUDE_BAYES else r"RW is the same in both versions."))
    write("res_calib", table("tab:res-calib", "Coverage and width of the central 90\\% interval",
                             "@{}l" + "c" * len(ALL) + "@{}", hdr, rows, notes))


def tab_calib_full(G, S, Bay):
    """Appendix: coverage for all models and versions; widths for the Gaussian and shadow versions."""
    B = ev.bound_dummy(G["D"].index).astype(bool)
    note("\nCALIBRATION (appendix, all models)")
    sets = [("Gaussian", G, MODELS), ("Shadow", S, MODELS[1:] + (["SRW"] if "SRW" in S else []))]
    if INCLUDE_BAYES:
        sets.append(("Bayes", Bay, ["A", "B", "C", "D"]))
    hdr = [r" & " + " & ".join(MAT_LABEL[c] for c in ALL) + r" \\"]
    rows = calib_rows(sets, [], B, "app")
    notes = (r"Share of target months with the outcome inside the central 90\% interval of the forecast that is "
             r"scored; 95 months at the bound, 105 away. Gaussian: truncated at zero. Shadow: $\gamma=1$. SRW: random walk in shadow yields. "
             + (r"Bayes: Gaussian version estimated with the Gibbs sampler. " if INCLUDE_BAYES else "")
             + (r"RW is the same in all versions." if INCLUDE_BAYES else r"RW is the same in both versions."))
    write("app_calib_cov", table("tab:app-calib-cov", "Coverage of the central 90\\% interval, all models",
                                 "@{}l" + "c" * len(ALL) + "@{}", hdr, rows, notes, size=r"\footnotesize"))
    rows = calib_rows([], sets[:2], B, "app")
    notes = (r"Average of $F_T^{-1}(0.95)-F_T^{-1}(0.05)$ in basis points; 95 months at the bound, 105 away. "
             r"Gaussian: truncated at zero. Shadow: $\gamma=1$. SRW: random walk in shadow yields. RW is the same in both versions."
             + (r" Not available for the Bayesian forecasts." if INCLUDE_BAYES else ""))
    rows = [r.replace("Panel C", "Panel A").replace("Panel D", "Panel B") if isinstance(r, str) else r for r in rows]
    assert not any(isinstance(r, str) and "coverage" in r for r in rows)
    write("app_calib_wid", table("tab:app-calib-width", "Width of the central 90\\% interval, all models",
                                 "@{}l" + "c" * len(ALL) + "@{}", hdr, rows, notes, size=r"\footnotesize"))


def tab_robust(runs):
    rows = []
    note("\nROBUSTNESS (full, bound, away, contrast | C-A full)")
    dash = "--"

    def row(label, W, drop=None, ranges=None, key="ls", origin=False, pair=("D", "B"), ca=True):
        d = W[pair[0]][key] - W[pair[1]][key] if isinstance(W, dict) and pair[0] in W else W
        e = W["C"][key] - W["A"][key] if ca else None
        if drop is not None:
            d = d.drop(drop)
            e = e.drop(drop) if e is not None else None
        if origin:
            o = W["D"]["origin"].values
            s = diff_stats_origin(d, o)
            s2 = diff_stats_origin(e, o) if e is not None else None
        else:
            s = diff_stats(d, ranges)
            s2 = diff_stats(e, ranges) if e is not None else None
        note(f"  {label}: {fm(s['full'])} {fm(s['bound'])} {fm(s['away'])} {fm(s['contrast'])}"
             + (f" | C-A {fm(s2['full'])}" if s2 else ""))
        return [label] + [mt(s[k]) for k in ("full", "bound", "away", "contrast")] + [mt(s2["full"]) if s2 else dash]

    def shadow_gain(label, Wg, Ws, drop=None, key="ls"):
        d = Ws["D"][key] - Wg["D"][key]
        if drop is not None:
            d = d.drop(drop)
        s = diff_stats(d)
        note(f"  shadow-Gaussian D, {label}: {fm(s['full'])} {fm(s['bound'])} {fm(s['away'])} {fm(s['contrast'])}")
        return [label] + [mt(s[k]) for k in ("full", "bound", "away", "contrast")] + [dash]

    G, S = runs["qml"], runs["shadow"]
    rows.append("Panel A: D$-$B, Gaussian (truncated)")
    rows.append(row("Main specification", G))
    if INCLUDE_BAYES:
        rows.append(row("Bayesian estimation", runs["bayes"]))
    rows.append(row("Factor random-walk mean", runs["rwmean"]))
    rows.append(row("Level effect", runs["level"]))
    rows.append(row("60-month window for $R$", runs["corr60"]))
    rows.append(row("No factor--fitting-error correlation", runs["nocc"]))
    rows.append(row("Without March 2020", G, drop=MARCH_2020))
    rows.append(row("Bound status at the origin", G, origin=True))
    rows.append(row("Untruncated densities", G, key="ls_raw"))
    rows.append(row("All eight maturities", G, key="ls8"))
    if "roll" in runs:
        rows.append(row("Rolling 86-month window", runs["roll"]))
    rows.append(f"Panel B: D$-$B, {SH}")
    rows.append(row("Main specification", S))
    rows.append(row("Factor random-walk mean", runs["rwmean_shadow"]))
    if "level_shadow" in runs:
        rows.append(row("Level effect", runs["level_shadow"]))
    rows.append(row("60-month window for $R$", runs["shadow_corr60"]))
    if "shadow_nocc" in runs:
        rows.append(row("No factor--fitting-error correlation", runs["shadow_nocc"]))
    rows.append(row("Without March 2020", S, drop=MARCH_2020))
    rows.append(row("Bound status at the origin", S, origin=True))
    rows.append(row("All eight maturities", S, key="ls8"))
    if "roll_shadow" in runs:
        rows.append(row("Rolling 86-month window", runs["roll_shadow"]))
    rows.append("Panel C: shadow minus Gaussian, model D")
    rows.append(shadow_gain("Main specification", G, S))
    rows.append(shadow_gain("Factor random-walk mean", runs["rwmean"], runs["rwmean_shadow"]))
    if "level_shadow" in runs:
        rows.append(shadow_gain("Level effect", runs["level"], runs["level_shadow"]))
    rows.append(shadow_gain("60-month window for $R$", runs["corr60"], runs["shadow_corr60"]))
    if "shadow_nocc" in runs:
        rows.append(shadow_gain("No factor--fitting-error correlation", runs["nocc"], runs["shadow_nocc"]))
    rows.append(shadow_gain("Without March 2020", G, S, drop=MARCH_2020))
    rows.append(shadow_gain("All eight maturities", G, S, key="ls8"))
    if "roll" in runs and "roll_shadow" in runs:
        rows.append(shadow_gain("Rolling 86-month window", runs["roll"], runs["roll_shadow"]))
    hdr = [r" & \multicolumn{4}{c}{Comparison in the panel title} & C$-$A \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-6}",
           r"Specification & Full & Bound & Away & Bound $-$ away & Full \\"]
    notes = (r"Mean monthly difference in the headline log score with Newey--West $t$-statistics (3 lags) in brackets; "
             r"bound and away means and their contrast from one regression on the full chronological series. Months: "
             r"200 in total, 95 at the bound and 105 away; without March 2020, 199, 94 and 105; bound status at the "
             r"origin, 96 and 104, with the full-sample mean equal to the main specification. Level effect: the "
             r"log 1-year yield at the end of month $t$, demeaned within the window like $\log\MOVE_t$, in every volatility equation for month $t+1$. 60-month window for $R$: the correlation matrix is "
             r"estimated from the last 60 months only; all other parameters as in the main specification. No "
             r"factor--fitting-error correlation: the correlations between factor and fitting-error shocks set to zero. Untruncated densities: "
             r"Gaussian forecasts scored without truncation at zero. All eight maturities: the average log score over "
             r"all eight maturities (1 to 30 years) in place of the six-maturity headline. "
             + (r"Rolling 86-month window: all models re-estimated at each origin on the last 86 month-ends only; for "
                r"this row the full-sample $t$-statistic can be compared with standard normal critical values, under the "
                r"conditions of \citet{giacomini2006}, as a test of equal accuracy of the two forecasting procedures. " if "roll" in runs else "")
             + r"Panel C: shadow D minus Gaussian D under the same change in both versions. Apart from that comparison, bracketed $t$-statistics are descriptive (\cref{sec:design-scores}).")
    write("res_robust", table("tab:res-robust", "Robustness of the main comparisons",
                              "@{}lccccc@{}", hdr, rows, notes, size=r"\footnotesize", sep="2.5pt"))


def tab_robust_crps(runs):
    """Appendix: the main robustness rows of tab_robust in CRPS (basis points)."""
    rows, dash = [], "--"
    note("\nROBUSTNESS IN CRPS (full, bound, away, contrast | C-A full)")

    def row(label, W, drop=None, origin=False, pair=("D", "B")):
        d, e = W[pair[0]]["crps"] - W[pair[1]]["crps"], W["C"]["crps"] - W["A"]["crps"]
        if drop is not None:
            d, e = d.drop(drop), e.drop(drop)
        if origin:
            o = W["D"]["origin"].values
            s, s2 = diff_stats_origin(d, o), diff_stats_origin(e, o)
        else:
            s, s2 = diff_stats(d), diff_stats(e)
        note(f"  {label}: {fm(s['full'])} {fm(s['bound'])} {fm(s['away'])} {fm(s['contrast'])} | C-A {fm(s2['full'])}")
        return [label] + [mt(s[k]) for k in ("full", "bound", "away", "contrast")] + [mt(s2["full"])]

    def gain(label, Wg, Ws, drop=None):
        d = Ws["D"]["crps"] - Wg["D"]["crps"]
        d = d.drop(drop) if drop is not None else d
        s = diff_stats(d)
        note(f"  shadow-Gaussian D, {label}: {fm(s['full'])} {fm(s['bound'])} {fm(s['away'])} {fm(s['contrast'])}")
        return [label] + [mt(s[k]) for k in ("full", "bound", "away", "contrast")] + [dash]

    G, S = runs["qml"], runs["shadow"]
    for pname, W, Wrw, Wroll in [("Panel A: D$-$B, Gaussian (truncated)", G, runs["rwmean"], runs.get("roll")),
                                 (f"Panel B: D$-$B, {SH}", S, runs["rwmean_shadow"], runs.get("roll_shadow"))]:
        rows.append(pname)
        rows.append(row("Main specification", W))
        rows.append(row("Factor random-walk mean", Wrw))
        rows.append(row("Without March 2020", W, drop=MARCH_2020))
        rows.append(row("Bound status at the origin", W, origin=True))
        if Wroll is not None:
            rows.append(row("Rolling 86-month window", Wroll))
    rows.append("Panel C: shadow minus Gaussian, model D")
    rows.append(gain("Main specification", G, S))
    rows.append(gain("Factor random-walk mean", runs["rwmean"], runs["rwmean_shadow"]))
    rows.append(gain("Without March 2020", G, S, drop=MARCH_2020))
    if "roll" in runs and "roll_shadow" in runs:
        rows.append(gain("Rolling 86-month window", runs["roll"], runs["roll_shadow"]))
    hdr = [r" & \multicolumn{4}{c}{Comparison in the panel title} & C$-$A \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-6}",
           r"Specification & Full & Bound & Away & Bound $-$ away & Full \\"]
    notes = (r"As \cref{tab:res-robust} but for the CRPS over the six headline maturities, in basis points; a negative "
             r"difference favours the first model. Mean monthly difference with Newey--West $t$-statistics (3 lags) in "
             r"brackets. " + DESC_T)
    write("app_robust_crps", table("tab:app-robust-crps", "Robustness of the main comparisons in CRPS",
                                   "@{}lccccc@{}", hdr, rows, notes, size=r"\footnotesize", sep="2.5pt"))


def tab_srw(runs):
    """Appendix: the shadow random walk against RW and the shadow DNS models."""
    S, G, Sr = runs["shadow"], runs["qml"], runs["rwmean_shadow"]
    srw = S["SRW"]
    rows = []
    note("\nSHADOW RANDOM WALK: differences (full, bound, away, contrast)")

    def r(label, d):
        s = diff_stats(d)
        note(f"  {label}: {fm(s['full'])} {fm(s['bound'])} {fm(s['away'])} {fm(s['contrast'])}")
        return [label] + [mt(s[k]) for k in ("full", "bound", "away", "contrast")]

    for key, klab in [("ls", "headline log score"), ("crps", "CRPS (bp)")]:
        rows.append(f"Panel: {klab}, main specification")
        rows.append(r(f"SRW$-$RW ({key})", srw[key] - G["RW"][key]))
        for m in ["M0", "A", "B", "C", "D"]:
            rows.append(r(f"{m}$-$SRW ({key})", S[m][key] - srw[key]))
        rows.append(f"Panel: {klab}, DNS models with the factor random-walk mean")
        for m in ["M0", "A", "B", "C", "D"]:
            rows.append(r(f"{m}$-$SRW ({key}, RW mean)", Sr[m][key] - srw[key]))
    rows.append("Panel: joint log score of the 2-, 5- and 10-year yields")
    for m in ["C", "D"]:
        rows.append(r(f"{m}$-$SRW (joint)", S[m]["logs_joint"] - srw["logs_joint"]))
    rows = [[x[0].split(" (")[0]] + x[1:] if isinstance(x, list) else x for x in rows]
    cells = []
    for c in ALL:
        s = diff_stats(srw[f"logsT_{c}"] - G["RW"][f"logsT_{c}"])
        cells.append(f"{c} {s['bound'][0]:.3f}/{s['away'][0]:.3f}")
    note("  SRW-RW by maturity, bound/away: " + " ".join(cells))
    hdr = [r" & Full & Bound & Away & Bound $-$ away \\"]
    notes = (r"SRW: random walk in shadow yields (\cref{sec:model-bound}). M0 and A to D: shadow version ($\gamma=1$); RW: random walk in observed yields, "
             r"truncated at zero. Mean monthly difference with Newey--West $t$-statistics (3 lags) in brackets; a "
             r"positive log-score difference and a negative CRPS difference favour the first model. Factor random-walk "
             r"mean: \cref{eq:rw-mean}. " + DESC_T)
    write("app_srw", table("tab:app-srw", "The random walk in shadow yields against the other forecasts",
                           "@{}lcccc@{}", hdr, rows, notes, size=r"\footnotesize"))


def tab_alt_levels(runs):
    """Appendix: headline log score of every model under the factor random-walk mean and the rolling window."""
    rows = []
    note("\nLEVELS UNDER ALTERNATIVE FORECAST CONSTRUCTIONS (log score full / bound / away)")
    specs = [("Factor random-walk mean", runs["rwmean"], runs["rwmean_shadow"])]
    if "roll" in runs and "roll_shadow" in runs:
        specs.append(("Rolling 86-month window", runs["roll"], runs["roll_shadow"]))
    for lab, Wg, Ws in specs:
        rows.append(f"Panel: {lab}")
        for m in MODELS:
            a, b = level_stats(Wg[m]["ls"]), level_stats(Ws[m]["ls"])
            rows.append([m] + [lv(a[k]) for k in ("full", "bound", "away")] + [lv(b[k]) for k in ("full", "bound", "away")])
            note(f"  {lab[:12]} {m}: G {a['full']:.4f} {a['bound']:.4f} {a['away']:.4f} | S {b['full']:.4f} {b['bound']:.4f} {b['away']:.4f}")
    hdr = [r" & \multicolumn{3}{c}{Gaussian (truncated)} & \multicolumn{3}{c}{Shadow ($\gamma=1$)} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r"Model & Full & Bound & Away & Full & Bound & Away \\"]
    notes = (r"Headline log score (average over the 1- to 10-year maturities; higher is better) under the two changes "
             r"to the forecast construction in \cref{sec:res-robust}; compare \cref{tab:res-rank} for the main "
             r"specification. 200 target months, 95 at the bound and 105 away. RW is unchanged by the factor mean; under "
             r"the rolling window its covariance is estimated from the last 86 month-ends.")
    write("app_alt_levels", table("tab:app-alt-levels", "Scores under alternative forecast constructions",
                                  "@{}lcccccc@{}", hdr, rows, notes, size=r"\footnotesize"))


def tab_rmse(G, S):
    """Main text: RMSE of the point forecasts in basis points, full sample, at and away from the bound.
    Gaussian: the location before truncation (mean_ columns), shared by M0 and A-D. Shadow: the mean of the forecast
    distribution of the observed yield. RW: the current yield."""
    df = pd.read_csv(ROOT / "data" / "monthly.csv", index_col="month", parse_dates=True)
    B = ev.bound_dummy(G["D"].index).astype(bool)

    def rmse(w, mask):
        err = 100 * (w[[f"mean_{c}" for c in ALL]].values - df.loc[w.index, ALL].values)
        return np.sqrt((err[mask] ** 2).mean(axis=0))

    rows = []
    note("\nRMSE OF THE POINT FORECASTS (bp)")
    for lab, mask in [("Panel A: full sample (200 months)", np.ones(len(B), bool)),
                      ("Panel B: at the bound (95 months)", B), ("Panel C: away from the bound (105 months)", ~B)]:
        rows.append(lab)
        for name, w in [("RW", G["RW"]), ("Gaussian DNS (M0, A--D)", G["M0"]), ("Shadow DNS, D", S["D"])]:
            v = rmse(w, mask)
            rows.append([name] + [f"${x:.1f}$" for x in v])
            note(f"  {lab[:7]} {name}: " + " ".join(f"{x:.2f}" for x in v))
        same = max(np.abs(rmse(G[m], mask) - rmse(G["M0"], mask)).max() for m in ["A", "B", "C", "D"])
        spread = max(np.abs(rmse(S[m], mask) - rmse(S["D"], mask)).max() for m in ["M0", "A", "B", "C"])
        note(f"    largest difference from M0 within the Gaussian version {same:.2e}; "
             f"from D within the shadow version {spread:.2f} bp")
    hdr = [r"Forecast & " + " & ".join(MAT_LABEL[c] for c in ALL) + r" \\"]
    notes = (r"Root mean squared error in basis points of the point forecast of the observed yield one month ahead. "
             r"Gaussian: the location in \cref{eq:location}, before truncation, which M0 and A to D share. Shadow: the "
             r"mean of the forecast distribution of the observed yield (\cref{sec:model-bound}); the RMSEs of M0 and A "
             r"to C differ from those of D by at most 0.2 basis points. RW: the current yield.")
    write("tab_res_rmse", table("tab:res-rmse", "Root mean squared error of the point forecasts",
                                "@{}l" + "c" * len(ALL) + "@{}", hdr, rows, notes, size=r"\footnotesize"))


def tab_bound3(G, S):
    """Main text: headline log score of the untruncated Gaussian, truncated Gaussian and shadow forecasts, and the two
    steps (truncation, shadow) for model D. Means and t-statistics as everywhere else: full sample from the series,
    bound and away from one regression on the full chronological series."""
    rows = []
    note("\nTREATMENT OF THE BOUND IN THREE STEPS (headline log score)")
    for m in MODELS:
        cells = []
        for w, key in [(G[m], "ls_raw"), (G[m], "ls"), (S[m], "ls")]:
            s = level_stats(w[key])
            cells += [f"${s[k]:.3f}$" for k in ("full", "bound", "away")]
        rows.append([m] + cells)
        note(f"  {m}: " + " ".join(c.strip("$") for c in cells))
    rows.append(r"Gains for D: mean difference ($t$)")
    tr = diff_stats(G["D"]["ls"] - G["D"]["ls_raw"])
    sh = diff_stats(S["D"]["ls"] - G["D"]["ls"])
    blank = [""] * 3
    rows.append(["Truncation gain"] + blank + [f"${tr[k][0]:.3f}$" for k in ("full", "bound", "away")] + blank)
    rows.append([""] + blank + [f"({tr[k][1]:.1f})" for k in ("full", "bound", "away")] + blank)
    rows.append(["Shadow gain"] + blank + blank + [f"${sh[k][0]:.3f}$" for k in ("full", "bound", "away")])
    rows.append([""] + blank + blank + [f"({sh[k][1]:.1f})" for k in ("full", "bound", "away")])
    note(f"  truncation gain D: {fm(tr['full'])} {fm(tr['bound'])} {fm(tr['away'])}")
    note(f"  shadow gain D:     {fm(sh['full'])} {fm(sh['bound'])} {fm(sh['away'])}")
    hdr = [r" & \multicolumn{3}{c}{Gaussian, untruncated} & \multicolumn{3}{c}{Gaussian, truncated} & "
           r"\multicolumn{3}{c}{Shadow ($\gamma=1$)} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
           r"Model & Full & Bound & Away & Full & Bound & Away & Full & Bound & Away \\"]
    notes = (r"Average log score over the 1- to 10-year maturities (higher is better), 200 target months, 95 at the "
             r"bound and 105 away. Untruncated: the Gaussian forecast scored without regard to the bound. Truncated: "
             r"the same forecast truncated at zero, as in the main comparisons. The gains are mean monthly differences "
             r"with Newey--West $t$-statistics (3 lags); bound and away means from one regression on the full "
             r"chronological series. The shadow gain is measured against the truncated forecast. RW is the random "
             r"walk in observed yields in all three columns.")
    write("tab_res_bound3", table("tab:res-bound3", "Headline log score by treatment of the lower bound",
                                  "@{}lccccccccc@{}", hdr, rows, notes, size=r"\footnotesize", sep="4pt"))


def ljung_box_p(x, lags=12):
    """Ljung-Box p-value with `lags` autocorrelations of the demeaned series."""
    from scipy.stats import chi2
    x = np.asarray(x, float) - np.mean(x)
    n, v = len(x), x @ x
    q = n * (n + 2) * sum((x[k:] @ x[:-k] / v) ** 2 / (n - k) for k in range(1, lags + 1))
    return 1 - chi2.cdf(q, lags)


def tab_resid():
    """Appendix: dependence in the fitting errors (before and after their AR(1)) and in the VAR innovations of the
    factors, full sample, Gaussian version."""
    import forecast as fc
    df = pd.read_csv(ROOT / "data" / "monthly.csv", index_col="month", parse_dates=True)
    F, Y = df[fc.FACTORS].values, df[fc.YCOLS].values
    E = Y - F @ fc.LAM.T
    _, X, eta = fc.mean_forecast(F, E, Y, "var")
    ac1 = lambda x: (x[1:] - x.mean()) @ (x[:-1] - x.mean()) / ((x - x.mean()) @ (x - x.mean()))   # sample acf, lag 1
    fp = lambda p: "$<0.001$" if p < 0.0005 else f"${p:.3f}$"
    rows = [r"Panel A: fitting errors, AR(1) innovations $\eta_t(\tau)$"]
    note("\nRESIDUAL DIAGNOSTICS (full sample, Gaussian)")
    for j, c in enumerate(fc.YCOLS):
        e, u = E[:, j], eta[:, j]
        cells = [f"${ac1(e):.2f}$", f"${ac1(u):.2f}$", fp(ljung_box_p(u)), fp(ljung_box_p(u ** 2)), f"${100 * u.std():.1f}$"]
        rows.append([f"{c[1:]}-year"] + cells)
        note(f"  {c}: " + " ".join(cells))
    rows.append(r"Panel B: factor innovations $x_{i,t}$ from the VAR")
    for i, name in enumerate(["Level", "Slope", "Curvature"]):
        u = X[:, i]
        cells = ["--", f"${ac1(u):.2f}$", fp(ljung_box_p(u)), fp(ljung_box_p(u ** 2)), f"${100 * u.std():.1f}$"]
        rows.append([name] + cells)
        note(f"  {name}: " + " ".join(cells))
    hdr = [r" & \multicolumn{2}{c}{Autocorrelation, lag 1} & \multicolumn{2}{c}{Ljung--Box $p$, 12 lags} & \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
           r"Series & Level & Innovation & Innovation & Squared & S.d.\ (bp) \\"]
    notes = (r"Full sample, November 2002 to August 2026 (286 month-ends), Gaussian version. Level: first-order "
             r"autocorrelation of the fitting error $e_t(\tau)$ before the AR(1) in \cref{eq:fe-ar}. Innovation: "
             r"residuals of the AR(1) for the fitting errors and of the VAR(1) for the factors. Ljung--Box $p$-values "
             r"from $\chi^2_{12}$, for the innovations and for their squares; the second column tests for dependence in "
             r"the variance. S.d.: standard deviation of the innovations in basis points per month.")
    write("tab_app_resid", table("tab:app-resid", "Dependence in the fitting errors and the factor innovations",
                                 "@{}lccccc@{}", hdr, rows, notes, size=r"\footnotesize"))


# ============================================================================ figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGDIR = ROOT / "thesis" / "figures"
INK, MUTED, GRID, SHADE = "#0b0b0b", "#52514e", "#d9d8d4", "#ecebe8"
GAUSS_C = "#8a8984"                                   # Gaussian version: neutral grey, dashed
MODEL_C = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100"}   # validated categorical order
MODEL_M = {"A": "o", "B": "s", "C": "^", "D": "D"}
BOUND_DARK, BOUND_LIGHT = "#1c5cab", "#86b6ef"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})
EPISODES = [("2010-01-01", "2015-11-30"), ("2020-03-01", "2022-02-28")]


def style(ax, ygrid=True):
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.4)
    ax.spines[["top", "right"]].set_visible(False)


def shade_bound(ax):
    for a, b in EPISODES:
        ax.axvspan(pd.Timestamp(a) - pd.Timedelta(days=15), pd.Timestamp(b) + pd.Timedelta(days=15),
                   color=SHADE, lw=0, zorder=0)


def save(fig, name):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / f"{name}.pdf")
    fig.savefig(OUT / f"{name}_check.png", dpi=140)
    plt.close(fig)
    note(f"wrote thesis/figures/{name}.pdf")


def fig_cumulative(G, S):
    """(a) cumulative shadow-minus-Gaussian log score, model D; (b) cumulative D-B, both versions."""
    fig, ax = plt.subplots(2, 1, figsize=(6.3, 4.6), sharex=True)
    for a in ax:
        style(a)
        shade_bound(a)
        a.axhline(0, color=MUTED, lw=0.5)
    c1 = (S["D"]["ls"] - G["D"]["ls"]).cumsum()
    ax[0].plot(c1.index, c1.values, color=INK, lw=1.3)
    ax[0].set_ylabel("Cumulative difference")
    ax[0].set_title("(a) Shadow minus Gaussian, model D", loc="left", fontsize=9, color=INK)
    m20a = pd.Timestamp("2020-03-31")
    ax[0].annotate("March 2020", xy=(m20a, c1.loc[m20a]), xytext=(pd.Timestamp("2016-06-30"), c1.loc[m20a] - 5),
                   fontsize=8, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    cg = (G["D"]["ls"] - G["B"]["ls"]).cumsum()
    cs = (S["D"]["ls"] - S["B"]["ls"]).cumsum()
    ax[1].plot(cg.index, cg.values, color=GAUSS_C, lw=1.2, ls=(0, (4, 2)))
    ax[1].plot(cs.index, cs.values, color=INK, lw=1.3)
    ax[1].text(cs.index[-1], cs.values[-1], "  Shadow", va="center", fontsize=8, color=INK)
    ax[1].text(cg.index[-1], cg.values[-1], "  Gaussian", va="center", fontsize=8, color=MUTED)
    ax[1].set_ylabel("Cumulative difference")
    ax[1].set_title("(b) D minus B", loc="left", fontsize=9, color=INK)
    m20 = pd.Timestamp("2020-03-31")
    ax[1].annotate("March 2020", xy=(m20, cs.loc[m20]), xytext=(pd.Timestamp("2017-01-31"), cs.max() * 1.02),
                   fontsize=8, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    ax[1].set_xlim(pd.Timestamp("2009-11-30"), pd.Timestamp("2027-06-30"))
    fig.tight_layout()
    save(fig, "fig_res_cumulative")
    note(f"  cumulative end values: shadow-Gaussian D {c1.iloc[-1]:.2f}; D-B Gaussian {cg.iloc[-1]:.2f}, shadow {cs.iloc[-1]:.2f}")
    note(f"  jump in March 2020: D-B Gaussian {(G['D']['ls'] - G['B']['ls']).loc[m20]:+.3f}, "
         f"shadow {(S['D']['ls'] - S['B']['ls']).loc[m20]:+.3f}")


def fig_maturity(G, S):
    """D-B log score by maturity: (a) full sample, both versions; (b) shadow, bound and away. +-2 HAC s.e."""
    x = np.arange(len(ALL))
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
    for a in ax:
        style(a)
        a.axhline(0, color=MUTED, lw=0.5)
        a.set_xticks(x)
        a.set_xticklabels([MAT_LABEL[c] for c in ALL])
        a.set_xlabel("Maturity")
    rows = []
    for vname, W, off, col, mk, fill in [("Gaussian", G, -0.12, GAUSS_C, "o", "white"), ("Shadow", S, 0.12, INK, "o", INK)]:
        mean, se = [], []
        for c in ALL:
            m, t = ev.nw_t(W["D"][f"logsT_{c}"] - W["B"][f"logsT_{c}"])
            mean.append(m); se.append(m / t)
            rows.append((vname, "full", c, m, t))
        mean, se = np.array(mean), np.array(se)
        ax[0].errorbar(x + off, mean, yerr=2 * se, fmt=mk, ms=4, mfc=fill, mec=col, color=col, lw=0.8, capsize=0,
                       label=vname)
    ax[0].set_title("(a) Full sample", loc="left", fontsize=9, color=INK)
    ax[0].set_ylabel("D$-$B, mean log-score difference")
    ax[0].legend(fontsize=8, loc="lower left")
    for grp, off, col in [("bound", -0.12, BOUND_DARK), ("away", 0.12, BOUND_LIGHT)]:
        mean, se = [], []
        for c in ALL:
            g = diff_stats(S["D"][f"logsT_{c}"] - S["B"][f"logsT_{c}"])
            m, t = g[grp]
            mean.append(m); se.append(m / t)
            rows.append(("Shadow", grp, c, m, t))
        ax[1].errorbar(x + off, mean, yerr=2 * np.array(se), fmt="o", ms=4, mfc=col, mec=col, color=col, lw=0.8,
                       capsize=0, label="At the bound" if grp == "bound" else "Away from the bound")
    ax[1].set_title("(b) Shadow, at and away from the bound", loc="left", fontsize=9, color=INK)
    ax[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_res_maturity")
    pd.DataFrame(rows, columns=["version", "sample", "maturity", "mean", "t"]).to_csv(OUT / "fig_res_maturity.csv", index=False)
    note("  D-B by maturity (mean [t]):")
    for r in rows:
        note(f"    {r[0]:8s} {r[1]:5s} {r[2]:4s} {r[3]:+.4f} [{r[4]:+.2f}]")


def fig_gamma(G, grid):
    """Headline log score of A-D against gamma, at the bound and away; truncated Gaussian as reference."""
    gammas = [0.5, 1.0, 2.0, 3.0]
    xg = np.arange(1, 5) + 0.6
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.1))
    rows = []
    for a, (grp, title) in zip(ax, [("bound", "(a) At the bound"), ("away", "(b) Away from the bound")]):
        style(a)
        a.axvspan(xg[1] - 0.25, xg[1] + 0.25, color=SHADE, lw=0, zorder=0)
        for m in ["A", "B", "C", "D"]:
            gv = level_stats(G[m]["ls"])[grp]
            ys = [level_stats(grid[g][m]["ls"])[grp] for g in gammas]
            a.plot(xg, ys, color=MODEL_C[m], lw=1.2, marker=MODEL_M[m], ms=4, mec="white", mew=0.5)
            xoff = {"A": -0.09, "B": -0.03, "C": 0.03, "D": 0.09}[m]           # keep close Gaussian points visible
            a.plot([0.8 + xoff], [gv], color=MODEL_C[m], marker=MODEL_M[m], ms=4, mec="white", mew=0.5, ls="none")
            rows.append([grp, m, gv] + ys)
        # direct labels at the right end, nudged apart so that close lines stay readable
        ends = sorted(((r[-1], r[1]) for r in rows if r[0] == grp))
        lo, hi = a.get_ylim()
        gap = 0.045 * (hi - lo)
        pos = []
        for v, m in ends:
            pos.append(max(v, pos[-1] + gap) if pos else v)
        for (v, m), yv in zip(ends, pos):
            a.text(xg[-1] + 0.14, yv, m, va="center", fontsize=8, color=INK)
        a.set_xticks([0.8] + list(xg))
        a.set_xticklabels(["Gauss.", "0.5", "1", "2", "3"])
        a.set_xlabel("Treatment of the bound ($\\gamma$)")
        a.set_title(title, loc="left", fontsize=9, color=INK)
        a.set_xlim(0.4, xg[-1] + 0.55)
    ax[0].set_ylabel("Headline log score")
    fig.tight_layout()
    save(fig, "fig_res_gamma")
    df = pd.DataFrame(rows, columns=["sample", "model", "gaussian", "g0.5", "g1", "g2", "g3"])
    df.to_csv(OUT / "fig_res_gamma.csv", index=False)
    note("  headline log score by gamma (Gaussian, 0.5, 1, 2, 3):")
    for r in rows:
        note(f"    {r[0]:5s} {r[1]}: " + " ".join(f"{v:.3f}" for v in r[2:]))


def fig_pit(G, S):
    """PIT histograms of model D, 1, 3 and 10 years, Gaussian and shadow: within-group shares, bound vs away."""
    mats = ["y1", "y3", "y10"]
    bins = np.linspace(0, 1, 11)
    mid = (bins[:-1] + bins[1:]) / 2
    B = ev.bound_dummy(G["D"].index).astype(bool)
    fig, ax = plt.subplots(2, 3, figsize=(6.3, 3.9), sharex=True, sharey=True)
    for i, (vname, W) in enumerate([("Gaussian", G), ("Shadow", S)]):
        for j, c in enumerate(mats):
            a = ax[i, j]
            style(a)
            u = W["D"][f"pitT_{c}"].clip(0, 1)
            hb, _ = np.histogram(u[B], bins)
            ha, _ = np.histogram(u[~B], bins)
            a.bar(mid - 0.023, hb / B.sum(), width=0.044, color=BOUND_DARK, lw=0)
            a.bar(mid + 0.023, ha / (~B).sum(), width=0.044, color=BOUND_LIGHT, lw=0)
            a.axhline(0.1, color=INK, lw=0.6, ls=(0, (3, 2)))
            if i == 0:
                a.set_title(f"{MAT_LABEL[c]}", fontsize=9, color=INK)
            if j == 0:
                a.set_ylabel(f"{vname}\nshare of months")
            if i == 1:
                a.set_xlabel("PIT")
            note(f"  PIT {vname} {c}: bound {[int(v) for v in hb]} away {[int(v) for v in ha]}")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BOUND_DARK, label="At the bound (95 months)"),
                        Patch(color=BOUND_LIGHT, label="Away (105 months)"),
                        plt.Line2D([], [], color=INK, lw=0.6, ls=(0, (3, 2)), label="Uniform (10%)")],
               loc="upper right", ncol=3, fontsize=8, bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig_res_pit")


# ============================================================================ appendix tables and diagnostics
EPIS = [("Jan 2010--Nov 2015", "2010-01-01", "2015-11-30"), ("Dec 2015--Feb 2020", "2015-12-01", "2020-02-29"),
        ("Mar 2020--Feb 2022", "2020-03-01", "2022-02-28"), ("Mar 2022--Aug 2026", "2022-03-01", "2026-08-31")]
GAMMAS = [0.5, 1.0, 2.0, 3.0]
BETA_ZERO = 1e-3
PROFILE_GRID = np.r_[1e-4, np.linspace(0.03, 0.6, 20)]          # beta (sd of log sigma) below this counts as the boundary beta = 0; same for s


def tab_gamma(G, grid):
    """Appendix: levels of A-D (and M0) by treatment of the bound, and D-B / C-A by gamma."""
    cols = ["Gauss."] + [f"{g:g}" for g in GAMMAS]
    rows = []
    note("\nGAMMA GRID: levels")
    for key, lab, dec in [("ls", "log score", 3), ("crps", "CRPS (bp)", 2)]:
        for smp in ("full", "bound", "away"):
            rows.append(f"Panel: {lab}, {dict(full='full sample', bound='at the bound', away='away from the bound')[smp]}")
            for m in ["M0", "A", "B", "C", "D"]:
                vals = [level_stats(G[m][key])[smp]] + [level_stats(grid[g][m][key])[smp] for g in GAMMAS]
                rows.append([m] + [lv(v, dec) for v in vals])
                note(f"  {key} {smp} {m}: " + " ".join(f"{v:.4f}" for v in vals))
    hdr = [r" & " + " & ".join(cols) + r" \\"]
    notes = (r"Averages over the 200 target months, the 95 months at the bound and the 105 away. Gauss.: Gaussian "
             r"version truncated at zero. Other columns: shadow version with the given $\gamma$; $\gamma=1$ is the "
             r"main specification, and the grid is a sensitivity analysis, not a rule for choosing $\gamma$. "
             r"Headline log score: higher is better. CRPS in basis points: lower is better.")
    write("app_gamma_levels", table("tab:app-gamma-levels", "Scores by treatment of the lower bound",
                                    "@{}l" + "c" * 5 + "@{}", hdr, rows, notes, size=r"\footnotesize"))
    rows = []
    note("\nGAMMA GRID: contrasts")
    for key, klab in [("ls", "headline log score"), ("crps", "CRPS (bp)")]:
        for a, b, lab in [("D", "B", "D$-$B"), ("C", "A", "C$-$A")]:
            rows.append(f"Panel: {lab}, {klab}")
            for name, W in [("Gaussian", G)] + [(f"$\\gamma={g:g}$", grid[g]) for g in GAMMAS]:
                d = diff_stats(W[a][key] - W[b][key])
                rows.append([name] + [mt(d[k]) for k in ("full", "bound", "away", "contrast")])
                note(f"  {key} {a}-{b} {name}: {fm(d['full'])} {fm(d['bound'])} {fm(d['away'])} {fm(d['contrast'])}")
    hdr = [r" & Full & Bound & Away & Bound $-$ away \\"]
    notes = (r"Mean monthly difference in the headline log score (Panels A and B) or the CRPS in basis points (Panels C "
             r"and D) with Newey--West $t$-statistics (3 lags) in brackets; bound and away means and their contrast from "
             r"one regression on the full chronological series. A positive log-score difference and a negative CRPS "
             r"difference favour the first model. Gaussian: truncated at zero. " + DESC_T)
    write("app_gamma_contrasts", table("tab:app-gamma-contrasts", "Volatility information by treatment of the lower bound",
                                       "@{}lcccc@{}", hdr, rows, notes, size=r"\footnotesize"))


def tab_episodes(G, S):
    """Appendix: contrasts by episode (contiguous subsamples, Newey-West on each)."""
    rows = []
    note("\nEPISODES")
    n = [len(sel(G["D"]["ls"], [(a, b)])) for _, a, b in EPIS]
    for vname, W in [("Gaussian (truncated)", G), ("Shadow ($\\gamma=1$)", S)]:
        rows.append(f"Panel: {vname}")
        for a, b, name in PAIRS4:
            d = W[a]["ls"] - W[b]["ls"]
            cells = [ev.nw_t(sel(d, [(x, y)])) for _, x, y in EPIS]
            rows.append([name] + [mt(c) for c in cells])
            note(f"  {vname[:8]} {a}-{b}: " + " ".join(fm(c) for c in cells))
    rows.append("Panel: shadow minus Gaussian, model D")
    d = S["D"]["ls"] - G["D"]["ls"]
    cells = [ev.nw_t(sel(d, [(x, y)])) for _, x, y in EPIS]
    rows.append(["D"] + [mt(c) for c in cells])
    note("  shadow-Gaussian D: " + " ".join(fm(c) for c in cells))
    rows.append("Panel: CRPS (bp)")
    for name, d in [("D$-$B, Gaussian", G["D"]["crps"] - G["B"]["crps"]), ("D$-$B, shadow", S["D"]["crps"] - S["B"]["crps"]),
                    ("Shadow minus Gaussian, D", S["D"]["crps"] - G["D"]["crps"])]:
        cells = [ev.nw_t(sel(d, [(x, y)])) for _, x, y in EPIS]
        rows.append([name] + [mt(c) for c in cells])
        note(f"  crps {name}: " + " ".join(fm(c) for c in cells))
    hdr = [r" & " + " & ".join(rf"\shortstack{{{e[0]}\\({k} months)}}" for e, k in zip(EPIS, n)) + r" \\"]
    notes = (r"Mean monthly difference in the headline log score within each episode, with Newey--West "
             r"$t$-statistics (3 lags) computed on the episode alone, in brackets; Panel D in CRPS (basis points), where "
             r"a negative difference favours the first model. The first and third episodes are the bound periods. " + DESC_T)
    write("app_episodes", table("tab:app-episodes", "Score differences by episode",
                                "@{}lcccc@{}", hdr, rows, notes, size=r"\footnotesize", sep="3pt"))


def sel(x, ranges):
    return pd.concat([x.loc[a:b] for a, b in ranges])


def tab_joint(G, S):
    """Appendix: joint log score (2, 5, 10y) and quantile backtest of the average 2/5/10/30y yield."""
    rows = []
    note("\nJOINT SCORE AND QUANTILE BACKTEST")
    for vname, W, ms in [("Gaussian", G, MODELS), ("Shadow", S, MODELS[1:] + (["SRW"] if "SRW" in S else []))]:
        for m in ms:
            js = level_stats(W[m]["logs_joint"])
            cells = [lv(js[k]) for k in ("full", "bound", "away")]
            for lvl in (0.05,):
                hits = (W[m]["pit_port"] > 1 - lvl).astype(int).values
                puc, pind = ev.kupiec_christoffersen(hits, lvl)
                fp = lambda p: "$<$0.005" if p < 0.005 else f"{p:.2f}"
                cells += [f"{hits.sum()}", fp(puc), fp(pind) if hits.sum() > 0 else "--"]
            rows.append([lab_m(vname, m)] + cells)
            note(f"  {vname} {m}: " + " ".join(cells))
    for vname, W in [("Gaussian", G), ("Shadow", S)]:
        d = diff_stats(W["D"]["logs_joint"] - W["B"]["logs_joint"])
        note(f"  joint D-B {vname}: {fm(d['full'])} {fm(d['bound'])} {fm(d['away'])} {fm(d['contrast'])}")
    hdr = [r" & \multicolumn{3}{c}{Joint log score} & \multicolumn{3}{c}{95\% quantile} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r" & Full & Bound & Away & Breaches & Kupiec & Christ. \\"]
    notes = (r"Joint log score: log density of the 2-, 5- and 10-year yields together, averaged over months. "
             r"Quantile backtest: number of months (of 200) in which the equal-weight average of the 2-, 5-, 10- and "
             r"30-year yields rose above the forecast's 95\% quantile (10 expected), with asymptotic "
             r"$p$-values of the unconditional coverage test of \citet{kupiec1995} and the independence test of "
             r"\citet{christoffersen1998}. In the Gaussian version both measures use the forecasts before truncation; "
             r"in the shadow version ($\gamma=1$) and for SRW, the random walk in shadow yields, the joint distribution of the observed yields.")
    write("app_joint", table("tab:app-joint", "Joint log score and quantile backtest",
                             "@{}l" + "c" * 6 + "@{}", hdr, rows, notes, size=r"\footnotesize", sep="3pt"))


def tab_boundary(G, S):
    """Appendix: share of origins with beta = 0 (and s = 0 in the RV equation), by model and factor."""
    rows = []
    note("\nBOUNDARY ESTIMATES (share of 200 origins; beta and s below 0.001)")
    for vname, W in [("Gaussian", G), ("Shadow ($\\gamma=1$)", S)]:
        rows.append(f"Panel: {vname}")
        for m in ["A", "B", "C", "D"]:
            b = [np.mean(W[m][f"beta_{f}"] < BETA_ZERO) for f in "LSC"]
            s_ = [np.mean(W[m][f"s_{f}"] < BETA_ZERO) for f in "LSC"] if m in ("B", "D") else None
            conv = np.mean([W[m][f"conv_{f}"].mean() for f in "LSC"])
            rows.append([m] + [f"{100 * v:.1f}" for v in b] + ([f"{100 * v:.1f}" for v in s_] if s_ else ["--"] * 3)
                        + [f"{100 * conv:.1f}"])
            note(f"  {vname[:8]} {m}: beta0 {b} s0 {s_} converged {conv:.3f}")
    hdr = [r" & \multicolumn{3}{c}{$\beta<0.001$} & \multicolumn{3}{c}{$s<0.001$} & \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r"Model & Level & Slope & Curvature & Level & Slope & Curvature & Estimates \\"]
    notes = (r"Percentage of the 200 forecast origins at which the QML estimate is numerically on the boundary. "
             r"$\beta<0.001$: the scale of the stochastic component of $\log\sigma_{i,t}$ is negligible (its "
             r"unconditional standard deviation when $\delta_i=0$), so volatility moves only with MOVE in C and D, "
             r"or not at all in A and B. $s<0.001$: the RV measurement error is negligible, so the model treats RV as "
             r"exact. Estimates: percentage of all fits that returned estimates, with BFGS stopping at its gradient "
             r"tolerance or on precision loss (\cref{sec:est-qml}); neither establishes that a parameter is well "
             r"identified.")
    write("app_boundary", table("tab:app-boundary", "Boundary estimates in the SV models",
                                "@{}l" + "c" * 7 + "@{}", hdr, rows, notes, size=r"\footnotesize"))


def tab_params(G, S):
    """Appendix: QML point estimates across the 200 expanding-window fits (median [10th, 90th percentile]).
    Point estimates only: no standard errors (sandwich SEs are not used for inference, sec:est-qml)."""
    pars = {"A": ["alpha", "beta", "phi"], "B": ["alpha", "beta", "phi", "c", "d", "s"],
            "C": ["alpha", "beta", "phi", "delta"], "D": ["alpha", "beta", "phi", "delta", "c", "d", "s"]}
    sym = {"alpha": r"$\alpha$", "beta": r"$\beta$", "phi": r"$\phi$", "delta": r"$\delta$",
           "c": "$c$", "d": "$d$", "s": "$s$"}
    rows = []
    note("\nPARAMETER ESTIMATES across the 200 expanding-window fits: median [p10, p90]")
    for vname, W in [("Gaussian", G), (r"Shadow ($\gamma=1$)", S)]:
        rows.append(f"Panel: {vname}")
        for m in ["A", "B", "C", "D"]:
            for k, p in enumerate(pars[m]):
                cells = []
                for f in "LSC":
                    v = W[m][f"{p}_{f}"].astype(float)
                    assert v.notna().all() and len(v) == 200
                    med, lo, hi = v.median(), v.quantile(0.1), v.quantile(0.9)
                    dag = r"$^\dagger$" if p == "phi" and np.mean(W[m][f"beta_{f}"] < BETA_ZERO) > 0.10 else ""
                    cells.append(f"${med:.2f}${dag} [${lo:.2f}$, ${hi:.2f}$]")
                    note(f"  {vname[:8]} {m} {p}_{f}: median {med:.3f} p10 {lo:.3f} p90 {hi:.3f}")
                rows.append([m if k == 0 else "", sym[p]] + cells)
    hdr = [r"Model & Parameter & Level & Slope & Curvature \\"]
    notes = (r"Median and, in brackets, the 10th and 90th percentiles of the QML point estimates over the 200 "
             r"expanding estimation windows. The windows overlap, so the ranges show how the estimates vary as the "
             r"sample grows, not sampling uncertainty. $\alpha$: mean of $\log\sigma_{i,t}$ ($\sigma$ in percentage "
             r"points per month; with $m_t$ demeaned in the window, also in C and D). $\beta$: unconditional standard "
             r"deviation of the stochastic component of $\log\sigma_{i,t}$. $\phi$: persistence. $\delta$: loading on "
             r"demeaned $\log\MOVE$ (\cref{eq:sv-move}). $c$, $d$, $s$: intercept, elasticity and noise standard "
             r"deviation in the RV equation (\cref{eq:rv}); $d=2$ if log RV moves one for one with log variance. "
             r"$^\dagger$: $\beta<0.001$ at more than 10\% of the origins (\cref{tab:app-boundary}). At those fits, "
             r"volatility is a deterministic function of the past. In A, $\phi$ then has no effect on the forecasts and "
             r"is not identified. In C, $\phi$ determines how long a change in MOVE affects volatility and is identified "
             r"only through MOVE.")
    write("app_params", table("tab:app-params", "QML estimates across the estimation windows",
                              "@{}llccc@{}", hdr, rows, notes, size=r"\footnotesize"))


def var_eigen(df, shadow_df):
    """Largest eigenvalue modulus of the estimated VAR(1) in every window, Gaussian and shadow factors."""
    import forecast as fc
    out = {}
    for vname, d0 in [("Gaussian", df), ("Shadow", shadow_df)]:
        F = d0[fc.FACTORS].values
        t0 = d0.index.get_loc(pd.Timestamp(fc.FIRST_ORIGIN))
        mods = []
        for t in range(t0, len(d0) - 1):
            Ft = F[: t + 1]
            Xv = np.column_stack([np.ones(len(Ft) - 1), Ft[:-1]])
            B = np.linalg.lstsq(Xv, Ft[1:], rcond=None)[0]
            mods.append(np.abs(np.linalg.eigvals(B[1:].T)).max())
        mods = np.array(mods)
        out[vname] = mods
        note(f"\nVAR STABILITY {vname}: largest |eigenvalue| min {mods.min():.4f} median {np.median(mods):.4f} "
             f"max {mods.max():.4f}; windows >= 1: {int((mods >= 1).sum())} of {len(mods)}")
        if (mods >= 1).any():
            idx = np.where(mods >= 1)[0]
            note("  windows with modulus >= 1 (origin): " + ", ".join(
                f"{d0.index[t0 + i]:%b %Y} ({mods[i]:.4f})" for i in idx))
    return out


def profile_c(df, origins, factors="S", models=("A", "B", "C", "D")):
    """Profile log likelihood in beta for the SV models at fixed origins (Gaussian version)."""
    import forecast as fc
    from scipy.optimize import minimize
    import qml_sv as q
    grid = PROFILE_GRID
    res = []
    for o in origins:
        t = df.index.get_loc(pd.Timestamp(o))
        d = df.iloc[: t + 1]
        F, Y = d[fc.FACTORS].values, d[fc.YCOLS].values
        E = Y - F @ fc.LAM.T
        _, X, _ = fc.mean_forecast(F, E, Y, "var")
        lm = d["logMOVE"].values[1:]
        mv = (lm - lm.mean())[:, None]
        for f in factors:
            i = fc.FACTORS.index(f)
            x = X[:, i]
            lrv = np.log(d[f"RV_{f}"].values[1:])
            for mname in models:
                use_rv, nm = mname in ("B", "D"), (1 if mname in ("C", "D") else 0)
                m_arr = mv if nm else np.zeros((len(x), 1))
                lx = 0.5 * np.log(x ** 2 + 1e-4 * np.var(x))
                full = q.fit_qml(x, m=mv[:, 0] if nm else None, log_rv=lrv if use_rv else None, std_errors=False)
                th_full = [full["par"]["alpha"], np.arctanh(full["par"]["phi"]), np.log(max(full["par"]["beta"], 1e-8))]
                if nm:
                    th_full += [full["par"]["delta"]]
                if use_rv:
                    th_full += [full["par"]["c"], full["par"]["d"], np.log(max(full["par"]["s"], 1e-8))]
                th_full = np.array(th_full)
                def nll_at(fr, b):
                    th = np.insert(fr, 2, np.log(b))
                    with np.errstate(all="ignore"):
                        v = -q.kalman(q.unpack(th, nm, use_rv), lx, m_arr, lrv if use_rv else None)[0].sum()
                    return v if np.isfinite(v) else 1e10
                free0 = np.delete(th_full, 2)
                generic = free0.copy()
                generic[1] = np.arctanh(0.9)
                best_v = np.full(len(grid), np.inf)
                best_x = [None] * len(grid)
                # continuation in both directions along the grid, plus two fixed starts at every point
                for pas, order in enumerate((range(len(grid)), range(len(grid) - 1, -1, -1))):
                    prev = None
                    for k in order:
                        starts = ([free0, generic] if pas == 0 else []) + ([prev] if prev is not None else [])
                        for st in starts:
                            r = minimize(nll_at, st, args=(grid[k],), method="BFGS")
                            if r.fun < best_v[k]:
                                best_v[k], best_x[k] = r.fun, r.x
                        prev = best_x[k]
                lls = list(-best_v)
                lls = np.array(lls)
                res.append({"origin": o, "factor": f, "model": mname, "beta_hat": full["par"]["beta"],
                            "ll_max": full["loglik"], **{f"b{k}": v for k, v in enumerate(lls)}})
                lr0 = 2 * (max(full["loglik"], lls.max()) - lls[0])
                note(f"  profile {o} {f} {mname}: beta_hat {full['par']['beta']:.4f}, LR(beta=0) {lr0:.2f}, "
                     f"grid max at beta {grid[lls.argmax()]:.3f}")
    prof = pd.DataFrame(res)
    prof.to_csv(OUT / "profile_beta.csv", index=False)
    return grid, prof


def tab_bandwidth(G, S):
    """Appendix: the main comparisons with Newey-West t-statistics at 3, 6 and 12 lags."""
    rows = []
    note("\nBANDWIDTH (mean, t with 3 / 6 / 12 lags)")
    items = []
    for vname, W in [("Gaussian (truncated)", G), ("Shadow ($\\gamma=1$)", S)]:
        items.append(f"Panel: {vname}")
        for lab, d, kind in [("D$-$B, full sample", W["D"]["ls"] - W["B"]["ls"], "full"),
                             ("D$-$B, at the bound", W["D"]["ls"] - W["B"]["ls"], "bound"),
                             ("D$-$B, away", W["D"]["ls"] - W["B"]["ls"], "away"),
                             ("D$-$B, bound $-$ away", W["D"]["ls"] - W["B"]["ls"], "contrast"),
                             ("C$-$A, full sample", W["C"]["ls"] - W["A"]["ls"], "full")]:
            items.append((lab, d, kind))
    items.append("Panel: shadow minus Gaussian, model D")
    dd = S["D"]["ls"] - G["D"]["ls"]
    items += [("Full sample", dd, "full"), ("At the bound", dd, "bound"), ("Bound $-$ away", dd, "contrast")]
    for it in items:
        if isinstance(it, str):
            rows.append(it)
            continue
        lab, d, kind = it
        vals = [diff_stats(d, lags=L)[kind] for L in (3, 6, 12)]
        rows.append([lab, f"${vals[0][0]:.3f}$"] + [f"${v[1]:.2f}$" for v in vals])
        note(f"  {lab}: {vals[0][0]:+.4f} t " + " / ".join(f"{v[1]:+.2f}" for v in vals))
    hdr = [r" & Mean & $t$ (3 lags) & $t$ (6 lags) & $t$ (12 lags) \\"]
    notes = (r"Mean monthly difference in the headline log score and its Newey--West $t$-statistic with 3, 6 and 12 "
             r"lags. Bound and away means and their contrast from one regression on the full chronological series. "
             r"The means do not depend on the number of lags. " + DESC_T)
    write("app_bandwidth", table("tab:app-bandwidth", "Newey--West bandwidth and the main comparisons",
                                 "@{}lcccc@{}", hdr, rows, notes, size=r"\footnotesize"))


def tab_profile():
    """Appendix: 2 x (maximum log likelihood - profile log likelihood at beta = 0.0001), slope factor."""
    prof = pd.read_csv(OUT / "profile_beta.csv")
    origins = list(dict.fromkeys(prof["origin"]))
    nb = len([c for c in prof.columns if c.startswith("b") and c[1:].isdigit()])
    rows = []
    note("\nPROFILE LR AT BETA = 0 (slope factor)")
    for m in ["A", "B", "C", "D"]:
        cells = []
        for o in origins:
            r = prof[(prof.origin == o) & (prof.model == m)].iloc[0]
            ll = np.array([r[f"b{k}"] for k in range(nb)])
            cells.append(2 * (max(ll.max(), r["ll_max"]) - ll[0]))
        rows.append([m] + [f"{c:.2f}" for c in cells])
        note(f"  {m}: " + " ".join(f"{c:.2f}" for c in cells))
    hdr = [r"Model & " + " & ".join(pd.Timestamp(o).strftime("%b %Y") for o in origins) + r" \\"]
    notes = (r"Twice the difference between the maximised quasi-log likelihood and the profile quasi-log likelihood "
             r"at $\beta=0.0001$, slope factor, Gaussian version, at five origins chosen by calendar position and "
             r"regime before the profiles were computed. Values that round to 0.00 mean that the maximum is at or next "
             r"to the boundary. Because "
             r"$\beta=0$ lies on the boundary of the parameter space and the likelihood is a quasi-likelihood, the "
             r"values are not compared with $\chi^2$ critical values.")
    write("app_profile", table("tab:app-profile", "Profile likelihood near $\\beta=0$, slope factor",
                               "@{}l" + "c" * len(origins) + "@{}", hdr, rows, notes, size=r"\footnotesize"))


def fig_profiles(grid, prof):
    origins = list(dict.fromkeys(prof["origin"]))
    fig, ax = plt.subplots(1, len(origins), figsize=(6.3, 2.4), sharey=True)
    for a, o in zip(ax, origins):
        style(a)
        for m in ["A", "B", "C", "D"]:
            r = prof[(prof.origin == o) & (prof.model == m)].iloc[0]
            ll = np.array([r[f"b{k}"] for k in range(len(grid))])
            top = max(ll.max(), r["ll_max"])
            a.plot(grid, ll - top, color=MODEL_C[m], lw=1.1, marker=MODEL_M[m], ms=2.2, markevery=5)
        a.set_ylim(-6, 0.3)
        a.set_title(pd.Timestamp(o).strftime("%b %Y"), fontsize=8.5, color=INK)
        a.set_xlabel("$\\beta$")
    ax[0].set_ylabel("Profile log lik.\n(relative to max.)")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=MODEL_C[m], marker=MODEL_M[m], ms=3, lw=1.1, label=m) for m in "ABCD"],
               loc="upper right", ncol=4, fontsize=8, bbox_to_anchor=(0.99, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "fig_app_profiles")


def main(what="tables"):
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {k: load(f"forecasts_{v}") for k, v in [
        ("qml", "qml"), ("shadow", "qml_shadow"), ("rwmean", "qml_rwmean"),
        ("rwmean_shadow", "qml_rwmean_shadow"), ("level", "qml_level"), ("corr60", "qml_corr60"),
        ("shadow_corr60", "qml_shadow_corr60"), ("nocc", "qml_nocc")]}
    runs["bayes"] = load("forecasts_bayes") if INCLUDE_BAYES else None
    for k, v in [("roll", "qml_roll86"), ("roll_shadow", "qml_shadow_roll86"),
                 ("level_shadow", "qml_shadow_level"), ("shadow_nocc", "qml_shadow_nocc")]:
        if (V2 / f"forecasts_{v}.csv").exists():
            runs[k] = load(f"forecasts_{v}")
    G, S = runs["qml"], runs["shadow"]
    srw = load_srw()
    if srw is not None:
        S["SRW"] = srw
    if what == "tables":
        tab_rank(G, S)
        tab_2x2(G, S)
        tab_2x2_crps(G, S)
        tab_calib(G, S, runs["bayes"])
        tab_calib_full(G, S, runs["bayes"])
        tab_robust(runs)
        tab_robust_crps(runs)
        tab_alt_levels(runs)
        tab_rmse(G, S)
        tab_bound3(G, S)
        if srw is not None:
            tab_srw(runs)
    if what == "figures":
        grid = {1.0: S}
        for g, suf in [(0.5, "g0.5"), (2.0, "g2"), (3.0, "g3")]:
            grid[g] = load(f"forecasts_qml_shadow_{suf}")
        fig_cumulative(G, S)
        fig_maturity(G, S)
        fig_gamma(G, grid)
        fig_pit(G, S)
    if what == "appendix":
        grid = {1.0: S}
        for g, suf in [(0.5, "g0.5"), (2.0, "g2"), (3.0, "g3")]:
            grid[g] = load(f"forecasts_qml_shadow_{suf}")
        tab_gamma(G, grid)
        tab_episodes(G, S)
        tab_joint(G, S)
        tab_boundary(G, S)
        tab_params(G, S)
        tab_bandwidth(G, S)
        tab_resid()
        if (OUT / "profile_beta.csv").exists():
            tab_profile()
            fig_profiles(PROFILE_GRID, pd.read_csv(OUT / "profile_beta.csv"))
    if what == "diagnostics":
        df = pd.read_csv(ROOT / "data" / "monthly.csv", index_col="month", parse_dates=True)
        dfs = pd.read_csv(ROOT / "data" / "monthly_shadow.csv", index_col="month", parse_dates=True)
        var_eigen(df, dfs)
        # origins fixed by calendar position and regime before looking: first origin, bound 2014,
        # away 2018, bound 2021, last origin
        grid_b, prof = profile_c(df, ["2009-12-31", "2014-12-31", "2018-12-31", "2021-12-31", "2026-07-31"])
        fig_profiles(grid_b, prof)
    (OUT / f"numbers_{what}.txt").write_text("\n".join(LOG))
    print("\n".join(LOG))


if __name__ == "__main__":
    main(*sys.argv[1:2])
