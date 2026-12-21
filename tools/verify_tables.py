"""Independent check of every number in the results tables (thesis/tables/res_*.tex, app_*.tex).
Written separately from exhibits.py and evaluate.py: own loading, explicit month lists for the bound
dating, statsmodels OLS with Newey-West (HAC, Bartlett, 3 lags, no small-sample correction).
Parses the numbers out of each .tex table and compares them with the recomputed values at the
displayed precision. Usage: python tools/verify_tables.py"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "thesis" / "tables"
H = ["y1", "y2", "y3", "y5", "y7", "y10"]
ALL = H + ["y20", "y30"]
MODELS = ["RW", "M0", "A", "B", "C", "D"]

months = pd.date_range("2010-01-31", "2026-08-31", freq="ME")
bound_list = list(pd.date_range("2010-01-31", "2015-11-30", freq="ME")) + list(pd.date_range("2020-03-31", "2022-02-28", freq="ME"))
liftoff_list = bound_list + [pd.Timestamp("2015-12-31"), pd.Timestamp("2022-03-31")]
# origin dating: target t+1 is classified by its origin month t
origin_bound = [m for m in months if (m - pd.offsets.MonthEnd(1)) in set(
    list(pd.date_range("2009-12-31", "2015-11-30", freq="ME")) + list(pd.date_range("2020-03-31", "2022-02-28", freq="ME")))]
assert len(bound_list) == 95 and len(liftoff_list) == 97 and len(origin_bound) == 96


def read(name):
    f = pd.read_csv(ROOT / "results" / "v2" / f"forecasts_{name}.csv", parse_dates=["target"])
    q = ROOT / "results" / "v3" / f"forecasts_{name}.csv"
    if q.exists():
        qq = pd.read_csv(q, parse_dates=["target"])
        f = f.merge(qq[["target", "model"] + [c for c in qq if c[:4] in ("q05_", "q95_")]], on=["target", "model"])
    out = {}
    for m, g in f.groupby("model"):
        g = g.set_index("target").sort_index()
        assert (g.index == months).all()
        r = pd.DataFrame(index=g.index)
        r["ls"] = g[[f"logsT_{c}" for c in H]].mean(axis=1)
        r["ls_raw"] = g[[f"logs_{c}" for c in H]].mean(axis=1)
        r["ls8"] = g[[f"logsT_{c}" for c in ALL]].mean(axis=1)
        r["crps"] = 100 * g[[f"crpsT_{c}" for c in H]].mean(axis=1)
        for c in ALL:
            pneg = 1 - np.exp(g[f"logs_{c}"] - g[f"logsT_{c}"])
            u = (g[f"pit_{c}"] - pneg) / (1 - pneg)
            r[f"in_{c}"] = ((u >= 0.05) & (u <= 0.95)).astype(float)
            if f"q05_{c}" in g:
                r[f"w_{c}"] = 100 * (g[f"q95_{c}"] - g[f"q05_{c}"])
        out[m] = r
    return out


def hac(y, X):
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": False})
    return res.params, res.tvalues


def stats(d, blist=bound_list):
    d = d.dropna()
    B = d.index.isin(blist).astype(float)
    p, t = hac(d.values, np.ones((len(d), 1)))
    full = (p[0], t[0])
    p2, t2 = hac(d.values, np.column_stack([1 - B, B]))
    p3, t3 = hac(d.values, np.column_stack([np.ones(len(d)), B]))
    # identity: full mean = weighted average of the group means
    assert abs(full[0] - ((1 - B).sum() * p2[0] + B.sum() * p2[1]) / len(d)) < 1e-12
    return {"full": full, "away": (p2[0], t2[0]), "bound": (p2[1], t2[1]), "contrast": (p3[1], t3[1])}


def tex_rows(name):
    """Numeric rows of a table: lists of floats, in order, from the body between midrule and bottomrule."""
    s = (TAB / f"{name}.tex").read_text()
    body = s[s.index(r"\midrule"):s.index(r"\bottomrule")]
    rows = []
    for line in body.split("\n"):
        if "multicolumn" in line or not line.strip().endswith(r"\\"):
            continue
        cells = line.split("&")[1:]
        nums = [float(x) for x in re.findall(r"-?\d+\.\d+", "&".join(cells))]
        if nums:
            rows.append(nums)
    return rows


ERR = []


def check(name, got, want, decs):
    assert len(got) == len(want), f"{name}: {len(got)} rows in table, {len(want)} recomputed"
    n = 0
    for i, (g, w) in enumerate(zip(got, want)):
        assert len(g) == len(w), f"{name} row {i}: {len(g)} vs {len(w)} numbers"
        for a, b, dd in zip(g, w, decs(i, len(w))):
            n += 1
            if abs(a - round(b, dd)) > 0.6 * 10 ** (-dd):
                ERR.append(f"{name} row {i}: table {a} vs recomputed {b:.5f}")
    print(f"{name}: {n} numbers checked")


def mt(v):
    return [v[0], v[1]]


INCLUDE_BAYES = False   # must match exhibits.py
G, S = read("qml"), read("qml_shadow")
BAY = read("bayes") if INCLUDE_BAYES else None
runs = {k: read(v) for k, v in [("rwmean", "qml_rwmean"), ("level", "qml_level"), ("corr60", "qml_corr60"),
                                ("nocc", "qml_nocc"), ("rwmean_shadow", "qml_rwmean_shadow"),
                                ("shadow_corr60", "qml_shadow_corr60")]}
for k, v in [("roll", "qml_roll86"), ("roll_shadow", "qml_shadow_roll86"),
             ("level_shadow", "qml_shadow_level"), ("shadow_nocc", "qml_shadow_nocc")]:
    if (ROOT / "results" / "v2" / f"forecasts_{v}.csv").exists():
        runs[k] = read(v)
Bm = months.isin(bound_list)
SRWF = ROOT / "results" / "v2" / "forecasts_shadow_rw.csv"
SRW = read("shadow_rw")["SRW"] if SRWF.exists() else None
if SRW is not None:
    S["SRW"] = SRW

# res_rank
want = []
for key in ("ls", "crps"):
    for m in MODELS:
        row = []
        for W in (G, S):
            x = W[m][key]
            row += [x.mean(), x[Bm].mean(), x[~Bm].mean()]
        want.append(row)
    if SRW is not None:
        x = SRW[key]
        want.append([x.mean(), x[Bm].mean(), x[~Bm].mean()])
nlev = len(MODELS) + (SRW is not None)
for m in (["RW"] if SRW is not None else []) + MODELS[1:]:
    sm_ = "SRW" if m == "RW" else m
    a, b = stats(S[sm_]["ls"] - G[m]["ls"]), stats(S[sm_]["crps"] - G[m]["crps"])
    want.append([a[k][0] for k in ("full", "bound", "away")] + [b[k][0] for k in ("full", "bound", "away")])
    want.append([a[k][1] for k in ("full", "bound", "away")] + [b[k][1] for k in ("full", "bound", "away")])
check("res_rank", tex_rows("res_rank"), want,
      lambda i, n: [3] * n if i < nlev else ([2] * n if i < 2 * nlev else ([3] * n if (i - 2 * nlev) % 2 == 0 else [2] * n)))

ORDER = ("full", "bound", "away", "contrast")
pairs = [("D", "B"), ("C", "A"), ("B", "A"), ("D", "C")]
want = []
for W in (G, S):
    for a, b in pairs:
        st = stats(W[a]["ls"] - W[b]["ls"])
        want.append(sum((mt(st[k]) for k in ORDER), []))
for W in (G, S):
    st = stats(W["D"]["crps"] - W["B"]["crps"])
    want.append(sum((mt(st[k]) for k in ORDER), []))
check("res_2x2", tex_rows("res_2x2"), want, lambda i, n: [3, 2] * (n // 2))
want = []
for W in (G, S):
    for a, b in pairs:
        st = stats(W[a]["crps"] - W[b]["crps"])
        want.append(sum((mt(st[k]) for k in ORDER), []))
check("app_2x2_crps", tex_rows("app_2x2_crps"), want, lambda i, n: [3, 2] * (n // 2))

# res_calib
want = []
for mask in (Bm, ~Bm):
    for W, ms in ((G, ["RW", "B", "C", "D"]), (S, ["B", "C", "D"] + (["SRW"] if SRW is not None else []))) + (((BAY, ["B", "C", "D"]),) if INCLUDE_BAYES else ()):
        for m in ms:
            want.append([W[m][f"in_{c}"][mask].mean() for c in ALL])
cov_n = len(want)
for mask in (Bm, ~Bm):
    for W, ms in ((G, ["RW", "B", "C", "D"]), (S, ["B", "C", "D"] + (["SRW"] if SRW is not None else []))):
        for m in ms:
            want.append([W[m][f"w_{c}"][mask].mean() for c in ALL])
rows = tex_rows("res_calib")
check("res_calib (coverage)", rows[:cov_n], want[:cov_n], lambda i, n: [2] * n)
wl = [[float(x) for x in re.findall(r"\d+", " ".join(l.split("&")[1:]))]
      for l in (TAB / "res_calib.tex").read_text().split("\n") if l.startswith(("RW &", "SRW &", "Gaussian", "Shadow"))]
wl = wl[-(len(want) - cov_n):]
for i, (g, w) in enumerate(zip(wl, want[cov_n:])):
    for a, b in zip(g, w):
        if abs(a - round(b)) > 0.6:
            ERR.append(f"res_calib width row {i}: table {a} vs recomputed {b:.2f}")
print(f"res_calib (width): {sum(len(w) for w in want[cov_n:])} numbers checked")

# res_robust
def rrow(W, key="ls", drop=None, blist=bound_list):
    d, e = W["D"][key] - W["B"][key], W["C"][key] - W["A"][key]
    if drop is not None:
        d, e = d.drop(drop), e.drop(drop)
    s, s2 = stats(d, blist), stats(e, blist)
    return sum((mt(s[k]) for k in ORDER), []) + mt(s2["full"])

def grow(Wg, Ws, drop=None, key="ls"):
    d = Ws["D"][key] - Wg["D"][key]
    if drop is not None:
        d = d.drop(drop)
    s = stats(d)
    return sum((mt(s[k]) for k in ORDER), [])

m20 = pd.Timestamp("2020-03-31")
opt = lambda k, f: [f(runs[k])] if k in runs else []
want = [rrow(G)] + ([rrow(BAY)] if INCLUDE_BAYES else []) + [rrow(runs["rwmean"]), rrow(runs["level"]), rrow(runs["corr60"]), rrow(runs["nocc"]),
        rrow(G, drop=m20), rrow(G, blist=origin_bound), rrow(G, key="ls_raw"),
        rrow(G, key="ls8")] + ([rrow(runs["roll"])] if "roll" in runs else []) + [
        rrow(S), rrow(runs["rwmean_shadow"])] + opt("level_shadow", rrow) + [rrow(runs["shadow_corr60"])] + opt("shadow_nocc", rrow) + [
        rrow(S, drop=m20), rrow(S, blist=origin_bound), rrow(S, key="ls8")] + (
        [rrow(runs["roll_shadow"])] if "roll_shadow" in runs else []) + [
        grow(G, S), grow(runs["rwmean"], runs["rwmean_shadow"])] + opt("level_shadow", lambda w: grow(runs["level"], w)) + [
        grow(runs["corr60"], runs["shadow_corr60"])] + opt("shadow_nocc", lambda w: grow(runs["nocc"], w)) + [
        grow(G, S, drop=m20), grow(G, S, key="ls8")] + (
        [grow(runs["roll"], runs["roll_shadow"])] if "roll" in runs and "roll_shadow" in runs else [])
check("res_robust", tex_rows("res_robust"), want, lambda i, n: [3, 2] * (n // 2))

# appendix calibration
want = []
for mask in (Bm, ~Bm):
    for W, ms in ((G, MODELS), (S, MODELS[1:] + (["SRW"] if SRW is not None else []))) + (((BAY, ["A", "B", "C", "D"]),) if INCLUDE_BAYES else ()):
        for m in ms:
            want.append([W[m][f"in_{c}"][mask].mean() for c in ALL])
check("app_calib_cov", tex_rows("app_calib_cov"), want, lambda i, n: [2] * n)
want = []
for mask in (Bm, ~Bm):
    for W, ms in ((G, MODELS), (S, MODELS[1:] + (["SRW"] if SRW is not None else []))):
        for m in ms:
            want.append([W[m][f"w_{c}"][mask].mean() for c in ALL])
wrows = [[float(x) for x in re.findall(r"\d+", " ".join(l.split("&")[1:]))]
         for l in (TAB / "app_calib_wid.tex").read_text().split("\n") if l.startswith(("RW &", "SRW &", "Gaussian", "Shadow"))]
assert len(wrows) == len(want), (len(wrows), len(want))
for i, (g, w) in enumerate(zip(wrows, want)):
    for a, b in zip(g, w):
        if abs(a - round(b)) > 0.6:
            ERR.append(f"app_calib_wid row {i}: table {a} vs recomputed {b:.2f}")
print(f"app_calib_wid: {sum(len(w) for w in want)} numbers checked")

# cross-checks with independently known facts
assert np.allclose(G["RW"]["ls"], S["RW"]["ls"])
print("\nRESULT:", "all numbers match" if not ERR else f"{len(ERR)} mismatches")
print("\n".join(ERR[:30]))

# ---- figures: data behind the maturity and gamma figures, and the cumulative end points
OUTX = ROOT / "results" / "exhibits"
fm_ = pd.read_csv(OUTX / "fig_res_maturity.csv")
gr = {1.0: S, 0.5: read("qml_shadow_g0.5"), 2.0: read("qml_shadow_g2"), 3.0: read("qml_shadow_g3")}
nfig = 0
def raw(W, m, c):
    f = pd.read_csv(ROOT / "results" / "v2" / f"forecasts_{W}.csv", parse_dates=["target"])
    return f[f.model == m].set_index("target").sort_index()[f"logsT_{c}"]
for W, vname in [("qml", "Gaussian"), ("qml_shadow", "Shadow")]:
    for c in ALL:
        d = raw(W, "D", c) - raw(W, "B", c)
        st = stats(d)
        for smp in (["full"] if vname == "Gaussian" else ["full", "bound", "away"]):
            r = fm_[(fm_.version == vname) & (fm_["sample"] == smp) & (fm_.maturity == c)].iloc[0]
            nfig += 2
            if abs(r["mean"] - st[smp][0]) > 1e-9 or abs(r["t"] - st[smp][1]) > 1e-6:
                ERR.append(f"fig maturity {vname} {smp} {c}: {r['mean']},{r['t']} vs {st[smp]}")
fg = pd.read_csv(OUTX / "fig_res_gamma.csv")
for _, r in fg.iterrows():
    mask = Bm if r["sample"] == "bound" else ~Bm
    want = [G[r.model]["ls"][mask].mean()] + [gr[g][r.model]["ls"][mask].mean() for g in (0.5, 1.0, 2.0, 3.0)]
    for a, b in zip([r.gaussian, r["g0.5"], r.g1, r.g2, r.g3], want):
        nfig += 1
        if abs(a - b) > 1e-9:
            ERR.append(f"fig gamma {r['sample']} {r.model}: {a} vs {b}")
print(f"figure data: {nfig} numbers checked")
print("RESULT (incl. figures):", "all numbers match" if not ERR else f"{len(ERR)} mismatches")
print("\n".join(ERR[:30]))

# ---- appendix tables (gamma grid, episodes, joint score and backtest, boundary shares)
from scipy.stats import chi2
def lv_mean(x, mask=None):
    return x.mean() if mask is None else x[mask].mean()
want = []
for key in ("ls", "crps"):
    for mask in (None, Bm, ~Bm):
        for m in ["M0", "A", "B", "C", "D"]:
            want.append([lv_mean(G[m][key], mask)] + [lv_mean(gr[g][m][key], mask) for g in (0.5, 1.0, 2.0, 3.0)])
check("app_gamma_levels", tex_rows("app_gamma_levels"), want, lambda i, n: [3] * n if i < 15 else [2] * n)
want = []
for key in ("ls", "crps"):
    for a, b in (("D", "B"), ("C", "A")):
        for W in [G] + [gr[g] for g in (0.5, 1.0, 2.0, 3.0)]:
            st = stats(W[a][key] - W[b][key])
            want.append(sum((mt(st[k]) for k in ORDER), []))
check("app_gamma_contrasts", tex_rows("app_gamma_contrasts"), want, lambda i, n: [3, 2] * (n // 2))

EP = [("2010-01-31", "2015-11-30"), ("2015-12-31", "2020-02-29"), ("2020-03-31", "2022-02-28"), ("2022-03-31", "2026-08-31")]
def ep_stat(d, a, b):
    x = d.loc[a:b]
    p, t = hac(x.values, np.ones((len(x), 1)))
    return [p[0], t[0]]
want = []
for W in (G, S):
    for a, b in pairs:
        d = W[a]["ls"] - W[b]["ls"]
        want.append(sum((ep_stat(d, x, y) for x, y in EP), []))
d = S["D"]["ls"] - G["D"]["ls"]
want.append(sum((ep_stat(d, x, y) for x, y in EP), []))
for d in (G["D"]["crps"] - G["B"]["crps"], S["D"]["crps"] - S["B"]["crps"], S["D"]["crps"] - G["D"]["crps"]):
    want.append(sum((ep_stat(d, x, y) for x, y in EP), []))
check("app_episodes", tex_rows("app_episodes"), want, lambda i, n: [3, 2] * (n // 2))

def raw_cols(name, cols):
    f = pd.read_csv(ROOT / "results" / "v2" / f"forecasts_{name}.csv", parse_dates=["target"])
    return {m: g.set_index("target").sort_index()[cols] for m, g in f.groupby("model")}
def kupiec_p(h, p):
    n, x = len(h), h.sum(); ph = x / n
    l0 = (n - x) * np.log(1 - p) + x * np.log(p)
    l1 = (n - x) * np.log(1 - ph) + (x * np.log(ph) if x > 0 else 0.0)
    return chi2.sf(-2 * (l0 - l1), 1)
def christ_p(h):
    a, b = h[:-1], h[1:]
    n00, n01, n10, n11 = [int(np.sum((a == i) & (b == j))) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]
    def ll(k, n):
        return 0.0 if k == 0 or k == n else k * np.log(k / n) + (n - k) * np.log(1 - k / n)
    p01 = (n01, n00 + n01); p11 = (n11, n10 + n11); pall = (n01 + n11, n00 + n01 + n10 + n11)
    lr = -2 * (ll(*pall) - ll(*p01) - ll(*p11))
    return chi2.sf(lr, 1)
jl = [l for l in (TAB / "app_joint.tex").read_text().split("\n") if l.startswith(("RW &", "SRW &", "Gaussian", "Shadow"))]
k = 0
nj = 0
for name, ms in (("qml", MODELS), ("qml_shadow", MODELS[1:])) + ((("shadow_rw", ["SRW"]),) if SRW is not None else ()):
    R = raw_cols(name, ["logs_joint", "pit_port"])
    for m in ms:
        js = R[m]["logs_joint"]
        exp = [f"{js.mean():.3f}", f"{js[Bm].mean():.3f}", f"{js[~Bm].mean():.3f}"]
        for lvl in (0.05,):
            h = (R[m]["pit_port"] > 1 - lvl).astype(int).values
            fp = lambda p: "<0.005" if p < 0.005 else f"{p:.2f}"
            exp += [str(int(h.sum())), fp(kupiec_p(h, lvl)), fp(christ_p(h)) if h.sum() > 0 else "--"]
        cells = [c.strip().rstrip("\\").strip().replace("$", "") for c in jl[k].split("&")[1:]]
        k += 1
        for a, b in zip(cells, exp):
            nj += 1
            if a != b:
                ERR.append(f"app_joint {name} {m}: table {a} vs recomputed {b}")
print(f"app_joint: {nj} cells checked")

# bandwidth table
def stats_l(d, L, blist=bound_list):
    d = d.dropna()
    B = d.index.isin(blist).astype(float)
    def h(X):
        r = sm.OLS(d.values, X).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": False})
        return r.params, r.tvalues
    p, t = h(np.ones((len(d), 1)))
    p2, t2 = h(np.column_stack([1 - B, B]))
    p3, t3 = h(np.column_stack([np.ones(len(d)), B]))
    return {"full": (p[0], t[0]), "away": (p2[0], t2[0]), "bound": (p2[1], t2[1]), "contrast": (p3[1], t3[1])}
want = []
for W in (G, S):
    for d, kind in [(W["D"]["ls"] - W["B"]["ls"], "full"), (W["D"]["ls"] - W["B"]["ls"], "bound"),
                    (W["D"]["ls"] - W["B"]["ls"], "away"), (W["D"]["ls"] - W["B"]["ls"], "contrast"),
                    (W["C"]["ls"] - W["A"]["ls"], "full")]:
        v = [stats_l(d, L)[kind] for L in (3, 6, 12)]
        want.append([v[0][0]] + [x[1] for x in v])
dd = S["D"]["ls"] - G["D"]["ls"]
for kind in ("full", "bound", "contrast"):
    v = [stats_l(dd, L)[kind] for L in (3, 6, 12)]
    want.append([v[0][0]] + [x[1] for x in v])
check("app_bandwidth", tex_rows("app_bandwidth"), want, lambda i, n: [3, 2, 2, 2])

want = []
for name in ("qml", "qml_shadow"):
    R = raw_cols(name, [f"{p}_{f}" for p in ("beta", "s", "conv") for f in "LSC"])
    for m in ["A", "B", "C", "D"]:
        row = [100 * np.mean(R[m][f"beta_{f}"] < 1e-3) for f in "LSC"]
        if m in ("B", "D"):
            row += [100 * np.mean(R[m][f"s_{f}"] < 1e-3) for f in "LSC"]
        row += [100 * np.mean([R[m][f"conv_{f}"].mean() for f in "LSC"])]
        want.append(row)
check("app_boundary", tex_rows("app_boundary"), want, lambda i, n: [1] * n)
print("RESULT (incl. appendix):", "all numbers match" if not ERR else f"{len(ERR)} mismatches")
print("\n".join(ERR[:30]))

# ---- tables added 26 Nov: robustness in CRPS, levels under alternative constructions, shadow random walk
want = []
for W, Wrw, Wroll in ((G, runs["rwmean"], runs.get("roll")), (S, runs["rwmean_shadow"], runs.get("roll_shadow"))):
    want += [rrow(W, key="crps"), rrow(Wrw, key="crps"), rrow(W, key="crps", drop=m20),
             rrow(W, key="crps", blist=origin_bound)] + ([rrow(Wroll, key="crps")] if Wroll is not None else [])
want += [grow(G, S, key="crps"), grow(runs["rwmean"], runs["rwmean_shadow"], key="crps"),
         grow(G, S, drop=m20, key="crps")] + (
        [grow(runs["roll"], runs["roll_shadow"], key="crps")] if "roll" in runs and "roll_shadow" in runs else [])
check("app_robust_crps", tex_rows("app_robust_crps"), want, lambda i, n: [3, 2] * (n // 2))
want = []
for Wg, Ws in ((runs["rwmean"], runs["rwmean_shadow"]),) + (((runs["roll"], runs["roll_shadow"]),) if "roll" in runs else ()):
    for m in MODELS:
        want.append([Wg[m]["ls"].mean(), Wg[m]["ls"][Bm].mean(), Wg[m]["ls"][~Bm].mean(),
                     Ws[m]["ls"].mean(), Ws[m]["ls"][Bm].mean(), Ws[m]["ls"][~Bm].mean()])
check("app_alt_levels", tex_rows("app_alt_levels"), want, lambda i, n: [3] * n)
if SRW is not None:
    want = []
    Sr = runs["rwmean_shadow"]
    for key in ("ls", "crps"):
        want.append(sum((mt(stats(SRW[key] - G["RW"][key])[k]) for k in ORDER), []))
        for m in ["M0", "A", "B", "C", "D"]:
            want.append(sum((mt(stats(S[m][key] - SRW[key])[k]) for k in ORDER), []))
        for m in ["M0", "A", "B", "C", "D"]:
            want.append(sum((mt(stats(Sr[m][key] - SRW[key])[k]) for k in ORDER), []))
    Rj, Rs = raw_cols("qml_shadow", ["logs_joint"]), raw_cols("shadow_rw", ["logs_joint"])["SRW"]["logs_joint"]
    for m in ["C", "D"]:
        want.append(sum((mt(stats(Rj[m]["logs_joint"] - Rs)[k]) for k in ORDER), []))
    check("app_srw", tex_rows("app_srw"), want, lambda i, n: [3, 2] * (n // 2))
print("RESULT (incl. 26 Nov tables):", "all numbers match" if not ERR else f"{len(ERR)} mismatches")
print("\n".join(ERR[:30]))
