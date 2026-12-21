"""
Recursive one-month-ahead density forecasts (Chapters 2 and 4). Notation as in the thesis.

At each forecast origin T (a month-end), using only data up to T:
  1. Location (shared by M0 and A-D): the Nelson-Siegel factors f_t = (L_t, S_t, C_t)' follow a VAR(1),
     f_{t+1} = mu_f + Gamma f_t + x_{t+1}, estimated by OLS; the fitting errors follow an AR(1) per maturity,
     e_{t+1}(tau) = rho_0(tau) + rho_1(tau) e_t(tau) + eta_{t+1}(tau), with eta_t(tau) = omega(tau) u_t(tau).
     The location of the yield forecast is Lambda f_{T+1|T} + e_{T+1|T} (eq:location).
  2. Volatility: x_{i,t} = sigma_{i,t} z_{i,t}, with log sigma_{i,t} estimated by QML for each factor (qml_sv.py):
     A latent SV only, B with log RV as a second measurement, C with demeaned log MOVE (m_t) in the state equation,
     D with both. M0 has constant variances.
  3. Covariance: the 11 standardised shocks (z_{i,t} and u_t(tau)) have a constant correlation matrix R, estimated
     from the window. Next month's covariance for draw j of sigma_{T+1}:
         Sigma_j = (Lambda  I_8) D_j R D_j (Lambda  I_8)',   D_j = diag(sigma_{L,j}, sigma_{S,j}, sigma_{C,j}, omega)
     and the forecast density is the average of N(location, Sigma_j) over the draws (eq:pred-int).
  4. Scores against the yields observed at T+1: log score, PIT, CRPS, central 90% interval quantiles, the joint log
     score of the 2-, 5- and 10-year yields and the PIT of the average 2/5/10/30-year yield (quantile backtest).
     Gaussian version: truncated at zero (logsT_, crpsT_); untruncated scores are kept (logs_, crps_).
     Shadow version (--shadow): the model runs on shadow yields g^-1(y) and is scored by change of variables.
Plus the random walk in observed yields (RW).

Results are appended to results/<outdir>/forecasts_qml<suffix>.csv one origin at a time, so a stopped run can be
restarted: origins already in the file are skipped. Random numbers are seeded per origin (1000 + t).

Usage (every run used in the thesis; run_pipeline.sh runs them all):
  python forecast.py                          # Gaussian version              -> forecasts_qml.csv
  python forecast.py --shadow                 # shadow version, gamma = 1     -> forecasts_qml_shadow.csv
  python forecast.py --shadow --gamma 2       # other gamma (also 0.5 and 3)  -> forecasts_qml_shadow_g2.csv
  python forecast.py --mean rw [--shadow]     # random-walk factor mean       -> forecasts_qml_rwmean[_shadow].csv
  python forecast.py --level [--shadow]       # log 1y yield in every volatility equation -> forecasts_qml[_shadow]_level.csv
  python forecast.py --corr-window 60 [--shadow]   # R from the last 60 months -> forecasts_qml[_shadow]_corr60.csv
  python forecast.py --no-crosscov [--shadow] # factor and fitting-error shocks uncorrelated -> forecasts_qml[_shadow]_nocc.csv
  python forecast.py --window 86 [--shadow]   # rolling window of 86 month-ends -> forecasts_qml[_shadow]_roll86.csv
  QML_OFFSET=1e-6 python forecast.py --outdir off6 [--shadow]   # offset check (tools/offset_check.py)
  PROJECT_FE=1 python forecast.py --outdir proj [--shadow]      # Lambda'e = 0 check (tools/projection_check.py)
  python forecast.py --quick                  # 4 origins only, to test
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, multivariate_normal
from scipy.optimize import brentq

from data import ns_loadings, MATURITIES_M, MATURITIES_Y
from qml_sv import fit_qml
import shadow
from shadow import g, g_inv, g_prime, gamma_suffix

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results" / "v2"
FACTORS = ["L", "S", "C"]
YCOLS = [f"y{m}" for m in MATURITIES_Y]
FIRST_ORIGIN = "2009-12-31"
N_PRED = 1000                                # draws of sigma_{T+1} used for the forecast
JOINT = ["y2", "y5", "y10"]                  # maturities for the joint log score
PORT = {"y2": 0.25, "y5": 0.25, "y10": 0.25, "y30": 0.25}   # average yield in the quantile backtest
LAM = ns_loadings(MATURITIES_M)              # 8 x 3


def mean_forecast(F, E, Y, mean_type):
    """Location of the yield forecast (eq:location) and the innovations the volatility models need.
    F: factors f_t (t+1 x 3), E: fitting errors e_t (t+1 x 8), Y: yields (t+1 x 8).
    Returns Lambda f_{T+1|T} + e_{T+1|T}, the factor innovations x_t (t x 3) and the fitting-error innovations
    eta_t (t x 8). mean_type "rw": the factor mean is the current value (eq:rw-mean) and x_t = f_t - f_{t-1}."""
    Yv, Xv = F[1:], np.column_stack([np.ones(len(F) - 1), F[:-1]])
    coef = np.linalg.lstsq(Xv, Yv, rcond=None)[0]       # VAR(1) by OLS: coef = [mu_f, Gamma]'
    X = Yv - Xv @ coef                                # factor innovations x_t, dated 1..t
    f_next = np.r_[1.0, F[-1]] @ coef                 # f_{T+1|T} = mu_f + Gamma f_T
    if mean_type == "rw":
        X, f_next = np.diff(F, axis=0), F[-1]
    # fitting errors: AR(1) with intercept per maturity, e_{t+1} = rho_0 + rho_1 e_t + eta_{t+1}
    rho = np.array([np.polyfit(E[:-1, j], E[1:, j], 1) for j in range(E.shape[1])])   # columns: rho_1, rho_0
    eta = E[1:] - (E[:-1] * rho[:, 0] + rho[:, 1])   # fitting-error innovations eta_t, dated 1..t
    e_next = rho[:, 0] * E[-1] + rho[:, 1]            # e_{T+1|T}
    if __import__("os").environ.get("PROJECT_FE") == "1":    # check only (tools/projection_check.py): Lambda'e = 0
        M = np.eye(len(LAM)) - LAM @ np.linalg.solve(LAM.T @ LAM, LAM.T)
        e_next, eta = M @ e_next, eta @ M
    return LAM @ f_next + e_next, X, eta


def shock_correlation(Zf, eta, crosscov, window=None):
    """Constant correlation matrix (11 x 11) of the standardised shocks: Zf = factor shocks divided by
    their filtered volatility (T x 3), eta / sd(eta) for the fitting errors (T x 8).
    crosscov=False: factor and fitting-error shocks uncorrelated; the factor block then uses the
    window (if any) and the fitting-error block the full sample.
    crosscov=True: one joint correlation matrix, from the last `window` months if a window is given."""
    if crosscov:
        Z = np.column_stack([Zf, eta])
        return np.corrcoef((Z[-window:] if window else Z).T)
    R = np.zeros((11, 11))
    R[:3, :3] = np.corrcoef((Zf[-window:] if window else Zf).T)
    R[3:, 3:] = np.corrcoef(eta.T)
    return R


def crps_sample(xs, y):
    """CRPS from draws xs of the forecast: E|X - y| - 0.5 E|X - X'| (sorted-sample formula)."""
    xs = np.sort(xs)
    n = len(xs)
    return np.abs(xs - y).mean() - (2 * np.arange(1, n + 1) - n - 1) @ xs / n**2


def mixture_quantile(m, sds, p):
    """Quantile of the equal-weight mixture of N(m, sds[k]^2): solves mean(Phi((q - m) / sds)) = p.
    Deterministic: it uses no random draws."""
    lo, hi = m - 12 * sds.max(), m + 12 * sds.max()
    return brentq(lambda q: norm.cdf((q - m) / sds).mean() - p, lo, hi, xtol=1e-10)


def mixture_scores(y, mu, covs, rng):
    """Scores for a predictive mixture: equal-weight normals N(mu, covs[m]), m = 1..M.
    y: realised yields (8,), mu: mean (8,), covs: (M x 8 x 8)."""
    sd = np.sqrt(np.einsum("mjj->mj", covs))                         # M x 8
    z = (y - mu) / sd
    dens = norm.pdf(z) / sd                                          # M x 8
    out = {}
    p_pos = norm.cdf(mu / sd).mean(0)                                # P(y >= 0) under the forecast
    for j, c in enumerate(YCOLS):
        out[f"logs_{c}"] = np.log(dens[:, j].mean())
        out[f"logsT_{c}"] = out[f"logs_{c}"] - np.log(p_pos[j])       # truncated at zero
        out[f"pit_{c}"] = norm.cdf(z[:, j]).mean()                   # P(forecast <= outcome)
        out[f"mean_{c}"] = mu[j]
        out[f"sd_{c}"] = np.sqrt((sd[:, j] ** 2).mean())
        # central 90% interval of the forecast truncated at zero, F_T(q) = (F(q) - F(0)) / P(Y >= 0)
        for p in (0.05, 0.95):
            out[f"q{int(round(100 * p)):02d}_{c}"] = mixture_quantile(mu[j], sd[:, j], 1 - p_pos[j] + p * p_pos[j])
        # CRPS by simulation: E|X - y| - 0.5 E|X - X'|, with 2000 draws X from the mixture
        comp = rng.integers(len(sd), size=2000)
        out[f"crps_{c}"] = crps_sample(mu[j] + sd[comp, j] * rng.standard_normal(2000), y[j])
        # same for the density truncated at zero (draws below zero discarded), as in the log score.
        # Its own generator, so the main random stream (and every other number) is unchanged.
        r2 = np.random.default_rng(j + int(1e6 * abs(y[j])))
        comp2 = r2.integers(len(sd), size=4000)
        xs2 = mu[j] + sd[comp2, j] * r2.standard_normal(4000)
        out[f"crpsT_{c}"] = crps_sample(xs2[xs2 >= 0], y[j])
    # joint log score for a few maturities
    idx = [YCOLS.index(c) for c in JOINT]
    sub = covs[:, idx][:, :, idx]
    out["logs_joint"] = np.log(np.mean([multivariate_normal.pdf(y[idx], mu[idx], S) for S in sub]))
    # portfolio: equal-weighted average yield; PIT used later for the VaR backtest
    w = np.array([PORT.get(c, 0.0) for c in YCOLS])
    out["pit_port"] = norm.cdf((w @ y - w @ mu) / np.sqrt(np.einsum("i,mij,j->m", w, covs, w))).mean()
    return out


def shadow_scores(y, mu, covs, rng):
    """Scores when the mixture N(mu, covs[m]) is for SHADOW yields and y = g(ybar) is observed.
    Density by change of variables, p_y(y) = p_ybar(g^-1(y)) / g'(g^-1(y)); its support is above the
    lower bound, so no truncation is needed (logsT = logs, i.e. zero probability below the bound)."""
    yb = g_inv(y)                                                    # outcome in shadow space
    jac = g_prime(yb)                                                # dy / dybar at the outcome
    sd = np.sqrt(np.einsum("mjj->mj", covs))
    z = (yb - mu) / sd
    dens = norm.pdf(z) / sd / jac
    out = {}
    for j, c in enumerate(YCOLS):
        out[f"logs_{c}"] = np.log(dens[:, j].mean())
        out[f"logsT_{c}"] = out[f"logs_{c}"]
        out[f"pit_{c}"] = norm.cdf(z[:, j]).mean()                   # P(Y <= y) = P(Ybar <= g^-1(y))
        comp = rng.integers(len(sd), size=2000)
        xs = g(mu[j] + sd[comp, j] * rng.standard_normal(2000))      # draws of the observed yield
        out[f"mean_{c}"], out[f"sd_{c}"] = xs.mean(), xs.std()
        out[f"crps_{c}"] = out[f"crpsT_{c}"] = crps_sample(xs, y[j])
        for p in (0.05, 0.95):                                       # g is increasing: Q_y(p) = g(Q_ybar(p))
            out[f"q{int(round(100 * p)):02d}_{c}"] = float(g(mixture_quantile(mu[j], sd[:, j], p)))
    idx = [YCOLS.index(c) for c in JOINT]
    sub = covs[:, idx][:, :, idx]
    out["logs_joint"] = (np.log(np.mean([multivariate_normal.pdf(yb[idx], mu[idx], S) for S in sub]))
                         - np.log(jac[idx]).sum())
    # portfolio of observed yields is nonlinear in the shadow yields: simulate its distribution
    w = np.array([PORT.get(c, 0.0) for c in YCOLS])
    comp = rng.integers(len(covs), size=2000)
    chol = np.linalg.cholesky(covs)
    draws = mu + np.einsum("nij,nj->ni", chol[comp], rng.standard_normal((2000, len(mu))))
    out["pit_port"] = np.mean(g(draws) @ w <= w @ y)
    return out


def forecast_origin(df, t, mean_type, method, rng, level_control=False, corr_window=None, shadow=False,
                    crosscov=True, window=None):
    """All models at origin index t. Returns a list of result rows. method: "qml" (the only estimator).
    shadow=True: df holds shadow factors (shadow.py); the SV models forecast shadow yields and are
    scored on observed yields by change of variables. The random walk stays in observed yields."""
    d = df.iloc[: t + 1] if window is None else df.iloc[t + 1 - window: t + 1]   # expanding or rolling window
    F, Y = d[FACTORS].values, d[YCOLS].values
    Ys = g_inv(Y) if shadow else Y                       # yields in the space the model lives in
    E = Ys - F @ LAM.T
    mu, X, eta = mean_forecast(F, E, Ys, mean_type)
    sd_eta = eta.std(0, ddof=1)
    A_ext = np.hstack([LAM, np.eye(len(YCOLS))])       # yields load on (factor shocks, fitting-error shocks)
    y_next = df[YCOLS].values[t + 1]
    base = {"origin": df.index[t], "target": df.index[t + 1]}
    rows = []
    score = shadow_scores if shadow else mixture_scores

    # M0: constant variances; the same correlation rule as the SV models (here the factor shocks are
    # standardised by their constant sd, so R is simply the correlation of the raw shocks)
    R0 = shock_correlation(X / X.std(0, ddof=1), eta / sd_eta, crosscov)
    D0 = np.r_[X.std(0, ddof=1), sd_eta]
    S0 = A_ext @ (D0[:, None] * R0 * D0[None]) @ A_ext.T
    rows.append({**base, "model": "M0", **score(y_next, mu, S0[None], rng)})

    # RW: random walk in yields, constant covariance of monthly yield changes
    S_rw = np.cov(np.diff(Y, axis=0).T)
    rows.append({**base, "model": "RW", **mixture_scores(y_next, Y[-1], S_rw[None], rng)})

    # SV models
    lm = d["logMOVE"].values[1:]
    m = lm - lm.mean()                                  # m_t = log MOVE_t, demeaned with data up to t only
    specs = {"A": {}, "B": {"rv": True}, "C": {"m": True}, "D": {"m": True, "rv": True}}
    if level_control:
        # level effect: volatility proportional to a power of the 1-year yield, i.e. log sigma linear in
        # log y(1). The demeaned log 1y yield enters every SV model, so B and D still differ only by MOVE.
        lr = np.log(d["y1"].values[1:])
        lev = lr - lr.mean()
        m = np.column_stack([m, lev])                   # MOVE first (delta), level second (delta2)
        specs = {"A": {"lev": True}, "B": {"lev": True, "rv": True},
                 "C": {"m": True}, "D": {"m": True, "rv": True}}
    for name, spec in specs.items():
        ls_next, ls_path, extra = [], [], {}
        for i, f in enumerate(FACTORS):
            kw = {}
            if spec.get("m"):
                kw["m"] = m
            if spec.get("lev"):
                kw["m"] = lev
            if spec.get("rv"):
                kw["log_rv"] = np.log(d[f"RV_{f}"].values[1:])
            q = fit_qml(X[:, i], std_errors=False, **kw)
            # next month's log sigma: draws from the filter's prediction N(X_{T+1|T}, Omega_{T+1|T})
            lsn = q["lsig_next"] + np.sqrt(q["O_next"]) * rng.standard_normal(N_PRED)
            path, par = q["lsig"], dict(q["par"])
            extra[f"conv_{f}"] = int(q["converged"])
            # store all parameters (thesis notation), e.g. to report how often estimates hit a
            # boundary (beta = 0: deterministic volatility; s = 0: RV treated as exact)
            if spec.get("lev"):                         # A and B with the level control:
                par["level"] = par.pop("delta", np.nan)  # their only coefficient is the level one
            elif "delta2" in par:                       # C and D with the level control
                par["level"] = par.pop("delta2")
            for k, v in par.items():
                extra[f"{k}_{f}"] = v
            ls_next.append(lsn)
            ls_path.append(path)
            extra[f"lsignext_{f}"] = lsn.mean()                      # forecast of log sigma_{t+1}
        # constant correlation R of the standardised shocks (x_t / filtered sigma_t, eta_t / omega)
        R = shock_correlation(X / np.exp(np.array(ls_path).T), eta / sd_eta, crosscov, corr_window)
        Dm = np.column_stack([np.exp(np.array(ls_next).T), np.tile(sd_eta, (N_PRED, 1))])   # diagonals of D_j, N_PRED x 11
        Sig = Dm[:, :, None] * R[None] * Dm[:, None, :]              # N_PRED x 11 x 11
        covs = A_ext[None] @ Sig @ A_ext.T[None]
        rows.append({**base, "model": name, **score(y_next, mu, covs, rng), **extra})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="only 4 origins, to test")
    ap.add_argument("--mean", default="var", choices=["var", "rw"])
    ap.add_argument("--method", default="qml", choices=["qml"], help="estimation method (QML only)")
    ap.add_argument("--level", action="store_true",
                    help="check: demeaned log 1y yield in the volatility equation of every SV model")
    ap.add_argument("--corr-window", type=int, default=None,
                    help="check: correlation matrix R from the last N months only (e.g. 60)")
    ap.add_argument("--shadow", action="store_true",
                    help="shadow version (data/monthly_shadow.csv from shadow.py)")
    ap.add_argument("--no-crosscov", action="store_true",
                    help="check: factor and fitting-error shocks uncorrelated")
    ap.add_argument("--outdir", default="v2",
                    help="subfolder of results/ to write to")
    ap.add_argument("--window", type=int, default=None,
                    help="check: rolling window of N month-ends (86 = the first expanding window)")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="with --shadow: smoothness gamma of the lower bound (needs shadow.py --gamma first)")
    args = ap.parse_args()
    if args.gamma != 1.0 and not args.shadow:
        ap.error("--gamma only applies with --shadow")
    shadow.set_gamma(args.gamma)
    gs = gamma_suffix(args.gamma)

    df = pd.read_csv(DATA / (f"monthly_shadow{gs}.csv" if args.shadow else "monthly.csv"),
                     index_col="month", parse_dates=True)
    res = RESULTS.parent / args.outdir
    res.mkdir(parents=True, exist_ok=True)
    out = res / (f"forecasts_{args.method}{'_rwmean' if args.mean == 'rw' else ''}"
                     f"{'_shadow' + gs if args.shadow else ''}{'_level' if args.level else ''}{f'_corr{args.corr_window}' if args.corr_window else ''}"
                     f"{'_nocc' if args.no_crosscov else ''}{f'_roll{args.window}' if args.window else ''}"
                     f"{'_quick' if args.quick else ''}.csv")
    t0_idx = df.index.get_loc(pd.Timestamp(FIRST_ORIGIN))
    origins = list(range(t0_idx, len(df) - 1))
    if args.quick:
        origins = origins[::len(origins) // 3][:4]

    done = set(pd.read_csv(out, parse_dates=["origin"])["origin"]) if out.exists() else set()
    todo = [t for t in origins if df.index[t] not in done]
    print(f"{len(origins)} origins, {len(origins) - len(todo)} already done, {len(todo)} to go -> {out.name}")

    start = time.time()
    for k, t in enumerate(todo):
        rng = np.random.default_rng(1000 + t)           # fixed per origin: reruns give the same result
        rows = forecast_origin(df, t, args.mean, args.method, rng, args.level, args.corr_window, args.shadow,
                               crosscov=not args.no_crosscov, window=args.window)
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        el = time.time() - start
        print(f"  {df.index[t]:%b %Y} done  ({el / 60:.1f} min, about {el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left)",
              flush=True)


if __name__ == "__main__":
    main()
