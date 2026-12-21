"""
Step 2: stochastic volatility (SV) sampler for one series.

Model (one factor innovation u_t, t = 1..T):
    u_t = exp(h_t / 2) * eps_t,                      eps_t ~ N(0, 1)
    h_t = mu + phi * (h_{t-1} - mu) + delta * x_{t-1} + sigma * eta_t,   eta_t ~ N(0, 1)
    h_1 ~ N(mu, sigma^2 / (1 - phi^2))               (start from the stationary distribution)
Optional RV measurement equation (models B and D):
    log RV_t = c + d * h_t + s * zeta_t,             zeta_t ~ N(0, 1)

Model A: no x, no RV.  B: RV.  C: x = log MOVE.  D: both.
Only model A is tested in this step; the x and RV parts are switched off by default.

Estimation: Gibbs sampler, repeating three blocks:
  1. mixture indicators: log(u_t^2) = h_t + log(eps_t^2), and log(eps_t^2) is approximated
     by a 10-component normal mixture (Omori, Chib, Shephard & Nakajima 2007). Given which
     component each t belongs to, the model for h is linear and Gaussian.
  2. the whole path h_1..h_T in one draw (precision sampler, Chan & Jeliazkov 2009).
     The posterior precision matrix is tridiagonal, so this is fast.
  3. the parameters: (mu, phi, delta, sigma^2) as a regression of h_t on h_{t-1} and x_{t-1};
     (c, d, s^2) as a regression of log RV_t on h_t.
     The regression uses t = 2..T only, so its conjugate draw leaves out the stationary density of
     h_1, N(mu, sigma^2 / (1 - phi^2)), which the path draw in step 2 does use. Since 25 Nov 2026 each
     conjugate draw is therefore a Metropolis-Hastings proposal, accepted with probability
     min(1, p(h_1 | proposal) / p(h_1 | current)); this makes the parameter updates target the same
     posterior as the path draw. The mixture approximation in step 1 is not reweighted, so the
     posterior is that of the mixture-approximated model (Omori et al. 2007 describe a correction).
"""
import time

import numpy as np
from scipy.linalg import cholesky_banded, solve_banded, cho_solve_banded

# Omori et al. (2007): 10-component approximation to the log chi-square(1) distribution
MIX_P = np.array([0.00609, 0.04775, 0.13057, 0.20674, 0.22715,
                  0.18842, 0.12047, 0.05591, 0.01575, 0.00115])
MIX_M = np.array([1.92677, 1.34744, 0.73504, 0.02266, -0.85173,
                  -1.97278, -3.46788, -5.55246, -8.68384, -14.65000])
MIX_V = np.array([0.11265, 0.17788, 0.26768, 0.40611, 0.62699,
                  0.98583, 1.57469, 2.54498, 4.16591, 7.33342])

PRIORS = {
    "mu": (0.0, 10.0**2),       # normal: mean, variance (log-variance scale, very vague)
    "phi": (0.9, 0.2**2),       # normal, truncated to (-1, 1): volatility is persistent
    "delta": (0.0, 1.0**2),     # normal: MOVE effect, centred on "no effect"
    "sigma2": (3.0, 0.2),       # inverse gamma: shape, scale (prior mean 0.1)
    "c": (0.0, 10.0**2),        # RV equation: intercept
    "d": (1.0, 1.0**2),         #   loading of log RV on h (1 = one-to-one)
    "s2": (3.0, 0.5),           #   inverse gamma for the RV noise variance
}


def simulate_sv(T, mu, phi, sigma, delta=0.0, x=None, rv=None, seed=0):
    """Simulate u_t (and optionally log RV_t) from the model. rv = (c, d, s) or None."""
    rng = np.random.default_rng(seed)
    x = np.zeros(T) if x is None else np.asarray(x, float)
    h = np.empty(T)
    h[0] = mu + sigma / np.sqrt(1 - phi**2) * rng.standard_normal()
    for t in range(1, T):
        h[t] = mu + phi * (h[t - 1] - mu) + delta * x[t - 1] + sigma * rng.standard_normal()
    u = np.exp(h / 2) * rng.standard_normal(T)
    out = {"u": u, "h": h}
    if rv is not None:
        c, d, s = rv
        out["log_rv"] = c + d * h + s * rng.standard_normal(T)
    return out


def _draw_h(ystar, s_ind, mu, phi, sigma2, delta, x, log_rv, c, d, s2, rng):
    """Precision sampler for h_1..h_T given everything else."""
    T = len(ystar)
    # Prior from the AR(1): H h = a + e, with H = I - phi * (lag), e ~ N(0, diag(omega))
    omega = np.full(T, sigma2)
    omega[0] = sigma2 / (1 - phi**2)
    a = np.empty(T)
    a[0] = mu
    a[1:] = mu * (1 - phi) + delta * x[:-1]
    # Prior precision K = H' diag(1/omega) H (tridiagonal) and K * prior mean = H' (a / omega)
    w = 1 / omega
    diag = w.copy()
    diag[:-1] += phi**2 * w[1:]
    off = -phi * w[1:]                     # element (t, t-1)
    rhs = a * w
    rhs[:-1] -= phi * a[1:] * w[1:]
    # Measurement 1: ystar_t - m_s = h_t + N(0, v_s)
    v = MIX_V[s_ind]
    diag = diag + 1 / v
    rhs = rhs + (ystar - MIX_M[s_ind]) / v
    # Measurement 2 (optional): log RV_t - c = d h_t + N(0, s2)
    if log_rv is not None:
        diag = diag + d**2 / s2
        rhs = rhs + d * (log_rv - c) / s2
    # Posterior precision P (tridiagonal, stored in lower banded form), mean = P^-1 rhs
    ab = np.zeros((2, T))
    ab[0] = diag
    ab[1, :-1] = off
    L = cholesky_banded(ab, lower=True)              # P = L L'
    mean = cho_solve_banded((L, True), rhs)
    # draw: h = mean + (L')^-1 z
    upper = np.zeros((2, T))                         # L' in upper banded form for solve_banded
    upper[1] = L[0]
    upper[0, 1:] = L[1, :-1]
    z = rng.standard_normal(T)
    return mean + solve_banded((0, 1), upper, z)


def _log_p_h1(h1, mu, phi, sigma2):
    """Log density of the initial state under the stationary distribution N(mu, sigma2 / (1 - phi^2))."""
    v = sigma2 / (1 - phi**2)
    return -0.5 * (np.log(2 * np.pi * v) + (h1 - mu) ** 2 / v)


def _draw_regression(y, X, b0, B0inv, a0, s0, sig2, rng):
    """Normal draw of coefficients given sig2, for y = X b + N(0, sig2)."""
    Pinv = np.linalg.inv(B0inv + X.T @ X / sig2)
    m = Pinv @ (B0inv @ b0 + X.T @ y / sig2)
    return rng.multivariate_normal(m, Pinv)


def _draw_ig(resid, a0, s0, rng):
    """Inverse gamma draw for a variance, given residuals and IG(a0, s0) prior."""
    a = a0 + len(resid) / 2
    b = s0 + resid @ resid / 2
    return 1 / rng.gamma(a, 1 / b)


def sample_sv(u, x=None, log_rv=None, n_draws=5000, burn=1000, seed=1, priors=PRIORS, verbose=True):
    """Gibbs sampler. Returns a dict of posterior draws (after burn-in).
    u: innovations (T,).  x: regressor in the volatility equation, dated like u (x_t affects h_{t+1}).
    log_rv: log realized variance, dated like u.  Leave x and log_rv as None for model A."""
    rng = np.random.default_rng(seed)
    u = np.asarray(u, float)
    T = len(u)
    use_x = x is not None
    use_rv = log_rv is not None
    x = np.zeros(T) if x is None else np.asarray(x, float)
    ystar = np.log(u**2 + 1e-4 * np.var(u))          # small offset avoids log(0)

    # starting values
    h = np.full(T, np.log(np.var(u)))
    mu, phi, delta, sigma2 = h[0], 0.9, 0.0, 0.1
    c, d, s2 = 0.0, 1.0, 0.5
    if use_rv:
        c, s2 = np.mean(log_rv - h), np.var(log_rv - h) + 0.1

    keep = n_draws - burn
    draws = {k: np.empty(keep) for k in ["mu", "phi", "sigma2"] + (["delta"] if use_x else [])
             + (["c", "d", "s2"] if use_rv else [])}
    draws["h"] = np.empty((keep, T))
    t0 = time.time()
    n_acc = [0, 0]                                   # MH acceptances for (mu, phi, delta) and sigma^2

    for it in range(n_draws):
        # 1. mixture indicators
        resid = ystar - h
        logp = np.log(MIX_P) - 0.5 * np.log(MIX_V) - 0.5 * (resid[:, None] - MIX_M) ** 2 / MIX_V
        prob = np.exp(logp - logp.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        s_ind = (prob.cumsum(1) > rng.random((T, 1))).argmax(1)

        # 2. volatility path
        h = _draw_h(ystar, s_ind, mu, phi, sigma2, delta, x, log_rv if use_rv else None,
                    c, d, s2, rng)

        # 3a. volatility equation: h_t = beta0 + phi h_{t-1} + delta x_{t-1} + sigma eta_t
        y_reg = h[1:]
        X = np.column_stack([np.ones(T - 1), h[:-1]] + ([x[:-1]] if use_x else []))
        b0 = np.array([priors["mu"][0] * (1 - priors["phi"][0]), priors["phi"][0]]
                      + ([priors["delta"][0]] if use_x else []))
        B0 = np.diag([priors["mu"][1], priors["phi"][1]] + ([priors["delta"][1]] if use_x else []))
        for _ in range(100):                          # keep phi inside (-1, 1)
            b = _draw_regression(y_reg, X, b0, np.linalg.inv(B0), *priors["sigma2"], sigma2, rng)
            if abs(b[1]) < 1:
                break
        # MH step for (mu, phi, delta): the conjugate draw is the proposal, the ratio is p(h_1 | .)
        if abs(b[1]) < 1:
            phi_p, mu_p = b[1], b[0] / (1 - b[1])
            if np.log(rng.random()) < _log_p_h1(h[0], mu_p, phi_p, sigma2) - _log_p_h1(h[0], mu, phi, sigma2):
                mu, phi, delta = mu_p, phi_p, (b[2] if use_x else 0.0)
                n_acc[0] += 1
        # MH step for sigma^2, given the current (mu, phi, delta)
        b_cur = np.r_[mu * (1 - phi), phi] if not use_x else np.r_[mu * (1 - phi), phi, delta]
        s2_p = _draw_ig(y_reg - X @ b_cur, *priors["sigma2"], rng)
        if np.log(rng.random()) < _log_p_h1(h[0], mu, phi, s2_p) - _log_p_h1(h[0], mu, phi, sigma2):
            sigma2 = s2_p
            n_acc[1] += 1

        # 3b. RV equation: log RV_t = c + d h_t + s zeta_t
        if use_rv:
            Xr = np.column_stack([np.ones(T), h])
            cd = _draw_regression(log_rv, Xr, np.array([priors["c"][0], priors["d"][0]]),
                                  np.linalg.inv(np.diag([priors["c"][1], priors["d"][1]])),
                                  *priors["s2"], s2, rng)
            c, d = cd
            s2 = _draw_ig(log_rv - Xr @ cd, *priors["s2"], rng)

        if it >= burn:
            j = it - burn
            draws["mu"][j], draws["phi"][j], draws["sigma2"][j], draws["h"][j] = mu, phi, sigma2, h
            if use_x:
                draws["delta"][j] = delta
            if use_rv:
                draws["c"][j], draws["d"][j], draws["s2"][j] = c, d, s2
        if verbose and (it + 1) % 1000 == 0:
            print(f"  draw {it + 1}/{n_draws}  ({time.time() - t0:.1f}s)", flush=True)

    draws["seconds"] = time.time() - t0
    draws["accept"] = (n_acc[0] / n_draws, n_acc[1] / n_draws)
    return draws


def inefficiency(x, max_lag=100):
    """Inefficiency factor 1 + 2 * sum of autocorrelations (how many draws are worth one
    independent draw). Below ~50 is fine for SV parameters."""
    x = x - x.mean()
    acf = np.correlate(x, x, "full")[len(x) - 1:] / (x @ x)
    s = 0.0
    for k in range(1, max_lag):
        if acf[k] < 0.05:
            break
        s += acf[k]
    return 1 + 2 * s


if __name__ == "__main__":
    assert abs(MIX_P @ MIX_M + 1.2704) < 1e-3          # mixture mean = E[log chi2(1)]
    TRUE = {"mu": -3.0, "phi": 0.95, "sigma": 0.25}     # monthly variance around exp(-3) = 0.05

    # Test 1: is the sampler correct? Simulate 20 long series (1,500 months each), estimate
    # each one, and count how often the 90% interval contains the true value. A correct
    # sampler gives about 90% (with 20 series, anything from roughly 75% to 100% is fine).
    print("=== Test 1: 20 simulated series of 1,500 months ===")
    res = {k: [] for k in TRUE}
    t0 = time.time()
    for rep in range(20):
        sim = simulate_sv(1500, TRUE["mu"], TRUE["phi"], TRUE["sigma"], seed=100 + rep)
        dr = sample_sv(sim["u"], n_draws=4000, burn=1000, seed=rep, verbose=False)
        for k, d in [("mu", dr["mu"]), ("phi", dr["phi"]), ("sigma", np.sqrt(dr["sigma2"]))]:
            lo, hi = np.percentile(d, [5, 95])
            res[k].append((d.mean(), lo <= TRUE[k] <= hi))
    print(f"({time.time() - t0:.0f} seconds)")
    print(f"{'parameter':10s} {'true':>7s} {'avg post.mean':>14s} {'90% interval covers true':>26s}")
    for k in TRUE:
        means, hits = zip(*res[k])
        print(f"{k:10s} {TRUE[k]:7.3f} {np.mean(means):14.3f} {np.mean(hits):>20.0%} of series")

    # Test 2: our real length (285 months), one series in detail. Shows how much a single
    # monthly series can tell us about volatility, before RV is added.
    print("\n=== Test 2: one simulated series of 285 months (our sample length) ===")
    sim = simulate_sv(285, TRUE["mu"], TRUE["phi"], TRUE["sigma"], seed=42)
    dr = sample_sv(sim["u"], n_draws=11000, burn=1000, seed=7, verbose=False)
    print(f"Time: {dr['seconds']:.1f} seconds for 11,000 draws")
    print(f"{'parameter':10s} {'true':>7s} {'post.mean':>10s} {'90% interval':>18s} {'ineff.':>7s}")
    for name, true, d in [("mu", TRUE["mu"], dr["mu"]), ("phi", TRUE["phi"], dr["phi"]),
                          ("sigma", TRUE["sigma"], np.sqrt(dr["sigma2"]))]:
        lo, hi = np.percentile(d, [5, 95])
        print(f"{name:10s} {true:7.3f} {d.mean():10.3f}   [{lo:6.3f}, {hi:6.3f}] {inefficiency(d):7.1f}")
    h_hat = dr["h"].mean(0)
    lo, hi = np.percentile(dr["h"], [5, 95], axis=0)
    print(f"Volatility path: corr(true h, posterior mean h) = {np.corrcoef(sim['h'], h_hat)[0, 1]:.2f}; "
          f"true h inside 90% band in {np.mean((sim['h'] >= lo) & (sim['h'] <= hi)):.0%} of months")
