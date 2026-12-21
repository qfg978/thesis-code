"""
Quasi-maximum likelihood (QML) estimation of the factor SV models with the Kalman filter (Section 3.1), following
Harvey, Ruiz & Shephard (1994) and Ruiz (1994). Notation as in Chapters 2 and 3 of the thesis:

    x_t          = sigma_t z_t,                                         z_t i.i.d. N(0, 1)
    log sigma_t  = (1 - phi) alpha + phi log sigma_{t-1} + delta m_{t-1} + kappa_t,
                   kappa_t i.i.d. N(0, sigma_kappa^2),   sigma_kappa^2 = beta^2 (1 - phi^2)
    log RV_t     = c + d log sigma_t + w_t,                             w_t i.i.d. N(0, s^2)   (models B and D)

The state is X_t = log sigma_t. The measurements, q_t = mu_q + a X_t + zeta_t with Var(zeta_t) = H (eq:meas):
    log|x_t| = mu_z + X_t + xi_t,    mu_z = E log|z_t| = -0.63518,  Var(xi_t) = pi^2 / 8
    log RV_t = c + d X_t + w_t       (second measurement in B and D)
so q_t = log|x_t|, mu_q = mu_z, a = 1, H = pi^2/8 in A and C, and q_t = (log|x_t|, log RV_t)', mu_q = (mu_z, c)',
a = (1, d)', H = diag(pi^2/8, s^2) in B and D. In the implementation the first measurement is
1/2 log(x_t^2 + c_T), with c_T = 1e-4 times the sample variance of x_t in the window (Section 3.3).
xi_t is not normal, and maximising the Gaussian likelihood from the filter gives QML estimates.

Parameters: alpha (mean of log sigma_t), beta (its unconditional sd when delta = 0), phi (persistence), delta
(loading on demeaned log MOVE; further predictors in the level-effect check are delta2, ...), c, d, s (RV equation).
The environment variable QML_OFFSET changes the factor 1e-4 in c_T; it is used only for the check in
tools/offset_check.py (QML_OFFSET=1e-6).
"""
import numpy as np
from scipy.optimize import minimize

MU_Z, VAR_XI = -0.63518, np.pi**2 / 8         # mu_z = E log|z_t| and Var(xi_t)


def delta_names(nm):
    """Names of the coefficients on the predictors: delta (MOVE), then delta2, delta3, ..."""
    return ["delta"] + [f"delta{j + 1}" for j in range(1, nm)]


def unpack(theta, nm, use_rv):
    """Unconstrained parameter vector -> model parameters (phi in (-1,1); beta, s > 0).
    nm: number of predictors in the volatility equation (0 for none)."""
    p = {"alpha": theta[0], "phi": np.tanh(theta[1]), "beta": np.exp(theta[2]), "b": np.zeros(max(nm, 1))}
    k = 3
    if nm:
        p["b"] = np.asarray(theta[k:k + nm])
        p.update(zip(delta_names(nm), p["b"]))
        k += nm
    if use_rv:
        p["c"], p["d"], p["s"] = theta[k], theta[k + 1], np.exp(theta[k + 2])
    p["sigma_kappa"] = p["beta"] * np.sqrt(1 - p["phi"] ** 2)
    return p


def kalman(p, lx, m, log_rv):
    """Kalman filter for the scalar state X_t = log sigma_t (eq:kf-err to eq:kf-pred).
    lx: log|x_t| (with the offset); m: predictors (T x nm), m_t enters log sigma_{t+1}; log_rv: log RV_t or None.
    Returns: log likelihood contribution of each month, X_{t|t} and Omega_{t|t} for every t,
    and the prediction X_{T+1|T}, Omega_{T+1|T}."""
    T = len(lx)
    alpha, phi, s2_kappa = p["alpha"], p["phi"], p["sigma_kappa"] ** 2
    X_pred, Omega_pred = alpha, p["beta"] ** 2           # start from the stationary distribution
    ll, X_filt, Omega_filt = np.empty(T), np.empty(T), np.empty(T)
    if log_rv is None:
        a, mu_q, H = np.array([1.0]), np.array([MU_Z]), np.array([VAR_XI])
    else:
        a, mu_q, H = np.array([1.0, p["d"]]), np.array([MU_Z, p["c"]]), np.array([VAR_XI, p["s"] ** 2])
    for t in range(T):
        q = np.array([lx[t]]) if log_rv is None else np.array([lx[t], log_rv[t]])
        v = q - mu_q - a * X_pred                        # prediction errors v_t
        V = np.outer(a, a) * Omega_pred + np.diag(H)     # their covariance V_t
        V_inv = np.linalg.inv(V)
        ll[t] = -0.5 * (len(q) * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + v @ V_inv @ v)
        K = Omega_pred * a @ V_inv                       # Kalman gain K_t
        X_filt[t] = X_pred + K @ v                       # update with this month's measurements
        Omega_filt[t] = Omega_pred * (1 - K @ a)
        X_pred = (1 - phi) * alpha + phi * X_filt[t] + m[t] @ p["b"]   # predict next month; p["b"] = (delta, ...)
        Omega_pred = phi**2 * Omega_filt[t] + s2_kappa
    return ll, X_filt, Omega_filt, X_pred, Omega_pred


def sandwich_se(ll_t, theta, names, to_natural):
    """Sandwich standard errors, by numerical derivatives, mapped to the natural scale."""
    k = len(theta)
    step = lambda i, e: np.eye(k)[i] * e
    # scores: derivative of each month's log likelihood (T x k)
    G = np.column_stack([(ll_t(theta + step(i, 1e-4)) - ll_t(theta - step(i, 1e-4))) / 2e-4
                         for i in range(k)])
    # Hessian of the total log likelihood
    f = lambda th: ll_t(th).sum()
    e = 1e-3
    Hess = np.empty((k, k))
    for i in range(k):
        for j in range(k):
            Hess[i, j] = (f(theta + step(i, e) + step(j, e)) - f(theta + step(i, e) - step(j, e))
                          - f(theta - step(i, e) + step(j, e)) + f(theta - step(i, e) - step(j, e))) / (4 * e**2)
    Hinv = np.linalg.inv(Hess)
    V = Hinv @ (G.T @ G) @ Hinv
    # delta method: covariance of the natural parameters (phi = tanh(.), beta = exp(.), ...)
    J = np.column_stack([(to_natural(theta + step(i, 1e-5)) - to_natural(theta - step(i, 1e-5))) / 2e-5
                         for i in range(k)])
    return dict(zip(names, np.sqrt(np.diag(J @ V @ J.T))))


def fit_qml(x, m=None, log_rv=None, std_errors=True):
    """QML estimates. Returns parameters, sandwich standard errors (not used for inference in the thesis), the
    filtered path X_{t|t} of log sigma_t ("lsig", variance "O") and the prediction X_{T+1|T} ("lsig_next", variance
    "O_next").
    x: innovations x_t. m: predictor(s) in the volatility equation (m_t affects log sigma_{t+1}).
    log_rv: log realized variance (second measurement of log sigma_t). Leave m and log_rv as None for model A."""
    x = np.asarray(x, float)
    use_rv = log_rv is not None
    if m is None:
        nm, m = 0, np.zeros((len(x), 1))
    else:
        m = np.asarray(m, float)
        m = m[:, None] if m.ndim == 1 else m
        nm = m.shape[1]
    c_T = float(__import__("os").environ.get("QML_OFFSET", "1e-4")) * np.var(x)    # offset c_T (Section 3.3)
    lx = 0.5 * np.log(x**2 + c_T)                        # first measurement, log|x_t| with the offset
    lv = np.log(np.var(x))
    # start: phi = 0.9, sigma_kappa = 0.15 (beta = 0.15 / sqrt(1 - 0.9^2)), d = 2, s = 0.5
    theta0 = np.array([lv / 2, np.arctanh(0.9), np.log(0.15 / np.sqrt(1 - 0.81))] + [0.0] * nm
                      + ([np.mean(log_rv) - lv, 2.0, np.log(0.5)] if use_rv else []))

    def ll_t(th):
        return kalman(unpack(th, nm, use_rv), lx, m, log_rv)[0]

    def negll(th):
        try:
            with np.errstate(all="ignore"):
                val = -ll_t(th).sum()
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            return 1e10                                  # failed evaluation: treat as a bad point
        return val if np.isfinite(val) else 1e10

    res = minimize(negll, theta0, method="BFGS")
    p = unpack(res.x, nm, use_rv)
    names = ["alpha", "beta", "phi"] + (delta_names(nm) if nm else []) + (["c", "d", "s"] if use_rv else [])
    se = {}
    if std_errors:
        to_natural = lambda th: np.array([unpack(th, nm, use_rv)[n] for n in names])
        se = sandwich_se(ll_t, res.x, names, to_natural)
    ll, X_filt, O_filt, X_next, O_next = kalman(p, lx, m, log_rv)
    return {"par": {n: p[n] for n in names}, "sigma_kappa": p["sigma_kappa"], "se": se, "loglik": ll.sum(),
            "lsig": X_filt, "O": O_filt, "lsig_next": X_next, "O_next": O_next,
            # status 2 = "precision loss": BFGS stops at the optimum but cannot shrink the
            # numerical gradient further. Checked against multi-start Nelder-Mead: same optimum.
            "converged": bool(res.success or res.status == 2)}
