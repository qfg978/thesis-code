"""
Step 3: test the RV equation and the MOVE term on simulated data (models B, C, D).

Fake data:
    v_t      = 0.9 v_{t-1} + 0.2 * noise
    x_t      = fb * (h_t - mu) + v_t                 (fake log MOVE)
    h_{t+1}  = mu + phi (h_t - mu) + delta x_t + sigma eta_{t+1}
    log RV_t = c + d h_t + s zeta_t

fb = 0: MOVE is unrelated to current volatility, exactly as the model assumes.
fb > 0: MOVE also tracks current volatility, as the real MOVE does. The model does not
        know this, so it is a test of what delta picks up when that assumption fails.
"""
import time

import numpy as np

from sv import sample_sv, inefficiency


def simulate(T, mu=-3.0, phi=0.9, sigma=0.25, delta=0.3, fb=0.0, c=0.0, d=1.0, s=0.4, seed=0):
    rng = np.random.default_rng(seed)
    T_all = T + 100                                     # first 100 months dropped (start-up)
    h, x, v = np.empty(T_all), np.empty(T_all), 0.0
    h[0] = mu
    for t in range(T_all):
        if t > 0:
            h[t] = mu + phi * (h[t - 1] - mu) + delta * x[t - 1] + sigma * rng.standard_normal()
        v = 0.9 * v + 0.2 * rng.standard_normal()
        x[t] = fb * (h[t] - mu) + v
    u = np.exp(h / 2) * rng.standard_normal(T_all)
    log_rv = c + d * h + s * rng.standard_normal(T_all)
    return {"u": u[100:], "h": h[100:], "x": x[100:], "log_rv": log_rv[100:]}


def interval(d):
    return f"{d.mean():6.3f} [{np.percentile(d, 5):6.3f}, {np.percentile(d, 95):6.3f}]"


if __name__ == "__main__":
    # Test 3: is model D estimated correctly when the data follow the model (fb = 0)?
    TRUE = {"mu": -3.0, "phi": 0.9, "sigma": 0.25, "delta": 0.3, "c": 0.0, "d": 1.0, "s": 0.4}
    print("=== Test 3: model D, data follow the model, 20 series of 1,500 months ===")
    hits, means = {}, {}
    t0 = time.time()
    for rep in range(20):
        sim = simulate(1500, seed=200 + rep)
        dr = sample_sv(sim["u"], x=sim["x"], log_rv=sim["log_rv"], n_draws=4000, burn=1000,
                       seed=rep, verbose=False)
        est = {"mu": dr["mu"], "phi": dr["phi"], "sigma": np.sqrt(dr["sigma2"]), "delta": dr["delta"],
               "c": dr["c"], "d": dr["d"], "s": np.sqrt(dr["s2"])}
        for k, draws in est.items():
            lo, hi = np.percentile(draws, [5, 95])
            hits.setdefault(k, []).append(lo <= TRUE[k] <= hi)
            means.setdefault(k, []).append(draws.mean())
    print(f"({time.time() - t0:.0f} seconds)")
    print(f"{'parameter':10s} {'true':>7s} {'avg post.mean':>14s} {'90% interval covers true':>26s}")
    for k in hits:
        print(f"{k:10s} {TRUE[k]:7.3f} {np.mean(means[k]):14.3f} {np.mean(hits[k]):>20.0%} of series")

    # Test 4: what does delta pick up if MOVE only tracks CURRENT volatility (true delta = 0)?
    print("\n=== Test 4: true delta = 0, but MOVE tracks current volatility (fb = 0.8) ===")
    for label, use_rv in [("C (MOVE, no RV)", False), ("D (MOVE + RV)", True)]:
        est, above = [], []
        for rep in range(12):
            sim = simulate(1500, phi=0.94, delta=0.0, fb=0.8, seed=400 + rep)
            dr = sample_sv(sim["u"], x=sim["x"], log_rv=sim["log_rv"] if use_rv else None,
                           n_draws=3000, burn=1000, seed=rep, verbose=False)
            est.append(dr["delta"].mean())
            above.append(np.percentile(dr["delta"], 5) > 0)
        print(f"{label:16s} average estimated delta {np.mean(est):.3f}; "
              f"90% interval entirely above zero in {np.mean(above):.0%} of series")

    # Test 5: one series of our real length, all four models (data follow the model).
    print("\n=== Test 5: one series of 285 months, models A-D (true phi 0.9, delta 0.3) ===")
    sim = simulate(285, seed=7)
    specs = {"A": {}, "B": {"log_rv": sim["log_rv"]}, "C": {"x": sim["x"]},
             "D": {"x": sim["x"], "log_rv": sim["log_rv"]}}
    print(f"{'model':6s} {'corr(true h, est. h)':>21s} {'phi':>24s} {'delta':>24s} {'sec':>5s}")
    for name, kw in specs.items():
        dr = sample_sv(sim["u"], n_draws=11000, burn=1000, seed=7, verbose=False, **kw)
        corr = np.corrcoef(sim["h"], dr["h"].mean(0))[0, 1]
        de = interval(dr["delta"]) if "delta" in dr else "-"
        print(f"{name:6s} {corr:21.2f} {interval(dr['phi']):>24s} {de:>24s} {dr['seconds']:5.1f}")
