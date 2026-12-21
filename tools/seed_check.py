"""Monte Carlo error of the scores: repeat the forecasts at 8 origins (4 with targets at the bound,
4 away) with 5 seeds. The seed changes the volatility draws and the CRPS draws (the truncated-CRPS
generator gets an offset too). Reports the across-seed sd of the monthly D-B differences in the
primary log score and in the six-maturity average CRPS, and of single monthly CRPS values.
Usage: python tools/seed_check.py [--shadow]"""
import sys, types
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import forecast as fc
import shadow

SHADOW = "--shadow" in sys.argv
shadow.set_gamma(1.0)
OFFSET = {"k": 0}
real_np = np
class _Rand:                                   # np.random with an offset on explicitly seeded generators
    def __getattr__(self, a):
        return getattr(real_np.random, a)
    def default_rng(self, seed=None):
        return real_np.random.default_rng(None if seed is None else seed + OFFSET["k"])
class _NP(types.ModuleType):
    def __getattr__(self, a):
        return getattr(real_np, a)
shim = _NP("numpy_shim"); shim.random = _Rand()
fc.np = shim

df = pd.read_csv(fc.DATA / ("monthly_shadow.csv" if SHADOW else "monthly.csv"), index_col="month", parse_dates=True)
H = ["y1", "y2", "y3", "y5", "y7", "y10"]
ORIGINS = ["2010-12-31", "2012-12-31", "2014-06-30", "2021-03-31",      # targets at the bound
           "2017-06-30", "2019-06-30", "2023-06-30", "2025-06-30"]      # targets away
SEEDS = [0, 7000, 8000, 9000, 10000]           # offset 0 = the seed used in the main run
out = []
for o in ORIGINS:
    t = df.index.get_loc(pd.Timestamp(o))
    for s in SEEDS:
        OFFSET["k"] = s
        rows = fc.forecast_origin(df, t, "var", "qml", real_np.random.default_rng(1000 + t + s), shadow=SHADOW)
        r = {m["model"]: m for m in rows}
        out.append({"origin": o, "seed": s,
                    "ls_DB": np.mean([r["D"][f"logsT_{c}"] for c in H]) - np.mean([r["B"][f"logsT_{c}"] for c in H]),
                    "crps_DB": np.mean([r["D"][f"crpsT_{c}"] for c in H]) - np.mean([r["B"][f"crpsT_{c}"] for c in H]),
                    "crps_D": np.mean([r["D"][f"crpsT_{c}"] for c in H]),
                    "crps_D_y1": r["D"]["crpsT_y1"]})
        print(o, s, {k: round(v, 5) for k, v in out[-1].items() if k not in ("origin", "seed")}, flush=True)
res = pd.DataFrame(out)
name = "shadow" if SHADOW else "gaussian"
out_dir = Path(__file__).resolve().parent.parent / "results" / "checks"
out_dir.mkdir(parents=True, exist_ok=True)
res.to_csv(out_dir / f"seed_check_{name}.csv", index=False)
sd = res.groupby("origin")[["ls_DB", "crps_DB", "crps_D", "crps_D_y1"]].std()
lev = res.groupby("origin")[["crps_D", "crps_D_y1"]].mean()
print(f"\n{name}: across-seed sd per origin (rms over the 8 origins)")
for c in ["ls_DB", "crps_DB", "crps_D", "crps_D_y1"]:
    print(f"  {c:10s} {np.sqrt((sd[c] ** 2).mean()):.5f}")
print(f"  relative to the level: six-maturity CRPS of D {np.sqrt(((sd['crps_D'] / lev['crps_D']) ** 2).mean()):.3%}, "
      f"1y CRPS of D {np.sqrt(((sd['crps_D_y1'] / lev['crps_D_y1']) ** 2).mean()):.3%}")
