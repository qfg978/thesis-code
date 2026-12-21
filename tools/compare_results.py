"""
Compare a rerun of the pipeline (results/) with the results behind the thesis (results_thesis/).

For every CSV that exists in both folders, rows are matched (forecast files by origin and model) and the
largest absolute difference over the numeric columns is reported, with the largest change in a model's
mean headline log score for the forecast files. Data files are compared with data_thesis/.
Usage: python tools/compare_results.py
"""
from pathlib import Path

import numpy as np
import warnings

import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

ROOT = Path(__file__).resolve().parent.parent
NEW, OLD = ROOT / "results", ROOT / "results_thesis"
H = ["y1", "y2", "y3", "y5", "y7", "y10"]


def numeric_diff(a, b):
    cols = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c])
            and pd.api.types.is_numeric_dtype(b[c])]
    if not cols:
        return np.nan, ""
    d = (a[cols] - b[cols]).abs().max()
    return float(d.max()), d.idxmax()


def compare_forecasts(fn, fo):
    a, b = pd.read_csv(fo), pd.read_csv(fn)
    key = ["origin", "model"]
    m = a.merge(b, on=key, suffixes=("_o", "_n"))
    cols = [c for c in a.columns if c in b.columns and c not in key + ["target"]
            and pd.api.types.is_numeric_dtype(a[c])]
    d = {c: np.nanmax(np.abs(m[c + "_o"] - m[c + "_n"])) for c in cols}
    worst = max(d, key=d.get)
    hd = m[[f"logsT_{c}_n" for c in H]].mean(axis=1) - m[[f"logsT_{c}_o" for c in H]].mean(axis=1)
    per_model = hd.groupby(m["model"]).mean().abs().max()
    status = "same rows" if len(m) == len(a) == len(b) else f"rows thesis {len(a)}, rerun {len(b)}, matched {len(m)}"
    print(f"  {fn.relative_to(NEW)!s:48s} {status:12s} max|diff| {d[worst]:.1e} ({worst}); "
          f"largest change in a model's mean headline score {per_model:.1e}")


def main():
    print("DATA (data/ against data_thesis/)")
    for fn in sorted((ROOT / "data").glob("monthly*.csv")):
        fo = ROOT / "data_thesis" / fn.name
        if fo.exists():
            dmax, col = numeric_diff(pd.read_csv(fo), pd.read_csv(fn))
            print(f"  {fn.name:48s} max|diff| {dmax:.1e} {col}")
    print("\nFORECASTS AND CHECKS (results/ against results_thesis/)")
    for fn in sorted(NEW.rglob("*.csv")):
        fo = OLD / fn.relative_to(NEW)
        if not fo.exists():
            print(f"  {fn.relative_to(NEW)!s:48s} no file in results_thesis")
            continue
        try:
            if fn.name.startswith("forecasts_"):
                compare_forecasts(fn, fo)
            else:
                a, b = pd.read_csv(fo), pd.read_csv(fn)
                dmax, col = numeric_diff(a.iloc[: len(b)], b.iloc[: len(a)])
                print(f"  {fn.relative_to(NEW)!s:48s} rows {len(a)}/{len(b)} max|diff| {dmax:.1e} {col}")
        except Exception as e:                       # report and continue with the other files
            print(f"  {fn.relative_to(NEW)!s:48s} could not compare: {e}")
    print("\nDifferences below about 1e-6 are rounding. Larger ones: check before changing any number in the text.")


if __name__ == "__main__":
    main()
