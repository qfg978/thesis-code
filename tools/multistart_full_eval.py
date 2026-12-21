#!/usr/bin/env python3
"""
Evaluate the full-sample optimisation check (tools/multistart_full.py): replace A and C in the saved forecasts by the
best-of-starts versions and compare the headline log-score statistics (95/105 dating, NW 3 lags) before and after.
Writes results/v2/forecasts_qml_msbest.csv and forecasts_qml_shadow_msbest.csv (saved file with A and C replaced) and
results/checks/multistart_full_eval.txt
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import exhibits as ex      # noqa: E402

LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


def main():
    for version, base in [("gaussian", "forecasts_qml"), ("shadow", "forecasts_qml_shadow")]:
        old = pd.read_csv(ROOT / "results" / "v2" / f"{base}.csv")
        new = pd.read_csv(ROOT / "results" / "checks" / f"multistart_full_{version}.csv")
        ch = [c for c in new.columns if c.startswith("choice_")]
        say(f"== {version}: windows where another candidate replaced the fixed start")
        for m in ("A", "C"):
            g = new[new.model == m]
            say(f"   {m}: " + ", ".join(f"{c[-1]} {int((g[c] != 'fixed').sum())}" for c in ch)
                + "   (by candidate: " + str(pd.Series(g[ch].values.ravel()).value_counts().to_dict()) + ")")
        keep = old[~old.model.isin(["A", "C"])]
        comb = pd.concat([keep, new[old.columns.intersection(new.columns)]], ignore_index=True)
        comb = comb.sort_values(["origin", "model"])
        comb.to_csv(ROOT / "results" / "v2" / f"{base}_msbest.csv", index=False)
    runs = {k: ex.load(v) for k, v in [("G", "forecasts_qml"), ("S", "forecasts_qml_shadow"),
                                         ("G*", "forecasts_qml_msbest"), ("S*", "forecasts_qml_shadow_msbest")]}
    keys = ("full", "bound", "away", "contrast")
    say("\nHeadline log score: before -> after (best of starts for A and C)")
    for v in ("G", "S"):
        for m in ("A", "C"):
            a, b = ex.level_stats(runs[v][m]["ls"]), ex.level_stats(runs[v + "*"][m]["ls"])
            say(f"  {v} {m} level: " + "  ".join(f"{k} {a[k]:.4f}->{b[k]:.4f}" for k in ("full", "bound", "away")))
        for x, y in [("C", "A"), ("D", "C"), ("B", "A"), ("D", "B")]:
            a = ex.diff_stats(runs[v][x]["ls"] - runs[v][y]["ls"])
            b = ex.diff_stats(runs[v + "*"][x]["ls"] - runs[v + "*"][y]["ls"])
            say(f"  {v} {x}-{y}: " + "  ".join(f"{k} {ex.fm(a[k])} -> {ex.fm(b[k])}" for k in keys))
    for m in ("A", "C"):
        a = ex.diff_stats(runs["S"][m]["ls"] - runs["G"][m]["ls"])
        b = ex.diff_stats(runs["S*"][m]["ls"] - runs["G*"][m]["ls"])
        say(f"  shadow-Gaussian {m}: " + "  ".join(f"{k} {ex.fm(a[k])} -> {ex.fm(b[k])}" for k in keys))
    say("\nCRPS (bp), C-A: ")
    for v in ("G", "S"):
        a = ex.diff_stats(runs[v]["C"]["crps"] - runs[v]["A"]["crps"])
        b = ex.diff_stats(runs[v + "*"]["C"]["crps"] - runs[v + "*"]["A"]["crps"])
        say(f"  {v}: " + "  ".join(f"{k} {ex.fm(a[k])} -> {ex.fm(b[k])}" for k in keys))
    (ROOT / "results" / "checks" / "multistart_full_eval.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
