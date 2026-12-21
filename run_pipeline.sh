#!/usr/bin/env bash
# Recompute the data, every forecast run and the numerical checks from the raw files, then the tables and figures.
# Run from the code folder:   bash run_pipeline.sh      (on a Mac: caffeinate -i bash run_pipeline.sh)
# Needs data/feds200628.csv (GSW yields, Federal Reserve) and data/Data_Move.csv (MOVE closes; not distributed).
# Optional: P=6 bash run_pipeline.sh   (number of jobs at a time; default: performance cores)
#
# The existing results are kept as results_thesis/ (and the monthly data files as data_thesis/),
# so the rerun can be compared with the files behind the thesis (tools/compare_results.py, last step).
# forecast.py skips origins that are already in its output file, so a stopped run resumes where it left off:
# start the script again and it continues.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${PY:-python}
P=${P:-$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || getconf _NPROCESSORS_ONLN)}
mkdir -p logs

# keep the results behind the thesis (only the first time the script runs)
if [ -d results ] && [ ! -d results_thesis ] && [ ! -f logs/.rerun_started ]; then
    mv results results_thesis
    mkdir -p data_thesis && cp data/monthly*.csv data_thesis/
fi
touch logs/.rerun_started
echo "$(date '+%H:%M')  start, $P jobs at a time"

# 1. data: monthly series from the daily GSW yields and MOVE; shadow series for each gamma
$PY data.py > logs/data.log 2>&1
for g in 1 0.5 2 3; do $PY shadow.py --gamma $g > logs/shadow_g$g.log 2>&1; done
echo "$(date '+%H:%M')  data done"

# 2. forecast runs and the simulation check (independent of each other)
cat > logs/jobs1.txt <<EOF
$PY forecast.py > logs/fc_gauss.log 2>&1
$PY forecast.py --shadow > logs/fc_shadow.log 2>&1
$PY forecast.py --mean rw > logs/fc_rwmean.log 2>&1
$PY forecast.py --mean rw --shadow > logs/fc_rwmean_shadow.log 2>&1
$PY forecast.py --shadow --gamma 0.5 > logs/fc_shadow_g0.5.log 2>&1
$PY forecast.py --shadow --gamma 2 > logs/fc_shadow_g2.log 2>&1
$PY forecast.py --shadow --gamma 3 > logs/fc_shadow_g3.log 2>&1
$PY forecast.py --level > logs/fc_level.log 2>&1
$PY forecast.py --shadow --level > logs/fc_level_shadow.log 2>&1
$PY forecast.py --corr-window 60 > logs/fc_corr60.log 2>&1
$PY forecast.py --shadow --corr-window 60 > logs/fc_shadow_corr60.log 2>&1
$PY forecast.py --no-crosscov > logs/fc_nocc.log 2>&1
$PY forecast.py --shadow --no-crosscov > logs/fc_nocc_shadow.log 2>&1
QML_OFFSET=1e-6 $PY forecast.py --outdir off6 > logs/fc_off6.log 2>&1
QML_OFFSET=1e-6 $PY forecast.py --shadow --outdir off6 > logs/fc_off6_shadow.log 2>&1
PROJECT_FE=1 $PY forecast.py --outdir proj > logs/fc_proj.log 2>&1
PROJECT_FE=1 $PY forecast.py --shadow --outdir proj > logs/fc_proj_shadow.log 2>&1
$PY forecast.py --window 86 > logs/fc_roll86.log 2>&1
$PY forecast.py --shadow --window 86 > logs/fc_roll86_shadow.log 2>&1
$PY tools/shadow_rw.py > logs/shadow_rw.log 2>&1
$PY tools/qml_recovery.py > logs/qml_recovery.log 2>&1
EOF
xargs -P "$P" -I{} sh -c '{}' < logs/jobs1.txt
echo "$(date '+%H:%M')  forecast runs done"

# 3. checks that start from the saved main runs
cat > logs/jobs2.txt <<EOF
$PY tools/multistart_full.py --version gaussian > logs/multistart_full_gauss.log 2>&1
$PY tools/multistart_full.py --version shadow > logs/multistart_full_shadow.log 2>&1
$PY tools/multistart_check.py --procs 1 > logs/multistart_check.log 2>&1
EOF
xargs -P "$P" -I{} sh -c '{}' < logs/jobs2.txt
echo "$(date '+%H:%M')  checks done"

# 4. compare with the files behind the thesis (if they were kept)
if [ -d results_thesis ]; then $PY tools/compare_results.py | tee logs/compare_results.txt; fi
echo "$(date '+%H:%M')  forecasts and checks finished"

# 5. tables, figures and the numbers quoted in the text
bash run_exhibits.sh
echo "$(date '+%H:%M')  finished"
