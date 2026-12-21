#!/usr/bin/env bash
# Tables, figures and the numbers quoted in the text, from the saved forecasts (run after run_pipeline.sh).
# Run from the code folder:   bash run_exhibits.sh
# Writes thesis/tables/*.tex, thesis/figures/*.pdf, results/exhibits/numbers_*.txt and results/checks/*.
# Takes a few minutes; the Monte Carlo check (tools/seed_check.py) re-forecasts 8 origins with 5 seeds per version.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${PY:-python}
mkdir -p logs

# Monte Carlo error of the scores (Appendix, tab:mc), in the background
$PY tools/seed_check.py > logs/seed_check_gaussian.log 2>&1 &
$PY tools/seed_check.py --shadow > logs/seed_check_shadow.log 2>&1 &

# Chapter 5 and Chapter 2 exhibits
$PY data_describe.py > logs/data_describe.log 2>&1                 # tab_desc, tab_maturity, fig_data
$PY model_figures.py > logs/model_figures.log 2>&1                 # fig_loadings, fig_transformation

# Chapter 6 and appendix exhibits
$PY exhibits.py tables > logs/exhibits_tables.log 2>&1             # res_*, tab_res_rmse, tab_res_bound3, app_2x2_crps,
                                                                   # app_calib_*, app_robust_crps, app_alt_levels, app_srw
$PY exhibits.py figures > logs/exhibits_figures.log 2>&1           # fig_res_*
$PY density_figure.py > logs/density_figure.log 2>&1              # fig_res_density (refits D at two origins)
$PY exhibits.py diagnostics > logs/exhibits_diagnostics.log 2>&1   # VAR stability, profiles, fig_app_profiles
$PY exhibits.py appendix > logs/exhibits_appendix.log 2>&1         # app_gamma_*, app_episodes, app_joint, app_boundary,
                                                                   # app_params, app_bandwidth, tab_app_resid, app_profile
$PY tools/fe_contribution.py > logs/fe_contribution.log 2>&1       # app_fe_contrib
$PY tools/multistart_full_eval.py > logs/multistart_full_eval.log 2>&1
$PY tools/checks_tables.py > logs/checks_tables.log 2>&1           # app_sim, app_multistart, app_multistart_full

# numbers quoted in the text
$PY tools/gw_tests.py > logs/gw_tests.log 2>&1                     # Giacomini-White tests (Section 6.6)
$PY tools/offset_check.py > logs/offset_check.log 2>&1             # offset c_T (Section 3.3)
$PY tools/projection_check.py > logs/projection_check.log 2>&1     # Lambda'e = 0 (footnote, Section 2.2)
$PY tools/bfgs_status.py > logs/bfgs_status.log 2>&1               # BFGS termination (Section 3.1), about 2 minutes
wait
echo "seed check (tab:mc):"; tail -n 6 logs/seed_check_gaussian.log logs/seed_check_shadow.log
$PY tools/text_numbers.py > logs/text_numbers.log 2>&1             # every other number in the text, by section

# independent recomputation of the numbers in the results tables (needs statsmodels)
$PY tools/verify_tables.py > logs/verify_tables.log 2>&1 && tail -n 1 logs/verify_tables.log || echo "verify_tables.py did not finish: see logs/verify_tables.log"
echo "done: tables in thesis/tables, figures in thesis/figures"
