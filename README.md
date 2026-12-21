# The Lower Bound and Option-Implied Volatility in Density Forecasts of U.S. Treasury Yields

Code for my MSc thesis in Economics at the University of Copenhagen, submitted on 21 December 2026 (supervisor: Heino Bohn Nielsen). The tag `thesis-submission` marks the version behind the submitted thesis.

The thesis compares one-month density forecasts of U.S. Treasury yields from a dynamic Nelson–Siegel model with factor stochastic volatility, in a Gaussian version truncated at zero and in a shadow-yield version, and with volatility informed by realized variance, the MOVE index, both or neither.

## Files

| File | Purpose |
|---|---|
| `data.py` | Monthly dataset (Chapter 5): month-end yields, Nelson–Siegel factors, monthly realized variances, month-end MOVE |
| `shadow.py` | Shadow yields and shadow factors for each value of γ (Section 2.5) |
| `qml_sv.py` | QML estimation of the factor SV models with the Kalman filter (Section 3.1) |
| `forecast.py` | Recursive one-month density forecasts for M0, A–D and the random walk, in both versions, including every robustness run (Chapters 2 and 4) |
| `evaluate.py`, `exhibits.py` | Scores, tests, tables and figures for Chapter 6 and the appendix |
| `data_describe.py`, `model_figures.py`, `density_figure.py` | Exhibits for Chapters 2, 5 and 6 |
| `sv.py`, `test_sv.py`, `test_qml.py` | Helper functions and checks used by the scripts above |
| `tools/` | Numerical checks (multiple starts, simulations, offset, simulation error), Giacomini–White tests, the numbers quoted in the text, an independent recomputation of the tables (`verify_tables.py`) and the keystroke count (`count_pages.py`) |
| `run_pipeline.sh` | Builds the data, runs every forecast run and check, then the exhibits |
| `run_exhibits.sh` | Tables, figures and quoted numbers from saved forecasts |

## Data (not included)

Place two files in `data/`:

- `feds200628.csv`: the daily zero-coupon yields of Gürkaynak, Sack and Wright (2007), from the Federal Reserve Board's [Nominal Yield Curve](https://www.federalreserve.gov/data/nominal-yield-curve.htm) page (CSV).
- `Data_Move.csv`: daily closes of the ICE BofA MOVE Index, with columns `date` and `move`. The series is proprietary and is not distributed here. The thesis uses closes obtained from Investing.com, cross-checked against Yahoo Finance.

## Running

Python 3 with `numpy`, `pandas`, `scipy`, `matplotlib` and `statsmodels`. From the repository folder:

```bash
bash run_pipeline.sh     # data, all forecast runs and checks, then the exhibits (several hours)
bash run_exhibits.sh     # tables, figures and quoted numbers from saved forecasts only
```

Forecasts are written to `results/`, logs to `logs/`, and tables and figures to `thesis/tables` and `thesis/figures`. Random numbers are seeded per forecast origin.

## Note

Parts of the code were developed with the help of generative AI tools, as stated in the declaration on generative AI in the thesis.
