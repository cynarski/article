# Chapter 5: controlled 10% / 60-day comparison (protocol C)

This addition is a new, prospective historical re-analysis, not an export of
the original A/B results. It fixes the confusion between seven **families**
and seven feature configurations of fewer families. The seven are LPPLS-CI,
BSADF-gap, logistic regression, decision tree, XGBoost, LightGBM and CatBoost.
All five ML models use the same Price+LPPLS features and fixed, explicitly
listed settings. This is a fixed-configuration benchmark, not an equal
hyperparameter-search-budget study. The existing tuned 08b results and
fixed 18 results are preserved separately.

## Run

Install from repository root:

```bash
pip install -e ".[research,test]"
```

Supply the authentic frozen `btc_usd_2015_2024.csv` (3653 daily closes) and `lppls_rolling_results_z_etykietami_baniek.csv` (all 107240 windows, including rejected fits). `lppls_rolling_results.csv` is also accepted as a filename by notebook 21. The notebook regenerates the corrected sampled-BSADF reference from the same prices using the corrected notebook 13 algorithm (199 replications; 693 positive daily states, 3534 labeled days). The supplied old BSADF CSV contained 686 positive daily states, so do not reuse it for protocol C. The large raw inputs are not added to the repository.

Run `21_Unified_Chapter5_Seven_Methods.ipynb`. To run the script directly after regenerating the reference:

```bash
python scripts/run_chapter5_unified.py \
  --prices btc_usd_2015_2024.csv \
  --fits lppls_rolling_results_z_etykietami_baniek.csv \
  --reference 13_wyniki_bubble/13_bubble_reference_daily_corrected.csv \
  --out 21_wyniki_chapter5
```

The expected OOS calendar is 2021-01-01 to 2024-11-01 (1401 days, 764 positives).
The outcome is at least 10% below the decision day's close at any point in
the following 60 calendar days. There is no 15% or 30-day forecast target.
Inputs are checked against the archive's published counts and SHA-256
fingerprints are saved in the run metadata. A count match is necessary but
does not by itself prove identity with the original archive.

## Evaluation and manuscript integration

- 5.3: `summary.csv`, `yearly_metrics.csv`, `always_positive.csv` and
  `chapter5_seven_methods.png`, `chapter5_yearly_ap.png`. Report AP, ROC-AUC,
  precision, recall, F1, specificity, confusion counts and realized alarm share.
- 5.7: for each fold select the threshold on the validation year only,
  maximizing balanced accuracy under a 10%, 20% or 30% alarm-share cap.
  Training and calibration labels must end before the next partition starts.
  An always-off threshold is permitted, and tied scores are not split.
  Use `validation_scores.csv`, `OOS_predictions.csv` and
  `chapter5_alarm_budgets.png`. A validation cap is not a test cap.
- 5.8: `event_metrics.csv`, `chapter5_event_comparison.png`. Reuse the
  existing drawdown-event definition: first 10% crossing below a prior
  180-day maximum, separated by 60 days; complete 60-day OOS lookback;
  new warnings after seven quiet days; lead of the most recent eligible
  onset. Unconfirmed warning starts use the main future-decline label.
  Lead is conditional on detection. This event catalogue is not another
  target for training the models.
- 5.9: `filter_coverage.csv`, `filter_sensitivity.csv`,
  `chapter5_filter_ap.png`. Rebuild all LPPLS daily features for R² thresholds
  0.80, 0.90 and 0.95 and refit the same XGBoost on identical dates; compare
  the LPPLS-CI rule too. The 0.90 result is taken from protocol C, not A/B.
  Do not choose the final R² filter based on OOS scores.

The three budgets and three LPPLS filter settings are sensitivity parameters,
not alternative future-decline tasks. The scripts produce PNGs from actual
forecasts, not from hard-coded historical table values. The real-data run was completed locally on 2026-11-29 using the supplied frozen inputs and a standalone implementation of the same protocol; the modular GitHub runner was updated to address CatBoost/scikit-learn compatibility and the old BSADF reference. The repository contains compact audited aggregate results under `results/chapter5_protocol_c/`; the manuscript and separate reproducibility archive contain the full per-date predictions and newly rendered PNGs. All 84 validation budgets, common date/target vectors and confusion totals were checked. Existing years were repeatedly inspected; this is not an untouched holdout. BSADF is a sampled approximation to PSY.
