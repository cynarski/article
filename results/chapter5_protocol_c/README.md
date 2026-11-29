# Protocol C — empirical results (2026-11-29)

Computed locally on the supplied 3653 daily BTC closing prices, 107240 complete LPPLS windows and regenerated corrected sampled-BSADF reference. The supplied original reference had 686 rather than 693 positive daily states; the corrected Monte Carlo implementation reproduces 693/3534. All seven methods have the same 1401 OOS dates, 764 positives and 11 evaluable events. The output checks confirmed all confusion totals, identical scores across budgets and validation-only caps. The CatBoost compatibility fix separates preprocessing from the estimator. These aggregates are rounded to eight decimals and are a compact publication audit, not the complete per-date exports. Full OOS and validation CSVs, corrected reference, exact local run and PNGs are delivered separately with the manuscript. The GitHub notebook and modular runner are the equivalent repository workflow; the local run used the same algorithm with a standalone implementation.

- summary.csv: counts, ranking and classification measures, all three budgets.
- yearly_ap.csv: annual AP (independent of alarm budget).
- event_metrics.csv: event results; empty median lead means zero hits.
- filter_sensitivity.csv: LPPLS-CI and retrained XGBoost.
- filter_coverage.csv: counts on the full historical fit archive.
- run_metadata.json: fingerprints and package versions.

At 30% validation alarm budget BSADF-gap has the highest AP (0.6296) but only 2/11 new-onset event hits; LPPLS-CI captures 6/11 (23.5 days median lead), and 7/11 at 10% budget. CatBoost has no alarms. BSADF test occupancy is 31.05% despite the validation cap. Stricter R² filtration reduces signal availability without consistent AP gains. This is exploratory OOS evaluation, not a virgin final holdout. A/B results remain separate.
