# Learning and portfolio guide

## Skills
Industrial data provenance, analog/digital signal audit, irregular time series and gap handling, causal aggregation/rolling features, horizon labels, temporal split/embargo, supervised and unsupervised ML, severe incident scarcity, validation AP/F2, window- and report-level evaluation, alert episode counting, persistence and regression, data/test/model reproducibility.

## Interview questions
1. Why not predict active incidents? That is contemporaneous diagnosis, not an early warning. Label only report starts in the next 24h.
2. Why not random split? Correlated adjacent readings and event windows would contaminate evaluation.
3. Why not fill gaps? Missing sensor exposure is real and may hide behavior; backfilling creates lookahead.
4. What is the independent sample size? Many windows, one asset, four documented reports. A window-level result cannot infer multi-asset incident reliability.
5. Why label no report rather than normal? Reports may be incomplete and unknown. Missing/no-report is not verified healthy.
6. Why compare to prior and persistence? A no-warning baseline can have 98.72% test accuracy; simple persistence can forecast temperature more accurately than complex regression.
7. Why not reverse poorly performing test scores? That retunes against held-out outcome and invalidates the independent evaluation.
8. Why no iid interval? Correlated rolling windows and one test report cannot support reliable incident confidence intervals.
9. What next? More asset-level independent data and verified timestamps, report and sensor timing, prospective validation and qualified engineering review.

Suggested resume bullet: Built a real industrial time-series case study on 1.52M readings, 15 sensors and four documented incidents; engineered 88 trailing features, evaluated seven classifiers/anomaly baselines with temporal embargo and report-level alerts, and benchmarked next-hour temperature forecasting against persistence. Reported negative generalization honestly and documented deployment limitations.

Do not claim real-world safety improvement, verified early warning, predictive maintenance savings or production deployment.
