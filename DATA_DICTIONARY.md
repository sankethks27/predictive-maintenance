# Data dictionary

## Raw UCI source: 17 columns
| Source field | Meaning / units | Role |
|---|---|---|
| Unnamed: 0 | Source index, increments by 10; not a physical equipment identifier | Audit only |
| timestamp | Source-reported date/time, timezone unspecified | Order, resampling, split and report alignment only |
| TP2 | Compressor pressure (bar) | Analog |
| TP3 | Pneumatic-panel pressure (bar) | Analog |
| H1 | Pressure associated with separator discharge (bar) | Analog |
| DV_pressure | Pressure associated with dryer discharge (bar) | Analog |
| Reservoirs | Downstream reservoir pressure (bar) | Analog |
| Oil_temperature | Compressor oil temperature (°C) | Analog |
| Motor_current | Motor phase current (A) | Analog |
| COMP | Air intake valve electrical state | Digital |
| DV_eletric | Source spelling; outlet valve electrical state | Digital |
| Towers | Dryer tower control state | Digital |
| MPG | Compressor control state | Digital |
| LPS | Low-pressure switch state | Digital |
| Pressure_switch | Dryer discharge switch state | Digital |
| Oil_level | Oil level signal | Digital |
| Caudal_impulses | Airflow pulse signal | Digital |

Numeric binary states as provided; do not infer a specific operating decision from any reading. Source sensor provenance: UCI dataset description. 15 signals, 7 analog, 8 digital. Negative small analog values retained unmodified; no missing values; irregular time gaps not filled. Source index and timestamps excluded from predictor matrix.

## Processed columns
| Column | Meaning |
|---|---|
| window_end | Decision timestamp t, [t−15m,t) completed aggregation |
| readings | Number of actual source readings in bin |
| valid_bin | At least 45 actual source rows in bin |
| sensor__mean15 | Mean of observed source readings in completed bin |
| sensor__std15, min15, max15 | Analog population SD and extrema in bin |
| sensor__mean1h, mean4h | Mean of 4/16 completed valid-bin averages |
| sensor__std4h | Analog population SD of 16 completed bin means |
| sensor__delta1h | Current completed bin mean minus mean four bins before |
| incident_within_24h | Label 1 if published incident onset strictly after t and within 24h; 0 if none listed. Missing in excluded rows |
| event_id | New source report ID for positive pre-report label; not predictor |
| split | Time-based train, validation, test, not predictor |
| label_status | Eligible, insufficient_history, active_report, post_report_excluded or horizon_embargo |
| eligible | Four valid hours of history and observable label under exclusions |
| future_1h_oil_temperature_c | Mean of oil-temperature means of the next 4 valid 15-minute bins; auxiliary regression target only |

Full feature allowlist exactly 88 signals/statistics in src/prepare.py. Each report row has start and end, type and severity taken from source description with new unique IDs. Full derived dataset is not raw-data replacement; source archive remains intact.
