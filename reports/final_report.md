# Pakistan Flight Delay Analysis & Prediction

**Course project – BS Computer Science (Data Science)**
**Data:** Open Data Pakistan, *Pakistan Flight Monitor* (Pakistan Civil Aviation Authority departure boards), 31 March 2024 – 29 June 2025
**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter, Streamlit

All numbers in this report were computed by the project code (`run_pipeline.py`) from the real dataset. Figures are in `outputs/figures/`,
tables in `outputs/tables/`.

---

## 1. Introduction

Flight delays cost passengers time and money and are a visible measure of how well airlines and airports operate. In Pakistan, passengers
often hear about delays and cancellations anecdotally, but rarely see figures based on data. This project uses real departure-board records from
Pakistan's main airports to measure how often flights leave late or are cancelled, find patterns by airport, airline, route and time, and build a
machine-learning tool that estimates the risk of a delay **before** a flight departs.

## 2. Problem Statement

Using real historical records, can we (a) describe delay and cancellation patterns at Pakistani airports, especially Lahore (LHE),
Karachi (KHI) and Islamabad (ISB), and (b) predict from schedule information alone whether a departure will be delayed by 15 minutes or more?

## 3. Project Objectives

1. Find and verify a genuine Pakistan-specific flight dataset; never substitute foreign or invented data.
2. Build a documented cleaning pipeline that keeps cancellations as a separate outcome and investigates outliers rather than deleting them.
3. Answer ten exploratory questions with statistics and charts.
4. Train and compare Logistic Regression, Decision Tree and Random Forest classifiers with a time-based, leakage-free setup.
5. Deliver an interactive Streamlit dashboard, including an individual **Flight Delay Risk Checker** and a **Flight Comparison** tool.

## 4. Dataset Description

### 4.1 Source selection
The brief required a Kaggle dataset. Kaggle was searched with keywords including "Pakistan flight data", "Pakistan flight delays",
"Lahore Karachi Islamabad flights" and "Pakistan aviation". **No flight-level Pakistani delay dataset was found.** The only Pakistan-specific
aviation dataset ("Pakistan Aviation Statistics 2006–2024", about 20 kB) contains yearly traffic totals with no departure times, so it cannot
measure delays. The other results were US delay datasets or global reference tables. Using US data and calling it Pakistani would be dishonest,
so, with approval, the project switched to an official Pakistani open-data source:

* **Name:** Pakistan Flight Monitor – `flight monitoring data.xlsx`
* **Publisher:** Gallup Pakistan (Digital Analytics team) on Open Data Pakistan, compiled from the PCAA flight-information website
* **URL:** https://opendata.com.pk/dataset/pakistan-flight-monitor
* **Licence:** Creative Commons Attribution (CC-BY)
* **File:** 4.3 MB Excel workbook, SHA-256 `3604e35f…dce23c4a`, stored unchanged in `data/raw/`

### 4.2 Verification checklist

| Check | Result |
|---|---|
| Geographical coverage | 5 Pakistani origin airports: Lahore, Karachi, Islamabad, Peshawar, Multan |
| Records and columns | 83,350 rows; 6 columns per sheet (one sheet per origin airport) |
| Date range | 31 Mar 2024 – 29 Jun 2025 (450 days with data; 6 days missing; March 2024 = 1 day only) |
| Pakistani airports included | Yes – LHE, KHI, ISB plus PEW and MUX |
| Delay / departure / arrival fields | Scheduled and actual **departure** time and status; **no arrival times; no delay causes** |
| Licence | CC-BY (free to use with attribution) |
| Supports statistics and ML | Yes – 70,469 departures with a measurable delay |

### 4.3 Columns
`Scheduled Time` (clock time), `Date`, `City` (destination), `Flight Number` (e.g. PK-301), `Departure Time` (actual clock time, blank if
cancelled) and `Status` (Departed / Cancelled / Expected). The origin airport comes from the sheet name.

## 5. Methodology

1. **Data understanding** (notebook 01) – inspect structure, missing values, coverage, and data-quality problems.
2. **Cleaning and feature engineering** (notebook 02, `src/data_cleaning.py`, `src/feature_engineering.py`).
3. **Exploratory and statistical analysis** (notebook 03, `src/eda.py`).
4. **Machine learning** (notebook 04, `src/train_model.py`, `src/evaluation.py`).
5. **Dashboard** (`dashboard/app.py`).
6. **Validation** – re-run all scripts and notebooks from scratch, check row accounting, leakage and dashboard start-up.

## 6. Data Cleaning and Preprocessing

| Step | Why | Result |
|---|---|---|
| Combine 5 sheets, add `origin` | One table is easier to analyse | 83,350 rows |
| Standardise text | Status typed as "Cancelled", "CANCELLED", "cancelled"; city spellings ("Abu-Dhabi", "Peking"), hidden non-breaking spaces | Consistent categories |
| Convert times to minutes after midnight | Times must be subtracted | `scheduled_min`, `actual_min` |
| Remove exact duplicates | Same flight recorded twice | 1 row |
| Set aside non-scheduled movements | Registrations (A6-RAS) and charter call signs (HFM-641) are not scheduled airline services | 185 rows (saved with reason) |
| Remove Emirates/flydubai codeshares | The same aircraft listed as both EK-2xxx and FZ with identical times; keeping both double-counts | 657 EK rows |
| Merge retimed duplicates | A flight listed at its original time (often "Cancelled") and again at a new time when it left; merged, delay measured from the **original** time | 181 rows merged into 137 flights |
| Classify outcome | Departed (has actual time) / Cancelled / Unknown ("Expected" or no time) | 70,469 / 11,798 / 59 |
| Compute delay with midnight rule | Only clock times are stored; 23:55 → 00:20 must be +25 min, not −1,415 | 2,709 flights crossed midnight |
| Flag outliers (not delete) | Brief requires investigation first | 1,420 delays ≥ 6 h; 408 departures > 30 min early |
| Flag "never departed" listings | 10 flight numbers listed 10+ times but never departed (e.g. EK-605 at Karachi, 279 listings) – possibly placeholders | 573 rows flagged |
| Feature engineering | Calendar, time-of-day, route, airline name, domestic flag, targets | 36 columns |
| Validation | Every raw row is either in the clean file or in `excluded_records.csv` with a reason; delays within the allowed window; cancelled flights have no delay | All checks pass |

**Delay rule.** delay = actual − scheduled, shifted by whole days until it lies between −120 and +1,319 minutes, i.e. we assume no flight leaves
more than 2 hours early. This resolves midnight crossings; the cost is that a few very long delays (≈ 12 h) could in principle be early departures
of a retimed flight. Those cases are flagged as extreme.

**Outlier investigation.** By the IQR rule (fence = Q3 + 1.5·IQR = 70 min), 11.8% of departures are outliers – far too many to be typing
errors. The 6-hour-plus delays are concentrated in a few airlines (Serene Air: 423, 15.7% of its departures; PIA 356; Airblue 319), which
matches their overall performance. They were kept.

**Cancellations** are a separate outcome and are never treated as a zero delay. They are excluded from delay statistics and from the delay
model, and analysed separately.

## 7. Exploratory Data Analysis

### 7.1 Airports (Q1)

| Airport | Scheduled | Delay rate (15+) | Mean delay | Median delay | Cancellation rate |
|---|---|---|---|---|---|
| Islamabad (ISB) | 23,434 | **61.3%** | 50.0 min | 18 min | 8.4% |
| Lahore (LHE) | 18,801 | 56.3% | 45.4 min | 17 min | 6.1% |
| Peshawar (PEW) | 4,805 | 53.1% | 47.0 min | 16 min | 13.7% |
| Karachi (KHI) | 30,241 | 50.5% | 37.0 min | 15 min | **25.4%** |
| Multan (MUX) | 5,045 | 42.7% | 30.2 min | 12 min | 6.3% |

Islamabad has both the highest delay rate and the largest number of delayed departures. Karachi, the busiest airport in the data, has the
lowest delay rate of the three main airports but cancels about one scheduled departure in four. Excluding never-departed listings changes this
only to 24.1%.

![Airport comparison](../outputs/figures/03_airport_comparison.png)
![Delay bands by airport](../outputs/figures/15_delay_bands_by_airport.png)

### 7.2 Airlines (Q2)
Among airlines with at least 300 scheduled departures, the highest delay rates were Batik Air Malaysia (81.0%), Kam Air (77.4%),
Thai Airways (76.7%), Serene Air (75.1%), Turkish Airlines (70.0%) and PIA (69.8%). The most punctual were China Southern (25.5%),
Saudia (32.4%), Etihad (36.3%), flynas (37.7%) and Qatar Airways (37.9%). Among Pakistani airlines, Fly Jinnah had the lowest delay rate (45.3%).
Serene Air stands out on every measure: average delay 171 min, median 44 min, cancellation rate 43.8%.

![Airline delay rate](../outputs/figures/04_airline_delay_rate.png)
![Airline × airport heatmap](../outputs/figures/10_airport_airline_heatmap.png)

### 7.3 Average delays (Q3, Q4)
Average departure delay is **43.2 minutes**, but the median is only **16 minutes**. The difference is caused by a long right tail of very late
flights. Trimming the most extreme 1% at each end gives a mean of 35.1 minutes. **Arrival delays cannot be computed** because the dataset
contains departures only.

![Delay distribution](../outputs/figures/01_delay_distribution_histogram.png)

### 7.4 Months and days (Q5, Q6)
The delay rate was highest in August 2024 (64.6%), January 2025 (63.2%) and July 2024 (62.7%), and lowest in March 2025 (39.9%).
Cancellations were stable at 10–14% until February 2025, then rose to 20.6–22.4% in March–May 2025. The data does not explain this rise.
With only 15 months of data, seasonal patterns cannot be separated from one-off events. Day-of-week differences are small: Thursday 57.9% and
Friday 57.5% (worst) vs Sunday 52.7% (best).

![Monthly trends](../outputs/figures/07_monthly_trends.png)
![Weekday](../outputs/figures/08_weekday_delay_rate.png)

### 7.5 Departure time (Q7)
Scheduled hour matters, but not in a simple "later is worse" way. The worst hours were 23:00 (69.0%), 15:00 (68.3%), 00:00 (66.5%) and
01:00 (65.6%); the best were 18:00 (41.7%) and 07:00 (45.5%).

![Departure hour](../outputs/figures/09_departure_hour_analysis.png)

### 7.6 Routes (Q8)
Among routes with at least 300 flights, the highest delay rates were Lahore → Kuala Lumpur (86.3%), Lahore → Bangkok (81.8%),
Islamabad → Istanbul (79.2%), Peshawar → Abu Dhabi (76.8%) and Islamabad → Kabul (76.1%). The most punctual were Karachi → Abu Dhabi (16.9%),
Karachi → Riyadh (22.4%) and Karachi → Bahrain (22.4%).

![Routes](../outputs/figures/11_route_delay_rate.png)

### 7.7 Cancellations (Q9)
11,798 of 82,326 scheduled departures were cancelled (**14.3%**; 13.7% excluding never-departed listings). Domestic flights were cancelled
much more often (25.7%) than international flights (8.9%). Domestic flights are also delayed slightly more often (58.3% vs 53.6%).

![Cancellations by airport and month](../outputs/figures/12_cancellation_by_airport_month.png)
![Domestic vs international](../outputs/figures/14_domestic_vs_international.png)

### 7.8 Causes of delay (Q10)
**Not answerable.** The departure boards record *whether* and *how much* a flight was late, not *why*. This report makes no claims about
weather, air-traffic control or any other cause.

## 8. Statistical Analysis

| Statistic (departed flights, n = 70,469) | Value |
|---|---|
| Mean | 43.2 min |
| Median | 16 min |
| Mode | 10 min |
| Standard deviation | 112.4 min |
| Minimum / maximum | −120 / 1,318 min |
| Q1 / Q3 / IQR | 8 / 33 / 25 min |
| Delayed 15+ min | 54.9% |
| Departed early | 8.5% |
| Cancellation rate (all scheduled) | 14.3% |

The large standard deviation and the mean far above the median show a **strongly right-skewed** distribution. For skewed data the median is the
better "typical" value, so the report quotes both. Spearman rank correlations between delay and simple numeric features are all weak
(|ρ| ≤ 0.18; strongest: Pakistani airline, 0.18). A single correlation number cannot capture categorical effects such as *which* airline, so these
weak values do not mean those factors are unimportant.

![Correlation heatmap](../outputs/figures/13_correlation_heatmap.png)

## 9. Data Visualization

Fifteen analysis charts and seven model charts were produced, each with a title, labelled axes with units, a legend where there is more than one
series, and a source note. A single colour-blind-checked palette is used throughout, and each airport keeps the same colour in every chart.
Box plots hide individual outliers for readability (stated on the chart); those values remain in all statistics.

## 10. Machine Learning Methodology

**Target.** `Delayed` = departure delay ≥ 15 min (1), `Not delayed` = < 15 min (0). Only departed flights are used. Cancellation risk is shown
separately as a historical rate.

**Features** – only information known before departure: origin, destination, airline, flight number, scheduled hour, day of week, month,
weekend flag and domestic flag. A coded leakage check (`train_model.leakage_check`) stops the script if any post-departure column (actual time,
delay, status, delay band, outlier flags) is ever listed as an input.

**Encoding.** One-hot encoding inside a scikit-learn `Pipeline`. Categories seen fewer than 30 times are grouped as "infrequent", and values never
seen in training map to that group. The same pipeline encodes training data, test data and dashboard inputs.

**Split.** Time-based. Training covers 31 Mar 2024 – 28 Feb 2025 (53,280 departures, 56.5% delayed). Testing covers 1 Mar – 29 Jun 2025
(17,189 departures, 49.9% delayed). The model is always tested on the "future".

**Class imbalance.** Mild (56/44 in training). Handled with `class_weight="balanced"`.

**Tuning.** A small grid per model, scored by ROC-AUC with 3-fold `TimeSeriesSplit` **inside the training period only**:
Logistic Regression C ∈ {0.1, 1}; Decision Tree max_depth ∈ {8, 14, 20} × min_samples_leaf ∈ {20, 60}; Random Forest (200 trees)
max_depth ∈ {20, None} × min_samples_leaf ∈ {3, 10}. Chosen: C = 1; depth 20 / leaf 60; depth None / leaf 3.

**Selection rule.** Highest test ROC-AUC, with F1 as tie-breaker. Accuracy is not used alone.

**Deployment.** The chosen model is refitted on all 70,469 departures and saved to `models/delay_classifier.joblib`. The test results below are
the honest performance estimate.

## 11. Model Evaluation

| Model (test period Mar–Jun 2025) | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.621 | **0.655** | 0.505 | 0.570 | **0.682** | 0.232 |
| Decision Tree | 0.606 | 0.624 | 0.528 | 0.572 | 0.642 | 0.241 |
| Random Forest | **0.623** | 0.632 | **0.582** | **0.606** | 0.672 | **0.230** |
| Baseline: always "Delayed" | 0.499 | 0.499 | 1.000 | 0.665 | 0.500 | 0.254 |

* The always-"Delayed" baseline has the highest F1 (0.665) only because it flags every flight. Its ROC-AUC of 0.50 shows it cannot tell flights
  apart. This is why ROC-AUC, which measures how well a model ranks flights from low to high risk, is the main selection metric.
* **Logistic Regression is selected** (ROC-AUC 0.682). Random Forest is close (0.672) and catches more delayed flights at the 0.5 threshold
  (recall 0.582), but ranks flights slightly less well. Logistic Regression is also the easiest model to explain.
* Training cross-validation ROC-AUC (0.69–0.70) is close to the test values, so there is no sign of serious overfitting. The small drop is
  consistent with the change in delay rate between periods (56.5% → 49.9%).

![Model comparison](../outputs/figures/16_model_comparison.png)
![Confusion matrices](../outputs/figures/17_confusion_matrices.png)
![ROC curves](../outputs/figures/18_roc_curves.png)

**Feature importance** (permutation importance, drop in ROC-AUC when a feature is shuffled): airline 0.102, flight number 0.039,
origin 0.022, month 0.015, destination 0.009, scheduled hour 0.009, domestic 0.001, day of week 0.001, weekend ≈ 0.

![Feature importance](../outputs/figures/19_feature_importance.png)

**Calibration and risk categories.** Predicted probabilities roughly follow observed delay rates. The dashboard's risk categories separate real
outcomes in the test period:

| Risk category | Predicted P(delay) | Test flights | Actually delayed 15+ |
|---|---|---|---|
| Low | < 40% | 7,987 | 35.2% |
| Medium | 40–65% | 6,334 | 58.8% |
| High | ≥ 65% | 2,868 | 70.9% |

![Calibration](../outputs/figures/20_probability_calibration.png)
![Risk bands](../outputs/figures/22_risk_band_check.png)

**Delay minutes (regression).** A Random Forest regressor (target clipped to −30…300 min) had a test MAE of 42.5 min. That is worse than
predicting each flight's historical median (MAE 36.7 min) or the overall median (36.9 min). It was therefore **not used**: the dashboard shows the
historical median delay, clearly labelled as historical, instead of a model estimate.

![Predicted vs actual minutes](../outputs/figures/21_predicted_vs_actual_delay.png)

## 12. Results and Findings

1. Delays are common. **54.9%** of departures left 15+ minutes late. The typical (median) delay was 16 minutes, but 2% of departures were 6+ hours late.
2. **Islamabad** had the highest delay rate (61.3%) and **Multan** the lowest (42.7%). **Karachi** had the lowest delay rate of the three main
   airports but the highest cancellation rate (25.4%).
3. **Airline is the strongest factor.** Serene Air and PIA performed worst among the large carriers. Gulf carriers such as Saudia, Etihad and
   Qatar Airways were the most punctual.
4. **Domestic flights** are cancelled almost three times as often as international flights (25.7% vs 8.9%).
5. Cancellations **roughly doubled in March–May 2025** at most airports. The cause is not in the data.
6. Schedule information alone gives a **moderately useful** delay model (ROC-AUC 0.68). Its risk categories separate low- and high-risk flights
   (35% vs 71% delayed), but individual predictions are uncertain.
7. Dashboard: `streamlit run dashboard/app.py` provides overview, airport, airline and time analysis, the **Flight Delay Risk Checker**
   (on-time and delay probabilities, risk category, historical record, explanation, and refusal for unsupported routes) and **Flight Comparison**
   (all flights on a route ranked by model-estimated or historical on-time probability, with the lowest-risk flight highlighted).

## 13. Limitations

* **Source:** the data is not from Kaggle (none suitable existed). It is an official Pakistani source, used with approval.
* **Departures only:** no arrival times, so arrival delays cannot be studied. No delay causes, so no causal claims are made.
* **Definition of "Departure Time":** the PCAA board does not say whether this is gate push-back or take-off. If it is take-off, the figures
  include taxi time, and delay rates would be higher than gate-based industry statistics.
* **No date on the actual departure time:** the midnight rule is an assumption. Delays near 12 hours are ambiguous.
* **Retiming:** if the board replaced a flight's original scheduled time without keeping the old row, that delay is understated and cannot be detected.
* **Cancellations:** collection frequency and the meaning of "Cancelled" on the board are undocumented. Karachi's high rate and the
  "never departed" listings may partly reflect recording practice.
* **Coverage:** 15 months, with 6 missing days and only 1 day in March 2024. Only Emirates/flydubai codeshares were removed; other codeshares may remain.
* **Airline names:** inferred from IATA codes. 28 rare codes (0.7% of flights) are shown as codes rather than guessed.
* **Model:** moderate accuracy. It has no knowledge of weather, aircraft rotation, crew or live conditions. Patterns changed between periods,
  and the data ends in June 2025, so predictions for later dates assume old patterns still hold. It is **not** a live flight-status tool, gives no
  guarantee, and says nothing about safety.

## 14. Conclusion

Real PCAA departure-board data shows that late departures are the norm rather than the exception at Pakistan's main airports. More than half of
all departures left 15+ minutes late, and one in seven scheduled departures was cancelled. Performance differs strongly by airline and airport;
Islamabad and Karachi face different problems (delays vs cancellations). A leakage-free machine-learning model using only schedule information
can rank flights by delay risk better than chance and produce meaningful Low/Medium/High categories, though it cannot predict individual flights
with confidence. The dashboard turns these results into a tool that helps passengers compare options, with clear labels separating historical
statistics from model estimates.

## 15. Future Improvements

* Add weather data (e.g. METAR for each airport) and test whether it improves predictions; this would also allow evidence-based statements about weather.
* Collect arrival records to study arrival delays and delay propagation (a late inbound aircraft causing a late departure).
* Extend the time range to separate seasonal patterns from one-off events, and retrain regularly as new months arrive.
* Add history-based features computed only from past data (e.g. a flight's delay rate over the previous 30 days).
* Model cancellations as a separate classification task.
* Investigate the March–May 2025 cancellation rise with external, documented sources.

## 16. References

1. Gallup Pakistan / Open Data Pakistan. *Pakistan Flight Monitor* (flight monitoring data.xlsx), CC-BY. https://opendata.com.pk/dataset/pakistan-flight-monitor
2. Pakistan Civil Aviation Authority (Pakistan Airports Authority) – flight information service, the original source of the departure-board records.
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. McKinney, W. (2010). Data Structures for Statistical Computing in Python. *Proceedings of the 9th Python in Science Conference*.
5. Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering*, 9(3), 90–95.
6. Waskom, M. (2021). seaborn: statistical data visualization. *Journal of Open Source Software*, 6(60), 3021.
7. Streamlit documentation. https://docs.streamlit.io
8. Scikit-learn user guide – Permutation feature importance; TimeSeriesSplit; Probability calibration. https://scikit-learn.org/stable/user_guide.html
