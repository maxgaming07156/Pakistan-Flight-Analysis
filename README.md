# Pakistan Flight Delay Analysis & Prediction

A complete data science project on **real departure records from Pakistan's airports**: Lahore (LHE), Karachi (KHI), Islamabad (ISB),
Peshawar (PEW) and Multan (MUX), covering 31 March 2024 – 29 June 2025. It includes data cleaning, exploratory analysis, three machine-learning
classifiers and an interactive Streamlit dashboard titled **PAKISTAN FLIGHT ANALYTICS**, with a Flight Delay Risk Checker and a Flight
Comparison tool.

> ⚠️ This is a **historical-data-based** tool. It uses no live flight data. Predictions are statistical estimates, never guarantees, and say nothing about aviation safety.

## Dataset

| | |
|---|---|
| Name | Pakistan Flight Monitor – `flight monitoring data.xlsx` |
| Publisher | Gallup Pakistan on **Open Data Pakistan**, compiled from the Pakistan Civil Aviation Authority flight-information website |
| Link | https://opendata.com.pk/dataset/pakistan-flight-monitor |
| Licence | Creative Commons Attribution (CC-BY) |
| Size | 83,350 departure records, 5 sheets (one per origin airport), 6 columns |

**Why not Kaggle?** A Kaggle search found no flight-level Pakistani delay dataset. The only Pakistani aviation dataset holds yearly totals with
no departure times. With approval, this official Pakistani open-data source was used instead. No foreign or invented data is used.

**Download instructions.** The original file is already included at `data/raw/flight-monitoring-data.xlsx`. To download it again, open the link
above, click *flight monitoring data.xlsx → Download*, and save it to `data/raw/` with exactly that name. The file in `data/raw/` is never
modified by the code.

## Project structure

```
Pakistan-Flight-Delay-Analysis/
├── data/
│   ├── raw/flight-monitoring-data.xlsx      original file (read-only)
│   └── processed/                           cleaned data, excluded rows + reasons, cleaning log
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_analysis.ipynb
│   └── 04_machine_learning.ipynb
├── src/
│   ├── config.py               paths and project settings
│   ├── data_cleaning.py        raw xlsx -> flights_clean.csv
│   ├── feature_engineering.py  -> flights_features.csv
│   ├── eda.py                  statistics tables + charts
│   ├── train_model.py          trains/compares the 3 models, saves the best
│   └── evaluation.py           metrics and model charts
├── dashboard/app.py            Streamlit dashboard
├── models/                     delay_classifier.joblib, model_metadata.json, route_support.csv
├── outputs/figures/            22 charts (PNG)
├── outputs/tables/             all summary tables (CSV/JSON)
├── reports/final_report.md     university report
├── reports/findings.md         key numbers at a glance
├── run_pipeline.py             runs every step in order
├── requirements.txt
└── .streamlit/config.toml      dashboard theme, telemetry off
```

## How to run (locally)

```bash
# 1. (recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. install packages
pip install -r requirements.txt

# 3. run the whole pipeline (about 2-3 minutes)
python run_pipeline.py

# 4. start the dashboard
streamlit run dashboard/app.py     # opens http://localhost:8501
```

Each step can also be run on its own: `python src/data_cleaning.py`, `python src/feature_engineering.py`, `python src/eda.py`,
`python src/train_model.py`. The notebooks can be opened with `jupyter notebook notebooks/` and run top to bottom. They are saved with their outputs.

## How to run in Google Colab

1. Zip the project folder and upload it to Colab (or to Google Drive).
2. In a Colab cell: `!unzip Pakistan-Flight-Delay-Analysis.zip -d /content/` and then
   `%cd /content/Pakistan-Flight-Delay-Analysis` and `!pip install -r requirements.txt`.
3. Open any notebook and set `PROJECT_DIR = "/content/Pakistan-Flight-Delay-Analysis"` in its first cell, or run `!python run_pipeline.py`.

The Streamlit dashboard is meant to run locally. Colab can't serve it without extra tunnelling tools.

## Main results (from the actual data)

* 82,326 clean scheduled departures: 70,469 departed, 11,798 cancelled (**14.3%**), 59 with unknown outcome.
* **54.9%** of departures left 15+ minutes late. Mean delay 43.2 min, median **16 min**.
* Islamabad has the highest delay rate (61.3%); Karachi has the highest cancellation rate (25.4%); Multan is the most punctual (42.7% delayed).
* Airline is the strongest factor. Serene Air (75.1% delayed, 43.8% cancelled) and PIA (69.8% delayed) perform worst among large carriers.
* Best model: **Logistic Regression**, test ROC-AUC 0.682 (time-based test on Mar–Jun 2025). Risk categories: Low → 35% actually delayed, High → 71%.
* A delay-minutes regression was tested but was less accurate than a flight's historical median, so the dashboard shows the historical median instead.

See `reports/findings.md` for all numbers and `reports/final_report.md` for the full report.

## Dashboard sections

* **Overview** – total flights, delayed, on time, average and median delay, cancellation rate.
* **Airport / Airline / Time Analysis** – comparisons and trends, with sidebar filters for airport, airline, date range and flight type.
* **Flight Delay Risk Checker** – enter airline, origin, destination, optional flight number, date and time. It shows the probability of departing
  on time, the probability of a 15+ min delay, a Low/Medium/High risk category, the historical record for that flight, and an explanation. Routes
  with fewer than 20 past departures for that airline are reported as **unsupported**; no number is invented for them.
* **Flight Comparison** – all flights on a route ranked by model-estimated or historical on-time probability, with the lowest-risk flight highlighted.
* **Model Performance** – metrics table, confusion matrices, ROC curves, feature importance, calibration and risk-band check.

## Key limitations

Departures only (no arrival delays, no delay causes). The meaning of the board's "Departure Time" (push-back vs take-off) is undocumented.
Actual departure dates are not stored, so a midnight rule is used. Data ends in June 2025. The model's accuracy is moderate.
Details are in section 13 of the report.
