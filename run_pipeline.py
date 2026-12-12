"""
run_pipeline.py
---------------
Runs the whole project in order:
    1. data cleaning        -> data/processed/flights_clean.csv
    2. feature engineering  -> data/processed/flights_features.csv
    3. EDA + charts         -> outputs/figures, outputs/tables
    4. model training       -> models/

Usage (from the project folder):
    python run_pipeline.py
Then start the dashboard with:
    streamlit run dashboard/app.py
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent / "src"))

import data_cleaning  # noqa: E402
import eda  # noqa: E402
import feature_engineering  # noqa: E402
import train_model  # noqa: E402

if __name__ == "__main__":
    for step_name, step in [("1/4 Data cleaning", data_cleaning.main),
                            ("2/4 Feature engineering", feature_engineering.main),
                            ("3/4 Exploratory analysis", eda.main),
                            ("4/4 Model training (about 2 minutes)", train_model.main)]:
        print(f"\n===== {step_name} =====")
        start = time.time()
        step()
        print(f"----- done in {time.time() - start:.0f}s")
    print("\nAll steps finished. Start the dashboard with:  streamlit run dashboard/app.py")
