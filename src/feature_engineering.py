"""
feature_engineering.py
----------------------
Adds analysis and model features to the cleaned departures table.

IMPORTANT (machine learning): every feature created here is known BEFORE
the flight leaves (date, scheduled time, airline, origin, destination,
flight number). The actual departure time and the delay itself are kept
only as the TARGET / for analysis, never as model inputs.

Run from the project root:
    python src/feature_engineering.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import config  # noqa: E402

# IATA airline codes -> names. Only codes we could confidently identify are
# mapped; others are shown as "Code XX" rather than guessed.
AIRLINE_NAMES = {
    "PK": "PIA (Pakistan International Airlines)",
    "9P": "Fly Jinnah",
    "PA": "Airblue",
    "PF": "AirSial",
    "ER": "Serene Air",
    "SV": "Saudia",
    "EK": "Emirates",
    "FZ": "flydubai",
    "QR": "Qatar Airways",
    "G9": "Air Arabia",
    "3L": "Air Arabia Abu Dhabi",
    "EY": "Etihad Airways",
    "TK": "Turkish Airlines",
    "XY": "flynas",
    "GF": "Gulf Air",
    "OV": "SalamAir",
    "WY": "Oman Air",
    "TG": "Thai Airways",
    "CZ": "China Southern Airlines",
    "CA": "Air China",
    "OD": "Batik Air Malaysia",
    "UL": "SriLankan Airlines",
    "IA": "Iraqi Airways",
    "J9": "Jazeera Airways",
    "KU": "Kuwait Airways",
    "J2": "Azerbaijan Airlines",
    "RQ": "Kam Air",
    "PC": "Pegasus Airlines",
    "ET": "Ethiopian Airlines",
    "BA": "British Airways",
    "F3": "flyadeal",
    "W5": "Mahan Air",
    "IR": "Iran Air",
    "HY": "Uzbekistan Airways",
    "FG": "Ariana Afghan Airlines",
}

# Destinations inside Pakistan (everything else is international).
DOMESTIC_CITIES = {
    "Karachi", "Lahore", "Islamabad", "Peshawar", "Multan", "Quetta", "Skardu",
    "Gilgit", "Sukkur", "Faisalabad", "Sialkot", "Turbat", "Gwadar", "Chitral",
    "D.I.Khan", "Sargodha", "Sui", "Islam Kot", "Salam Kot",
}

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def time_of_day(hour):
    """Group the scheduled hour into four easy-to-read periods."""
    if 0 <= hour < 6:
        return "Night (00-06)"
    if hour < 12:
        return "Morning (06-12)"
    if hour < 18:
        return "Afternoon (12-18)"
    return "Evening (18-24)"


def add_features(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Calendar features (known in advance)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["year_month"] = df["date"].dt.strftime("%Y-%m")
    df["day_of_week"] = df["date"].dt.dayofweek          # 0 = Monday
    df["day_name"] = df["day_of_week"].map(lambda i: DAY_NAMES[i])
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)  # Sat, Sun

    # Scheduled-time features
    df["sched_hour"] = (df["scheduled_min"] // 60).astype(int)
    df["time_of_day"] = df["sched_hour"].map(time_of_day)
    df["scheduled_datetime"] = df["date"] + pd.to_timedelta(df["scheduled_min"], unit="m")

    # Route / airline features
    df["route"] = df["origin"] + " → " + df["destination"]
    df["airline_name"] = df["airline_code"].map(AIRLINE_NAMES).fillna("Code " + df["airline_code"])
    df["is_domestic"] = df["destination"].isin(DOMESTIC_CITIES).astype(int)
    df["flight_type"] = np.where(df["is_domestic"] == 1, "Domestic", "International")
    df["is_pakistani_airline"] = df["airline_code"].isin(["PK", "9P", "PA", "PF", "ER"]).astype(int)

    # Targets / outcome indicators (NOT model inputs)
    df["is_cancelled"] = (df["outcome"] == "Cancelled").astype(int)
    departed = df["outcome"] == "Departed"
    df["is_delayed_15"] = np.where(
        departed, (df["dep_delay_min"] >= config.DELAY_THRESHOLD_MIN).astype(float), np.nan
    )
    df["delay_category"] = pd.cut(
        df["dep_delay_min"],
        bins=[-10_000, -1, 14, 59, 179, 10_000],
        labels=["Early", "On time (0-14 min)", "15-59 min", "1-3 hours", "3+ hours"],
    )
    return df


def main():
    config.make_folders()
    df = pd.read_csv(config.CLEAN_FILE, parse_dates=["date"])
    features = add_features(df)
    features.to_csv(config.FEATURES_FILE, index=False)
    print(f"Saved {config.FEATURES_FILE}  shape={features.shape}")
    unmapped = features.loc[features["airline_name"].str.startswith("Code "), "airline_code"]
    print(f"Airline codes without a confirmed name: {unmapped.nunique()} "
          f"codes, {len(unmapped)} rows ({len(unmapped) / len(features):.2%})")


if __name__ == "__main__":
    main()
