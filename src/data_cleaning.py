"""
data_cleaning.py
----------------
Turns the raw Open Data Pakistan / CAA "Pakistan Flight Monitor" workbook into
one clean table of departures.

The raw file has one sheet per ORIGIN airport (Lahore, Peshawar, Islamabad,
Multan, Karachi). Each row is one departure shown on that airport's
departure board, with columns:
    Scheduled Time | Date | City (destination) | Flight Number |
    Departure Time (actual) | Status

Run from the project root:
    python src/data_cleaning.py

Output:
    data/processed/flights_clean.csv     one row per departure
    data/processed/excluded_records.csv  rows set aside + the reason
    data/processed/cleaning_log.json     row counts for every step
The original file in data/raw/ is only read, never modified.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import config  # noqa: E402

# Spelling variants of the same destination found in the raw data.
CITY_FIXES = {
    "Abu-Dhabi": "Abu Dhabi",
    "BISHKEK": "Bishkek",
    "Al-Qassim": "Al Qassim",
    "Gassim": "Al Qassim",
    "elq": "Al Qassim",           # ELQ is the IATA code of Qassim airport
    "Dushambe": "Dushanbe",
    "Kuwait City": "Kuwait",
    "Mazar-i-sharif": "Mazar-I-Sharif",
    "Ra'sal-Khaymah": "Ras Al-Khaimah",
    "Ras al-Khaimah": "Ras Al-Khaimah",
    "Peking": "Beijing",
    "Rome CIA": "Rome",
    "Alahsa": "Al Ahsa",
    "Hofuf": "Al Ahsa",           # Hofuf is the city of Al Ahsa airport
    "AL Maktoum/Dubai": "Dubai Al Maktoum",
    "juzuk": "JUZIC",
}

# A normal scheduled flight number = 2-character airline code, a dash, digits
# (e.g. "PK-301", "9P-670", "EK-2103"). Anything else (aircraft registrations
# such as "A6-RAS", 3-letter charter call signs such as "HFM-641") is treated
# as a non-scheduled / charter movement.
SCHEDULED_FLIGHT_PATTERN = re.compile(r"^[A-Z0-9]{2}-\d{1,4}$")


# --------------------------------------------------------------------------
# Step 1: load
# --------------------------------------------------------------------------
def load_raw_data(path=config.RAW_DATA_FILE):
    """Read every sheet and stack them, adding the sheet name as origin."""
    sheets = pd.read_excel(path, sheet_name=None)  # dict: sheet name -> DataFrame
    frames = []
    for sheet_name, sheet_df in sheets.items():
        sheet_df = sheet_df.copy()
        sheet_df["origin"] = sheet_name
        frames.append(sheet_df)
    raw = pd.concat(frames, ignore_index=True)
    raw["raw_row_id"] = np.arange(len(raw))  # lets us trace any row back
    return raw


# --------------------------------------------------------------------------
# Step 2: standardise text and types
# --------------------------------------------------------------------------
def time_to_minutes(value):
    """Convert a time-of-day (datetime.time or 'HH:MM:SS' text) to minutes after midnight."""
    if pd.isna(value):
        return np.nan
    if hasattr(value, "hour"):
        return value.hour * 60 + value.minute
    parts = str(value).strip().split(":")
    return int(parts[0]) * 60 + int(parts[1])


def standardise_columns(raw):
    df = pd.DataFrame()
    df["raw_row_id"] = raw["raw_row_id"]
    df["origin"] = raw["origin"].str.strip()
    df["date"] = pd.to_datetime(raw["Date"]).dt.normalize()

    # Destination city: remove non-breaking spaces, trim, fix spelling variants
    city = raw["City"].astype(str).str.replace("\xa0", " ", regex=False).str.strip()
    df["destination"] = city.replace(CITY_FIXES)

    # Flight number: upper case, no spaces
    df["flight_number"] = (
        raw["Flight Number"].astype(str).str.upper().str.replace(" ", "", regex=False)
    )

    # Status was typed in several cases: "Cancelled", "CANCELLED", "cancelled" ...
    df["status_raw"] = raw["Status"].astype(str).str.strip()
    df["status"] = df["status_raw"].str.title()

    df["scheduled_min"] = raw["Scheduled Time"].map(time_to_minutes)
    df["actual_min"] = raw["Departure Time"].map(time_to_minutes)
    return df


# --------------------------------------------------------------------------
# Step 3: delay calculation
# --------------------------------------------------------------------------
def compute_delay(scheduled_min, actual_min):
    """
    Departure delay in minutes = actual - scheduled.

    Problem: the data stores only clock times, not the date of the actual
    departure. A flight scheduled at 23:50 that leaves at 00:20 gives
    actual - scheduled = 20 - 1430 = -1410, although it was 30 min late.

    Rule used: a flight cannot plausibly leave more than 2 hours early, so
    we shift the raw difference by whole days (1440 min) until it lies in
    [-120, +1320) minutes, i.e. between 2 h early and 22 h late.
    """
    diff = actual_min - scheduled_min
    low = config.EARLIEST_PLAUSIBLE_MIN
    # ((diff - low) mod 1440) + low   puts every value into [low, low + 1440)
    return ((diff - low) % 1440) + low


# --------------------------------------------------------------------------
# Main cleaning routine
# --------------------------------------------------------------------------
def clean(raw):
    log = {"raw_rows": int(len(raw))}
    excluded_parts = []

    df = standardise_columns(raw)

    # Exact duplicates (every column identical) ---------------------------
    cols = ["origin", "date", "destination", "flight_number", "status",
            "scheduled_min", "actual_min"]
    exact_dup = df.duplicated(subset=cols, keep="first")
    log["exact_duplicates_removed"] = int(exact_dup.sum())
    excluded_parts.append(df[exact_dup].assign(exclusion_reason="exact duplicate"))
    df = df[~exact_dup]

    # Non-scheduled movements (charters, registrations, call signs) -------
    is_scheduled = df["flight_number"].str.match(SCHEDULED_FLIGHT_PATTERN)
    log["non_scheduled_movements_set_aside"] = int((~is_scheduled).sum())
    excluded_parts.append(
        df[~is_scheduled].assign(exclusion_reason="non-standard flight number (charter/private)")
    )
    df = df[is_scheduled].copy()

    df["airline_code"] = df["flight_number"].str.split("-").str[0]

    # Emirates / flydubai codeshares ---------------------------------------
    # Emirates sells seats on many flydubai flights under its own number
    # (EK-2xxx). The board then lists the SAME aircraft twice: once as FZ and
    # once as EK, with identical times, destination and status.
    # We keep the operating carrier (FZ) and drop the duplicate EK listing.
    match_cols = ["origin", "date", "scheduled_min", "destination", "actual_min", "status"]
    fz_keys = df.loc[df["airline_code"] == "FZ", match_cols].drop_duplicates()
    ek_rows = df[df["airline_code"] == "EK"].reset_index()
    ek_matched = ek_rows.merge(fz_keys, on=match_cols, how="inner")["index"]
    codeshare_mask = df.index.isin(ek_matched)
    log["ek_fz_codeshares_removed"] = int(codeshare_mask.sum())
    excluded_parts.append(
        df[codeshare_mask].assign(exclusion_reason="EK codeshare of an FZ flight already listed")
    )
    df = df[~codeshare_mask].copy()

    # Retimed flights listed twice ------------------------------------------
    # Sometimes a flight appears twice on the same day: once at its original
    # time (often marked "Cancelled") and again at a NEW scheduled time when
    # it actually left. Treating both as separate flights would count a fake
    # cancellation AND hide the real delay. Rules for each (origin, date,
    # flight_number) group with 2+ rows:
    #   * if all departed rows share one actual time (or there is only one
    #     departed row): merge into ONE departed flight, keeping the EARLIEST
    #     scheduled time, so the delay is measured from the original plan;
    #   * if every row is cancelled: keep one cancelled row;
    #   * otherwise (two different real departures): keep all rows unchanged.
    key = ["origin", "date", "flight_number"]
    group_size = df.groupby(key)["raw_row_id"].transform("size")
    singles = df[group_size == 1].copy()
    singles["was_retimed"] = False
    multi = df[group_size > 1]

    merged_rows, dropped_ids = [], []
    for _, grp in multi.groupby(key):
        departed = grp[(grp["status"] == "Departed") & grp["actual_min"].notna()]
        grp_sorted = grp.sort_values("scheduled_min")
        if len(departed) >= 1 and departed["actual_min"].nunique() == 1:
            row = departed.iloc[0].copy()
            row["scheduled_min"] = grp_sorted["scheduled_min"].iloc[0]
            row["was_retimed"] = True
            merged_rows.append(row)
            dropped_ids += [i for i in grp["raw_row_id"] if i != row["raw_row_id"]]
        elif (grp["status"] == "Cancelled").all():
            row = grp_sorted.iloc[0].copy()
            row["was_retimed"] = False
            merged_rows.append(row)
            dropped_ids += [i for i in grp["raw_row_id"] if i != row["raw_row_id"]]
        else:
            keep = grp.copy()
            keep["was_retimed"] = False
            merged_rows.extend([r for _, r in keep.iterrows()])

    multi_clean = pd.DataFrame(merged_rows)
    df = pd.concat([singles, multi_clean], ignore_index=True)
    retime_dropped = multi[multi["raw_row_id"].isin(dropped_ids)]
    log["retimed_duplicate_rows_merged"] = int(len(retime_dropped))
    log["flights_marked_retimed"] = int(df["was_retimed"].sum())
    excluded_parts.append(
        retime_dropped.assign(exclusion_reason="second listing of a retimed flight (merged)")
    )

    # Operational outcome ---------------------------------------------------
    # Departed  -> has an actual time, delay can be measured
    # Cancelled -> kept as its own outcome (NOT a zero delay)
    # Unknown   -> "Expected" (no final status when data was collected) or
    #              "Departed" with no actual time: delay cannot be measured
    outcome = np.where(
        df["status"].eq("Cancelled"), "Cancelled",
        np.where(df["status"].eq("Departed") & df["actual_min"].notna(), "Departed", "Unknown"),
    )
    df["outcome"] = outcome
    log["outcome_counts"] = df["outcome"].value_counts().to_dict()

    # Consistency check: a cancelled flight must not have a departure time
    bad = (df["outcome"] == "Cancelled") & df["actual_min"].notna()
    log["cancelled_with_departure_time"] = int(bad.sum())

    # Data-quality flag: some flight numbers are listed 10+ times at an
    # airport but NEVER departed in 15 months (e.g. EK-605 at Karachi).
    # They may be schedule placeholders rather than real cancellations.
    # We keep them (and report results with and without them).
    grp = df.groupby(["origin", "flight_number"])["outcome"]
    listings = grp.transform("size")
    departures = grp.transform(lambda s: (s == "Departed").sum())
    df["never_departed_listing"] = (departures == 0) & (listings >= 10)
    log["never_departed_listing_rows_flagged"] = int(df["never_departed_listing"].sum())

    # Delay ------------------------------------------------------------------
    df["dep_delay_min"] = np.where(
        df["outcome"] == "Departed",
        compute_delay(df["scheduled_min"], df["actual_min"]),
        np.nan,
    )
    raw_diff = df["actual_min"] - df["scheduled_min"]
    df["crossed_midnight"] = (df["outcome"] == "Departed") & (raw_diff != df["dep_delay_min"])

    # Outlier FLAGS (nothing is deleted) --------------------------------------
    df["is_extreme_delay"] = df["dep_delay_min"] >= config.EXTREME_DELAY_MIN
    df["is_early_over_30"] = df["dep_delay_min"] < -30
    log["extreme_delays_flagged"] = int(df["is_extreme_delay"].sum())
    log["early_over_30_flagged"] = int(df["is_early_over_30"].sum())
    log["crossed_midnight"] = int(df["crossed_midnight"].sum())

    # Times as readable HH:MM text
    df["scheduled_time"] = df["scheduled_min"].map(lambda m: f"{int(m)//60:02d}:{int(m)%60:02d}")
    df["actual_time"] = df["actual_min"].map(
        lambda m: "" if pd.isna(m) else f"{int(m)//60:02d}:{int(m)%60:02d}"
    )

    df = df.sort_values(["date", "origin", "scheduled_min", "flight_number"]).reset_index(drop=True)
    excluded = pd.concat(excluded_parts, ignore_index=True)
    log["clean_rows"] = int(len(df))
    log["excluded_rows"] = int(len(excluded))
    return df, excluded, log


def validate(df, log):
    """Final checks. Raises an error if something is wrong."""
    assert log["clean_rows"] + log["excluded_rows"] == log["raw_rows"], "row accounting mismatch"
    assert df["outcome"].isin(["Departed", "Cancelled", "Unknown"]).all()
    dep = df[df["outcome"] == "Departed"]
    assert dep["dep_delay_min"].notna().all(), "departed flight without delay"
    assert dep["dep_delay_min"].between(config.EARLIEST_PLAUSIBLE_MIN,
                                        config.LATEST_PLAUSIBLE_MIN - 1).all()
    assert df.loc[df["outcome"] != "Departed", "dep_delay_min"].isna().all()
    assert df["scheduled_min"].between(0, 1439).all()
    assert df["date"].notna().all()
    print("Validation passed: every raw row is either in the clean file or in the excluded file.")


def main():
    config.make_folders()
    print(f"Reading {config.RAW_DATA_FILE.name} ...")
    raw = load_raw_data()
    df, excluded, log = clean(raw)
    validate(df, log)

    out_cols = ["raw_row_id", "origin", "date", "destination", "flight_number", "airline_code",
                "scheduled_time", "actual_time", "scheduled_min", "actual_min", "status_raw",
                "outcome", "dep_delay_min", "crossed_midnight", "is_extreme_delay",
                "is_early_over_30", "was_retimed", "never_departed_listing"]
    df[out_cols].to_csv(config.CLEAN_FILE, index=False)
    excluded.to_csv(config.EXCLUDED_FILE, index=False)
    with open(config.CLEANING_LOG_FILE, "w") as f:
        json.dump(log, f, indent=2, default=str)

    print(json.dumps(log, indent=2, default=str))
    print(f"Saved {config.CLEAN_FILE}")


if __name__ == "__main__":
    main()
