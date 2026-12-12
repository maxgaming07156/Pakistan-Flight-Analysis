"""
config.py
---------
One place for file paths and project-wide settings, so every script and
notebook uses the same locations. Paths are built relative to this file,
so the project works on any computer (and in Google Colab) without edits.
"""

from pathlib import Path

# Project root = the folder that contains src/, data/, notebooks/ ...
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---- Data -------------------------------------------------------------------
RAW_DATA_FILE = PROJECT_ROOT / "data" / "raw" / "flight-monitoring-data.xlsx"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEAN_FILE = PROCESSED_DIR / "flights_clean.csv"          # after cleaning
FEATURES_FILE = PROCESSED_DIR / "flights_features.csv"    # after feature engineering
EXCLUDED_FILE = PROCESSED_DIR / "excluded_records.csv"    # rows set aside, with reason
CLEANING_LOG_FILE = PROCESSED_DIR / "cleaning_log.json"   # counts for every step

# ---- Outputs ----------------------------------------------------------------
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
MODELS_DIR = PROJECT_ROOT / "models"

# ---- Project definitions ----------------------------------------------------
# A departure is "Delayed" when it leaves 15 minutes or more after schedule.
# This is the standard industry on-time threshold.
DELAY_THRESHOLD_MIN = 15

# The source only stores the clock time of the actual departure (no date).
# We therefore assume every real departure happened between 2 hours BEFORE
# and 22 hours AFTER its scheduled time. See data_cleaning.compute_delay().
EARLIEST_PLAUSIBLE_MIN = -120
LATEST_PLAUSIBLE_MIN = 1320  # 22 hours

# Delays of 6 hours or more are flagged (not removed) as "extreme".
EXTREME_DELAY_MIN = 360

# Time-based split for machine learning:
# train on flights before this date, test on flights on/after it.
TEST_START_DATE = "2025-03-01"

RANDOM_STATE = 42

# Origin airports of interest named in the project brief
FOCUS_AIRPORTS = ["Lahore", "Karachi", "Islamabad"]

AIRPORT_INFO = {
    "Lahore": ("LHE", "Allama Iqbal International Airport"),
    "Karachi": ("KHI", "Jinnah International Airport"),
    "Islamabad": ("ISB", "Islamabad International Airport"),
    "Peshawar": ("PEW", "Bacha Khan International Airport"),
    "Multan": ("MUX", "Multan International Airport"),
}


def make_folders():
    """Create output folders if they do not exist yet."""
    for folder in [PROCESSED_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
