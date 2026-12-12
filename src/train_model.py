"""
train_model.py
--------------
Trains and compares three classifiers that predict, BEFORE departure,
whether a flight will leave 15+ minutes late:
    1. Logistic Regression   2. Decision Tree   3. Random Forest
plus a regression model for the expected delay in minutes.

Design decisions (all explained in the report):
  * Only pre-departure information is used as input: origin, destination,
    airline, flight number, scheduled hour, day of week, month, weekend,
    domestic/international. NO actual times, delay values or statuses.
  * Only flights that actually departed are used (a cancelled flight has no
    departure delay). Cancellation risk is shown separately as a historical
    rate in the dashboard.
  * Time-based split: train on flights before 1 Mar 2025, test on
    1 Mar – 29 Jun 2025, so the model is always tested on the "future".
  * Hyper-parameters are tuned with TimeSeriesSplit cross-validation inside
    the training period only (the test period is never looked at).
  * Class imbalance is mild (~55% delayed) and is handled with
    class_weight="balanced".
  * The best model is chosen by ROC-AUC and F1-score, not accuracy.

Run from the project root:
    python src/train_model.py
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

sys.path.append(str(Path(__file__).resolve().parent))
import config  # noqa: E402
import evaluation as ev  # noqa: E402

# ---- Inputs the model may use (all known before departure) -----------------
CATEGORICAL_FEATURES = ["origin", "destination", "airline_code", "flight_number",
                        "sched_hour", "day_of_week", "month"]
BINARY_FEATURES = ["is_weekend", "is_domestic"]
MODEL_FEATURES = CATEGORICAL_FEATURES + BINARY_FEATURES
TARGET = "is_delayed_15"

# Columns that must NEVER be model inputs (checked automatically below)
FORBIDDEN_FEATURES = ["actual_min", "actual_time", "dep_delay_min", "is_delayed_15", "outcome",
                      "status_raw", "is_cancelled", "delay_category", "is_extreme_delay",
                      "is_early_over_30", "crossed_midnight", "was_retimed", "never_departed_listing"]

FEATURE_LABELS = {"origin": "Origin airport", "destination": "Destination", "airline_code": "Airline",
                  "flight_number": "Flight number", "sched_hour": "Scheduled hour",
                  "day_of_week": "Day of week", "month": "Month", "is_weekend": "Weekend",
                  "is_domestic": "Domestic/international"}

# Risk categories from the predicted probability of a 15+ min delay
RISK_BANDS = [(0.0, 0.40, "Low"), (0.40, 0.65, "Medium"), (0.65, 1.01, "High")]

# Minimum number of training departures for a route+airline to be "supported"
MIN_SUPPORT_FLIGHTS = 20


def risk_category(prob):
    for low, high, name in RISK_BANDS:
        if low <= prob < high:
            return name
    return "High"


def make_preprocessor():
    """One-hot encode categories. Values seen fewer than 30 times are grouped
    as 'infrequent'; values never seen in training map to that group too."""
    return ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30),
         CATEGORICAL_FEATURES),
        ("binary", "passthrough", BINARY_FEATURES),
    ])


def model_setups():
    """The three models and the small grid of settings tried for each."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced"),
            {"model__C": [0.1, 1.0]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=config.RANDOM_STATE),
            {"model__max_depth": [8, 14, 20], "model__min_samples_leaf": [20, 60]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, class_weight="balanced", max_features="sqrt",
                                   n_jobs=-1, random_state=config.RANDOM_STATE),
            {"model__max_depth": [20, None], "model__min_samples_leaf": [3, 10]},
        ),
    }


def load_model_data():
    df = pd.read_csv(config.FEATURES_FILE, parse_dates=["date", "scheduled_datetime"])
    dep = df[df["outcome"] == "Departed"].copy()
    dep = dep.sort_values("scheduled_datetime").reset_index(drop=True)
    dep[TARGET] = dep[TARGET].astype(int)
    # make sure category-like numbers are treated as categories
    for col in ["sched_hour", "day_of_week", "month"]:
        dep[col] = dep[col].astype(str)
    return df, dep


def leakage_check():
    overlap = set(MODEL_FEATURES) & set(FORBIDDEN_FEATURES)
    assert not overlap, f"Leakage! post-departure columns used as features: {overlap}"
    print("Leakage check passed: no post-departure information in the model inputs.")


def main():
    config.make_folders()
    leakage_check()
    all_flights, dep = load_model_data()

    test_start = pd.Timestamp(config.TEST_START_DATE)
    train = dep[dep["date"] < test_start]
    test = dep[dep["date"] >= test_start]
    X_train, y_train = train[MODEL_FEATURES], train[TARGET]
    X_test, y_test = test[MODEL_FEATURES], test[TARGET]
    print(f"Train: {len(train):,} flights ({train['date'].min().date()} to {train['date'].max().date()}), "
          f"delayed share {y_train.mean():.1%}")
    print(f"Test : {len(test):,} flights ({test['date'].min().date()} to {test['date'].max().date()}), "
          f"delayed share {y_test.mean():.1%}")

    # ---- Train + tune each classifier ---------------------------------------
    cv = TimeSeriesSplit(n_splits=3)
    results, best_params, cv_scores = {}, {}, {}
    for name, (estimator, grid) in model_setups().items():
        start = time.time()
        pipe = Pipeline([("prep", make_preprocessor()), ("model", estimator)])
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=1)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        prob = best.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        results[name] = {"model": best, "y_prob": prob, "y_pred": pred,
                         **ev.classification_metrics(y_test, pred, prob)}
        best_params[name] = search.best_params_
        cv_scores[name] = search.best_score_
        print(f"{name:20s} CV ROC-AUC={search.best_score_:.3f}  test ROC-AUC={results[name]['roc_auc']:.3f}  "
              f"F1={results[name]['f1']:.3f}  params={search.best_params_}  ({time.time() - start:.0f}s)")

    # Baseline: always predict the majority class seen in training
    majority = int(y_train.mean() >= 0.5)
    base_prob = np.full(len(y_test), y_train.mean())
    base_pred = np.full(len(y_test), majority)
    results["Baseline (always 'Delayed')"] = {"y_prob": base_prob, "y_pred": base_pred,
                                             **ev.classification_metrics(y_test, base_pred, base_prob)}

    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "brier_score"]
    comparison = pd.DataFrame({n: {m: r[m] for m in metric_cols} for n, r in results.items()}).T
    comparison["cv_roc_auc_train"] = pd.Series(cv_scores)
    comparison.to_csv(config.TABLES_DIR / "model_comparison.csv")
    print("\n", comparison.round(3))

    # ---- Choose the best model: highest ROC-AUC, F1 as tie-breaker ----------
    candidates = comparison.drop(index="Baseline (always 'Delayed')")
    best_name = candidates.sort_values(["roc_auc", "f1"], ascending=False).index[0]
    print(f"\nBest model: {best_name}")

    # ---- Plots ----------------------------------------------------------------
    ev.plot_model_comparison(comparison)
    ev.plot_confusion_matrices({k: v for k, v in results.items() if not k.startswith("Baseline")}, y_test)
    ev.plot_roc_curves({k: v for k, v in results.items() if not k.startswith("Baseline")}, y_test)
    ev.plot_calibration(results, y_test)

    # Permutation importance on a sample of the test period (drop in ROC-AUC)
    sample = test.sample(n=min(8000, len(test)), random_state=config.RANDOM_STATE)
    perm = permutation_importance(results[best_name]["model"], sample[MODEL_FEATURES], sample[TARGET],
                                  scoring="roc_auc", n_repeats=5, random_state=config.RANDOM_STATE, n_jobs=1)
    importance = pd.DataFrame({"feature": MODEL_FEATURES, "importance_mean": perm.importances_mean,
                               "importance_std": perm.importances_std})
    importance["label"] = importance["feature"].map(FEATURE_LABELS)
    importance.sort_values("importance_mean", ascending=False).to_csv(
        config.TABLES_DIR / "feature_importance.csv", index=False)
    ev.plot_feature_importance(importance)

    # ---- Risk categories: check that they separate real outcomes -------------
    test_out = test[["date", "origin", "destination", "airline_code", "flight_number",
                     "scheduled_time", "dep_delay_min", TARGET]].copy()
    test_out["pred_prob_delay"] = results[best_name]["y_prob"]
    test_out["risk_category"] = test_out["pred_prob_delay"].map(risk_category)
    bands = (test_out.groupby("risk_category")
             .agg(flights=(TARGET, "size"), actual_delay_rate=(TARGET, "mean"),
                  mean_pred_prob=("pred_prob_delay", "mean"),
                  median_actual_delay_min=("dep_delay_min", "median"))
             .reindex(["Low", "Medium", "High"]))
    bands.to_csv(config.TABLES_DIR / "risk_band_check.csv")
    ev.plot_risk_bands(bands)
    print("\nRisk band check (test period):\n", bands.round(3))

    # ---- Regression: expected delay in minutes --------------------------------
    # Target clipped to [-30, 300] min so a few 6h+ delays don't dominate.
    clip_low, clip_high = -30, 300
    reg = Pipeline([("prep", make_preprocessor()),
                    ("model", RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
                                                    max_features="sqrt", n_jobs=-1,
                                                    random_state=config.RANDOM_STATE))])
    reg.fit(X_train, train["dep_delay_min"].clip(clip_low, clip_high))
    reg_pred = reg.predict(X_test)
    actual = test["dep_delay_min"].values
    # Baselines: (a) overall training median, (b) each flight number's training median
    overall_median = train["dep_delay_min"].median()
    flight_median = train.groupby("flight_number")["dep_delay_min"].median()
    flight_base = test["flight_number"].map(flight_median).fillna(overall_median).values
    reg_results = {
        "Random Forest regressor": ev.regression_metrics(actual, reg_pred),
        "Baseline: overall median": ev.regression_metrics(actual, np.full(len(actual), overall_median)),
        "Baseline: flight's historical median": ev.regression_metrics(actual, flight_base),
    }
    reg_table = pd.DataFrame(reg_results).T
    reg_table.to_csv(config.TABLES_DIR / "regression_comparison.csv")
    print("\nRegression (delay minutes) on test period:\n", reg_table.round(2))
    ev.plot_predicted_vs_actual_minutes(actual, reg_pred, flight_base)
    test_out["pred_delay_min"] = reg_pred
    # Is the regressor good enough to show users? Only if it clearly beats the
    # simple historical median (at least 10% lower mean absolute error).
    reg_mae = reg_results["Random Forest regressor"]["mae_min"]
    base_mae = reg_results["Baseline: flight's historical median"]["mae_min"]
    regression_is_useful = reg_mae <= 0.9 * base_mae
    print(f"Regressor useful for the dashboard? {regression_is_useful} "
          f"(MAE {reg_mae:.1f} vs historical-median MAE {base_mae:.1f} min)")
    test_out.to_csv(config.TABLES_DIR / "test_predictions.csv", index=False)

    # ---- Refit the chosen models on ALL data for the dashboard ----------------
    # The evaluation above is the honest estimate of performance. For the
    # final tool we retrain the same settings on every month available, so
    # predictions use the most recent patterns.
    X_all, y_all = dep[MODEL_FEATURES], dep[TARGET]
    final_clf = results[best_name]["model"]
    final_clf.fit(X_all, y_all)
    joblib.dump(final_clf, config.MODELS_DIR / "delay_classifier.joblib", compress=3)
    old_reg = config.MODELS_DIR / "delay_regressor.joblib"
    if regression_is_useful:
        reg.fit(X_all, dep["dep_delay_min"].clip(clip_low, clip_high))
        joblib.dump(reg, old_reg, compress=3)
    elif old_reg.exists():
        old_reg.unlink()  # never leave an unsuitable model where the dashboard could load it

    # Route + airline combinations the model has enough history for
    support = (dep.groupby(["origin", "destination", "airline_code"]).size()
               .rename("departures").reset_index())
    support["supported"] = support["departures"] >= MIN_SUPPORT_FLIGHTS
    support.to_csv(config.MODELS_DIR / "route_support.csv", index=False)

    metadata = {
        "best_model": best_name,
        "best_params": {k: {p: (None if v is None else v) for p, v in d.items()} for k, d in best_params.items()},
        "features": MODEL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "binary_features": BINARY_FEATURES,
        "target": "Departure delay >= 15 minutes",
        "decision_threshold": 0.5,
        "risk_bands": [{"low": lo, "high": min(hi, 1.0), "name": n} for lo, hi, n in RISK_BANDS],
        "train_period": [str(train["date"].min().date()), str(train["date"].max().date())],
        "test_period": [str(test["date"].min().date()), str(test["date"].max().date())],
        "final_model_trained_on": [str(dep["date"].min().date()), str(dep["date"].max().date())],
        "train_rows": int(len(train)), "test_rows": int(len(test)), "final_rows": int(len(dep)),
        "test_metrics": {k: float(v) for k, v in comparison.loc[best_name].items()},
        "regression_test_metrics": {k: {m: float(x) for m, x in v.items()} for k, v in reg_results.items()},
        "regression_target_clip": [clip_low, clip_high],
        "regression_used_in_dashboard": bool(regression_is_useful),
        "min_support_flights": MIN_SUPPORT_FLIGHTS,
    }
    with open(config.MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nSaved models and metadata to {config.MODELS_DIR}")


if __name__ == "__main__":
    main()
