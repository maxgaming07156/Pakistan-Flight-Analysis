"""
evaluation.py
-------------
Helper functions to measure and plot model performance. Used by
train_model.py and the machine-learning notebook.

Key metrics (for the class "Delayed 15+ min"):
  * Accuracy  - share of all predictions that are correct.
  * Precision - of the flights we PREDICT as delayed, how many really were.
  * Recall    - of the flights that REALLY were delayed, how many we caught.
  * F1-score  - harmonic mean of precision and recall (balances the two).
  * ROC-AUC   - probability that the model gives a randomly chosen delayed
                flight a higher risk score than a randomly chosen on-time
                flight. 0.5 = random guessing, 1.0 = perfect ranking.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             mean_absolute_error, precision_score, recall_score, roc_auc_score,
                             roc_curve)

sys.path.append(str(Path(__file__).resolve().parent))
import config  # noqa: E402
from eda import BLUE, ORANGE, AQUA, YELLOW, GREY, TEXT, SEQ_BLUE, set_style, save  # noqa: E402

MODEL_COLORS = {"Logistic Regression": BLUE, "Decision Tree": ORANGE,
                "Random Forest": AQUA, "Baseline (always 'Delayed')": GREY}


def classification_metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_prob)) > 1 else 0.5,
        "brier_score": brier_score_loss(y_true, y_prob),
    }


def regression_metrics(y_true, y_pred):
    err = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    return {"mae_min": mean_absolute_error(y_true, y_pred),
            "median_abs_error_min": float(np.median(err)),
            "share_within_15_min": float((err <= 15).mean())}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_confusion_matrices(results, y_true, file_name="17_confusion_matrices.png"):
    set_style()
    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.3))
    for ax, name in zip(np.atleast_1d(axes), names):
        cm = confusion_matrix(y_true, results[name]["y_pred"])
        share = cm / cm.sum()
        ax.imshow(share, cmap=SEQ_BLUE, vmin=0, vmax=0.6)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({share[i, j]:.1%})", ha="center", va="center",
                        fontsize=10, color="white" if share[i, j] > 0.2 else TEXT, fontweight="bold")
        ax.set_xticks([0, 1], ["On time", "Delayed"])
        ax.set_yticks([0, 1], ["On time", "Delayed"])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title(name, fontsize=11.5)
        ax.grid(False)
    fig.suptitle("Confusion matrices on the test period (Mar–Jun 2025)", fontweight="bold", fontsize=13)
    save(fig, file_name)


def plot_roc_curves(results, y_true, file_name="18_roc_curves.png"):
    set_style()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(y_true, r["y_prob"])
        ax.plot(fpr, tpr, linewidth=2, color=MODEL_COLORS.get(name, YELLOW),
                label=f"{name} (AUC = {roc_auc_score(y_true, r['y_prob']):.3f})")
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1, label="Random guess (AUC = 0.5)")
    ax.set_xlabel("False positive rate (on-time flights wrongly flagged)")
    ax.set_ylabel("True positive rate (delayed flights caught)")
    ax.set_title("ROC curves on the test period")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, file_name)


def plot_model_comparison(table, file_name="16_model_comparison.png"):
    set_style()
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / len(table)
    x = np.arange(len(metrics))
    for i, (name, row) in enumerate(table.iterrows()):
        bars = ax.bar(x + i * width - 0.4 + width / 2, row[metrics], width * 0.9,
                      color=MODEL_COLORS.get(name, YELLOW), label=name)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in row[metrics]], fontsize=7.5, padding=2)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (0 – 1, higher is better)")
    ax.set_xlabel("Metric (positive class = Delayed 15+ min)")
    ax.set_title("Model comparison on the test period (Mar–Jun 2025)")
    ax.legend(ncol=len(table), loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=9)
    save(fig, file_name)


def plot_feature_importance(importance, file_name="19_feature_importance.png"):
    set_style()
    imp = importance.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(imp["label"], imp["importance_mean"], xerr=imp["importance_std"], color=BLUE,
            height=0.6, error_kw={"ecolor": GREY, "capsize": 3})
    ax.set_xlabel("Drop in ROC-AUC when the feature is randomly shuffled")
    ax.set_ylabel("Input feature")
    ax.set_title("Which inputs matter most? (permutation importance, best model)")
    ax.figure._source_note = "Computed on the test period. Error bars = standard deviation over 5 shuffles."
    save(fig, file_name)


def plot_calibration(results, y_true, file_name="20_probability_calibration.png"):
    """Predicted delay probability vs the share of flights that were actually delayed."""
    set_style()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, r in results.items():
        if name.startswith("Baseline"):
            continue
        frac, mean_pred = calibration_curve(y_true, r["y_prob"], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", markersize=6, linewidth=2,
                color=MODEL_COLORS.get(name, YELLOW), label=name)
    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1, label="Perfectly calibrated")
    ax.set_xlabel("Predicted probability of delay (mean of bin)")
    ax.set_ylabel("Actual share of flights delayed 15+ min")
    ax.set_title("Predicted vs actual delay rate (calibration)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=9)
    ax.figure._source_note = "Test flights grouped into 10 equal-size bins by predicted probability."
    save(fig, file_name)


def plot_predicted_vs_actual_minutes(y_true, y_pred, baseline_pred, file_name="21_predicted_vs_actual_delay.png"):
    """Group test flights by predicted delay and compare with what really happened."""
    set_style()
    df = pd.DataFrame({"actual": y_true, "pred": y_pred, "base": baseline_pred})
    df["bin"] = pd.qcut(df["pred"], 10, duplicates="drop")
    g = df.groupby("bin", observed=True).agg(pred=("pred", "mean"), actual_median=("actual", "median"),
                                             actual_q1=("actual", lambda s: s.quantile(0.25)),
                                             actual_q3=("actual", lambda s: s.quantile(0.75)))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.fill_between(g["pred"], g["actual_q1"], g["actual_q3"], color="#cce3fd",
                    label="Actual delay, middle 50% of flights")
    ax.plot(g["pred"], g["actual_median"], marker="o", color=BLUE, linewidth=2, markersize=6,
            label="Actual delay, median")
    lim = max(g["pred"].max(), g["actual_median"].max()) * 1.15
    ax.plot([0, lim], [0, lim], color=GREY, linestyle="--", linewidth=1, label="Prediction = actual")
    ax.set_xlabel("Predicted departure delay (minutes, mean of bin)")
    ax.set_ylabel("Actual departure delay (minutes)")
    ax.set_title("Random Forest regressor: predicted vs actual delay minutes\n(test period – not accurate enough to use in the dashboard)", fontsize=11.5)
    ax.legend(loc="upper left", fontsize=9)
    ax.figure._source_note = "Test flights grouped into 10 equal-size bins by predicted delay."
    save(fig, file_name)


def plot_risk_bands(band_table, file_name="22_risk_band_check.png"):
    set_style()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = [AQUA, YELLOW, ORANGE]
    bars = ax.bar(band_table.index, band_table["actual_delay_rate"], color=colors[:len(band_table)], width=0.55)
    ax.bar_label(bars, labels=[f"{r:.0%} delayed\n({int(n):,} flights)" for r, n in
                               zip(band_table["actual_delay_rate"], band_table["flights"])], padding=3, fontsize=9)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Risk category assigned by the model")
    ax.set_ylabel("Actual share delayed 15+ min")
    ax.set_title("Do the risk categories work? (test period)")
    save(fig, file_name)
