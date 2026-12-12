"""
eda.py
------
Exploratory data analysis: summary statistics, comparison tables and every
chart used in the report. Charts go to outputs/figures/, tables to
outputs/tables/, and the headline numbers to outputs/tables/summary_stats.json.

Run from the project root (after data_cleaning.py and feature_engineering.py):
    python src/eda.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parent))
import config  # noqa: E402

# ---------------------------------------------------------------------------
# Chart style: one consistent, colour-blind-checked palette for every figure
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
YELLOW, MAGENTA, GREEN, VIOLET, RED = "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
GREY = "#8a8a8a"
TEXT = "#191919"
# Fixed colour per origin airport, so an airport has the same colour in every chart
AIRPORT_COLORS = {"Islamabad": BLUE, "Karachi": ORANGE, "Lahore": AQUA,
                  "Multan": YELLOW, "Peshawar": VIOLET}
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#efefef", "#c62f30"])

MIN_FLIGHTS_AIRLINE = 300   # airlines with fewer flights are left out of rankings
MIN_FLIGHTS_ROUTE = 300


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 10.5,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "legend.frameon": False,
    })


def save(fig, name):
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    note = getattr(fig, "_source_note", None)
    if note:  # source note sits below everything, so it never overlaps axis labels
        fig.text(0.01, -0.01, note, fontsize=7.5, color="#777777", va="top", ha="left")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {path.relative_to(config.PROJECT_ROOT)}")


def source_note(ax, extra=""):
    note = "Source: Open Data Pakistan – Pakistan Flight Monitor (PCAA departure boards), 31 Mar 2024 – 29 Jun 2025"
    ax.figure._source_note = note + (f"\n{extra}" if extra else "")


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def load_features():
    df = pd.read_csv(config.FEATURES_FILE, parse_dates=["date", "scheduled_datetime"])
    return df


def group_summary(df, by, min_flights=0):
    """Flights, cancellation rate, delay rate and delay statistics per group."""
    dep = df[df["outcome"] == "Departed"]
    total = df.groupby(by).size().rename("scheduled_flights")
    cancelled = df.groupby(by)["is_cancelled"].sum().rename("cancelled")
    departed = dep.groupby(by).size().rename("departed")
    stats = dep.groupby(by)["dep_delay_min"].agg(
        mean_delay_min="mean", median_delay_min="median", std_delay_min="std")
    delayed = dep.groupby(by)["is_delayed_15"].mean().rename("delay_rate")
    out = pd.concat([total, departed, cancelled, delayed, stats], axis=1).fillna(0)
    out["cancellation_rate"] = out["cancelled"] / out["scheduled_flights"]
    out["on_time_rate"] = 1 - out["delay_rate"]
    out = out[out["scheduled_flights"] >= min_flights]
    return out.sort_values("scheduled_flights", ascending=False)


def overall_statistics(df):
    dep = df[df["outcome"] == "Departed"]
    delay = dep["dep_delay_min"]
    mode_value = delay.mode().iloc[0]
    q = delay.quantile([0.25, 0.5, 0.75])
    excl = df[~df["never_departed_listing"]]
    stats = {
        "date_first": str(df["date"].min().date()),
        "date_last": str(df["date"].max().date()),
        "days_with_data": int(df["date"].nunique()),
        "origin_airports": sorted(df["origin"].unique().tolist()),
        "destinations": int(df["destination"].nunique()),
        "airline_codes": int(df["airline_code"].nunique()),
        "flight_numbers": int(df["flight_number"].nunique()),
        "total_scheduled_flights": int(len(df)),
        "departed": int((df["outcome"] == "Departed").sum()),
        "cancelled": int((df["outcome"] == "Cancelled").sum()),
        "unknown_outcome": int((df["outcome"] == "Unknown").sum()),
        "cancellation_rate": float(df["is_cancelled"].mean()),
        "cancellation_rate_excl_never_departed_listings": float(excl["is_cancelled"].mean()),
        "delayed_15_count": int(dep["is_delayed_15"].sum()),
        "on_time_count": int((dep["is_delayed_15"] == 0).sum()),
        "delay_rate_15": float(dep["is_delayed_15"].mean()),
        "delay_mean_min": float(delay.mean()),
        "delay_median_min": float(delay.median()),
        "delay_mode_min": float(mode_value),
        "delay_std_min": float(delay.std()),
        "delay_min_min": float(delay.min()),
        "delay_max_min": float(delay.max()),
        "delay_q1_min": float(q[0.25]),
        "delay_q3_min": float(q[0.75]),
        "delay_iqr_min": float(q[0.75] - q[0.25]),
        "delay_mean_trimmed_1pct_min": float(delay[delay.between(delay.quantile(0.01), delay.quantile(0.99))].mean()),
        "extreme_delays_6h_plus": int(dep["is_extreme_delay"].sum()),
        "early_over_30": int(dep["is_early_over_30"].sum()),
        "share_departed_early": float((delay < 0).mean()),
        "domestic_share": float(df["is_domestic"].mean()),
    }
    return stats


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def fig_delay_histogram(df):
    dep = df[df["outcome"] == "Departed"]
    d = dep["dep_delay_min"]
    shown = d.clip(-60, 300)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(shown, bins=np.arange(-60, 305, 5), color=BLUE, edgecolor="white", linewidth=0.6)
    ax.axvline(config.DELAY_THRESHOLD_MIN, color=TEXT, linestyle="--", linewidth=1.2)
    ax.text(config.DELAY_THRESHOLD_MIN + 4, ax.get_ylim()[1] * 0.93, "15-min delay threshold", fontsize=9)
    ax.axvline(d.median(), color=ORANGE, linewidth=1.6)
    ax.text(d.median() + 4, ax.get_ylim()[1] * 0.83, f"median = {d.median():.0f} min",
            fontsize=9, color=TEXT)
    ax.set_title("Distribution of departure delays (all departed flights)")
    ax.set_xlabel("Departure delay (minutes; values beyond −60 / +300 are grouped at the edges)")
    ax.set_ylabel("Number of flights")
    source_note(ax, f"n = {len(d):,} departed flights. Negative values = left before schedule.")
    save(fig, "01_delay_distribution_histogram.png")


def fig_airport_boxplot(df):
    dep = df[df["outcome"] == "Departed"]
    order = dep.groupby("origin")["dep_delay_min"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=dep, x="origin", y="dep_delay_min", order=order, hue="origin",
                palette=AIRPORT_COLORS, showfliers=False, width=0.5, linewidth=1.1, ax=ax,
                legend=False)
    ax.axhline(config.DELAY_THRESHOLD_MIN, color=TEXT, linestyle="--", linewidth=1)
    ax.set_title("Departure delay spread by origin airport")
    ax.set_xlabel("Origin airport")
    ax.set_ylabel("Departure delay (minutes)")
    source_note(ax, "Boxes = middle 50% of flights, line = median, whiskers = 1.5×IQR. "
                    "Outliers hidden for readability (they remain in all statistics).")
    save(fig, "02_airport_delay_boxplot.png")


def fig_airport_comparison(airport):
    a = airport.sort_values("delay_rate")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    colors = [AIRPORT_COLORS[x] for x in a.index]
    for ax, col, title in [(axes[0], "delay_rate", "Share of departures delayed 15+ min"),
                           (axes[1], "cancellation_rate", "Share of scheduled flights cancelled")]:
        bars = ax.barh(a.index, a[col], color=colors, height=0.6)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in a[col]], padding=3, fontsize=9)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("Percent of flights")
        ax.set_xlim(0, max(a[col]) * 1.2)
    axes[0].set_ylabel("Origin airport")
    fig.suptitle("Airport comparison: delays and cancellations", fontweight="bold", fontsize=13)
    source_note(axes[0])
    save(fig, "03_airport_comparison.png")


def fig_airline_rates(airline):
    a = airline.copy()
    a["label"] = a["airline_name"]
    for col, fname, title, color in [
        ("delay_rate", "04_airline_delay_rate.png", "Share of departures delayed 15+ min, by airline", BLUE),
        ("cancellation_rate", "05_airline_cancellation_rate.png", "Cancellation rate by airline", ORANGE),
    ]:
        s = a.sort_values(col)
        fig, ax = plt.subplots(figsize=(10, 7))
        bars = ax.barh(s["label"], s[col], color=color, height=0.65)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in s[col]], padding=3, fontsize=8.5)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlim(0, s[col].max() * 1.15)
        ax.set_title(title)
        ax.set_xlabel("Percent of flights")
        ax.set_ylabel("Airline")
        source_note(ax, f"Airlines with at least {MIN_FLIGHTS_AIRLINE} scheduled departures from the 5 airports.")
        save(fig, fname)


def fig_airline_boxplot(df, airline):
    dep = df[(df["outcome"] == "Departed") & df["airline_code"].isin(airline.index)]
    order = dep.groupby("airline_name")["dep_delay_min"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.boxplot(data=dep, y="airline_name", x="dep_delay_min", order=order, color="#9dc8f7",
                showfliers=False, width=0.55, linewidth=1, ax=ax)
    ax.axvline(config.DELAY_THRESHOLD_MIN, color=TEXT, linestyle="--", linewidth=1)
    ax.set_title("Departure delay spread by airline")
    ax.set_xlabel("Departure delay (minutes)")
    ax.set_ylabel("Airline")
    source_note(ax, "Outliers hidden for readability; sorted by median delay.")
    save(fig, "06_airline_delay_boxplot.png")


def fig_monthly(monthly):
    m = monthly.sort_index().drop(index="2024-03", errors="ignore")  # only 1 day of data
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    x = np.arange(len(m))
    axes[0].plot(x, m["delay_rate"], color=BLUE, marker="o", linewidth=2, markersize=6)
    axes[0].set_ylabel("Delayed 15+ min (%)")
    axes[0].set_title("Share of departures delayed 15+ minutes, by month")
    axes[1].plot(x, m["cancellation_rate"], color=ORANGE, marker="o", linewidth=2, markersize=6)
    axes[1].set_ylabel("Cancelled (%)")
    axes[1].set_title("Share of scheduled flights cancelled, by month")
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0, None)
    axes[1].set_xticks(x, m.index, rotation=45)
    axes[1].set_xlabel("Month")
    source_note(axes[1], "Mar 2024 (one day of data, 31 Mar) omitted.")
    save(fig, "07_monthly_trends.png")


def fig_weekday(weekday):
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    w = weekday.reindex(order)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(w.index, w["delay_rate"], color=BLUE, width=0.6)
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in w["delay_rate"]], padding=3, fontsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, w["delay_rate"].max() * 1.15)
    ax.set_title("Share of departures delayed 15+ minutes, by day of week")
    ax.set_xlabel("Day of week (scheduled departure date)")
    ax.set_ylabel("Delayed 15+ min (%)")
    source_note(ax)
    save(fig, "08_weekday_delay_rate.png")


def fig_hour(hourly):
    h = hourly.reindex(range(24))
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(h.index, h["delay_rate"], color=BLUE, marker="o", linewidth=2, markersize=5)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].set_ylabel("Delayed 15+ min (%)")
    axes[0].set_title("Delay rate by scheduled departure hour")
    axes[1].bar(h.index, h["scheduled_flights"], color="#9dc8f7", width=0.7)
    axes[1].set_ylabel("Scheduled flights")
    axes[1].set_title("Number of scheduled departures by hour", fontsize=11)
    axes[1].set_xticks(range(24))
    axes[1].set_xlabel("Scheduled departure hour (local time, 0 = midnight)")
    source_note(axes[1])
    save(fig, "09_departure_hour_analysis.png")


def fig_airport_airline_heatmap(df, airline):
    top = airline.head(10).index
    dep = df[(df["outcome"] == "Departed") & df["airline_code"].isin(top)]
    rate = dep.pivot_table(index="airline_name", columns="origin", values="is_delayed_15", aggfunc="mean")
    count = dep.pivot_table(index="airline_name", columns="origin", values="is_delayed_15", aggfunc="size")
    rate = rate.where(count >= 100)   # hide cells with too few flights to be reliable
    rate = rate.loc[rate.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    sns.heatmap(rate, annot=True, fmt=".0%", cmap=SEQ_BLUE, vmin=0, vmax=1, linewidths=2,
                linecolor="white", cbar_kws={"label": "Delayed 15+ min (%)", "format": PercentFormatter(1.0)},
                ax=ax, annot_kws={"fontsize": 9})
    ax.set_title("Delay rate by airline and origin airport")
    ax.set_xlabel("Origin airport")
    ax.set_ylabel("Airline (10 largest by flights)")
    source_note(ax, "Blank cell = fewer than 100 departures for that airline at that airport.")
    save(fig, "10_airport_airline_heatmap.png")


def fig_routes(route):
    r = route.sort_values("delay_rate").tail(15)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    bars = ax.barh(r.index, r["delay_rate"], color=BLUE, height=0.65)
    ax.bar_label(bars, labels=[f"{v:.0%}  ({int(n):,} flights)" for v, n in zip(r["delay_rate"], r["departed"])],
                 padding=3, fontsize=8.5)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, 1.05)
    ax.set_title("15 routes with the highest delay rate")
    ax.set_xlabel("Departures delayed 15+ min (%)")
    ax.set_ylabel("Route (origin → destination)")
    source_note(ax, f"Routes with at least {MIN_FLIGHTS_ROUTE} scheduled departures.")
    save(fig, "11_route_delay_rate.png")


def fig_cancellations(df):
    m = df.groupby(["year_month", "origin"])["is_cancelled"].mean().unstack()
    m = m.drop(index="2024-03", errors="ignore")
    fig, ax = plt.subplots(figsize=(11, 5))
    for origin in m.columns:
        ax.plot(m.index, m[origin], marker="o", markersize=5, linewidth=2,
                color=AIRPORT_COLORS[origin], label=origin)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Monthly cancellation rate by origin airport")
    ax.set_xlabel("Month")
    ax.set_ylabel("Scheduled flights cancelled (%)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Origin airport", ncol=5, loc="upper left")
    source_note(ax, "Mar 2024 (one day only) omitted.")
    save(fig, "12_cancellation_by_airport_month.png")


def fig_correlation(df):
    dep = df[df["outcome"] == "Departed"]
    cols = {"sched_hour": "Scheduled hour", "day_of_week": "Day of week", "month": "Month",
            "is_weekend": "Weekend", "is_domestic": "Domestic flight",
            "is_pakistani_airline": "Pakistani airline", "dep_delay_min": "Delay (min)",
            "is_delayed_15": "Delayed 15+"}
    corr = dep[list(cols)].rename(columns=cols).corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=DIVERGING, vmin=-1, vmax=1, center=0,
                linewidths=2, linecolor="white", cbar_kws={"label": "Spearman correlation"}, ax=ax,
                annot_kws={"fontsize": 9})
    ax.set_title("Correlation between flight features and delay")
    source_note(ax, "Spearman rank correlation (robust to the skewed delay values).")
    save(fig, "13_correlation_heatmap.png")
    return corr


def fig_domestic(df):
    t = group_summary(df, "flight_type")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, title in [(axes[0], "delay_rate", "Delayed 15+ min"),
                           (axes[1], "cancellation_rate", "Cancelled")]:
        bars = ax.bar(t.index, t[col], color=[BLUE, ORANGE], width=0.5)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in t[col]], padding=3)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0, t[col].max() * 1.2)
        ax.set_title(title, fontsize=11.5)
        ax.set_ylabel("Percent of flights")
        ax.set_xlabel("Flight type")
    fig.suptitle("Domestic vs international departures", fontweight="bold", fontsize=13)
    source_note(axes[0])
    save(fig, "14_domestic_vs_international.png")
    return t


def fig_delay_categories(df):
    dep = df[df["outcome"] == "Departed"]
    order = ["Early", "On time (0-14 min)", "15-59 min", "1-3 hours", "3+ hours"]
    share = pd.crosstab(dep["origin"], dep["delay_category"], normalize="index")[order]
    share = share.loc[share[["15-59 min", "1-3 hours", "3+ hours"]].sum(axis=1).sort_values().index]
    colors = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    left = np.zeros(len(share))
    for cat, color in zip(order, colors):
        ax.barh(share.index, share[cat], left=left, color=color, label=cat, height=0.6,
                edgecolor="white", linewidth=2)
        for i, (l, v) in enumerate(zip(left, share[cat])):
            if v >= 0.06:
                ax.text(l + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8.5,
                        color="white" if cat in order[2:] else TEXT)
        left += share[cat].values
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, 1)
    ax.set_title("How late do departures leave? Delay bands by origin airport")
    ax.set_xlabel("Share of departed flights")
    ax.set_ylabel("Origin airport")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.17), title="Delay band")
    ax.grid(False)
    source_note(ax)
    save(fig, "15_delay_bands_by_airport.png")


# ---------------------------------------------------------------------------
def main():
    config.make_folders()
    set_style()
    df = load_features()
    print(f"Loaded {len(df):,} flights")

    stats = overall_statistics(df)
    airport = group_summary(df, "origin")
    airline = group_summary(df, "airline_code", MIN_FLIGHTS_AIRLINE)
    names = df.drop_duplicates("airline_code").set_index("airline_code")["airline_name"]
    airline.insert(0, "airline_name", names.reindex(airline.index))
    monthly = group_summary(df, "year_month")
    weekday = group_summary(df, "day_name")
    hourly = group_summary(df, "sched_hour")
    tod = group_summary(df, "time_of_day")
    route = group_summary(df, "route", MIN_FLIGHTS_ROUTE)
    flight_type = group_summary(df, "flight_type")
    airport_excl = group_summary(df[~df["never_departed_listing"]], "origin")

    # Extreme-delay investigation: who has the 6h+ delays?
    dep = df[df["outcome"] == "Departed"]
    extreme = (dep.groupby("airline_name")["is_extreme_delay"]
               .agg(extreme_delays="sum", share="mean")
               .sort_values("extreme_delays", ascending=False))

    tables = {"airport_summary": airport, "airline_summary": airline, "monthly_summary": monthly,
              "weekday_summary": weekday, "hourly_summary": hourly, "time_of_day_summary": tod,
              "route_summary": route, "flight_type_summary": flight_type,
              "airport_summary_excl_never_departed": airport_excl, "extreme_delays_by_airline": extreme}
    for name, table in tables.items():
        table.to_csv(config.TABLES_DIR / f"{name}.csv")

    # Answers to the project questions that we can compute directly
    stats["airport_most_delays_rate"] = airport["delay_rate"].idxmax()
    stats["airport_most_delays_count"] = (dep.groupby("origin")["is_delayed_15"].sum()).idxmax()
    stats["airline_highest_delay_rate"] = airline["delay_rate"].idxmax()
    stats["month_highest_delay_rate"] = monthly.drop(index="2024-03")["delay_rate"].idxmax()
    stats["weekday_highest_delay_rate"] = weekday["delay_rate"].idxmax()
    stats["weekday_lowest_delay_rate"] = weekday["delay_rate"].idxmin()
    stats["hour_highest_delay_rate"] = int(hourly[hourly["scheduled_flights"] >= 500]["delay_rate"].idxmax())
    stats["hour_lowest_delay_rate"] = int(hourly[hourly["scheduled_flights"] >= 500]["delay_rate"].idxmin())
    stats["route_highest_delay_rate"] = route["delay_rate"].idxmax()

    with open(config.TABLES_DIR / "summary_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("Drawing charts ...")
    fig_delay_histogram(df)
    fig_airport_boxplot(df)
    fig_airport_comparison(airport)
    fig_airline_rates(airline)
    fig_airline_boxplot(df, airline)
    fig_monthly(monthly)
    fig_weekday(weekday)
    fig_hour(hourly)
    fig_airport_airline_heatmap(df, airline)
    fig_routes(route)
    fig_cancellations(df)
    corr = fig_correlation(df)
    corr.to_csv(config.TABLES_DIR / "correlation_matrix.csv")
    fig_domestic(df)
    fig_delay_categories(df)

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
