"""
PAKISTAN FLIGHT ANALYTICS – Streamlit dashboard
================================================
Run from the project root:
    streamlit run dashboard/app.py

Requires the pipeline to have been run first (python run_pipeline.py), which
creates data/processed/flights_features.csv and models/.

IMPORTANT: this is a HISTORICAL-DATA-BASED tool. It does not know live flight
statuses. Predictions are statistical estimates learnt from departures between
31 Mar 2024 and 29 Jun 2025 and are never a guarantee.
"""

import json
import sys
from datetime import date, time
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
import config  # noqa: E402

st.set_page_config(page_title="Pakistan Flight Analytics", page_icon="✈️", layout="wide")

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
AIRPORT_COLORS = {"Islamabad": BLUE, "Karachi": ORANGE, "Lahore": AQUA, "Multan": YELLOW, "Peshawar": VIOLET}
RISK_COLORS = {"Low": "#008a17", "Medium": "#b07800", "High": "#c62f30"}
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MIN_FLIGHT_HISTORY = 10   # a flight number needs this many departures to be compared


# ---------------------------------------------------------------------------
# Loading (cached so it only happens once)
# ---------------------------------------------------------------------------
@st.cache_data
def load_flights():
    df = pd.read_csv(config.FEATURES_FILE, parse_dates=["date", "scheduled_datetime"])
    return df


@st.cache_resource
def load_model():
    model = joblib.load(config.MODELS_DIR / "delay_classifier.joblib")
    with open(config.MODELS_DIR / "model_metadata.json") as f:
        meta = json.load(f)
    support = pd.read_csv(config.MODELS_DIR / "route_support.csv")
    regressor = None
    reg_path = config.MODELS_DIR / "delay_regressor.joblib"
    if meta.get("regression_used_in_dashboard") and reg_path.exists():
        regressor = joblib.load(reg_path)
    return model, meta, support, regressor


def check_files():
    missing = [p for p in [config.FEATURES_FILE, config.MODELS_DIR / "delay_classifier.joblib"] if not p.exists()]
    if missing:
        st.error("Required files are missing. Run `python run_pipeline.py` from the project folder first.\n\n"
                 + "\n".join(f"- {m.relative_to(ROOT)}" for m in missing))
        st.stop()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def summarise(df, by):
    """Flights, delay rate, cancellation rate and delay statistics per group."""
    dep = df[df["outcome"] == "Departed"]
    out = pd.DataFrame({
        "Scheduled flights": df.groupby(by).size(),
        "Departed": dep.groupby(by).size(),
        "Cancelled": df.groupby(by)["is_cancelled"].sum(),
        "Delay rate (15+ min)": dep.groupby(by)["is_delayed_15"].mean(),
        "Average delay (min)": dep.groupby(by)["dep_delay_min"].mean(),
        "Median delay (min)": dep.groupby(by)["dep_delay_min"].median(),
    }).fillna(0)
    out["Cancellation rate"] = out["Cancelled"] / out["Scheduled flights"]
    out["On-time rate"] = 1 - out["Delay rate (15+ min)"]
    return out.reset_index()


def pct_format(table, cols):
    return table.style.format({c: "{:.1%}" for c in cols} | {
        "Average delay (min)": "{:.1f}", "Median delay (min)": "{:.0f}",
        "Scheduled flights": "{:,.0f}", "Departed": "{:,.0f}", "Cancelled": "{:,.0f}"})


def bar_chart(data, x, y, color=BLUE, title="", x_title="", y_title="", percent=True, sort="-x", color_field=None):
    enc_x = alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(format=".0%" if percent else "d"))
    chart = alt.Chart(data).mark_bar(cornerRadiusEnd=3, size=18).encode(
        x=enc_x,
        y=alt.Y(f"{y}:N", sort=sort, title=y_title),
        tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:Q", format=".1%" if percent else ".1f")]
                + ([alt.Tooltip("Scheduled flights:Q", format=",")] if "Scheduled flights" in data else []),
    )
    if color_field:
        chart = chart.encode(color=alt.Color(f"{color_field}:N", scale=alt.Scale(
            domain=list(AIRPORT_COLORS), range=list(AIRPORT_COLORS.values())), legend=None))
    else:
        chart = chart.encode(color=alt.value(color))
    return chart.properties(title=title, height=max(160, 28 * len(data)))


def line_chart(data, x, y, title, y_title, color=BLUE, percent=True, color_field=None, x_type="O"):
    base = alt.Chart(data).encode(
        x=alt.X(f"{x}:{x_type}", title=x.replace("_", " ").title()),
        y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(format=".0%" if percent else "d")),
        tooltip=[alt.Tooltip(f"{x}:{x_type}"), alt.Tooltip(f"{y}:Q", format=".1%" if percent else ".1f")]
                + ([alt.Tooltip(f"{color_field}:N")] if color_field else []),
    )
    if color_field:
        colors = alt.Color(f"{color_field}:N", scale=alt.Scale(domain=list(AIRPORT_COLORS),
                                                                range=list(AIRPORT_COLORS.values())))
        chart = base.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=50)).encode(color=colors)
    else:
        chart = base.mark_line(strokeWidth=2, color=color, point=alt.OverlayMarkDef(size=50, color=color))
    return chart.properties(title=title, height=300)


def risk_category(prob, meta):
    for band in meta["risk_bands"]:
        if band["low"] <= prob < band["high"] or (band["name"] == "High" and prob >= band["low"]):
            return band["name"]
    return "High"


def make_model_input(origin, destination, airline, flight_number, flight_date, sched_time):
    """Build the one-row table the model expects – ONLY pre-departure information."""
    from feature_engineering import DOMESTIC_CITIES
    return pd.DataFrame([{
        "origin": origin,
        "destination": destination,
        "airline_code": airline,
        "flight_number": flight_number,
        "sched_hour": str(sched_time.hour),
        "day_of_week": str(flight_date.weekday()),
        "month": str(flight_date.month),
        "is_weekend": int(flight_date.weekday() >= 5),
        "is_domestic": int(destination in DOMESTIC_CITIES),
    }])


def historical_disclaimer():
    st.info("ℹ️ **Historical-data-based prediction tool.** No live flight data is used. Estimates are learnt "
            "from Pakistan CAA departure-board records (31 Mar 2024 – 29 Jun 2025). A low delay probability "
            "is **not a guarantee** that a flight will be on time, and says **nothing about aviation safety**.")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_overview(df):
    st.header("Overview")
    dep = df[df["outcome"] == "Departed"]
    c = st.columns(6)
    c[0].metric("Total flights analysed", f"{len(df):,}")
    c[1].metric("Delayed (15+ min)", f"{int(dep['is_delayed_15'].sum()):,}")
    c[1].caption(f"{dep['is_delayed_15'].mean():.1%} of departures")
    c[2].metric("On time (<15 min)", f"{int((dep['is_delayed_15'] == 0).sum()):,}")
    c[2].caption(f"{1 - dep['is_delayed_15'].mean():.1%} of departures")
    c[3].metric("Average delay", f"{dep['dep_delay_min'].mean():.1f} min")
    c[4].metric("Median delay", f"{dep['dep_delay_min'].median():.0f} min")
    c[5].metric("Cancellation rate", f"{df['is_cancelled'].mean():.1%}")
    c[5].caption(f"{int(df['is_cancelled'].sum()):,} cancelled")
    st.caption("Delayed = departed 15 minutes or more after the scheduled time. Cancelled flights are counted "
               "separately and never treated as zero delay. Average delay is pulled up by a few very long delays; "
               "the median is the 'typical' flight.")

    left, right = st.columns(2)
    clipped = dep["dep_delay_min"].clip(-60, 300).dropna()
    edges = list(range(-60, 310, 10))
    counts = pd.cut(clipped, bins=edges, right=True, include_lowest=True).value_counts().sort_index()
    hist_df = pd.DataFrame({
        "bin_start": edges[:-1],
        "bin_end": edges[1:],
        "Flights": [int(c) for c in counts.values],
    })
    chart = alt.Chart(hist_df).mark_bar(color=BLUE).encode(
        x=alt.X("bin_start:Q", bin=alt.Bin(binned=True, step=10), title="Departure delay (minutes, capped at −60 / +300)"),
        x2="bin_end:Q",
        y=alt.Y("Flights:Q", title="Number of flights"),
        tooltip=[
            alt.Tooltip("bin_start:Q", title="From (min)"),
            alt.Tooltip("bin_end:Q", title="To (min)"),
            alt.Tooltip("Flights:Q", title="Flights", format=","),
        ],
    ).properties(title="Distribution of departure delays", height=320)
    left.altair_chart(chart, width="stretch")

    outcome = df["outcome"].value_counts().rename_axis("Outcome").reset_index(name="Flights")
    band = dep["delay_category"].value_counts().rename_axis("Delay band").reset_index(name="Flights")
    order = ["Early", "On time (0-14 min)", "15-59 min", "1-3 hours", "3+ hours"]
    chart2 = alt.Chart(band).mark_bar(cornerRadiusEnd=3, size=22).encode(
        y=alt.Y("Delay band:N", sort=order, title="Delay band"),
        x=alt.X("Flights:Q", title="Number of departed flights"),
        color=alt.Color("Delay band:N", scale=alt.Scale(domain=order,
                        range=["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]), legend=None),
        tooltip=["Delay band", alt.Tooltip("Flights:Q", format=",")],
    ).properties(title="How late do flights leave?", height=320)
    right.altair_chart(chart2, width="stretch")
    st.dataframe(outcome, hide_index=True)


def page_airports(df):
    st.header("Airport analysis")
    present = [a for a in config.FOCUS_AIRPORTS if a in df["origin"].unique()]
    absent = [a for a in config.FOCUS_AIRPORTS if a not in present]
    st.write(f"Origin airports in the current selection: **{', '.join(sorted(df['origin'].unique()))}**. "
             "The data also covers Peshawar and Multan; use the sidebar filter to include or exclude airports.")
    if absent:
        st.warning(f"No records in the current filter for: {', '.join(absent)}.")
    t = summarise(df, "origin").rename(columns={"origin": "Airport"})
    t.insert(1, "IATA", t["Airport"].map(lambda a: config.AIRPORT_INFO.get(a, ("",))[0]))
    c1, c2 = st.columns(2)
    c1.altair_chart(bar_chart(t, "Delay rate (15+ min)", "Airport", title="Share of departures delayed 15+ min",
                              x_title="Delayed 15+ min (%)", y_title="Origin airport", color_field="Airport"),
                    width="stretch")
    c2.altair_chart(bar_chart(t, "Cancellation rate", "Airport", title="Share of scheduled flights cancelled",
                              x_title="Cancelled (%)", y_title="Origin airport", color_field="Airport"),
                    width="stretch")
    st.subheader("Airport-level statistics")
    st.dataframe(pct_format(t, ["Delay rate (15+ min)", "Cancellation rate", "On-time rate"]), hide_index=True)

    monthly = df.groupby(["year_month", "origin"]).agg(rate=("is_delayed_15", "mean")).reset_index()
    st.altair_chart(line_chart(monthly, "year_month", "rate", "Monthly delay rate by airport",
                               "Delayed 15+ min (%)", color_field="origin"), width="stretch")
    dep = df[df["outcome"] == "Departed"]
    box_rows = []
    for airport, grp in dep.groupby("origin"):
        s = grp["dep_delay_min"].clip(-60, 240).dropna()
        if s.empty:
            continue
        q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        lower = float(s[s >= q1 - 1.5 * iqr].min())
        upper = float(s[s <= q3 + 1.5 * iqr].max())
        box_rows.append({"origin": airport, "lower": lower, "q1": float(q1), "median": float(med), "q3": float(q3), "upper": upper})
    box_df = pd.DataFrame(box_rows)
    color_enc = alt.Color("origin:N", scale=alt.Scale(domain=list(AIRPORT_COLORS), range=list(AIRPORT_COLORS.values())), legend=None)
    base_box = alt.Chart(box_df).encode(x=alt.X("origin:N", title="Origin airport"))
    whiskers = base_box.mark_rule(color="#555").encode(
        y=alt.Y("lower:Q", title="Departure delay (minutes)"), y2="upper:Q",
    )
    boxes = base_box.mark_bar(size=36, cornerRadius=2).encode(
        y="q1:Q", y2="q3:Q", color=color_enc,
        tooltip=[
            alt.Tooltip("origin:N", title="Airport"),
            alt.Tooltip("lower:Q", title="Min (whisker)", format=".0f"),
            alt.Tooltip("q1:Q", title="25th pct", format=".0f"),
            alt.Tooltip("median:Q", title="Median", format=".0f"),
            alt.Tooltip("q3:Q", title="75th pct", format=".0f"),
            alt.Tooltip("upper:Q", title="Max (whisker)", format=".0f"),
        ],
    )
    medians = base_box.mark_tick(color="white", size=36, thickness=2).encode(y="median:Q")
    box = (whiskers + boxes + medians).properties(title="Delay spread by airport (outliers hidden)", height=320)
    st.altair_chart(box, width="stretch")


def page_airlines(df):
    st.header("Airline analysis")
    min_flights = st.slider("Only show airlines with at least this many scheduled flights", 50, 2000, 300, 50)
    t = summarise(df, "airline_name").rename(columns={"airline_name": "Airline"})
    t = t[t["Scheduled flights"] >= min_flights]
    if t.empty:
        st.warning("No airline meets this minimum in the current filter.")
        return
    c1, c2 = st.columns(2)
    c1.altair_chart(bar_chart(t, "On-time rate", "Airline", color=AQUA, title="Airline reliability: on-time rate (departed <15 min late)",
                              x_title="On-time departures (%)", y_title="Airline"), width="stretch")
    c2.altair_chart(bar_chart(t, "Average delay (min)", "Airline", color=ORANGE, percent=False,
                              title="Average departure delay", x_title="Average delay (minutes)", y_title="Airline"),
                    width="stretch")
    worst = t.sort_values("Average delay (min)", ascending=False).head(3)
    names = [f"{a} ({m:.0f} min)" for a, m in zip(worst["Airline"], worst["Average delay (min)"])]
    st.write("**Highest average delays:** " + "; ".join(names))
    st.altair_chart(bar_chart(t, "Cancellation rate", "Airline", color=ORANGE, title="Cancellation rate",
                              x_title="Cancelled (%)", y_title="Airline"), width="stretch")
    st.dataframe(pct_format(t, ["Delay rate (15+ min)", "Cancellation rate", "On-time rate"]), hide_index=True)


def page_time(df):
    st.header("Time analysis")
    monthly = summarise(df, "year_month")
    c1, c2 = st.columns(2)
    c1.altair_chart(line_chart(monthly, "year_month", "Delay rate (15+ min)", "Monthly delay rate", "Delayed 15+ min (%)"),
                    width="stretch")
    c2.altair_chart(line_chart(monthly, "year_month", "Cancellation rate", "Monthly cancellation rate", "Cancelled (%)",
                               color=ORANGE), width="stretch")
    st.caption("March 2024 contains only one day of data (31 March).")
    weekly = summarise(df, "day_name").rename(columns={"day_name": "Day"})
    chart = alt.Chart(weekly).mark_bar(color=BLUE, size=40, cornerRadiusEnd=3).encode(
        x=alt.X("Day:N", sort=DAY_ORDER, title="Day of week"),
        y=alt.Y("Delay rate (15+ min):Q", axis=alt.Axis(format=".0%"), title="Delayed 15+ min (%)"),
        tooltip=["Day", alt.Tooltip("Delay rate (15+ min):Q", format=".1%"), alt.Tooltip("Scheduled flights:Q", format=",")],
    ).properties(title="Weekly pattern: delay rate by day of week", height=300)
    st.altair_chart(chart, width="stretch")
    hourly = summarise(df, "sched_hour")
    c3, c4 = st.columns(2)
    c3.altair_chart(line_chart(hourly, "sched_hour", "Delay rate (15+ min)", "Delay rate by scheduled departure hour",
                               "Delayed 15+ min (%)", x_type="Q"), width="stretch")
    vol = alt.Chart(hourly).mark_bar(color="#9dc8f7").encode(
        x=alt.X("sched_hour:O", title="Scheduled hour (local time)"),
        y=alt.Y("Scheduled flights:Q", title="Scheduled flights"),
        tooltip=["sched_hour", alt.Tooltip("Scheduled flights:Q", format=",")]).properties(
        title="Number of departures by hour", height=300)
    c4.altair_chart(vol, width="stretch")
    tod = summarise(df, "time_of_day").rename(columns={"time_of_day": "Time of day"})
    st.dataframe(pct_format(tod, ["Delay rate (15+ min)", "Cancellation rate", "On-time rate"]), hide_index=True)


def history_for(df, origin, destination, airline, flight_number=None):
    h = df[(df["origin"] == origin) & (df["destination"] == destination) & (df["airline_code"] == airline)]
    if flight_number:
        h = h[h["flight_number"] == flight_number]
    dep = h[h["outcome"] == "Departed"]
    return h, dep


def page_risk_checker(df, model, meta, support, regressor):
    st.header("✈️ Flight Delay Risk Checker")
    historical_disclaimer()

    airlines = (df.groupby(["airline_code", "airline_name"]).size().reset_index(name="n")
                .sort_values("n", ascending=False))
    airline_labels = {r.airline_code: f"{r.airline_name} ({r.airline_code})" for r in airlines.itertuples()}

    c1, c2, c3 = st.columns(3)
    origin = c1.selectbox("Origin airport", sorted(df["origin"].unique()))
    airline = c2.selectbox("Airline", list(airline_labels), format_func=lambda a: airline_labels[a])
    dests = sorted(df[(df["origin"] == origin) & (df["airline_code"] == airline)]["destination"].unique())
    if not dests:
        st.error(f"Unsupported: {airline_labels[airline]} has no recorded departures from {origin} in the data, "
                 "so no prediction can be made.")
        return
    destination = c3.selectbox("Destination", dests)

    flights_on_route = (df[(df["origin"] == origin) & (df["destination"] == destination) & (df["airline_code"] == airline)]
                        .groupby("flight_number").agg(n=("outcome", "size"),
                                                      usual_time=("scheduled_time", lambda s: s.mode().iloc[0]))
                        .sort_values("n", ascending=False))
    c4, c5, c6 = st.columns(3)
    options = ["Not sure / any"] + flights_on_route.index.tolist()
    flight_choice = c4.selectbox("Flight number (optional)", options,
                                 format_func=lambda f: f if f == options[0] else
                                 f"{f} (usually {flights_on_route.loc[f, 'usual_time']}, {flights_on_route.loc[f, 'n']} records)")
    flight_date = c5.date_input("Scheduled departure date", value=date(2025, 7, 1), min_value=date(2024, 1, 1))
    default_time = time(12, 0)
    if flight_choice != options[0]:
        hh, mm = map(int, flights_on_route.loc[flight_choice, "usual_time"].split(":"))
        default_time = time(hh, mm)
    sched_time = c6.time_input("Scheduled departure time", value=default_time, step=300)

    # ---- Is this route supported by the training data? ----------------------
    row = support[(support["origin"] == origin) & (support["destination"] == destination) &
                  (support["airline_code"] == airline)]
    if row.empty or not bool(row["supported"].iloc[0]):
        n = 0 if row.empty else int(row["departures"].iloc[0])
        st.error(f"**Prediction unsupported.** The model has only {n} recorded departures for "
                 f"{airline_labels[airline]} on {origin} → {destination} (minimum {meta['min_support_flights']}). "
                 "Showing a probability here would be guesswork, so none is given.")
        return
    flight_number = flight_choice if flight_choice != options[0] else "UNKNOWN"
    if flight_date > date(2025, 6, 29):
        st.warning("This date is after the end of the data (29 Jun 2025). The estimate assumes the patterns of "
                   "Mar 2024 – Jun 2025 still apply; schedules and airline performance may have changed.")

    # ---- Prediction ------------------------------------------------------------
    X = make_model_input(origin, destination, airline, flight_number, flight_date, sched_time)
    p_delay = float(model.predict_proba(X)[0, 1])
    p_on_time = 1 - p_delay
    risk = risk_category(p_delay, meta)

    st.subheader("Model estimate (machine learning)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Probability of departing on time (<15 min late)", f"{p_on_time:.0%}")
    m2.metric("Probability of a delay of 15+ minutes", f"{p_delay:.0%}")
    m3.markdown(f"<div style='padding-top:6px'>Delay risk category<br>"
                f"<span style='font-size:2rem;font-weight:700;color:{RISK_COLORS[risk]}'>● {risk}</span></div>",
                unsafe_allow_html=True)
    probs = pd.DataFrame({"Outcome": ["On time (<15 min)", "Delayed 15+ min"], "Probability": [p_on_time, p_delay]})
    chart = alt.Chart(probs).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%"), title="Estimated probability"),
        y=alt.Y("Outcome:N", title=None, sort=probs["Outcome"].tolist()),
        color=alt.Color("Outcome:N", scale=alt.Scale(domain=probs["Outcome"].tolist(), range=[AQUA, ORANGE]), legend=None),
        tooltip=["Outcome", alt.Tooltip("Probability:Q", format=".1%")]).properties(height=alt.Step(40),
        title="On-time vs delayed probability")
    st.altair_chart(chart, width="stretch")
    bands = " · ".join(f"{b['name']}: {b['low']:.0%}–{min(b['high'], 1):.0%}" for b in meta["risk_bands"])
    tm = meta["test_metrics"]
    st.caption(f"Risk categories use the predicted delay probability ({bands}). In the Mar–Jun 2025 test period, "
               f"flights rated Low were delayed about 35% of the time, Medium 59% and High 71%. Model: "
               f"{meta['best_model']}, test ROC-AUC {tm['roc_auc']:.2f} – useful for comparing flights, far from certain."
               + ("" if flight_number != "UNKNOWN" else " No flight number chosen: the estimate uses airline, route, "
                  "date and time patterns only."))

    # ---- Historical statistics (clearly separate) ----------------------------------
    st.subheader("Historical record (actual past flights, not a prediction)")
    hist, hist_dep = history_for(df, origin, destination, airline, None if flight_number == "UNKNOWN" else flight_number)
    scope = f"flight {flight_number}" if flight_number != "UNKNOWN" else f"all {airline_labels[airline]} flights on this route"
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Past scheduled flights", f"{len(hist):,}")
    h2.metric("Historical on-time %", f"{1 - hist_dep['is_delayed_15'].mean():.0%}" if len(hist_dep) else "–")
    h3.metric("Historical average delay", f"{hist_dep['dep_delay_min'].mean():.0f} min" if len(hist_dep) else "–")
    h4.metric("Historical cancellation rate", f"{hist['is_cancelled'].mean():.0%}" if len(hist) else "–")
    st.caption(f"Based on {scope}, 31 Mar 2024 – 29 Jun 2025.")

    st.markdown("**Expected departure delay in minutes**")
    if regressor is not None:
        mins = float(regressor.predict(X)[0])
        st.write(f"Model estimate: about **{mins:.0f} minutes**.")
    else:
        med = hist_dep["dep_delay_min"].median() if len(hist_dep) else float("nan")
        reg = meta["regression_test_metrics"]
        reg_mae = reg["Random Forest regressor"]["mae_min"]
        base_mae = reg["Baseline: flight's historical median"]["mae_min"]
        st.write(f"Typical (median) historical delay for {scope}: **{med:.0f} minutes**. "
                 f"This is a historical figure, not a machine-learning prediction. A regression model was tested "
                 f"but its error (MAE {reg_mae:.0f} min) was worse than simply using "
                 f"each flight's historical median (MAE {base_mae:.0f} min), "
                 "so it is not used.")

    if len(hist_dep) >= 5:
        trend = hist.groupby("year_month").agg(rate=("is_delayed_15", "mean"), n=("outcome", "size")).reset_index()
        st.altair_chart(line_chart(trend, "year_month", "rate", f"Historical monthly delay rate – {scope}",
                                   "Delayed 15+ min (%)"), width="stretch")

    with st.expander("Why this estimate? (how the model works)"):
        airline_rate = df[(df["airline_code"] == airline) & (df["outcome"] == "Departed")]["is_delayed_15"].mean()
        hour_rate = df[(df["sched_hour"] == sched_time.hour) & (df["outcome"] == "Departed")]["is_delayed_15"].mean()
        overall = df.loc[df["outcome"] == "Departed", "is_delayed_15"].mean()
        st.write(f"- Across all airports, **{airline_labels[airline]}** departures were delayed 15+ min "
                 f"{airline_rate:.0%} of the time (all airlines: {overall:.0%}). Airline is the model's most important input.")
        st.write(f"- Flights scheduled in the **{sched_time.hour:02d}:00** hour were delayed {hour_rate:.0%} of the time.")
        st.write("- Inputs used: origin, destination, airline, flight number, scheduled hour, day of week, month, "
                 "weekend and domestic/international. Weather, aircraft rotation and live operations are NOT known to the model.")


def page_comparison(df, model, meta, support):
    st.header("Flight comparison")
    historical_disclaimer()
    c1, c2, c3 = st.columns(3)
    origin = c1.selectbox("Origin airport", sorted(df["origin"].unique()), key="cmp_o")
    destination = c2.selectbox("Destination", sorted(df[df["origin"] == origin]["destination"].unique()),
                               index=None, placeholder="Choose a destination", key="cmp_d")
    flight_date = c3.date_input("Travel date", value=date(2025, 7, 1), min_value=date(2024, 1, 1), key="cmp_date")
    if destination is None:
        st.info("Choose a destination to compare the flights on that route.")
        return

    route = df[(df["origin"] == origin) & (df["destination"] == destination)]
    rows = []
    for (airline, fn), g in route.groupby(["airline_code", "flight_number"]):
        dep = g[g["outcome"] == "Departed"]
        if len(dep) < MIN_FLIGHT_HISTORY:
            continue
        usual = g["scheduled_time"].mode().iloc[0]
        hh, mm = map(int, usual.split(":"))
        supported = not support[(support["origin"] == origin) & (support["destination"] == destination) &
                                (support["airline_code"] == airline) & support["supported"]].empty
        p = float(model.predict_proba(make_model_input(origin, destination, airline, fn, flight_date,
                                                       time(hh, mm)))[0, 1]) if supported else None
        rows.append({
            "Flight": fn, "Airline": g["airline_name"].iloc[0], "Route": f"{origin} → {destination}",
            "Usual time": usual, "Past flights": len(g),
            "Historical on-time %": 1 - dep["is_delayed_15"].mean(),
            "Historical avg delay (min)": dep["dep_delay_min"].mean(),
            "Historical cancellation %": g["is_cancelled"].mean(),
            "Predicted delay probability": p,
            "Predicted on-time probability": None if p is None else 1 - p,
            "Risk category": "Unsupported" if p is None else risk_category(p, meta),
        })
    if not rows:
        st.warning(f"No flight on {origin} → {destination} has at least {MIN_FLIGHT_HISTORY} recorded departures, "
                   "so there is nothing reliable to compare.")
        return
    table = pd.DataFrame(rows)
    rank_by = st.radio("Rank flights by", ["Model-estimated on-time probability", "Historical on-time %"], horizontal=True)
    key = "Predicted on-time probability" if rank_by.startswith("Model") else "Historical on-time %"
    table = table.sort_values(key, ascending=False, na_position="last").reset_index(drop=True)
    best = table.iloc[0]
    st.success(f"Lowest estimated delay risk on {flight_date:%d %b %Y}: **{best['Flight']} ({best['Airline']})**, usually "
               f"departing {best['Usual time']} — {best[key]:.0%} {'estimated' if key.startswith('Predicted') else 'historical'} "
               "on-time probability. This is a comparison of risks, not a guarantee.")
    st.caption("Expected delay minutes are not shown as a prediction because the regression model was not accurate "
               "enough; the historical average delay is shown instead.")

    def highlight(row):
        return ["background-color: #e3f5ec; font-weight: 600" if row.name == 0 else "" for _ in row]

    st.dataframe(table.style.apply(highlight, axis=1).format({
        "Historical on-time %": "{:.0%}", "Historical avg delay (min)": "{:.0f}", "Historical cancellation %": "{:.0%}",
        "Predicted delay probability": "{:.0%}", "Predicted on-time probability": "{:.0%}"}, na_rep="–"),
        hide_index=True, width="stretch")

    plot = table.dropna(subset=["Predicted on-time probability"]).melt(
        id_vars=["Flight"], value_vars=["Predicted on-time probability", "Historical on-time %"],
        var_name="Measure", value_name="Value")
    chart = alt.Chart(plot).mark_bar(size=12).encode(
        y=alt.Y("Flight:N", sort=table["Flight"].tolist(), title="Flight"),
        x=alt.X("Value:Q", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1]), title="On-time probability"),
        yOffset="Measure:N",
        color=alt.Color("Measure:N", scale=alt.Scale(range=[BLUE, "#9dc8f7"]), title=None),
        tooltip=["Flight", "Measure", alt.Tooltip("Value:Q", format=".1%")]).properties(
        title="Model estimate vs historical on-time performance", height=max(200, 40 * len(table)))
    st.altair_chart(chart, width="stretch")


def page_model(meta):
    st.header("Model performance")
    st.write(f"**Best model:** {meta['best_model']} (chosen by ROC-AUC, then F1-score). "
             f"Trained on {meta['train_period'][0]} – {meta['train_period'][1]} ({meta['train_rows']:,} departures), "
             f"tested on {meta['test_period'][0]} – {meta['test_period'][1]} ({meta['test_rows']:,} departures). "
             f"The dashboard uses the same model retrained on all {meta['final_rows']:,} departures.")
    comp = pd.read_csv(config.TABLES_DIR / "model_comparison.csv", index_col=0)
    st.dataframe(comp.style.format("{:.3f}", na_rep="–"), width="stretch")
    st.caption("The 'always Delayed' baseline has a high recall and F1 only because it flags every flight; its ROC-AUC "
               "of 0.50 shows it cannot tell flights apart. That is why models are compared on ROC-AUC, not accuracy or F1 alone.")
    figs = [("16_model_comparison.png", "Model comparison"), ("17_confusion_matrices.png", "Confusion matrices"),
            ("18_roc_curves.png", "ROC curves"), ("19_feature_importance.png", "Feature importance"),
            ("20_probability_calibration.png", "Predicted vs actual delay rate"),
            ("22_risk_band_check.png", "Risk categories vs actual outcomes"),
            ("21_predicted_vs_actual_delay.png", "Regression: predicted vs actual minutes"),
            ("07_monthly_trends.png", "Historical delay trends"), ("04_airline_delay_rate.png", "Airline reliability comparison")]
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, (f, cap) in zip(cols, figs[i:i + 2]):
            path = config.FIGURES_DIR / f
            if path.exists():
                col.image(str(path), caption=cap, width="stretch")


# ---------------------------------------------------------------------------
def main():
    check_files()
    df_all = load_flights()
    model, meta, support, regressor = load_model()

    st.title("PAKISTAN FLIGHT ANALYTICS")
    st.caption("Departures from Lahore, Karachi, Islamabad, Peshawar and Multan · Source: Open Data Pakistan – "
               "Pakistan Flight Monitor (PCAA departure boards, compiled by Gallup Pakistan, CC-BY) · "
               "31 Mar 2024 – 29 Jun 2025")

    page = st.sidebar.radio("Section", ["Overview", "Airport Analysis", "Airline Analysis", "Time Analysis",
                                        "Flight Delay Risk Checker", "Flight Comparison", "Model Performance"])
    analysis_pages = ["Overview", "Airport Analysis", "Airline Analysis", "Time Analysis"]
    df = df_all
    if page in analysis_pages:
        st.sidebar.markdown("### Filters")
        airports = st.sidebar.multiselect("Origin airports", sorted(df_all["origin"].unique()),
                                          default=sorted(df_all["origin"].unique()))
        airline_counts = df_all["airline_name"].value_counts()
        airlines = st.sidebar.multiselect("Airlines (empty = all)", airline_counts.index.tolist())
        d0, d1 = df_all["date"].min().date(), df_all["date"].max().date()
        dates = st.sidebar.date_input("Date range", value=(d0, d1), min_value=d0, max_value=d1)
        ftype = st.sidebar.multiselect("Flight type", ["Domestic", "International"], default=["Domestic", "International"])
        df = df_all[df_all["origin"].isin(airports) & df_all["flight_type"].isin(ftype)]
        if airlines:
            df = df[df["airline_name"].isin(airlines)]
        if isinstance(dates, tuple) and len(dates) == 2:
            df = df[(df["date"].dt.date >= dates[0]) & (df["date"].dt.date <= dates[1])]
        st.sidebar.caption(f"{len(df):,} of {len(df_all):,} flights selected")
        if df.empty:
            st.warning("No flights match the current filters.")
            return

    if page == "Overview":
        page_overview(df)
    elif page == "Airport Analysis":
        page_airports(df)
    elif page == "Airline Analysis":
        page_airlines(df)
    elif page == "Time Analysis":
        page_time(df)
    elif page == "Flight Delay Risk Checker":
        page_risk_checker(df_all, model, meta, support, regressor)
    elif page == "Flight Comparison":
        page_comparison(df_all, model, meta, support)
    else:
        page_model(meta)


if __name__ == "__main__":
    main()
