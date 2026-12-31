import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Power load forecast", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;600;800&display=swap');
.stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp button, .stApp li,
.stApp td, .stApp th, .card, .hero, [data-testid="stMetricValue"] {font-family:'Vazirmatn', Tahoma, sans-serif;}
.stApp {direction:ltr; text-align:left;}
.stApp th, .stApp td {text-align:left !important;}
[data-testid="stSlider"] {direction:ltr;}
.hero {background:#0f766e; color:white; border-radius:14px; padding:18px 24px; margin-bottom:12px;}
.hero b {font-size:1.7rem; display:block;}
.card {border:1px solid rgba(128,128,128,.25); border-left:6px solid var(--c); border-radius:12px;
       padding:12px 16px; margin-bottom:12px; background:rgba(128,128,128,.07); min-height:128px;}
.card b {display:block; font-size:1.5rem; color:var(--c); margin:6px 0;}
.card span {opacity:.75; font-size:.85rem; display:block;}
</style>""", unsafe_allow_html=True)

r = pickle.load(open("myModel.sav", "rb"))
data, m, features, limit = r["data"], r["metrics"], r["features"], r["limit"]
train = data[~data["date"].isin(r["test_days"])]
spread = (r["info"]["temp_max"] - r["info"]["temp"]).mean()
TYPES = ["Low", "Medium", "High"]
ACTIONS = ["Wait", "Charge", "Discharge"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def card(col, title, value, note, color):
    col.markdown(f'<div class="card" style="--c:{color}"><span>{title}</span><b>{value}</b>'
                 f'<span>{note}</span></div>', unsafe_allow_html=True)


def usual(month, weekday):
    # Usual 24-hour load for this month and weekday
    part = train[train["month"] == month]
    base = part.groupby("hour")["power"].mean()
    same = part[part["weekday"] == weekday].groupby("hour")["power"].mean()
    return same.reindex(range(24)).fillna(base).values


def predict(x, row):
    t = int(r["day_clf"].predict([row])[0])               # classification: day type
    x[:, features.index("type_profile")] = r["profiles"][t]   # clustering output
    forecast = r["reg"].predict(x)                         # regression
    peak = r["clf"].predict(x)                             # Ensemble
    return t, forecast, peak, forecast + r["delta"][t]     # reinforcement learning


def show(t, forecast, peak, after, hour=None, actual=None):
    c = st.columns(4)
    c[0].metric("Daily peak (MW)", f"{forecast.max():.1f}")
    c[1].metric("Peak time", f"{forecast.argmax()}:00")
    c[2].metric("Peak hours", int(peak.sum()))
    c[3].metric("Peak with battery (MW)", f"{after.max():.1f}", f"{after.max() - forecast.max():.1f}",
                delta_color="inverse")
    fig = plt.figure(figsize=(12, 4.2))
    if actual is not None:
        plt.plot(actual, "k:", label="actual")
    plt.plot(forecast, color="#0f766e", linewidth=2.5, label="forecast")
    plt.plot(after, color="#d97706", label="with battery")
    hours = np.where(peak == 1)[0]
    plt.scatter(hours, forecast[hours], color="#dc2626", zorder=3, label="peak hour")
    plt.axhline(limit, color="gray", linestyle="--", label="peak limit")
    if hour is not None:
        plt.axvline(hour, color="#7c3aed", alpha=0.25, linewidth=10, label="selected hour")
    plt.xticks(range(24))
    plt.xlabel("hour")
    plt.ylabel("MW")
    plt.grid(alpha=0.25)
    plt.legend()
    st.pyplot(fig)
    plt.close(fig)
    with st.expander("Hour-by-hour table"):
        st.dataframe(pd.DataFrame({
            "Hour": range(24), "Forecast (MW)": forecast.round(1),
            "Status": np.where(peak == 1, "Peak", "Normal"),
            "Battery action": [ACTIONS[k] for k in r["actions"][t]]}), hide_index=True)


st.markdown('<div class="hero"><b>City power load planner</b>'
            'Load forecast, peak-hour warning and battery plan</div>', unsafe_allow_html=True)
tabs = st.tabs(["Prediction", "Real-day test", "Pipeline", "Data", "Clustering",
                "Classification", "Regression", "Ensemble", "Reinforcement learning", "Overfitting check"])

with tabs[0]:
    with st.container(border=True):
        st.subheader("Enter the day's conditions")
        a, b, c = st.columns(3)
        month = MONTHS.index(a.selectbox("Month", MONTHS, index=7)) + 1
        weekday = DAYS.index(b.selectbox("Weekday", DAYS))
        hour = c.slider("Hour", 0, 23, 20)
        a, b, c = st.columns(3)
        temp = a.slider("Average temperature (°C)", 0, 40, 25)
        humidity = b.slider("Humidity (%)", 10, 95, 65)
        wind = c.slider("Wind speed", 0.0, 5.0, 2.0)
        level = st.slider("Recent city load compared with usual (%)", 70, 130, 100,
                          help="100 means yesterday's and last week's load at the same hour matched that month's average.")
        go = st.button("Predict", type="primary")
    if go:
        yesterday = usual(month, (weekday - 1) % 7) * level / 100
        last_week = usual(month, weekday) * level / 100
        x = np.array([[weekday, h, temp, humidity, wind, yesterday[h], last_week[h], 0]
                      for h in range(24)], dtype=float)
        row = [month, weekday, temp, temp + spread, humidity, wind, yesterday.mean(), yesterday.max()]
        t, forecast, peak, after = predict(x, row)
        is_peak = peak[hour] == 1
        if is_peak:
            st.error(f"{hour}:00 is a peak hour. Prepare reserve capacity and shift non-essential loads.")
        else:
            st.success(f"{hour}:00 is normal. No action needed.")
        c = st.columns(4)
        card(c[0], "1. Clustering + classification", f"{TYPES[t]} day", "Detected day type", "#7c3aed")
        card(c[1], "2. Regression", f"{forecast[hour]:.1f} MW", f"Forecast load at {hour}:00", "#0f766e")
        card(c[2], "3. Ensemble classification", "Peak" if is_peak else "Normal",
             f"Peak limit: {limit:.1f} MW", "#dc2626" if is_peak else "#16a34a")
        card(c[3], "4. Reinforcement learning", ACTIONS[r["actions"][t][hour]], "Battery action this hour", "#d97706")
        st.progress(float(np.clip(forecast[hour] / limit, 0, 1)),
                    text=f"{forecast[hour] / limit:.0%} of the peak limit")
        show(t, forecast, peak, after, hour=hour)

with tabs[1]:
    st.info("The model is tested on a day it did not train on and compared with the actual load.")
    a, b = st.columns(2)
    date = a.selectbox("Test day", r["test_days"])
    change = b.slider("What-if: temperature change (°C)", -8, 8, 0)
    day = data[data["date"] == date]
    row = r["info"].loc[date].copy()
    row["temp"] += change
    row["temp_max"] += change
    x = day[features].values.astype(float)
    x[:, features.index("Temperature")] += change
    t, forecast, peak, after = predict(x, row.values)
    st.subheader(f"Day type: {TYPES[t]}")
    show(t, forecast, peak, after, actual=day["power"].values if change == 0 else None)

with tabs[2]:
    st.subheader("Where is each topic used in the prediction?")
    st.write("**Data → Clustering → Day type → Regression → Peak detection → Battery**")
    st.table(pd.DataFrame([
        ["1", "Introduction", "Hourly data and lag features (yesterday, last week)"],
        ["2", "Clustering", "Group days into low, medium and high; take each group's profile"],
        ["3", "Classification + Ensemble", "Predict the type of the coming day"],
        ["4", "Regression", "Forecast each hour's load"],
        ["5", "Classification + Ensemble", "Decide whether each hour is a peak"],
        ["6", "Reinforcement Learning", "Battery charge/discharge plan per day type"]],
        columns=["Step", "Topic", "Used for"]).set_index("Step"))


with tabs[9]:
    st.info("A training score far above the test score means the model memorised the data.")
    st.table(pd.DataFrame([
        ["Regression (R2)", f"{m['train_r2']:.3f}", f"{m['r2']:.3f}"],
        ["Peak hour (accuracy)", f"{m['train_acc']:.1%}", f"{m['acc']:.1%}"],
        ["Day type (accuracy)", f"{m['type_train_acc']:.1%}", f"{m['type_acc']:.1%}"]],
        columns=["Model", "Train", "Test"]).set_index("Model"))
    st.write(f"Model R2 on the time-ordered test (last 20% of the year): {m['chrono_r2']:.3f}")
    st.write(f"Naive (same as yesterday) R2 on the same test: {m['chrono_base']:.3f}")
    st.image("fig_overfit.png")


def topic(tab, use, result, image):
    with tab:
        st.info("Used for: " + use)
        st.success(result)
        st.image(image)


topic(tabs[3], "Read the data, make it hourly and build the lag features.",
      f"{data['date'].nunique()} days of data prepared.", "fig_intro.png")
topic(tabs[4], "Group the days; each group's profile feeds regression and the day type feeds the battery.",
      "KMeans groups are used in the prediction; the other two are for comparison.", "fig_clustering.png")
topic(tabs[5], "Detect the coming day's type and its peak hours.",
      f"Day-type accuracy: {m['type_acc']:.1%} | Peak-hour accuracy: {m['acc']:.1%}", "fig_classification.png")
topic(tabs[6], "Forecast the load for all 24 hours.",
      f"{m['reg_name']} | R2 = {m['r2']:.3f} | RMSE = {m['rmse']:.1f} MW | "
      f"Naive R2 (same as yesterday) = {m['base_r2']:.3f}", "fig_regression.png")
topic(tabs[7], "Bagging for day type and peak hours.",
      f"Selected peak-hour model: {m['clf_name']}", "fig_ensemble.png")
topic(tabs[8], "Learn when to charge and discharge for each day type (Q-learning).",
      f"Average daily peak reduction on test days: {m['reduction']:.1f}%", "fig_reinforcement.png")
