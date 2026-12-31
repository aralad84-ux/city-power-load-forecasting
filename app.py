import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="پیش‌بینی برق", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;600;800&display=swap');
.stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp button, .stApp li,
.stApp td, .stApp th, .card, .hero, [data-testid="stMetricValue"] {font-family:'Vazirmatn', Tahoma, sans-serif;}
.stApp {direction:rtl; text-align:right;}
.stApp th, .stApp td {text-align:right !important;}
[data-testid="stSlider"] {direction:ltr;}
.hero {background:#0f766e; color:white; border-radius:14px; padding:18px 24px; margin-bottom:12px;}
.hero b {font-size:1.7rem; display:block;}
.card {border:1px solid rgba(128,128,128,.25); border-right:6px solid var(--c); border-radius:12px;
       padding:12px 16px; margin-bottom:12px; background:rgba(128,128,128,.07); min-height:128px;}
.card b {display:block; font-size:1.5rem; color:var(--c); margin:6px 0;}
.card span {opacity:.75; font-size:.85rem; display:block;}
</style>""", unsafe_allow_html=True)

r = pickle.load(open("myModel.sav", "rb"))
data, m, features, limit = r["data"], r["metrics"], r["features"], r["limit"]
train = data[~data["date"].isin(r["test_days"])]
spread = (r["info"]["temp_max"] - r["info"]["temp"]).mean()
TYPES = ["کم‌مصرف", "متوسط", "پرمصرف"]
ACTIONS = ["صبر", "شارژ", "دشارژ"]
MONTHS = ["ژانویه", "فوریه", "مارس", "آوریل", "مه", "ژوئن", "ژوئیه", "اوت", "سپتامبر", "اکتبر", "نوامبر", "دسامبر"]
DAYS = ["دوشنبه", "سه‌شنبه", "چهارشنبه", "پنجشنبه", "جمعه", "شنبه", "یکشنبه"]


def card(col, title, value, note, color):
    col.markdown(f'<div class="card" style="--c:{color}"><span>{title}</span><b>{value}</b>'
                 f'<span>{note}</span></div>', unsafe_allow_html=True)


def usual(month, weekday):
    # مصرف معمول ۲۴ ساعت در همان ماه و همان روز هفته
    part = train[train["month"] == month]
    base = part.groupby("hour")["power"].mean()
    same = part[part["weekday"] == weekday].groupby("hour")["power"].mean()
    return same.reindex(range(24)).fillna(base).values


def predict(x, row):
    t = int(r["day_clf"].predict([row])[0])               # طبقه‌بندی: نوع روز
    x[:, features.index("type_profile")] = r["profiles"][t]   # خروجی خوشه‌بندی
    forecast = r["reg"].predict(x)                         # رگرسیون
    peak = r["clf"].predict(x)                             # Ensemble
    return t, forecast, peak, forecast + r["delta"][t]     # یادگیری تقویتی


def show(t, forecast, peak, after, hour=None, actual=None):
    c = st.columns(4)
    c[0].metric("اوج مصرف روز (MW)", f"{forecast.max():.1f}")
    c[1].metric("ساعت اوج", f"{forecast.argmax()}:00")
    c[2].metric("تعداد ساعت‌های پرمصرف", int(peak.sum()))
    c[3].metric("اوج با باتری (MW)", f"{after.max():.1f}", f"{after.max() - forecast.max():.1f}",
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
    with st.expander("جدول ساعت به ساعت"):
        st.dataframe(pd.DataFrame({
            "ساعت": range(24), "پیش‌بینی (MW)": forecast.round(1),
            "وضعیت": np.where(peak == 1, "پرمصرف", "عادی"),
            "دستور باتری": [ACTIONS[k] for k in r["actions"][t]]}), hide_index=True)


st.markdown('<div class="hero"><b>برنامه‌ریزی مصرف برق شهر</b>'
            'پیش‌بینی مصرف، هشدار ساعت پرمصرف و برنامه‌ی باتری</div>', unsafe_allow_html=True)
tabs = st.tabs(["پیش‌بینی", "آزمون روز واقعی", "مسیر مباحث", "داده", "خوشه‌بندی",
                "طبقه‌بندی", "رگرسیون", "Ensemble", "یادگیری تقویتی", "بررسی Overfitting"])

with tabs[0]:
    with st.container(border=True):
        st.subheader("شرایط روز را وارد کنید")
        a, b, c = st.columns(3)
        month = MONTHS.index(a.selectbox("ماه", MONTHS, index=7)) + 1
        weekday = DAYS.index(b.selectbox("روز هفته", DAYS))
        hour = c.slider("ساعت", 0, 23, 20)
        a, b, c = st.columns(3)
        temp = a.slider("میانگین دمای روز (°C)", 0, 40, 25)
        humidity = b.slider("رطوبت (%)", 10, 95, 65)
        wind = c.slider("سرعت باد", 0.0, 5.0, 2.0)
        level = st.slider("مصرف اخیر شهر نسبت به معمول (%)", 70, 130, 100,
                          help="۱۰۰ یعنی مصرف دیروز و هفته‌ی قبل در همان ساعت، برابر میانگین همان ماه بوده است.")
        go = st.button("پیش‌بینی کن", type="primary")
    if go:
        yesterday = usual(month, (weekday - 1) % 7) * level / 100
        last_week = usual(month, weekday) * level / 100
        x = np.array([[weekday, h, temp, humidity, wind, yesterday[h], last_week[h], 0]
                      for h in range(24)], dtype=float)
        row = [month, weekday, temp, temp + spread, humidity, wind, yesterday.mean(), yesterday.max()]
        t, forecast, peak, after = predict(x, row)
        is_peak = peak[hour] == 1
        if is_peak:
            st.error(f"ساعت {hour}:00 پرمصرف است. ظرفیت ذخیره آماده باشد و مصارف غیرضروری جابه‌جا شوند.")
        else:
            st.success(f"ساعت {hour}:00 عادی است و اقدامی لازم نیست.")
        c = st.columns(4)
        card(c[0], "۱. خوشه‌بندی + طبقه‌بندی", f"روز {TYPES[t]}", "نوع روز تشخیص داده شد", "#7c3aed")
        card(c[1], "۲. رگرسیون", f"{forecast[hour]:.1f} MW", f"مصرف پیش‌بینی‌شده‌ی ساعت {hour}", "#0f766e")
        card(c[2], "۳. طبقه‌بندی Ensemble", "پرمصرف" if is_peak else "عادی",
             f"مرز پرمصرف: {limit:.1f} MW", "#dc2626" if is_peak else "#16a34a")
        card(c[3], "۴. یادگیری تقویتی", ACTIONS[r["actions"][t][hour]], "دستور باتری در این ساعت", "#d97706")
        st.progress(float(np.clip(forecast[hour] / limit, 0, 1)),
                    text=f"{forecast[hour] / limit:.0%} از مرز پرمصرف")
        show(t, forecast, peak, after, hour=hour)

with tabs[1]:
    st.info("مدل روی روزی که در آموزش ندیده امتحان می‌شود و با مقدار واقعی مقایسه می‌شود.")
    a, b = st.columns(2)
    date = a.selectbox("روز تست", r["test_days"])
    change = b.slider("سناریو: تغییر دما (درجه)", -8, 8, 0)
    day = data[data["date"] == date]
    row = r["info"].loc[date].copy()
    row["temp"] += change
    row["temp_max"] += change
    x = day[features].values.astype(float)
    x[:, features.index("Temperature")] += change
    t, forecast, peak, after = predict(x, row.values)
    st.subheader(f"نوع روز: {TYPES[t]}")
    show(t, forecast, peak, after, actual=day["power"].values if change == 0 else None)

with tabs[2]:
    st.subheader("هر مبحث کجای پیش‌بینی استفاده شده است؟")
    st.write("**داده ← خوشه‌بندی ← تشخیص نوع روز ← رگرسیون ← تشخیص اوج ← باتری**")
    st.table(pd.DataFrame([
        ["۱", "Introduction", "ساعتی کردن داده و ساختن مصرف دیروز و هفته‌ی قبل"],
        ["۲", "Clustering", "تقسیم روزها به کم‌مصرف، متوسط و پرمصرف و گرفتن الگوی هر گروه"],
        ["۳", "Classification + Ensemble", "تشخیص نوع روزِ پیش رو"],
        ["۴", "Regression", "پیش‌بینی مصرف هر ساعت"],
        ["۵", "Classification + Ensemble", "تشخیص پرمصرف بودن هر ساعت"],
        ["۶", "Reinforcement Learning", "برنامه‌ی شارژ و دشارژ باتری برای هر نوع روز"]],
        columns=["مرحله", "مبحث", "برای چه استفاده شد"]).set_index("مرحله"))


with tabs[9]:
    st.info("اگر امتیاز آموزش خیلی بالاتر از تست باشد، مدل داده را حفظ کرده است.")
    st.table(pd.DataFrame([
        ["رگرسیون (R2)", f"{m['train_r2']:.3f}", f"{m['r2']:.3f}"],
        ["ساعت پرمصرف (دقت)", f"{m['train_acc']:.1%}", f"{m['acc']:.1%}"],
        ["نوع روز (دقت)", f"{m['type_train_acc']:.1%}", f"{m['type_acc']:.1%}"]],
        columns=["مدل", "آموزش", "تست"]).set_index("مدل"))
    st.write(f"R2 مدل در آزمون زمانی (۲۰٪ آخر سال): {m['chrono_r2']:.3f}")
    st.write(f"R2 حدس «مثل دیروز» در همان آزمون: {m['chrono_base']:.3f}")
    st.image("fig_overfit.png")


def topic(tab, use, result, image):
    with tab:
        st.info("برای چه استفاده شد: " + use)
        st.success(result)
        st.image(image)


topic(tabs[3], "خواندن داده، ساعتی کردن آن و ساختن ویژگی‌های دیروز و هفته قبل.",
      f"{data['date'].nunique()} روز داده آماده شد.", "fig_intro.png")
topic(tabs[4], "گروه‌بندی روزها؛ الگوی ۲۴ ساعته‌ی هر گروه ورودی رگرسیون و نوع روز ورودی باتری است.",
      "گروه‌های KMeans در پیش‌بینی استفاده می‌شوند و دو روش دیگر برای مقایسه‌اند.", "fig_clustering.png")
topic(tabs[5], "تشخیص نوع روزِ پیش رو و ساعت‌های پرمصرف.",
      f"دقت نوع روز: {m['type_acc']:.1%} | دقت ساعت پرمصرف: {m['acc']:.1%}", "fig_classification.png")
topic(tabs[6], "پیش‌بینی مقدار مصرف هر ۲۴ ساعت.",
      f"{m['reg_name']} | R2 = {m['r2']:.3f} | خطا = {m['rmse']:.1f} MW | "
      f"R2 حدس ساده (مثل دیروز) = {m['base_r2']:.3f}", "fig_regression.png")
topic(tabs[7], "Bagging در تشخیص نوع روز و ساعت پرمصرف.",
      f"مدل منتخب ساعت پرمصرف: {m['clf_name']}", "fig_ensemble.png")
topic(tabs[8], "یادگیری زمان شارژ و دشارژ باتری برای هر نوع روز (Q-learning).",
      f"میانگین کاهش اوج روزانه در روزهای تست: {m['reduction']:.1f}%", "fig_reinforcement.png")
