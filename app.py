import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Swiggy Demand Forecaster",
    page_icon="🍛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Global theme ───────────────────────────────────────────────────────────────
PRIMARY   = "#FC8019"   # Swiggy orange
DARK_BG   = "#1A1A2E"
CARD_BG   = "#16213E"
ACCENT    = "#E94560"
TEXT_MAIN = "#EAEAEA"
TEXT_MUTE = "#8892A4"
GREEN     = "#0FCB8C"
PURPLE    = "#7C6AF7"

plt.rcParams.update({
    "figure.facecolor":  DARK_BG,
    "axes.facecolor":    CARD_BG,
    "axes.edgecolor":    "#2A2A4A",
    "axes.labelcolor":   TEXT_MUTE,
    "axes.titlecolor":   TEXT_MAIN,
    "xtick.color":       TEXT_MUTE,
    "ytick.color":       TEXT_MUTE,
    "text.color":        TEXT_MAIN,
    "grid.color":        "#2A2A4A",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "sans-serif",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;600;700&display=swap');

  html, body, [class*="css"] {{
      font-family: 'DM Sans', sans-serif;
      background-color: {DARK_BG};
      color: {TEXT_MAIN};
  }}

  /* Sidebar */
  [data-testid="stSidebar"] {{
      background: linear-gradient(180deg, #0D0D1A 0%, {DARK_BG} 100%);
      border-right: 1px solid #2A2A4A;
  }}
  [data-testid="stSidebar"] .stRadio label {{
      color: {TEXT_MUTE} !important;
      font-size: 0.9rem;
      padding: 6px 0;
      transition: color 0.2s;
  }}
  [data-testid="stSidebar"] .stRadio label:hover {{
      color: {PRIMARY} !important;
  }}

  /* Main area */
  .main .block-container {{
      padding-top: 2rem;
      max-width: 1200px;
  }}

  /* Metric cards */
  [data-testid="stMetric"] {{
      background: {CARD_BG};
      border: 1px solid #2A2A4A;
      border-left: 4px solid {PRIMARY};
      border-radius: 12px;
      padding: 1.2rem 1.5rem;
      transition: transform 0.15s;
  }}
  [data-testid="stMetric"]:hover {{ transform: translateY(-2px); }}
  [data-testid="stMetricLabel"] {{ color: {TEXT_MUTE} !important; font-size: 0.8rem !important; text-transform: uppercase; letter-spacing: 0.08em; }}
  [data-testid="stMetricValue"] {{ color: {PRIMARY} !important; font-family: 'Space Grotesk', sans-serif !important; font-size: 2rem !important; font-weight: 700 !important; }}

  /* Section headers */
  h1 {{
      font-family: 'Space Grotesk', sans-serif !important;
      font-weight: 700 !important;
      font-size: 2rem !important;
      color: {TEXT_MAIN} !important;
      border-bottom: 2px solid {PRIMARY};
      padding-bottom: 0.4rem;
      margin-bottom: 1.5rem !important;
  }}
  h2, h3 {{
      font-family: 'Space Grotesk', sans-serif !important;
      color: {TEXT_MAIN} !important;
  }}

  /* Cards */
  .swiggy-card {{
      background: {CARD_BG};
      border: 1px solid #2A2A4A;
      border-radius: 14px;
      padding: 1.5rem;
      margin-bottom: 1rem;
  }}

  /* Success / info boxes */
  .stSuccess, .stInfo {{
      border-radius: 12px !important;
      font-family: 'Space Grotesk', sans-serif !important;
  }}

  /* Selectbox, slider */
  .stSelectbox > div > div, .stSlider > div {{
      background: {CARD_BG} !important;
      border-radius: 8px !important;
  }}

  /* Horizontal rule */
  hr {{ border-color: #2A2A4A; }}

  /* Pill badge */
  .badge {{
      display: inline-block;
      background: {PRIMARY}22;
      color: {PRIMARY};
      border: 1px solid {PRIMARY}55;
      border-radius: 20px;
      padding: 2px 12px;
      font-size: 0.75rem;
      font-weight: 600;
      letter-spacing: 0.05em;
      margin-right: 6px;
  }}
  .badge-green {{
      background: {GREEN}22; color: {GREEN}; border-color: {GREEN}55;
  }}
  .badge-purple {{
      background: {PURPLE}22; color: {PURPLE}; border-color: {PURPLE}55;
  }}

  /* Prediction hero */
  .pred-hero {{
      background: linear-gradient(135deg, {PRIMARY}22 0%, {ACCENT}11 100%);
      border: 1px solid {PRIMARY}44;
      border-radius: 16px;
      padding: 2rem;
      text-align: center;
      margin: 1.5rem 0;
  }}
  .pred-hero .pred-num {{
      font-family: 'Space Grotesk', sans-serif;
      font-size: 3.5rem;
      font-weight: 700;
      color: {PRIMARY};
      line-height: 1;
  }}
  .pred-hero .pred-label {{
      color: {TEXT_MUTE};
      font-size: 0.85rem;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      margin-bottom: 0.5rem;
  }}
</style>
""", unsafe_allow_html=True)

# ── Data generation ────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    np.random.seed(42)
    from datetime import datetime, timedelta
    start     = datetime(2023, 1, 1)
    n_days    = 730
    cities    = ["Bangalore", "Mumbai", "Delhi", "Hyderabad", "Chennai"]
    cuisines  = ["North Indian", "South Indian", "Chinese", "Pizza", "Biryani", "Burger", "Desserts"]
    weather   = ["Clear", "Rainy", "Cloudy", "Hot"]
    records   = []
    for i in range(n_days):
        date = start + timedelta(days=i)
        for city in cities:
            for cuisine in cuisines:
                base    = np.random.randint(200, 800)
                dow     = date.weekday()
                dow_m   = 1.4 if dow >= 5 else (1.2 if dow == 4 else 1.0)
                season_m= 1.3 if date.month in [12,1,2] else (1.15 if date.month in [6,7,8] else 1.0)
                cuis_m  = {"Biryani":1.5,"Pizza":1.3,"Burger":1.2,"North Indian":1.1,
                           "Chinese":1.0,"South Indian":0.9,"Desserts":0.8}[cuisine]
                w       = np.random.choice(weather, p=[0.5,0.2,0.2,0.1])
                w_m     = 1.3 if w=="Rainy" else (0.9 if w=="Hot" else 1.0)
                c_m     = {"Bangalore":1.3,"Mumbai":1.2,"Delhi":1.1,"Hyderabad":1.0,"Chennai":0.95}[city]
                holiday = int((date.month==10 and date.day in [2,24]) or
                              (date.month==12 and date.day==25) or
                              (date.month==1  and date.day==1))
                orders  = int(base*dow_m*season_m*cuis_m*w_m*c_m*(1.5 if holiday else 1.0)*np.random.uniform(0.85,1.15))
                records.append({"date":date,"city":city,"cuisine":cuisine,"orders":orders,
                                "weather":w,"is_holiday":holiday,"day_of_week":dow,
                                "month":date.month,"week_of_year":date.isocalendar()[1],"is_weekend":int(dow>=5)})
    return pd.DataFrame(records)


@st.cache_data
def engineer_and_train(df):
    df = df.sort_values(["city","cuisine","date"]).copy()
    le_city    = LabelEncoder(); df["city_enc"]    = le_city.fit_transform(df["city"])
    le_cuisine = LabelEncoder(); df["cuisine_enc"] = le_cuisine.fit_transform(df["cuisine"])
    le_weather = LabelEncoder(); df["weather_enc"] = le_weather.fit_transform(df["weather"])
    for lag in [7,14,28]:
        df[f"lag_{lag}"] = df.groupby(["city","cuisine"])["orders"].shift(lag)
    for w in [7,14]:
        df[f"rm_{w}"] = df.groupby(["city","cuisine"])["orders"].transform(
            lambda x: x.shift(1).rolling(w, min_periods=1).mean())
        df[f"rs_{w}"] = df.groupby(["city","cuisine"])["orders"].transform(
            lambda x: x.shift(1).rolling(w, min_periods=1).std().fillna(0))
    df = df.dropna().reset_index(drop=True)
    feats = ["city_enc","cuisine_enc","weather_enc","day_of_week","month",
             "week_of_year","is_weekend","is_holiday",
             "lag_7","lag_14","lag_28","rm_7","rm_14","rs_7","rs_15"]
    feats = ["city_enc","cuisine_enc","weather_enc","day_of_week","month",
             "week_of_year","is_weekend","is_holiday",
             "lag_7","lag_14","lag_28","rm_7","rm_14","rs_7","rs_14"]
    X, y  = df[feats], df["orders"]
    split = int(len(df)*0.8)
    model = GradientBoostingRegressor(n_estimators=150, random_state=42)
    model.fit(X.iloc[:split], y.iloc[:split])
    preds   = model.predict(X.iloc[split:])
    y_test  = y.iloc[split:]
    metrics = {
        "MAE":  round(mean_absolute_error(y_test, preds), 1),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, preds)), 1),
        "R²":   round(r2_score(y_test, preds), 3),
        "MAPE": round(np.mean(np.abs((y_test-preds)/y_test))*100, 1)
    }
    return df, model, feats, metrics, y_test, preds

# ── Load ───────────────────────────────────────────────────────────────────────
df_raw = load_data()
df, model, feats, metrics, y_test, preds = engineer_and_train(df_raw)
cities   = sorted(df_raw["city"].unique())
cuisines = sorted(df_raw["cuisine"].unique())

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='text-align:center; padding: 1rem 0 0.5rem;'>
      <div style='font-size:2.5rem;'>🍛</div>
      <div style='font-family: Space Grotesk, sans-serif; font-size:1.15rem; font-weight:700; color:{TEXT_MAIN};'>Demand Forecaster</div>
      <div style='font-size:0.75rem; color:{TEXT_MUTE}; margin-top:2px;'>Swiggy-style Analytics</div>
    </div>
    <hr style='margin:1rem 0;'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["📊  Dashboard", "🔮  Predict Orders", "📈  EDA"],
        label_visibility="collapsed"
    )

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.7rem;color:{TEXT_MUTE};text-align:center;'>Model: Gradient Boosting · 730 days · 5 cities · 7 cuisines</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
if "Dashboard" in page:
    st.markdown("# 📊 Demand Dashboard")

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE",      f"{metrics['MAE']:,}",  "orders avg. error")
    c2.metric("RMSE",     f"{metrics['RMSE']:,}", "root mean sq. error")
    c3.metric("R² Score", str(metrics['R²']),     "variance explained")
    c4.metric("MAPE",     f"{metrics['MAPE']}%",  "mean abs. % error")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Actual vs Predicted ──
    st.markdown("### Actual vs Predicted — Test Set (300 samples)")
    fig, ax = plt.subplots(figsize=(13, 3.5))
    ax.fill_between(range(300), preds[:300]*0.9, preds[:300]*1.1,
                    alpha=0.15, color=GREEN, label="±10% band")
    ax.plot(y_test.values[:300], label="Actual",    color=ACCENT,  linewidth=1.4, alpha=0.9)
    ax.plot(preds[:300],         label="Predicted", color=GREEN,   linewidth=1.4, linestyle="--")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlabel("Sample index"); ax.set_ylabel("Orders")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig); plt.close()

    # ── Heatmap + Feature Importance ──
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("### Demand Heatmap — City × Cuisine")
        pivot = df.groupby(["city","cuisine"])["orders"].mean().unstack()
        fig, ax = plt.subplots(figsize=(9, 4.5))
        sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd",
                    linewidths=0.5, linecolor="#1A1A2E",
                    annot_kws={"size": 8, "color": "white"}, ax=ax)
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.tick_params(axis='x', rotation=30, labelsize=8)
        ax.tick_params(axis='y', rotation=0,  labelsize=8)
        fig.tight_layout()
        st.pyplot(fig); plt.close()

    with col2:
        st.markdown("### Feature Importance")
        imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=True).tail(10)
        colors = [PRIMARY if i >= 8 else PURPLE for i in range(len(imp))]
        fig, ax = plt.subplots(figsize=(6, 4.5))
        imp.plot(kind="barh", color=colors[::-1], ax=ax, edgecolor="none")
        ax.set_xlabel("Importance"); ax.grid(axis='x', alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Weekly Seasonality ──
    st.markdown("### Weekly Order Seasonality")
    weekly = df.groupby("day_of_week")["orders"].mean()
    days   = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    bar_colors = [PRIMARY if i >= 5 else PURPLE for i in range(7)]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    bars = ax.bar(days, weekly.values, color=bar_colors, edgecolor="none", width=0.6)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f"{int(bar.get_height()):,}", ha='center', va='bottom', fontsize=8, color=TEXT_MUTE)
    ax.set_ylabel("Avg Orders"); ax.grid(axis='y', alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    st.pyplot(fig); plt.close()

    # ── Key Insights ──
    st.markdown("### 💡 Key Business Insights")
    i1, i2, i3, i4 = st.columns(4)
    for col, icon, title, body in [
        (i1, "🌧️", "Rainy Weather Surge",  "+30% orders during rain — leverage dynamic surge pricing"),
        (i2, "🍛", "Biryani Leads",         "Biryani tops demand across all 5 cities consistently"),
        (i3, "📅", "Weekend Spike",          "Saturday & Sunday are 40% higher than weekday average"),
        (i4, "🎉", "Holiday Multiplier",     "Holiday order volume hits 1.5× normal — critical for fleet"),
    ]:
        with col:
            st.markdown(f"""
            <div class='swiggy-card' style='border-left:4px solid {PRIMARY};'>
              <div style='font-size:1.6rem;'>{icon}</div>
              <div style='font-weight:600; font-size:0.9rem; margin:6px 0 4px;'>{title}</div>
              <div style='font-size:0.78rem; color:{TEXT_MUTE};'>{body}</div>
            </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — PREDICT
# ─────────────────────────────────────────────────────────────────────────────
elif "Predict" in page:
    st.markdown("# 🔮 Predict Order Volume")
    st.markdown(f"<div style='color:{TEXT_MUTE}; margin-bottom:1.5rem;'>Configure inputs to forecast expected demand for any city-cuisine-condition combination.</div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        city    = st.selectbox("🏙️ City",    cities)
        cuisine = st.selectbox("🍽️ Cuisine", cuisines)
    with col2:
        weather     = st.selectbox("🌤️ Weather", ["Clear", "Rainy", "Cloudy", "Hot"])
        day_of_week = st.slider("📅 Day of Week (0=Mon, 6=Sun)", 0, 6, 5)
    with col3:
        month      = st.slider("📆 Month", 1, 12, 6)
        is_holiday = st.toggle("🎉 Is Holiday?")

    st.markdown("#### 📦 Recent Order History (Lag Inputs)")
    lc1, lc2, lc3 = st.columns(3)
    with lc1: lag7  = st.number_input("Orders — 7 days ago",  200, 2000, 500, step=10)
    with lc2: lag14 = st.number_input("Orders — 14 days ago", 200, 2000, 480, step=10)
    with lc3: lag28 = st.number_input("Orders — 28 days ago", 200, 2000, 460, step=10)

    try:
        le_city    = LabelEncoder().fit(df["city"])
        le_cuisine = LabelEncoder().fit(df["cuisine"])
        le_weather = LabelEncoder().fit(df["weather"])

        woy        = (month - 1) * 4 + 2
        is_weekend = int(day_of_week >= 5)
        rm7  = (lag7 + lag14) / 2
        rm14 = (lag7 + lag14 + lag28) / 3
        rs7  = np.std([lag7, lag14])
        rs14 = np.std([lag7, lag14, lag28])

        row = pd.DataFrame([{
            "city_enc":    le_city.transform([city])[0],
            "cuisine_enc": le_cuisine.transform([cuisine])[0],
            "weather_enc": le_weather.transform([weather])[0],
            "day_of_week": day_of_week, "month": month,
            "week_of_year": woy, "is_weekend": is_weekend,
            "is_holiday": int(is_holiday),
            "lag_7": lag7, "lag_14": lag14, "lag_28": lag28,
            "rm_7": rm7, "rm_14": rm14, "rs_7": rs7, "rs_14": rs14
        }])
        pred = int(model.predict(row)[0])
        low, high = int(pred * 0.9), int(pred * 1.1)

        # Hero prediction display
        day_names = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        st.markdown(f"""
        <div class='pred-hero'>
          <div class='pred-label'>Forecasted Orders</div>
          <div class='pred-num'>{pred:,}</div>
          <div style='color:{TEXT_MUTE}; font-size:0.85rem; margin-top:0.6rem;'>
            {cuisine} · {city} · {day_names[day_of_week]} · {weather}
          </div>
          <div style='margin-top:1rem;'>
            <span class='badge'>Low {low:,}</span>
            <span class='badge-green'>Expected {pred:,}</span>
            <span class='badge badge-purple'>High {high:,}</span>
          </div>
          <div style='color:{TEXT_MUTE}; font-size:0.72rem; margin-top:0.8rem;'>±10% confidence band</div>
        </div>""", unsafe_allow_html=True)

        # Mini sparkline trend
        st.markdown("#### 📉 Demand Trajectory (lag inputs trend)")
        fig, ax = plt.subplots(figsize=(7, 2.5))
        x_pts  = [28, 14, 7, 0]
        y_pts  = [lag28, lag14, lag7, pred]
        ax.plot(x_pts, y_pts, color=PRIMARY, marker="o", markersize=7, linewidth=2)
        ax.fill_between(x_pts, y_pts, alpha=0.1, color=PRIMARY)
        ax.set_xticks(x_pts)
        ax.set_xticklabels(["28d ago","14d ago","7d ago","Today"])
        ax.set_ylabel("Orders")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.invert_xaxis()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig); plt.close()

    except Exception as e:
        st.error(f"Prediction error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — EDA
# ─────────────────────────────────────────────────────────────────────────────
elif "EDA" in page:
    st.markdown("# 📈 Exploratory Data Analysis")

    city_filter = st.multiselect("Filter by City", cities, default=cities[:3])
    df_f = df[df["city"].isin(city_filter)] if city_filter else df

    # ── Monthly Trend ──
    st.markdown("### Monthly Order Trend by Cuisine")
    monthly = df_f.groupby(["month","cuisine"])["orders"].mean().reset_index()
    palette = [PRIMARY, GREEN, ACCENT, PURPLE, "#F7C59F", "#4ECDC4", "#FFE66D"]
    fig, ax = plt.subplots(figsize=(12, 4))
    for idx, c in enumerate(monthly["cuisine"].unique()):
        sub = monthly[monthly["cuisine"] == c]
        ax.plot(sub["month"], sub["orders"], marker="o", markersize=4,
                label=c, color=palette[idx % len(palette)], linewidth=1.8, alpha=0.9)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
    ax.set_ylabel("Avg Orders")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig); plt.close()

    # ── Weather + Holiday side by side ──
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🌤️ Weather Impact on Orders")
        weather_avg = df_f.groupby("weather")["orders"].mean().sort_values(ascending=False)
        w_colors    = {w: c for w, c in zip(["Rainy","Cloudy","Clear","Hot"], [PRIMARY, PURPLE, GREEN, ACCENT])}
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bars = ax.bar(weather_avg.index, weather_avg.values,
                      color=[w_colors.get(w, TEXT_MUTE) for w in weather_avg.index],
                      edgecolor="none", width=0.55)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                    f"{int(bar.get_height()):,}", ha='center', va='bottom', fontsize=8, color=TEXT_MUTE)
        ax.set_ylabel("Avg Orders"); ax.grid(axis='y', alpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        fig.tight_layout()
        st.pyplot(fig); plt.close()

    with col2:
        st.markdown("### 🎉 Holiday vs Non-Holiday")
        h = df_f.groupby("is_holiday")["orders"].mean()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bars = ax.bar(["Non-Holiday", "Holiday"], h.values,
                      color=[PURPLE, PRIMARY], edgecolor="none", width=0.45)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                    f"{int(bar.get_height()):,}", ha='center', va='bottom', fontsize=8, color=TEXT_MUTE)
        ax.set_ylabel("Avg Orders"); ax.grid(axis='y', alpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        fig.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Cuisine distribution ──
    st.markdown("### 🍽️ Cuisine Order Distribution")
    cuisine_avg = df_f.groupby("cuisine")["orders"].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    colors = [PRIMARY if i >= len(cuisine_avg)-2 else PURPLE for i in range(len(cuisine_avg))]
    cuisine_avg.plot(kind="barh", color=colors, edgecolor="none", ax=ax)
    ax.set_xlabel("Avg Orders")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig); plt.close()

    # ── City comparison ──
    st.markdown("### 🏙️ City-wise Total Order Volume")
    city_total = df_f.groupby("city")["orders"].sum().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 3))
    city_total.plot(kind="barh", color=PRIMARY, edgecolor="none", alpha=0.85, ax=ax)
    ax.set_xlabel("Total Orders")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1e6):.1f}M"))
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig); plt.close()
