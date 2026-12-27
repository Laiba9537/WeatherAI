
import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
from datetime import date
from pathlib import Path

# =============== PAGE CONFIG ===============
st.set_page_config(
    page_title="WeatherAI | Faisalabad",
    page_icon="🌤️",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "faisalabad_weather_data.csv"
MODEL_FILE = BASE_DIR / "weather_best_model.pkl"
FEATURE_FILE = BASE_DIR / "weather_features.pkl"
RESULTS_FILE = BASE_DIR / "weather_model_results.csv"

LATITUDE = 31.4504
LONGITUDE = 73.1350
API_URL = "https://api.open-meteo.com/v1/forecast"

# =============== BLUE SKY THEME ===============
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #eaf5ff 0%, #f6faff 55%, #e7f2ff 100%);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102b50, #174d7c);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    background: linear-gradient(90deg, #123b70, #168bd2);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 43px;
    font-weight: 800;
    letter-spacing: -1px;
}

.subtitle {
    color: #58718d;
    font-size: 15px;
    margin-top: -12px;
}

.section-title {
    color: #123b70;
    font-size: 25px;
    font-weight: 700;
}

.hero-card {
    background: linear-gradient(120deg, #12345b, #147bb7);
    padding: 30px;
    border-radius: 22px;
    color: white;
    box-shadow: 0 10px 25px rgba(18,59,112,0.16);
    margin: 12px 0 22px 0;
}

.hero-card h2 {
    color: white;
    font-size: 30px;
}

.hero-temp {
    font-size: 54px;
    font-weight: 800;
    color: #a9e4ff;
}

.weather-card {
    background: white;
    border: 1px solid #dcecff;
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 5px 18px rgba(30,90,145,0.07);
    min-height: 110px;
}

.card-label {
    color: #69819b;
    font-size: 13px;
    font-weight: 600;
}

.card-value {
    color: #123b70;
    font-size: 25px;
    font-weight: 800;
    margin-top: 6px;
}

div[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid #dcecff;
    border-radius: 16px;
    padding: 16px;
    box-shadow: 0 4px 14px rgba(30,90,145,0.06);
}

/* Improve contrast of Streamlit metric cards on the light background */
div[data-testid="stMetric"] label,
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p,
div[data-testid="stMetricLabel"] span {
    color: #334155 !important;
    opacity: 1 !important;
}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] div,
div[data-testid="stMetricValue"] > div {
    color: #102b50 !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #102b50 !important;
    font-weight: 700 !important;
}

div[data-testid="stMetricDelta"],
div[data-testid="stMetricDelta"] svg {
    opacity: 1 !important;
}

/* Keep regular Streamlit text readable on the pale blue page */
.stApp, .stApp p, .stApp label, .stApp li,
.stApp [data-testid="stMarkdownContainer"] {
    color: #243b53;
}

.hero-card, .hero-card p, .hero-card h2 {
    color: #ffffff !important;
    opacity: 1 !important;
}

.stApp h1, .stApp h2, .stApp h3,
.stApp [data-testid="stSubheader"] {
    color: #123b70 !important;
    opacity: 1 !important;
}

.stButton > button {
    background: linear-gradient(90deg, #1267a5, #20a4df);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 22px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #0d4f85, #1687c5);
    color: white;
    border: none;
}

div[data-testid="stDataFrame"] {
    background: white;
    border-radius: 14px;
}

h1, h2, h3 {
    color: #123b70;
}

hr {
    border-color: #d5e8fa;
}

.footer {
    text-align: center;
    color: #6d8299;
    font-size: 12px;
    padding: 18px;
}
</style>
""", unsafe_allow_html=True)


# =============== DATA FUNCTIONS ===============
@st.cache_data
def load_dataset():
    if not DATA_FILE.exists():
        return None
    data = pd.read_csv(DATA_FILE)
    data["time"] = pd.to_datetime(data["time"])
    return data.sort_values("time").reset_index(drop=True)


@st.cache_data(ttl=600)
def get_weather():
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "current": (
            "temperature_2m,relative_humidity_2m,"
            "precipitation,wind_speed_10m"
        ),
        "hourly": (
            "temperature_2m,relative_humidity_2m,"
            "precipitation_probability,precipitation,wind_speed_10m"
        ),
        "daily": (
            "weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_sum,precipitation_probability_max,"
            "wind_speed_10m_max"
        ),
        "timezone": "Asia/Karachi",
        "forecast_days": 7
    }

    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


df = load_dataset()


# =============== HEADER ===============
st.markdown(
    '<div class="main-title">🌤️ WeatherAI</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Smart Time Series Weather Prediction | Faisalabad, Pakistan</div>',
    unsafe_allow_html=True
)

st.divider()


# =============== SIDEBAR ===============
st.sidebar.markdown("# 🌤️ WeatherAI")
st.sidebar.markdown("### Smart Weather System")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home Dashboard",
        "7-Day Weather Forecast",
        "Custom AI Prediction",
        "Historical Analysis",
        "Model Performance"
    ]
)

st.sidebar.divider()
st.sidebar.caption("📍 Faisalabad, Pakistan")
st.sidebar.caption("🌡️ Temperature unit: Celsius")


# =============== HOME DASHBOARD ===============
if page == "Home Dashboard":

    st.markdown(
        '<div class="section-title">🏠 Weather Dashboard</div>',
        unsafe_allow_html=True
    )

    try:
        weather = get_weather()
        current = weather["current"]

        st.markdown(f"""
        <div class="hero-card">
            <h2>📍 Faisalabad, Pakistan</h2>
            <div class="hero-temp">{current["temperature_2m"]} °C</div>
            <p>Current Temperature</p>
            <p>Live weather information powered by Open-Meteo</p>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "💧 Humidity",
            f'{current["relative_humidity_2m"]}%'
        )
        c2.metric(
            "🌧️ Precipitation",
            f'{current["precipitation"]} mm'
        )
        c3.metric(
            "💨 Wind Speed",
            f'{current["wind_speed_10m"]} km/h'
        )
        c4.metric(
            "🌡️ Temperature",
            f'{current["temperature_2m"]} °C'
        )

    except Exception as e:
        st.error(f"Weather API error: {e}")

    st.divider()
    st.subheader("📊 Historical Dataset Overview")

    if df is not None:
        a, b, c = st.columns(3)
        a.metric("Total Records", f"{len(df):,}")
        b.metric("Start Date", str(df["time"].min().date()))
        c.metric("End Date", str(df["time"].max().date()))

        st.subheader("Recent Weather Records")
        st.dataframe(
            df.tail(10),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning("Historical dataset not found.")


# =============== 7 DAY FORECAST ===============
elif page == "7-Day Weather Forecast":

    st.markdown(
        '<div class="section-title">📅 7-Day Weather Forecast</div>',
        unsafe_allow_html=True
    )
    st.markdown("<p style='color:#64748b;margin-top:-8px;'>Faisalabad, Pakistan · Live forecast</p>", unsafe_allow_html=True)

    # Forecast page-only styling: clean monochrome cards inspired by modern weather apps.
    st.markdown("""
    <style>
    .forecast-day-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 17px;
        padding: 13px 8px;
        text-align: center;
        min-height: 155px;
        box-shadow: 0 3px 12px rgba(15,23,42,.045);
    }
    .forecast-day-card .day {font-size:12px;font-weight:700;color:#475569;}
    .forecast-day-card .icon {font-size:28px;margin:8px 0;}
    .forecast-day-card .high {font-size:18px;font-weight:800;color:#111827;}
    .forecast-day-card .low {font-size:14px;font-weight:600;color:#94a3b8;}
    .forecast-day-card .rain {font-size:11px;color:#64748b;margin-top:7px;}
    .forecast-selected-panel {
        background: #111827;
        border-radius: 22px;
        padding: 22px 25px;
        color: white;
        margin: 12px 0 18px 0;
    }
    .forecast-selected-panel * {color:white !important;}
    </style>
    """, unsafe_allow_html=True)

    def weather_emoji(code):
        code = int(code) if pd.notna(code) else 0
        if code == 0:
            return "☀️", "Clear"
        if code in (1, 2):
            return "🌤️", "Mostly clear"
        if code == 3:
            return "☁️", "Cloudy"
        if code in (45, 48):
            return "🌫️", "Fog"
        if code in (51, 53, 55, 56, 57):
            return "🌦️", "Drizzle"
        if code in (61, 63, 65, 66, 67, 80, 81, 82):
            return "🌧️", "Rain"
        if code in (71, 73, 75, 77, 85, 86):
            return "❄️", "Snow"
        if code in ( thunderstorms := (95, 96, 99) ):
            return "⛈️", "Thunderstorm"
        return "🌥️", "Mixed conditions"

    try:
        weather = get_weather()
        daily = weather["daily"]
        hourly = weather["hourly"]

        hourly_df = pd.DataFrame({
            "time": pd.to_datetime(hourly["time"]),
            "temperature": hourly["temperature_2m"],
            "humidity": hourly["relative_humidity_2m"]
        })
        hourly_df["date"] = hourly_df["time"].dt.date

        daily_df = pd.DataFrame({
            "Date": pd.to_datetime(daily["time"]).date,
            "Weather Code": daily.get("weather_code", [0] * len(daily["time"])),
            "Maximum Temperature (°C)": daily["temperature_2m_max"],
            "Minimum Temperature (°C)": daily["temperature_2m_min"],
            "Rain Probability (%)": daily["precipitation_probability_max"],
            "Rainfall (mm)": daily["precipitation_sum"],
            "Maximum Wind Speed (km/h)": daily["wind_speed_10m_max"]
        })

        mean_temp = hourly_df.groupby("date")["temperature"].mean()
        mean_humidity = hourly_df.groupby("date")["humidity"].mean()
        daily_df["Mean Temperature (°C)"] = daily_df["Date"].map(mean_temp)
        daily_df["Mean Humidity (%)"] = daily_df["Date"].map(mean_humidity)
        daily_df["Weather"] = daily_df["Weather Code"].apply(lambda c: weather_emoji(c)[1])
        daily_df["Icon"] = daily_df["Weather Code"].apply(lambda c: weather_emoji(c)[0])

        st.caption("🌐 Forecast is fetched live from Open-Meteo. Forecast values can change as weather conditions update.")
        st.markdown("### 🗓️ Your week at a glance")

        cards = st.columns(len(daily_df))
        for col, (_, row) in zip(cards, daily_df.iterrows()):
            day_label = pd.Timestamp(row["Date"]).strftime("%a")
            rain_value = row["Rain Probability (%)"]
            rain_label = f"💧 {int(rain_value)}%" if pd.notna(rain_value) else "💧 —"
            with col:
                st.markdown(f"""
                <div class="forecast-day-card">
                    <div class="day">{day_label}<br>{pd.Timestamp(row['Date']).strftime('%d %b')}</div>
                    <div class="icon">{row['Icon']}</div>
                    <div class="high">{row['Maximum Temperature (°C)']:.0f}°</div>
                    <div class="low">{row['Minimum Temperature (°C)']:.0f}°</div>
                    <div class="rain">{rain_label}</div>
                </div>
                """, unsafe_allow_html=True)

        st.divider()
        st.markdown("### 🔎 Detailed forecast")
        selected_date = st.selectbox(
            "Select a day to see its details",
            daily_df["Date"].tolist(),
            format_func=lambda d: pd.Timestamp(d).strftime("%A, %d %B %Y")
        )
        selected = daily_df[daily_df["Date"] == selected_date].iloc[0]
        icon, description = weather_emoji(selected["Weather Code"])

        st.markdown(f"""
        <div class="forecast-selected-panel">
            <div style="font-size:14px;opacity:.85">{pd.Timestamp(selected_date).strftime('%A, %d %B')}</div>
            <div style="display:flex;align-items:center;gap:18px;flex-wrap:wrap;">
                <div style="font-size:48px;line-height:1.2">{icon}</div>
                <div>
                    <div style="font-size:34px;font-weight:800;line-height:1.2">{selected['Mean Temperature (°C)']:.1f}°C</div>
                    <div style="font-size:15px">{description} · High {selected['Maximum Temperature (°C)']:.1f}° / Low {selected['Minimum Temperature (°C)']:.1f}°</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("💧 Mean Humidity", f"{selected['Mean Humidity (%)']:.0f}%" if pd.notna(selected["Mean Humidity (%)"]) else "—")
        m2.metric("🌧️ Rain Chance", f"{selected['Rain Probability (%)']:.0f}%" if pd.notna(selected["Rain Probability (%)"]) else "—")
        m3.metric("🌦️ Rainfall", f"{selected['Rainfall (mm)']:.1f} mm" if pd.notna(selected["Rainfall (mm)"]) else "—")
        m4.metric("💨 Max Wind", f"{selected['Maximum Wind Speed (km/h)']:.1f} km/h" if pd.notna(selected["Maximum Wind Speed (km/h)"]) else "—")

        st.divider()
        st.markdown("### 📈 7-day temperature trend")
        chart_df = daily_df.set_index("Date")[[
            "Minimum Temperature (°C)",
            "Mean Temperature (°C)",
            "Maximum Temperature (°C)"
        ]]
        st.line_chart(chart_df, use_container_width=True)

        with st.expander("📋 View complete weekly forecast table"):
            table_df = daily_df[[
                "Date", "Weather", "Minimum Temperature (°C)",
                "Mean Temperature (°C)", "Maximum Temperature (°C)",
                "Mean Humidity (%)", "Rain Probability (%)", "Rainfall (mm)",
                "Maximum Wind Speed (km/h)"
            ]].copy()
            st.dataframe(table_df, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Forecast could not load: {e}")


# =============== CUSTOM AI PREDICTION ===============
elif page == "Custom AI Prediction":

    st.markdown("""
    <div style="border:1px solid #d8d8d8;border-radius:22px;padding:24px 26px;margin:4px 0 20px;background:linear-gradient(135deg,#ffffff,#f4f4f4);">
        <div style="font-size:13px;letter-spacing:2px;text-transform:uppercase;color:#666;font-weight:700;">WeatherAI · Smart estimation</div>
        <div style="font-size:30px;font-weight:800;color:#111;margin-top:5px;">🤖 Custom AI Prediction</div>
        <div style="font-size:14px;color:#555;margin-top:7px;">Enter weather details and let the trained model estimate the next-day mean temperature.</div>
    </div>
    """, unsafe_allow_html=True)

    if not MODEL_FILE.exists() or not FEATURE_FILE.exists():
        st.error("Model or feature file not found.")
        st.stop()

    try:
        model = joblib.load(MODEL_FILE)
        feature_names = joblib.load(FEATURE_FILE)
    except Exception as e:
        st.error(f"Model loading error: {e}")
        st.stop()

    latest = df.iloc[-1] if df is not None else None

    def default_value(column, fallback=25.0):
        if latest is not None and column in df.columns:
            value = latest[column]
            if pd.notna(value):
                return float(value)
        return fallback

    st.markdown("### 🌦️ Weather conditions")
    st.caption("Current / observed weather values used as model inputs")

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            temp_mean = st.number_input("🌡️ Mean Temperature (°C)", value=default_value("temperature_2m_mean"), min_value=-30.0, max_value=60.0, step=0.1)
            temp_max = st.number_input("☀️ Maximum Temperature (°C)", value=default_value("temperature_2m_max", 30), min_value=-30.0, max_value=60.0, step=0.1)
        with c2:
            temp_min = st.number_input("❄️ Minimum Temperature (°C)", value=default_value("temperature_2m_min", 20), min_value=-30.0, max_value=60.0, step=0.1)
            humidity = st.number_input("💧 Humidity (%)", value=default_value("relative_humidity_2m_mean", 50), min_value=0.0, max_value=100.0, step=1.0)
        with c3:
            rainfall = st.number_input("🌧️ Rainfall (mm)", value=default_value("precipitation_sum", 0), min_value=0.0, max_value=500.0, step=0.1)
            wind = st.number_input("💨 Wind Speed (km/h)", value=default_value("wind_speed_10m_max", 10), min_value=0.0, max_value=300.0, step=0.5)

    st.markdown("### 📈 Temperature history")
    st.caption("Recent temperatures and rolling averages help the model identify patterns")
    with st.container(border=True):
        p1, p2, p3 = st.columns(3)
        with p1:
            lag1 = st.number_input("1 day ago (°C)", value=default_value("temperature_2m_mean"), step=0.1)
            lag2 = st.number_input("2 days ago (°C)", value=default_value("temperature_2m_mean"), step=0.1)
        with p2:
            lag3 = st.number_input("3 days ago (°C)", value=default_value("temperature_2m_mean"), step=0.1)
            lag7 = st.number_input("7 days ago (°C)", value=default_value("temperature_2m_mean"), step=0.1)
        with p3:
            rolling3 = st.number_input("3-day rolling mean (°C)", value=default_value("temperature_2m_mean"), step=0.1)
            rolling7 = st.number_input("7-day rolling mean (°C)", value=default_value("temperature_2m_mean"), step=0.1)

    st.markdown("### 🗓️ Prediction date")
    with st.container(border=True):
        prediction_date = st.date_input(
            "Select prediction date",
            value=date.today(),
            help="Choose a date from the calendar. Month and day-of-year are calculated automatically."
        )
        prediction_month = prediction_date.month
        day_of_year = prediction_date.timetuple().tm_yday

    values = {
        "temperature_2m_mean": temp_mean,
        "temperature_2m_max": temp_max,
        "temperature_2m_min": temp_min,
        "relative_humidity_2m_mean": humidity,
        "precipitation_sum": rainfall,
        "wind_speed_10m_max": wind,
        "temp_lag_1": lag1,
        "temp_lag_2": lag2,
        "temp_lag_3": lag3,
        "temp_lag_7": lag7,
        "temp_rolling_mean_3": rolling3,
        "temp_rolling_mean_7": rolling7,
        "month": prediction_month,
        "day_of_year": day_of_year
    }

    st.markdown(" ")
    predict_clicked = st.button("✨  Generate AI Prediction", type="primary", use_container_width=True)

    if predict_clicked:
        input_data = pd.DataFrame([[values.get(feature, 0.0) for feature in feature_names]], columns=feature_names)
        try:
            prediction = float(model.predict(input_data)[0])
            # Visual scale is illustrative only; it does not classify the weather.
            scale_pct = max(0, min(100, (prediction + 10) / 50 * 100))
            st.markdown(f"""
            <div style="margin-top:22px;border:1px solid #cfcfcf;border-radius:24px;padding:26px;background:#111;color:#fff;">
                <div style="font-size:12px;letter-spacing:2px;text-transform:uppercase;color:#c9c9c9;font-weight:700;">Your AI result</div>
                <div style="display:flex;align-items:center;gap:18px;flex-wrap:wrap;margin-top:8px;">
                    <div style="font-size:56px;line-height:1.1;">🌡️</div>
                    <div>
                        <div style="font-size:48px;font-weight:800;line-height:1.1;color:#fff;">{prediction:.2f}°C</div>
                        <div style="font-size:15px;color:#ddd;margin-top:5px;">Estimated next-day mean temperature</div>
                    </div>
                </div>
                <div style="margin-top:20px;background:#3b3b3b;border-radius:99px;height:9px;overflow:hidden;">
                    <div style="height:9px;width:{scale_pct:.1f}%;background:linear-gradient(90deg,#aaa,#fff);border-radius:99px;"></div>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:11px;color:#bbb;margin-top:6px;"><span>−10°C</span><span>40°C</span></div>
            </div>
            """, unsafe_allow_html=True)
            st.warning("This is an ML estimate based on the values you entered. It is not an official weather forecast.")
        except Exception as e:
            st.error(f"Prediction error: {e}")

# =============== HISTORICAL ANALYSIS ===============
elif page == "Historical Analysis":

    st.markdown(
        '<div class="section-title">📊 Historical Weather Analysis</div>',
        unsafe_allow_html=True
    )

    if df is None:
        st.error("Historical dataset not found.")
        st.stop()

    st.info("Explore historical weather records from your dataset.")

    min_date = df["time"].min().date()
    max_date = df["time"].max().date()

    selected_date = st.date_input(
        "Select Historical Date",
        value=max_date,
        min_value=min_date,
        max_value=max_date
    )

    selected_row = df[df["time"].dt.date == selected_date]

    if not selected_row.empty:
        st.subheader(f"🌤️ Weather on {selected_date}")
        st.dataframe(
            selected_row,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning("No record found for this date.")

    st.divider()
    st.subheader("🌡️ Historical Temperature Trend")

    temp_columns = [
        col for col in [
            "temperature_2m_mean",
            "temperature_2m_max",
            "temperature_2m_min"
        ] if col in df.columns
    ]

    if temp_columns:
        st.line_chart(
            df.set_index("time")[temp_columns]
        )

    st.subheader("🌧️ Historical Rainfall")

    if "precipitation_sum" in df.columns:
        st.bar_chart(
            df.set_index("time")["precipitation_sum"]
        )


# =============== MODEL PERFORMANCE ===============
elif page == "Model Performance":

    st.markdown(
        '<div class="section-title">📈 Model Performance</div>',
        unsafe_allow_html=True
    )

    if RESULTS_FILE.exists():
        results = pd.read_csv(RESULTS_FILE)
        st.subheader("Model Comparison")
        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning("Model results file not found.")

    st.divider()
    st.subheader("🏆 Best Model Results")

    a, b, c = st.columns(3)

    a.metric("MAE", "0.860 °C")
    b.metric("RMSE", "1.181 °C")
    c.metric("R² Score", "0.9787")

    st.info(
        "MAE and RMSE show prediction error in Celsius. "
        "R² measures how well the model explains variation in the target."
    )


# =============== FOOTER ===============
st.divider()

st.markdown("""
<div class="footer">
    🌤️ WeatherAI | Faisalabad, Pakistan<br>
    Smart Time Series Weather Prediction | All temperatures in °C
</div>
""", unsafe_allow_html=True)
