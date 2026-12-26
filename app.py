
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
    layout="wide",
    initial_sidebar_state="expanded"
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
    min-width: 285px;
    width: 285px;
}

/* Keep navigation visible for first-time visitors */
[data-testid="stSidebarCollapseButton"] {
    display: none !important;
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

.hourly-card, .forecast-day-card {
    background: #ffffff;
    border: 1px solid #dcecff;
    border-radius: 16px;
    padding: 14px 10px;
    text-align: center;
    box-shadow: 0 5px 18px rgba(30,90,145,0.07);
    min-height: 130px;
}
.hourly-time { color: #58718d; font-size: 12px; font-weight: 600; }
.hourly-icon { font-size: 25px; margin: 5px 0; }
.hourly-temp { color: #123b70; font-size: 22px; font-weight: 800; }
.hourly-detail { color: #405b78; font-size: 11px; margin-top: 4px; }
.forecast-day-name { color: #123b70; font-size: 16px; font-weight: 700; }
.forecast-day-date { color: #69819b; font-size: 11px; }
.forecast-day-condition { color: #405b78; font-size: 12px; margin: 8px 0; }
.forecast-day-temp { color: #123b70; font-size: 17px; font-weight: 700; }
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
            "precipitation_probability,precipitation,wind_speed_10m,weather_code"
        ),
        "daily": (
            "temperature_2m_max,temperature_2m_min,"
            "precipitation_sum,precipitation_probability_max,"
            "wind_speed_10m_max,weather_code"
        ),
        "timezone": "Asia/Karachi",
        "forecast_days": 7
    }

    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def weather_condition(code):
    """Convert Open-Meteo WMO weather codes into short readable conditions."""
    code = int(code) if pd.notna(code) else -1
    conditions = {
        0: "Clear sky", 1: "Mostly clear", 2: "Partly cloudy", 3: "Cloudy",
        45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Drizzle",
        55: "Heavy drizzle", 56: "Freezing drizzle", 57: "Freezing drizzle",
        61: "Light rain", 63: "Rain", 65: "Heavy rain", 66: "Freezing rain",
        67: "Heavy freezing rain", 71: "Light snow", 73: "Snow",
        75: "Heavy snow", 77: "Snow grains", 80: "Rain showers",
        81: "Rain showers", 82: "Heavy rain showers", 85: "Snow showers",
        86: "Heavy snow showers",  95: "Thunderstorm",
        96: "Thunderstorm with hail", 99: "Thunderstorm with hail"
    }
    return conditions.get(code, "Weather condition unavailable")


def weather_emoji(code):
    code = int(code) if pd.notna(code) else -1
    if code == 0: return "☀️"
    if code in (1, 2): return "🌤️"
    if code == 3: return "☁️"
    if code in (45, 48): return "🌫️"
    if 51 <= code <= 67 or 80 <= code <= 82: return "🌧️"
    if 71 <= code <= 77 or 85 <= code <= 86: return "🌨️"
    if code >= 95: return "⛈️"
    return "🌡️"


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


        st.divider()
        st.subheader("🕒 Today's Hourly Weather")
        st.caption("Hourly weather information for Faisalabad, shown by local Pakistan time.")

        hourly = weather["hourly"]
        hourly_today = pd.DataFrame({
            "time": pd.to_datetime(hourly["time"]),
            "temperature": hourly["temperature_2m"],
            "humidity": hourly["relative_humidity_2m"],
            "rain_probability": hourly["precipitation_probability"],
            "wind": hourly["wind_speed_10m"],
            "weather_code": hourly["weather_code"]
        })
        current_day = pd.Timestamp(current["time"]).date()
        hourly_today = hourly_today[hourly_today["time"].dt.date == current_day]

        if not hourly_today.empty:
            for base in range(0, len(hourly_today), 6):
                chunk = hourly_today.iloc[base:base + 6]
                cols = st.columns(6)
                for col, (_, hour_row) in zip(cols, chunk.iterrows()):
                    with col:
                        time_label = hour_row["time"].strftime("%I %p").lstrip("0")
                        emoji = weather_emoji(hour_row["weather_code"])
                        condition = weather_condition(hour_row["weather_code"])
                        st.markdown(f"""
                        <div class="hourly-card">
                            <div class="hourly-time">{time_label}</div>
                            <div class="hourly-icon">{emoji}</div>
                            <div class="hourly-temp">{hour_row["temperature"]:.1f}°</div>
                            <div class="hourly-detail">{condition}</div>
                            <div class="hourly-detail">💧 {hour_row["rain_probability"]}% rain</div>
                        </div>
                        """, unsafe_allow_html=True)
        else:
            st.info("Today's hourly forecast is not available right now.")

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
            "Maximum Temperature (°C)": daily["temperature_2m_max"],
            "Minimum Temperature (°C)": daily["temperature_2m_min"],
            "Rain Probability (%)": daily["precipitation_probability_max"],
            "Rainfall (mm)": daily["precipitation_sum"],
            "Maximum Wind Speed (km/h)": daily["wind_speed_10m_max"],
            "Weather Code": daily["weather_code"]
        })

        mean_temp = hourly_df.groupby("date")["temperature"].mean()
        mean_humidity = hourly_df.groupby("date")["humidity"].mean()

        daily_df["Mean Temperature (°C)"] = daily_df["Date"].map(mean_temp)
        daily_df["Mean Humidity (%)"] = daily_df["Date"].map(mean_humidity)

        daily_df = daily_df[
            [
                "Date",
                "Minimum Temperature (°C)",
                "Mean Temperature (°C)",
                "Maximum Temperature (°C)",
                "Mean Humidity (%)",
                "Rain Probability (%)",
                "Rainfall (mm)",
                "Maximum Wind Speed (km/h)"
            ]
        ]

        st.info("🌐 Forecast data is retrieved live from Open-Meteo.")

        st.subheader("🗓️ This Week — Day-by-Day Forecast")
        week_cols = st.columns(4)
        for idx, (_, day_row) in enumerate(daily_df.iterrows()):
            col = week_cols[idx % 4]
            day_name = pd.Timestamp(day_row["Date"]).strftime("%A")
            date_label = pd.Timestamp(day_row["Date"]).strftime("%b %d")
            code = day_row["Weather Code"]
            emoji = weather_emoji(code)
            condition = weather_condition(code)
            with col:
                st.markdown(f"""
                <div class="forecast-day-card">
                    <div class="forecast-day-name">{day_name}</div>
                    <div class="forecast-day-date">{date_label}</div>
                    <div class="hourly-icon">{emoji}</div>
                    <div class="forecast-day-condition">{condition}</div>
                    <div class="forecast-day-temp">
                        {day_row["Maximum Temperature (°C)"]:.1f}° / {day_row["Minimum Temperature (°C)"]:.1f}°
                    </div>
                    <div class="hourly-detail">🌧️ Rain chance: {day_row["Rain Probability (%)"]}%</div>
                </div>
                """, unsafe_allow_html=True)

        st.subheader("Select Forecast Date")
        selected_date = st.selectbox(
            "Choose a date",
            daily_df["Date"].tolist()
        )

        selected = daily_df[daily_df["Date"] == selected_date].iloc[0]

        x1, x2, x3 = st.columns(3)
        x1.metric(
            "🌡️ Minimum",
            f'{selected["Minimum Temperature (°C)"]:.1f} °C'
        )
        x2.metric(
            "🌤️ Mean",
            f'{selected["Mean Temperature (°C)"]:.1f} °C'
        )
        x3.metric(
            "☀️ Maximum",
            f'{selected["Maximum Temperature (°C)"]:.1f} °C'
        )

        x4, x5, x6 = st.columns(3)
        x4.metric("💧 Humidity", f'{selected["Mean Humidity (%)"]:.1f}%')
        x5.metric("🌧️ Rain Probability", f'{selected["Rain Probability (%)"]}%')
        x6.metric("💨 Wind", f'{selected["Maximum Wind Speed (km/h)"]} km/h')

        st.divider()
        st.subheader("📈 Weekly Temperature Trend")

        chart_df = daily_df.set_index("Date")[
            [
                "Minimum Temperature (°C)",
                "Mean Temperature (°C)",
                "Maximum Temperature (°C)"
            ]
        ]

        st.line_chart(chart_df)

        st.subheader("📋 Complete Weekly Forecast")
        st.dataframe(
            daily_df,
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:
        st.error(f"Forecast could not load: {e}")


# =============== CUSTOM AI PREDICTION ===============
elif page == "Custom AI Prediction":

    st.markdown(
        '<div class="section-title">🤖 Custom AI Prediction</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Enter weather conditions below. The trained model estimates "
        "the next day's mean temperature."
    )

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

    st.subheader("📅 Prediction Date Information")
    st.caption("Choose the target date first. The Day of Year feature is calculated automatically from the selected date.")

    d1, d2 = st.columns(2)
    with d1:
        prediction_month = st.selectbox(
            "Month",
            list(range(1, 13)),
            index=date.today().month - 1,
            format_func=lambda month_num: date(2000, month_num, 1).strftime("%B")
        )
    with d2:
        selected_prediction_date = st.date_input(
            "Prediction Date",
            value=date.today(),
            help="Select the date for the model's prediction date features."
        )

    day_of_year = selected_prediction_date.timetuple().tm_yday

    st.divider()
    st.subheader("🌤️ Weather Conditions")

    c1, c2, c3 = st.columns(3)

    with c1:
        temp_mean = st.number_input(
            "Mean Temperature (°C)",
            value=default_value("temperature_2m_mean"),
            min_value=-30.0,
            max_value=60.0
        )
        temp_max = st.number_input(
            "Maximum Temperature (°C)",
            value=default_value("temperature_2m_max", 30),
            min_value=-30.0,
            max_value=60.0
        )

    with c2:
        temp_min = st.number_input(
            "Minimum Temperature (°C)",
            value=default_value("temperature_2m_min", 20),
            min_value=-30.0,
            max_value=60.0
        )
        humidity = st.number_input(
            "Humidity (%)",
            value=default_value("relative_humidity_2m_mean", 50),
            min_value=0.0,
            max_value=100.0
        )

    with c3:
        rainfall = st.number_input(
            "Rainfall (mm)",
            value=default_value("precipitation_sum", 0),
            min_value=0.0,
            max_value=500.0
        )
        wind = st.number_input(
            "Wind Speed (km/h)",
            value=default_value("wind_speed_10m_max", 10),
            min_value=0.0,
            max_value=300.0
        )

    st.divider()
    st.subheader("📈 Previous Temperature Information")

    p1, p2 = st.columns(2)

    with p1:
        lag1 = st.number_input(
            "Temperature 1 Day Ago (°C)",
            value=default_value("temperature_2m_mean")
        )
        lag2 = st.number_input(
            "Temperature 2 Days Ago (°C)",
            value=default_value("temperature_2m_mean")
        )
        lag3 = st.number_input(
            "Temperature 3 Days Ago (°C)",
            value=default_value("temperature_2m_mean")
        )

    with p2:
        lag7 = st.number_input(
            "Temperature 7 Days Ago (°C)",
            value=default_value("temperature_2m_mean")
        )
        rolling3 = st.number_input(
            "3-Day Rolling Mean (°C)",
            value=default_value("temperature_2m_mean")
        )
        rolling7 = st.number_input(
            "7-Day Rolling Mean (°C)",
            value=default_value("temperature_2m_mean")
        )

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

    if st.button("🔮 Predict Temperature", type="primary"):

        input_data = pd.DataFrame(
            [[values.get(feature, 0.0) for feature in feature_names]],
            columns=feature_names
        )

        try:
            prediction = float(model.predict(input_data)[0])

            st.markdown(f"""
            <div class="hero-card">
                <h2>🤖 AI Prediction Result</h2>
                <div class="hero-temp">{prediction:.2f} °C</div>
                <p>Estimated Next-Day Mean Temperature</p>
            </div>
            """, unsafe_allow_html=True)

            st.warning(
                "This is an ML estimate based on the values you entered. "
                "It is not an official weather forecast."
            )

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
