import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime

# ── Page Config ──
st.set_page_config(
    page_title="Surge Pricing Dashboard",
    page_icon="🌧️",
    layout="wide"
)

API_BASE = "https://surge-pricing.onrender.com/api"

# ── Helpers ──
def get_weather(city):
    try:
        r = requests.get(f"{API_BASE}/weather", params={"city": city}, timeout=5)
        return r.json()
    except:
        return None

def get_prediction(data):
    try:
        r = requests.post(f"{API_BASE}/predict", json=data, timeout=5)
        return r.json()
    except:
        return None

def get_history():
    try:
        r = requests.get(f"{API_BASE}/history", timeout=5)
        return r.json()
    except:
        return []

def get_model_info():
    try:
        r = requests.get(f"{API_BASE}/model/info", timeout=5)
        return r.json()
    except:
        return {}

# ── Sidebar ──
st.sidebar.title("⚙️ Settings")
city = st.sidebar.text_input("City", value="London")
location = st.sidebar.selectbox("Location Type", [
    "city_center", "airport", "business_district", "suburbs", "residential"
])
historical_demand = st.sidebar.slider("Historical Demand", 0.0, 1.0, 0.5)
traffic_index = st.sidebar.slider("Traffic Index", 0.0, 1.0, 0.5)
predict_btn = st.sidebar.button("🔮 Predict Surge", use_container_width=True)

# ── Header ──
st.title("🌧️ AI Surge Pricing System")
st.markdown("Real-time surge pricing predictions powered by XGBoost & Live Weather Data")
st.divider()

# ── Weather Section ──
st.subheader("🌤️ Live Weather")
weather = get_weather(city)

if weather:
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("🌧️ Rainfall",    f"{weather.get('rainfall_mm', 0):.1f} mm")
    col2.metric("🌡️ Temperature", f"{weather.get('temperature_c', 0):.1f} °C")
    col3.metric("💧 Humidity",    f"{weather.get('humidity_pct', 0):.0f}%")
    col4.metric("💨 Wind Speed",  f"{weather.get('wind_speed_kmh', 0):.1f} km/h")
    col5.metric("👁️ Visibility",  f"{weather.get('visibility_km', 0):.1f} km")

    if weather.get("mock"):
        st.info("ℹ️ Using mock weather data. Add your API key in .env to get live data.")
else:
    st.error("Could not fetch weather data. Make sure Django server is running.")

st.divider()

# ── Prediction Section ──
st.subheader("🔮 Surge Prediction")

if predict_btn and weather:
    payload = {
        "location":          location,
        "rainfall_mm":       weather.get("rainfall_mm", 0),
        "temperature_c":     weather.get("temperature_c", 15),
        "humidity_pct":      weather.get("humidity_pct", 60),
        "wind_speed_kmh":    weather.get("wind_speed_kmh", 10),
        "visibility_km":     weather.get("visibility_km", 10),
        "weather_code":      weather.get("weather_code", 800),
        "historical_demand": historical_demand,
        "traffic_index":     traffic_index,
    }

    with st.spinner("Predicting..."):
        result = get_prediction(payload)

    if result and "surge_pct" in result:
        col1, col2, col3 = st.columns(3)
        col1.metric("⚡ Surge %",      f"{result['surge_pct']:.1f}%")
        col2.metric("✖️ Multiplier",   f"{result['multiplier']:.3f}x")
        col3.metric("🎯 Confidence",   f"{result['confidence_score']*100:.0f}%")

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=result["surge_pct"],
            title={"text": "Surge Pricing %"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": "darkblue"},
                "steps": [
                    {"range": [0,  30], "color": "green"},
                    {"range": [30, 60], "color": "orange"},
                    {"range": [60, 100],"color": "red"},
                ],
                "threshold": {
                    "line":  {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": result["surge_pct"]
                }
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

        # Feature drivers
        if result.get("drivers"):
            st.subheader("📊 Top Pricing Drivers")
            drivers_df = pd.DataFrame(result["drivers"])
            fig2 = px.bar(
                drivers_df,
                x="importance",
                y="feature",
                orientation="h",
                title="Feature Importance (%)",
                color="importance",
                color_continuous_scale="Blues"
            )
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.error("Prediction failed. Make sure model is trained.")

elif predict_btn and not weather:
    st.error("Could not get weather data to make prediction.")

st.divider()

# ── Historical Trends ──
st.subheader("📈 Historical Predictions")
history = get_history()

if history:
    df = pd.DataFrame(history)
    df["created_at"] = pd.to_datetime(df["created_at"])

    fig3 = px.line(
        df,
        x="created_at",
        y="surge_pct",
        color="location",
        title="Surge % Over Time by Location",
        labels={"surge_pct": "Surge %", "created_at": "Time"}
    )
    st.plotly_chart(fig3, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig4 = px.scatter(
            df,
            x="rainfall_mm",
            y="surge_pct",
            color="location",
            title="Rainfall vs Surge %",
            labels={"rainfall_mm": "Rainfall (mm)", "surge_pct": "Surge %"}
        )
        st.plotly_chart(fig4, use_container_width=True)

    with col2:
        fig5 = px.box(
            df,
            x="location",
            y="surge_pct",
            title="Surge % by Location",
            color="location"
        )
        st.plotly_chart(fig5, use_container_width=True)

    st.subheader("📋 Recent Predictions")
    st.dataframe(
        df[["created_at", "location", "rainfall_mm",
            "surge_pct", "multiplier", "confidence_score"]].head(20),
        use_container_width=True
    )
else:
    st.info("No prediction history yet. Make some predictions first!")

st.divider()

# ── Model Info ──
st.subheader("🤖 Model Performance")
model_info = get_model_info()

if model_info and model_info.get("metrics"):
    m = model_info["metrics"]
    col1, col2, col3 = st.columns(3)
    col1.metric("📉 RMSE", f"{m.get('rmse', 'N/A')}")
    col2.metric("📉 MAE",  f"{m.get('mae',  'N/A')}")
    col3.metric("📈 R²",   f"{m.get('r2',   'N/A')}")

    if model_info.get("feature_importance"):
        fi = model_info["feature_importance"]
        fi_df = pd.DataFrame(list(fi.items())[:10], columns=["Feature", "Importance"])
        fig6 = px.bar(
            fi_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Model Feature Importance",
            color="Importance",
            color_continuous_scale="Viridis"
        )
        st.plotly_chart(fig6, use_container_width=True)
else:
    st.info("Model info not available. Train the model first.")

st.divider()
st.caption("Built with Django + XGBoost + Streamlit | AI Surge Pricing System")