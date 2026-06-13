# 🌧️ AI-Based Dynamic Surge Pricing System

An AI-powered surge pricing prediction system that estimates percentage price increases during different weather conditions using real-time weather data and machine learning.

---

## 🚀 Live Demo
Coming soon after deployment on Render.
https://surge-pricing.onrender.com/api/health

## 📌 Project Overview

This system predicts surge pricing percentages for ride-sharing and delivery services based on:
- Live weather conditions (rain, wind, visibility)
- Time of day and day of week
- Location type
- Historical demand
- Traffic conditions

---

## 🏗️ Project Structure
surge-pricing/

├── backend/

│   ├── api/          → Django REST API endpoints

│   ├── config/       → Django settings and URLs

│   └── ml/           → XGBoost ML model

├── frontend/

│   └── dashboard.py  → Streamlit interactive dashboard

├── docs/             → Documentation

├── scripts/          → Helper scripts

├── .gitignore

├── README.md

└── requirements.txt

---

## 🧠 Machine Learning Model

- **Algorithm:** XGBoost Regression
- **Training Data:** 5,000 synthetic data points based on real-world pricing logic
- **R² Score:** 0.88 (88% accuracy)
- **RMSE:** 2.30
- **MAE:** 1.84

### Input Features
| Feature | Description |
|---------|-------------|
| rainfall_mm | Rainfall intensity in millimeters |
| temperature_c | Temperature in Celsius |
| humidity_pct | Humidity percentage |
| wind_speed_kmh | Wind speed in km/h |
| visibility_km | Visibility in kilometers |
| weather_code | OpenWeatherMap weather code |
| hour_of_day | Hour of the day (0-23) |
| day_of_week | Day of the week (0-6) |
| location | Location type |
| historical_demand | Historical demand index (0-1) |
| traffic_index | Traffic congestion index (0-1) |

### Target Variable
- **surge_pct** → Surge pricing percentage (0-100%)

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /api/health | Health check |
| GET | /api/weather?city=London | Get live weather |
| POST | /api/predict | Get surge prediction |
| GET | /api/history | Get prediction history |
| GET | /api/model/info | Get model metrics |
| POST | /api/model/retrain | Retrain the model |

### Example Prediction Request
```json
POST /api/predict
{
    "location": "city_center",
    "rainfall_mm": 15.0,
    "temperature_c": 12.0,
    "humidity_pct": 85.0,
    "wind_speed_kmh": 25.0,
    "visibility_km": 3.0,
    "weather_code": 501,
    "historical_demand": 0.8,
    "traffic_index": 0.7
}
```

### Example Response
```json
{
    "surge_pct": 78.7,
    "multiplier": 1.787,
    "confidence_score": 0.78,
    "drivers": [...],
    "timestamp": "2026-06-13T10:18:24"
}
```

---

## 📊 Dashboard Features

- 🌤️ Live weather monitoring
- 🔮 Surge pricing prediction with gauge chart
- 📈 Historical trends visualization
- 📊 Feature importance charts
- 🤖 Model performance metrics
- 🗺️ Location based predictions

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| ML Model | XGBoost, Scikit-learn, Pandas, NumPy |
| Backend | Django, Django REST Framework |
| Frontend | Streamlit, Plotly |
| Database | SQLite (dev), PostgreSQL (prod) |
| Weather API | OpenWeatherMap |
| Deployment | Render |

---

## ⚙️ Local Setup

### Prerequisites
- Python 3.10+
- Anaconda
- Git

### Installation

**1. Clone the repository**
```bash
git clone https://github.com/Abdul769469/surge-pricing.git
cd surge-pricing
```

**2. Create conda environment**
```bash
conda create -n surge-env python=3.10
conda activate surge-env
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Set up environment variables**
```bash
# Create .env file and add:
DJANGO_SECRET_KEY=your-secret-key
WEATHER_API_KEY=your-openweathermap-api-key
```

**5. Train the ML model**
```bash
cd backend
python -m ml.model
```

**6. Run migrations**
```bash
python manage.py makemigrations api
python manage.py migrate
```

**7. Start Django server**
```bash
python manage.py runserver
```

**8. Start Streamlit dashboard**
```bash
# Open new terminal
cd frontend
streamlit run dashboard.py
```

**9. Open in browser**

Django API  → http://127.0.0.1:8000/api/health

Dashboard   → http://localhost:8501


---

## 📈 How Surge Pricing Works

| Surge % | Level | Meaning |
|---------|-------|---------|
| 0 - 30% | 🟢 Low | Normal conditions |
| 30 - 60% | 🟠 Medium | Busy period or light rain |
| 60 - 100% | 🔴 High | Heavy rain, rush hour, high demand |

### Example
- Normal ride price: £10
- Surge: 78.7%
- Final price: £10 × 1.787 = **£17.87**

---

## 🔮 Future Improvements

- [ ] Real-time model retraining pipeline
- [ ] Docker containerization
- [ ] Celery + Redis for background jobs
- [ ] SHAP values for explainable AI
- [ ] Demand forecasting with time-series models
- [ ] CI/CD deployment workflow
- [ ] Prometheus and Grafana monitoring

---

## 👨‍💻 Author

**Abdul** — built with Django, XGBoost and Streamlit

---

## 📄 License

MIT License — free to use and modify.
