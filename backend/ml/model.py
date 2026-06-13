import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings("ignore")

MODEL_PATH = Path(__file__).parent / "artifacts"
MODEL_PATH.mkdir(exist_ok=True)


def generate_synthetic_data(n_samples=5000):
    np.random.seed(42)
    hours = np.random.randint(0, 24, n_samples)
    days = np.random.randint(0, 7, n_samples)
    locations = np.random.choice(
        ["city_center", "suburbs", "airport", "residential", "business_district"],
        n_samples
    )
    rainfall = np.random.exponential(scale=3, size=n_samples).clip(0, 50)
    temp = np.random.normal(15, 8, n_samples).clip(-10, 45)
    humidity = np.random.uniform(30, 100, n_samples)
    wind_speed = np.random.exponential(scale=5, size=n_samples).clip(0, 60)
    visibility = np.random.uniform(0.5, 10, n_samples)
    weather_code = np.random.choice([800, 500, 501, 502, 200, 300, 600, 701, 741], n_samples)

    base_demand = (
        0.3
        + 0.25 * np.sin(2 * np.pi * hours / 24)
        + 0.15 * ((days < 5).astype(float))
        + 0.05 * np.random.normal(0, 1, n_samples)
    ).clip(0, 1)

    traffic = (
        0.4 * base_demand
        + 0.3 * (rainfall / 50)
        + 0.3 * np.random.uniform(0, 1, n_samples)
    ).clip(0, 1)

    loc_map = {
        "city_center": 8, "airport": 6, "business_district": 5,
        "suburbs": 2, "residential": 1
    }

    surge = (
        15
        + 0.8 * rainfall
        + 0.3 * (100 - visibility)
        + 0.2 * (humidity - 50).clip(0)
        + 0.15 * wind_speed
        + 12 * base_demand
        + 10 * traffic
        + 5 * ((hours >= 7) & (hours <= 9)).astype(float)
        + 5 * ((hours >= 17) & (hours <= 19)).astype(float)
        - 0.1 * temp
        + 3 * ((weather_code >= 500) & (weather_code < 600)).astype(float)
        + np.random.normal(0, 2, n_samples)
        + np.array([loc_map[l] for l in locations])
    ).clip(0, 100)

    return pd.DataFrame({
        "rainfall_mm": rainfall,
        "temperature_c": temp,
        "humidity_pct": humidity,
        "wind_speed_kmh": wind_speed,
        "visibility_km": visibility,
        "weather_code": weather_code,
        "hour_of_day": hours,
        "day_of_week": days,
        "location": locations,
        "historical_demand": base_demand,
        "traffic_index": traffic,
        "surge_pct": surge,
    })


LOCATION_MAP = {
    "city_center": 4, "airport": 3, "business_district": 2,
    "suburbs": 1, "residential": 0
}


def engineer_features(df):
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["is_rush_hour"] = ((df["hour_of_day"].between(7, 9)) | (df["hour_of_day"].between(17, 19))).astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_night"] = ((df["hour_of_day"] < 6) | (df["hour_of_day"] > 22)).astype(int)
    df["is_raining"] = (df["rainfall_mm"] > 0.5).astype(int)
    df["heavy_rain"] = (df["rainfall_mm"] > 10).astype(int)
    df["low_visibility"] = (df["visibility_km"] < 2).astype(int)
    df["rain_x_demand"] = df["rainfall_mm"] * df["historical_demand"]
    if "location" in df.columns:
        df["location_enc"] = df["location"].map(LOCATION_MAP).fillna(0).astype(int)
    return df


FEATURE_COLS = [
    "rainfall_mm", "temperature_c", "humidity_pct", "wind_speed_kmh",
    "visibility_km", "weather_code", "historical_demand", "traffic_index",
    "hour_sin", "hour_cos", "day_sin", "day_cos",
    "is_rush_hour", "is_weekend", "is_night",
    "is_raining", "heavy_rain", "low_visibility", "rain_x_demand",
    "location_enc",
]


def train_model():
    print("Generating training data...")
    df = generate_synthetic_data(5000)
    df = engineer_features(df)

    X = df[FEATURE_COLS]
    y = df["surge_pct"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training XGBoost model...")
    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="rmse"
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    metrics = {"rmse": round(rmse, 3), "mae": round(mae, 3), "r2": round(r2, 4)}
    print(f"RMSE: {rmse:.2f} | MAE: {mae:.2f} | R2: {r2:.4f}")

    importance = dict(zip(FEATURE_COLS, model.feature_importances_.tolist()))
    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    joblib.dump(model, MODEL_PATH / "xgb_surge_model.pkl")
    with open(MODEL_PATH / "metrics.json", "w") as f:
        json.dump({
            "metrics": metrics,
            "feature_importance": importance,
            "trained_at": datetime.utcnow().isoformat()
        }, f, indent=2)

    print("Model saved!")
    return {"metrics": metrics, "feature_importance": importance}


class SurgePricingPredictor:
    def __init__(self):
        self.model = None
        self.metrics = {}
        self.feature_importance = {}
        self._load()

    def _load(self):
        model_file = MODEL_PATH / "xgb_surge_model.pkl"
        metrics_file = MODEL_PATH / "metrics.json"
        if model_file.exists():
            self.model = joblib.load(model_file)
            if metrics_file.exists():
                with open(metrics_file) as f:
                    data = json.load(f)
                    self.metrics = data.get("metrics", {})
                    self.feature_importance = data.get("feature_importance", {})

    def predict(self, weather, location="city_center",
                hour=None, day=None,
                historical_demand=0.5, traffic_index=0.5):

        if self.model is None:
            raise RuntimeError("Model not trained yet.")

        now = datetime.now()
        hour = hour if hour is not None else now.hour
        day = day if day is not None else now.weekday()

        row = pd.DataFrame([{
            "rainfall_mm":    weather.get("rainfall_mm", 0),
            "temperature_c":  weather.get("temperature_c", 15),
            "humidity_pct":   weather.get("humidity_pct", 60),
            "wind_speed_kmh": weather.get("wind_speed_kmh", 10),
            "visibility_km":  weather.get("visibility_km", 10),
            "weather_code":   weather.get("weather_code", 800),
            "hour_of_day":    hour,
            "day_of_week":    day,
            "location":       location,
            "historical_demand": historical_demand,
            "traffic_index":  traffic_index,
        }])

        row = engineer_features(row)
        X = row[FEATURE_COLS]
        surge = float(self.model.predict(X)[0])
        surge = max(0, min(100, surge))

        confidence = 0.92 if weather.get("rainfall_mm", 0) == 0 else 0.78

        top_features = list(self.feature_importance.items())[:5]
        drivers = [
            {
                "feature": feat,
                "importance": round(imp * 100, 1),
                "value": round(float(row[feat].iloc[0]), 3) if feat in row.columns else 0
            }
            for feat, imp in top_features
        ]

        return {
            "surge_pct":      round(surge, 2),
            "confidence_score": round(confidence, 2),
            "multiplier":     round(1 + surge / 100, 3),
            "drivers":        drivers,
            "timestamp":      datetime.utcnow().isoformat(),
        }


_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = SurgePricingPredictor()
    return _predictor


if __name__ == "__main__":
    result = train_model()
    print("\nTop 5 Feature Importances:")
    for k, v in list(result["feature_importance"].items())[:5]:
        print(f"  {k}: {v:.4f}")