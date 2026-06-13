import requests
import json
from datetime import datetime
from django.conf import settings
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .models import PredictionLog, ModelVersion
from .serializers import PredictionLogSerializer, PredictRequestSerializer
from ml.model import get_predictor, train_model


class HealthView(APIView):
    def get(self, request):
        return Response({"status": "ok", "timestamp": datetime.utcnow().isoformat()})


class WeatherView(APIView):
    def get(self, request):
        city = request.query_params.get("city", "London")
        api_key = settings.WEATHER_API_KEY

        if not api_key:
            # Return mock data if no API key
            return Response({
                "city": city,
                "rainfall_mm": 5.0,
                "temperature_c": 14.0,
                "humidity_pct": 78.0,
                "wind_speed_kmh": 20.0,
                "visibility_km": 6.0,
                "weather_code": 500,
                "description": "light rain",
                "mock": True
            })

        try:
            url = f"{settings.WEATHER_API_BASE}/weather"
            params = {"q": city, "appid": api_key, "units": "metric"}
            resp = requests.get(url, params=params, timeout=5)
            data = resp.json()

            rainfall = 0.0
            if "rain" in data:
                rainfall = data["rain"].get("1h", 0.0)

            return Response({
                "city": city,
                "rainfall_mm": rainfall,
                "temperature_c": data["main"]["temp"],
                "humidity_pct": data["main"]["humidity"],
                "wind_speed_kmh": data["wind"]["speed"] * 3.6,
                "visibility_km": data.get("visibility", 10000) / 1000,
                "weather_code": data["weather"][0]["id"],
                "description": data["weather"][0]["description"],
                "mock": False
            })
        except Exception as e:
            return Response({"error": str(e)}, status=500)


class PredictView(APIView):
    def post(self, request):
        serializer = PredictRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=400)

        data = serializer.validated_data
        weather = {
            "rainfall_mm":    data["rainfall_mm"],
            "temperature_c":  data["temperature_c"],
            "humidity_pct":   data["humidity_pct"],
            "wind_speed_kmh": data["wind_speed_kmh"],
            "visibility_km":  data["visibility_km"],
            "weather_code":   data["weather_code"],
        }

        try:
            predictor = get_predictor()
            result = predictor.predict(
                weather=weather,
                location=data["location"],
                historical_demand=data["historical_demand"],
                traffic_index=data["traffic_index"],
            )

            # Save to database
            PredictionLog.objects.create(
                location=data["location"],
                hour_of_day=datetime.now().hour,
                day_of_week=datetime.now().weekday(),
                rainfall_mm=data["rainfall_mm"],
                temperature_c=data["temperature_c"],
                humidity_pct=data["humidity_pct"],
                wind_speed_kmh=data["wind_speed_kmh"],
                visibility_km=data["visibility_km"],
                weather_code=data["weather_code"],
                historical_demand=data["historical_demand"],
                traffic_index=data["traffic_index"],
                surge_pct=result["surge_pct"],
                multiplier=result["multiplier"],
                confidence_score=result["confidence_score"],
                drivers_json=json.dumps(result["drivers"]),
            )

            return Response(result)
        except RuntimeError as e:
            return Response({"error": str(e)}, status=500)


class HistoryView(APIView):
    def get(self, request):
        logs = PredictionLog.objects.all()[:50]
        serializer = PredictionLogSerializer(logs, many=True)
        return Response(serializer.data)


class ModelInfoView(APIView):
    def get(self, request):
        predictor = get_predictor()
        return Response({
            "metrics": predictor.metrics,
            "feature_importance": predictor.feature_importance,
            "model_loaded": predictor.model is not None,
        })


class ModelRetrainView(APIView):
    def post(self, request):
        try:
            result = train_model()
            ModelVersion.objects.create(
                rmse=result["metrics"]["rmse"],
                mae=result["metrics"]["mae"],
                r2=result["metrics"]["r2"],
                notes="Manual retrain"
            )
            # Reload predictor
            import ml.model as ml_module
            ml_module._predictor = None
            return Response({"message": "Model retrained!", "metrics": result["metrics"]})
        except Exception as e:
            return Response({"error": str(e)}, status=500)