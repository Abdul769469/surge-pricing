from rest_framework import serializers
from .models import PredictionLog, ModelVersion


class PredictionLogSerializer(serializers.ModelSerializer):
    class Meta:
        model = PredictionLog
        fields = "__all__"


class ModelVersionSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelVersion
        fields = "__all__"


class PredictRequestSerializer(serializers.Serializer):
    location          = serializers.CharField(default="city_center")
    rainfall_mm       = serializers.FloatField(default=0.0)
    temperature_c     = serializers.FloatField(default=15.0)
    humidity_pct      = serializers.FloatField(default=60.0)
    wind_speed_kmh    = serializers.FloatField(default=10.0)
    visibility_km     = serializers.FloatField(default=10.0)
    weather_code      = serializers.IntegerField(default=800)
    historical_demand = serializers.FloatField(default=0.5)
    traffic_index     = serializers.FloatField(default=0.5)