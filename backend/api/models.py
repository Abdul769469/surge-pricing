from django.db import models
import json


class PredictionLog(models.Model):
    created_at        = models.DateTimeField(auto_now_add=True, db_index=True)
    location          = models.CharField(max_length=100)
    hour_of_day       = models.IntegerField()
    day_of_week       = models.IntegerField()
    rainfall_mm       = models.FloatField()
    temperature_c     = models.FloatField()
    humidity_pct      = models.FloatField()
    wind_speed_kmh    = models.FloatField()
    visibility_km     = models.FloatField()
    weather_code      = models.IntegerField()
    historical_demand = models.FloatField()
    traffic_index     = models.FloatField()
    surge_pct         = models.FloatField()
    multiplier        = models.FloatField()
    confidence_score  = models.FloatField()
    drivers_json      = models.TextField(default="[]")

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.location} | {self.surge_pct:.1f}%"


class ModelVersion(models.Model):
    trained_at = models.DateTimeField(auto_now_add=True)
    rmse       = models.FloatField()
    mae        = models.FloatField()
    r2         = models.FloatField()
    notes      = models.CharField(max_length=500, blank=True)

    class Meta:
        ordering = ["-trained_at"]

    def __str__(self):
        return f"R2={self.r2:.4f} | {self.trained_at:%Y-%m-%d}"