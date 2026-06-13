from django.urls import path
from . import views

urlpatterns = [
    path("health",         views.HealthView.as_view(),        name="health"),
    path("weather",        views.WeatherView.as_view(),       name="weather"),
    path("predict",        views.PredictView.as_view(),       name="predict"),
    path("history",        views.HistoryView.as_view(),       name="history"),
    path("model/info",     views.ModelInfoView.as_view(),     name="model-info"),
    path("model/retrain",  views.ModelRetrainView.as_view(),  name="model-retrain"),
]