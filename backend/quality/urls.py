from django.urls import path

from . import views

urlpatterns = [
    path("events/", views.ingest_event),
    path("stats/live/", views.stats_live),
    path("rolls/", views.rolls_list),
    path("rolls/<str:roll_id>/summary/", views.roll_summary),
    path("defects/", views.defects_list),
]
