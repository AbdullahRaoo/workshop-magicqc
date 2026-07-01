from django.urls import include, path

from quality import views

urlpatterns = [
    path("", views.index),
    path("api/", include("quality.urls")),
]
