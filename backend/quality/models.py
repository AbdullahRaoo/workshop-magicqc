from django.db import models


class Roll(models.Model):
    """A fabric roll being inspected (shop-floor unit of production)."""
    roll_id = models.CharField(max_length=64, unique=True, db_index=True)
    started_at = models.DateTimeField(auto_now_add=True)
    notes = models.CharField(max_length=255, blank=True, default="")

    def __str__(self) -> str:
        return self.roll_id


class FrameEvent(models.Model):
    """One inspected frame and its overall verdict."""
    roll = models.ForeignKey(Roll, related_name="events", on_delete=models.CASCADE)
    frame_id = models.IntegerField()
    timestamp = models.DateTimeField()
    defect_count = models.IntegerField(default=0)
    verdict = models.CharField(max_length=8, default="PASS")  # PASS / FAIL
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        indexes = [models.Index(fields=["roll", "frame_id"])]

    def __str__(self) -> str:
        return f"{self.roll.roll_id}#{self.frame_id} {self.verdict}"


class Detection(models.Model):
    """A single defect box within a frame."""
    event = models.ForeignKey(FrameEvent, related_name="detections", on_delete=models.CASCADE)
    cls = models.CharField(max_length=32, db_index=True)
    confidence = models.FloatField()
    bbox = models.JSONField(default=list)  # [x1, y1, x2, y2]
    area = models.IntegerField(default=0)

    def __str__(self) -> str:
        return f"{self.cls} {self.confidence:.2f}"
