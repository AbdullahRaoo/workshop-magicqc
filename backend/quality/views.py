"""JSON API views for the fabric-defect quality backend.

Plain Django (no DRF) to keep dependencies to just Django. Every endpoint
returns JSON; the ingest endpoint is CSRF-exempt so the edge service can POST.
"""
import json

from django.db.models import Count
from django.http import HttpResponse, JsonResponse
from django.utils import timezone
from django.utils.dateparse import parse_datetime
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from .models import Detection, FrameEvent, Roll

DEFECT_CLASSES = ["color_stain", "hole", "oil_stain"]


def index(request):
    return JsonResponse({
        "service": "MagicQC fabric-defect backend",
        "endpoints": [
            "POST /api/events/",
            "GET  /api/stats/live/",
            "GET  /api/rolls/",
            "GET  /api/rolls/<roll_id>/summary/",
            "GET  /api/defects/?class=hole&limit=50",
        ],
    })


@csrf_exempt
@require_http_methods(["POST", "OPTIONS"])
def ingest_event(request):
    """Ingest one FrameEvent produced by the edge service."""
    if request.method == "OPTIONS":
        return HttpResponse(status=204)
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return JsonResponse({"error": "invalid JSON"}, status=400)

    roll_id = payload.get("roll_id")
    if not roll_id:
        return JsonResponse({"error": "roll_id required"}, status=400)

    roll, _ = Roll.objects.get_or_create(roll_id=roll_id)
    ts = parse_datetime(payload.get("timestamp", "")) or timezone.now()

    detections = payload.get("detections", []) or []
    event = FrameEvent.objects.create(
        roll=roll,
        frame_id=int(payload.get("frame_id", 0)),
        timestamp=ts,
        defect_count=len(detections),
        verdict="FAIL" if detections else "PASS",
    )
    Detection.objects.bulk_create([
        Detection(
            event=event,
            cls=str(d.get("cls", "unknown")),
            confidence=float(d.get("confidence", 0.0)),
            bbox=d.get("bbox", []),
            area=int(d.get("area", 0)),
        )
        for d in detections
    ])
    return JsonResponse({"id": event.id, "verdict": event.verdict}, status=201)


def _class_breakdown(qs):
    counts = {c: 0 for c in DEFECT_CLASSES}
    for row in qs.values("cls").annotate(n=Count("id")):
        counts[row["cls"]] = row["n"]
    return counts


@require_http_methods(["GET"])
def stats_live(request):
    """Aggregate KPIs for the ERP dashboard."""
    total_frames = FrameEvent.objects.count()
    fail_frames = FrameEvent.objects.filter(verdict="FAIL").count()
    total_defects = Detection.objects.count()
    defect_rate = round(100.0 * fail_frames / total_frames, 2) if total_frames else 0.0

    recent = (FrameEvent.objects.order_by("-created_at")
              .values("roll__roll_id", "frame_id", "verdict",
                      "defect_count", "timestamp")[:40])

    return JsonResponse({
        "generated_at": timezone.now().isoformat(),
        "total_frames": total_frames,
        "fail_frames": fail_frames,
        "pass_frames": total_frames - fail_frames,
        "total_defects": total_defects,
        "defect_rate_pct": defect_rate,
        "yield_pct": round(100.0 - defect_rate, 2),
        "class_breakdown": _class_breakdown(Detection.objects.all()),
        "rolls": Roll.objects.count(),
        "recent_events": list(recent),
    })


@require_http_methods(["GET"])
def rolls_list(request):
    out = []
    for roll in Roll.objects.all().order_by("-started_at"):
        events = roll.events.all()
        total = events.count()
        fails = events.filter(verdict="FAIL").count()
        out.append({
            "roll_id": roll.roll_id,
            "started_at": roll.started_at.isoformat(),
            "frames": total,
            "fail_frames": fails,
            "defect_rate_pct": round(100.0 * fails / total, 2) if total else 0.0,
        })
    return JsonResponse({"rolls": out})


@require_http_methods(["GET"])
def roll_summary(request, roll_id):
    try:
        roll = Roll.objects.get(roll_id=roll_id)
    except Roll.DoesNotExist:
        return JsonResponse({"error": "roll not found"}, status=404)
    events = roll.events.all()
    total = events.count()
    fails = events.filter(verdict="FAIL").count()
    dets = Detection.objects.filter(event__roll=roll)
    return JsonResponse({
        "roll_id": roll.roll_id,
        "started_at": roll.started_at.isoformat(),
        "frames": total,
        "fail_frames": fails,
        "defect_rate_pct": round(100.0 * fails / total, 2) if total else 0.0,
        "total_defects": dets.count(),
        "class_breakdown": _class_breakdown(dets),
    })


@require_http_methods(["GET"])
def defects_list(request):
    cls = request.GET.get("class")
    try:
        limit = min(int(request.GET.get("limit", 50)), 500)
    except ValueError:
        limit = 50
    qs = Detection.objects.select_related("event", "event__roll").order_by("-id")
    if cls:
        qs = qs.filter(cls=cls)
    out = [{
        "id": d.id,
        "roll_id": d.event.roll.roll_id,
        "frame_id": d.event.frame_id,
        "cls": d.cls,
        "confidence": round(d.confidence, 4),
        "bbox": d.bbox,
        "area": d.area,
        "timestamp": d.event.timestamp.isoformat(),
    } for d in qs[:limit]]
    return JsonResponse({"count": len(out), "detections": out})
