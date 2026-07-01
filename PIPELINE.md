# Vision AI in Manufacturing — Fabric Defect Detection Pipeline

End-to-end plan for the CPD Workshop *"Applications of Vision AI in Manufacturing Industries"*
(NUTECH × Robionix × PTUT, 2–3 July 2026). This document maps the two-day syllabus onto a
concrete, buildable pipeline and records what the existing `Training_Code/` already provides.

---

## 1. Workshop content (from the poster)

**Theme:** *From concept to deployment — building real-world industrial AI solutions.*

### Day 1 — Fundamentals of AI & Computer Vision
1. Introduction to Computer Vision and AI — a step toward vision-based automation
2. Introduction to YOLO models — object detection and classification
3. Web APIs & Backend (Python **Django**) — managing server-side data communication
4. Database Fundamentals (**MySQL**) — structured data from shop-floor to Manager PC
5. Frontend Basics with **React/Next.js** — interactive UI for industrial dashboards
6. Real-Time Industrial Camera Interfacing — camera configuration and interfacing

### Day 2 — Industrial Project Dive (Fabric Defect Detection)
1. Dataset Preparation & Model Training — dataset collection and formatting
2. Back-end API Configuration — connecting backend with front-end UI
3. Building Real-time ERP Quality Dashboards — quality + production statistics
4. Automated Textile Pipeline Demo — real-time fabric defect detection & pipeline flow
5. Vibe Coding and Prompt Engineering Session

---

## 2. What `Training_Code/` already provides

Decoded from the checkpoint and scripts:

| Aspect            | Finding                                                             |
|-------------------|--------------------------------------------------------------------|
| Model             | **YOLO26s** detection model (`yolo26s.yaml`), Ultralytics          |
| Task              | `detect` (bounding boxes)                                          |
| Classes (3)       | **`color_stain`, `hole`, `oil_stain`** — fabric defects            |
| Training source   | Roboflow export `fabric inspection.v2i.yolo26`, run `v2_yolo26s_1400` |
| Inference size    | 640                                                                |
| Camera            | **Luxonis OAK-1-W** via DepthAI 3.3.0 (USB)                        |

- **`capture.py`** — grabs 1920×1080 frames from the OAK camera, lets you draw a **ROI**
  (saved to `roi.json`) so only the fabric region is kept, and saves `frame_XXXX.jpg`
  manually (`s`) or on an auto-interval (`--auto`). This is the **dataset-collection** tool.
- **`test_model.py`** — loads `best.pt`, runs **live inference** on the OAK camera (crops to
  the same ROI, plots boxes, shows FPS + per-class counts) or batch inference on saved images.
  This is the **inference/validation** tool.

**Gaps for a full product** (each maps to a Day 1/2 topic):
no training script (done externally on Roboflow), no Django backend, no MySQL persistence,
no REST API, no React/Next dashboard, no detection-event serialization, no PLC/alarm hook.

---

## 3. Target architecture

```
                          OFFLINE (build the model)                 LIVE (run on the line)
              ┌──────────────────────────────────────┐   ┌───────────────────────────────────────┐

  ┌────────────────────────┐                                        ┌────────────────────────┐
  │   CAMERA (shared)       │                                        │   CAMERA (shared)       │
  │  cameras.py             │                                        │  cameras.py             │
  │  • MindVision (MV-SUS.) │                                        │  • MindVision / OAK-D   │
  │  • OAK-D                 │                                       │  • non-blocking lock    │
  │  non-blocking lock      │                                        └───────────┬────────────┘
  └───────────┬────────────┘                                                    │ raw frames
              │ raw frames                                                       ▼
              ▼                                                      ┌────────────────────────┐
  ┌────────────────────────┐     ┌──────────────────┐               │  EDGE SERVICE          │
  │  capture.py            │     │   train.py        │               │  edge_service/         │
  │  • live preview        │     │   YOLO26s train   │               │  1. grab frame         │
  │  • draw ROI (roi.json) │──▶  │   + validate      │──┐            │  2. crop to ROI        │
  │  • save frames         │ img │                   │  │ best.pt    │  3. YOLO detect        │
  └────────────────────────┘     └──────────────────┘  ├──────────▶│  4. debounce N frames  │
              │ dataset (JPGs)                          │            │  5. build event JSON   │
              ▼                                         │            │  6. POST (buffer if    │
  ┌────────────────────────┐                           │            │     offline)           │
  │  Roboflow labeling      │──────────────────────────┘            └───────────┬────────────┘
  │  (color_stain/hole/oil) │                                                    │ event JSON
  └────────────────────────┘                                                    ▼
                                                                     ┌────────────────────────┐
   test_model.py ── live check on either camera ◀── best.pt         │  DJANGO REST API       │
                                                                     │  backend/  POST /events│
                                                                     │  Roll·FrameEvent·Detect│
                                                                     └───────────┬────────────┘
                                                                                 │ ORM
                                                                                 ▼
                                                                     ┌────────────────────────┐
                                                                     │  DATABASE              │
                                                                     │  SQLite (dev)/ MySQL   │
                                                                     └───────────┬────────────┘
                                                                                 │ GET /stats,/rolls
                                                                                 ▼
                                                                     ┌────────────────────────┐
                                                                     │  NEXT.js ERP DASHBOARD │
                                                                     │  frontend/  KPIs +2s    │
                                                                     │  yield% · defect rate  │
                                                                     │  per-class · live table│
                                                                     └────────────────────────┘
```

**Compact data flow:**
`Camera (MindVision/OAK via cameras.py) → edge_service (ROI → YOLO26s → debounce → event) →
Django API → DB → Next.js dashboard`. Offline, `capture.py` collects the dataset and
`train.py` produces `best.pt`; `test_model.py` spot-checks it on either camera. One
non-blocking camera lock guarantees the tools never contend for the hardware.

---

## 4. Pipeline stages

### Stage A — Data acquisition  *(Day 1: camera interfacing)*
- Use `capture.py --camera {oak,mindvision}` with a fixed ROI over the moving fabric
  (both cameras share the `cameras.py` layer with non-blocking exclusive access).
- Standardize lighting (diffuse LED bar) and camera-to-fabric distance so the training and
  deployment domains match.
- Collect a balanced set across all 3 classes **plus** clean "no-defect" fabric; use
  `--auto` while the roll moves to capture natural variation.

### Stage B — Dataset prep & training  *(Day 2: dataset + training)*
- Label in Roboflow (matches the existing `.v2i.yolo26` workflow); export YOLO format.
- Split 70/20/10 (train/val/test).
- Augment for textile realism: brightness/contrast, blur, slight rotation, mosaic; keep
  defect boxes tight.
- Train `yolo26s` at imgsz 640; track mAP50-95 per class → produces a new `best.pt`.
- **Add a `train.py`** for reproducibility (currently missing).
- Validate with `test_model.py --no-live` on the held-out set before deploying live.

### Stage C — Edge inference service  *(Day 1: YOLO + Day 2: pipeline demo)*
Refactor the live loop in `test_model.py` into a long-running **service** that emits
structured events instead of only drawing boxes:
- Pluggable frame **source** (`--source`): `mindvision` (MindVision SDK via
  `mvsdk.py`), `oak` (DepthAI), `folder` (image replay), `synthetic` (no hardware).
- Per frame:
  `{timestamp, roll_id, frame_id, [{class, confidence, bbox, area}], defect_count, verdict}`.
- Debounce (defect must persist N frames) to cut false positives on moving fabric.
- POST each event to the Django API with an async queue + local buffer so a network drop
  never loses data.
- Optional GPIO/PLC hook: on `FAIL`, trigger a marker/alarm (the "QC PASS/FAIL" feedback
  shown on the poster).

### Stage D — Django backend + MySQL  *(Day 1: Django + MySQL, Day 2: API config)*
- **Models:** `Roll`, `DefectEvent` (FK → Roll, class, conf, bbox, image path, ts),
  `ProductionShift`, `QualitySummary`.
- **Endpoints:**
  - `POST /api/events/` — ingest from edge
  - `GET /api/rolls/{id}/summary`
  - `GET /api/stats/live`
  - `GET /api/defects?class=hole&from=...`
- Store annotated defect crops to disk/object storage; keep the path in MySQL.
- Aggregate: defects-per-meter, defect-rate %, class breakdown, PASS/FAIL yield per roll/shift.

### Stage E — ERP quality dashboard  *(Day 1: React/Next + Day 2: dashboards)*
- Live tiles: current FPS, defect rate, last verdict, camera status.
- Charts: defects over time, class distribution (color_stain / hole / oil_stain),
  yield per roll/shift.
- Defect gallery: recent annotated crops with class + confidence.
- Poll `GET /api/stats/live` (or use WebSocket/SSE for true real-time).

### Stage F — Demo & iteration  *(Day 2: pipeline demo + vibe coding)*
- Full loop: fabric moves → OAK captures → YOLO flags a hole/stain → event hits MySQL →
  dashboard tile flips to FAIL and the crop appears — end to end.
- Use the Vibe Coding / prompt-engineering session to scaffold Django models, serializers,
  and Next.js components quickly.

---

## 5. Suggested repo layout

```
Training_Code/        # existing: capture.py, test_model.py, best.pt
train.py              # NEW: reproducible training
edge_service/         # NEW: inference loop -> API events
backend/              # NEW: Django + MySQL (models, REST)
frontend/             # NEW: Next.js/React ERP dashboard
docker-compose.yml    # NEW: MySQL + backend + frontend
```

## 6. Recommended build order
1. **Edge-service refactor** of `test_model.py` — bridges existing CV code to Day 2 work.
2. `train.py` — make retraining reproducible in-repo.
3. **Django backend + MySQL** — models, serializers, `POST /api/events/`.
4. **Next.js dashboard** — live tiles + charts against the API.
5. **Wire the full demo** + optional PLC/alarm hook.
