# MagicQC — Vision AI Fabric Defect Detection Pipeline

End-to-end reference implementation for the CPD Workshop *"Applications of Vision AI
in Manufacturing Industries"*. See [PIPELINE.md](PIPELINE.md) for the full design and
how each part maps onto the Day 1 / Day 2 syllabus.

```
Camera (MindVision | OAK-D) ─▶ edge_service ─▶ Django API ─▶ SQLite/MySQL ─▶ Next.js console
        cameras.py              YOLO26 + boxes    (REST)       (quality DB)    (live feed + KPIs)
                                     │
                                     └── MJPEG live feed :8090 ─────────────▶ dashboard viewport
```

The system runs on **real cameras only** — a MindVision industrial camera or a
Luxonis OAK-D. The edge service runs YOLO26 on the frames, draws bounding boxes,
serves a live MJPEG feed, and posts defect events to the backend; the dashboard
shows that live feed alongside quality KPIs.

## Components

| Path             | What it is                                                        |
|------------------|-------------------------------------------------------------------|
| `cameras.py`     | Shared camera layer (OAK-D + MindVision) with non-blocking exclusive access; used by capture/test/edge |
| `Training_Code/` | Dataset capture (`capture.py`) + YOLO inference (`test_model.py`), both dual-camera + `best.pt` (YOLO26s: color_stain, hole, oil_stain) |
| `train.py`       | Reproducible YOLO training/validation wrapper                     |
| `edge_service/`  | Camera → YOLO26 → debounced events + offline buffering + MJPEG live feed |
| `backend/`       | Django REST API + quality database (SQLite default, MySQL-switchable) |
| `frontend/`      | Next.js inspection console: live feed, yield gauge, charts, KPIs  |
| `docker-compose.yml` | MySQL + backend + frontend for one-command bring-up          |

## Prerequisites
- A camera attached: **MindVision** (install the MindVision SDK/driver; `mvsdk.py` is
  at the repo root) **or** **OAK-D** (`pip install depthai`).
- `pip install ultralytics opencv-python` for YOLO inference + on-frame boxes.

## Run it (3 terminals)

**1. Backend** (terminal 1)
```bash
cd backend
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
```

**2. Dashboard** (terminal 2)
```bash
cd frontend
npm install
npm run dev            # http://localhost:3000
```

**3. Edge service** (terminal 3) — pick your camera

MindVision:
```bash
cd edge_service
pip install -r requirements.txt
python service.py --source mindvision --weights ../Training_Code/best.pt \
    --roi-file ../Training_Code/roi.json --mv-exposure-ms 60 \
    --api-url http://127.0.0.1:8000/api/events/ --roll-id ROLL-001
```

OAK-D:
```bash
python service.py --source oak --weights ../Training_Code/best.pt \
    --roi-file ../Training_Code/roi.json \
    --api-url http://127.0.0.1:8000/api/events/ --roll-id ROLL-001
```

Open **http://localhost:3000** — the camera viewport shows live frames with defect
boxes, the yield gauge and KPIs update every 2 s. The live feed is served by the edge
service at `http://127.0.0.1:8090/stream.mjpg` (change with `--stream-port`, or
`--stream-port 0` to disable). `--dry-run` (drop `--api-url`) prints events without a backend.

Camera flags: `--mv-exposure-ms` (MindVision manual exposure), `--mv-device`
(index when multiple MindVision cameras are attached). ROI from `roi.json` is
applied to whichever camera you choose.

### Dataset collection & live model test (both cameras)

`capture.py` and `test_model.py` use the same shared `cameras.py` layer, so they
work with either camera via a **required** `--camera` flag:

```bash
# Collect a dataset (draw ROI with 'r', save with 's', quit with 'q')
python Training_Code/capture.py --camera oak        --out dataset/raw
python Training_Code/capture.py --camera mindvision --mv-exposure-ms 30 --out dataset/raw

# Live-test the trained model on the camera
python Training_Code/test_model.py --camera mindvision --weights Training_Code/best.pt
```

**Exclusive access:** a physical camera can only be opened by one tool at a time.
`cameras.py` takes a non-blocking OS lock, so if (say) `capture.py` is holding the
camera and you start the edge service on the same camera, it fails immediately with
`CameraBusyError` instead of hanging. Stop the first tool, then start the next.

Point the backend at MySQL by setting `DB_ENGINE=mysql` and the `DB_*` env vars
(see `backend/server/settings.py`), or just run `docker compose up --build`.

## API summary

| Method | Endpoint                        | Purpose                          |
|--------|---------------------------------|----------------------------------|
| POST   | `/api/events/`                  | Ingest a frame event (edge → API)|
| GET    | `/api/stats/live/`              | Dashboard KPIs + recent frames   |
| GET    | `/api/rolls/`                   | Per-roll quality summary         |
| GET    | `/api/rolls/<roll_id>/summary/` | One roll's detail                |
| GET    | `/api/defects/?class=hole`      | Recent detections (filterable)   |
