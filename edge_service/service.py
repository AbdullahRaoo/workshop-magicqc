"""Edge inference service.

Grabs frames from a real camera (OAK-D or MindVision), runs the trained YOLO26
model, debounces detections across frames to suppress flicker, draws bounding
boxes, serves a live MJPEG feed for the dashboard, and ships FrameEvents to the
Django ingest API. If the API is unreachable, events are buffered to a local
JSONL file and flushed on the next successful POST so nothing is lost.

Examples
--------
# MindVision + trained weights, posting to the backend + live feed on :8090
python service.py --source mindvision \
    --weights ../Training_Code/best.pt --roi-file ../Training_Code/roi.json \
    --api-url http://127.0.0.1:8000/api/events/ --roll-id ROLL-001

# OAK-D
python service.py --source oak \
    --weights ../Training_Code/best.pt --roi-file ../Training_Code/roi.json \
    --api-url http://<manager-pc>:8000/api/events/ --roll-id ROLL-042
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import requests

from detectors import build_detector
from events import FrameEvent
from sources import CameraError, build_source, load_roi
from video_stream import FrameBroadcaster, start_stream_server

# BGR colors per defect class for on-frame boxes (match the dashboard legend).
CLASS_BGR = {
    "hole": (38, 38, 220),          # red
    "oil_stain": (9, 113, 180),     # amber-brown
    "color_stain": (237, 49, 124),  # violet
}
PASS_BGR = (61, 158, 41)   # green
FAIL_BGR = (38, 38, 220)   # red


class EventShipper:
    """POSTs events to the API; buffers to disk on failure and replays later."""

    def __init__(self, api_url: str | None, buffer_path: Path, timeout: float = 3.0):
        self.api_url = api_url
        self.buffer_path = buffer_path
        self.timeout = timeout
        self._pending: deque[dict] = deque()
        if buffer_path.exists():
            for line in buffer_path.read_text().splitlines():
                if line.strip():
                    self._pending.append(json.loads(line))

    def _persist_buffer(self) -> None:
        self.buffer_path.write_text(
            "".join(json.dumps(e) + "\n" for e in self._pending)
        )

    def send(self, payload: dict) -> bool:
        if self.api_url is None:
            return False
        self._pending.append(payload)
        ok_any = False
        while self._pending:
            item = self._pending[0]
            try:
                r = requests.post(self.api_url, json=item, timeout=self.timeout)
                r.raise_for_status()
                self._pending.popleft()
                ok_any = True
            except requests.RequestException:
                break  # keep this and the rest buffered for next time
        self._persist_buffer()
        return ok_any


class Debouncer:
    """A defect class must appear in >= `min_hits` of the last `window` frames
    before it is reported, cutting single-frame false positives on moving fabric."""

    def __init__(self, window: int = 3, min_hits: int = 2):
        self.window = window
        self.min_hits = min_hits
        self._hist: dict[str, deque[int]] = {}

    def filter(self, detections):
        present = {d.cls for d in detections}
        classes = set(self._hist) | present
        stable = set()
        for cls in classes:
            hist = self._hist.setdefault(cls, deque(maxlen=self.window))
            hist.append(1 if cls in present else 0)
            if sum(hist) >= self.min_hits:
                stable.add(cls)
        return [d for d in detections if d.cls in stable]


def annotate(frame, detections, verdict: str, fps: float, stream_width: int):
    """Draw boxes, labels and a verdict banner; return a resized BGR frame."""
    img = frame.copy()
    for d in detections:
        x1, y1, x2, y2 = d.bbox
        color = CLASS_BGR.get(d.cls, (0, 200, 0))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{d.cls} {d.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Resize for streaming (camera frames can be 2448x2048).
    h, w = img.shape[:2]
    if stream_width and w > stream_width:
        scale = stream_width / w
        img = cv2.resize(img, (stream_width, int(h * scale)))

    banner = FAIL_BGR if verdict == "FAIL" else PASS_BGR
    cv2.rectangle(img, (0, 0), (img.shape[1], 32), banner, -1)
    cv2.putText(img, f"{verdict}   defects:{len(detections)}   {fps:.1f} fps",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fabric-defect edge inference service "
                                            "(real camera + YOLO26).")
    p.add_argument("--source", choices=["oak", "mindvision"], required=True,
                   help="Camera to use (required).")
    p.add_argument("--mv-exposure-ms", type=float, default=30.0,
                   help="MindVision manual exposure in ms (default: 30)")
    p.add_argument("--mv-device", type=int, default=0,
                   help="MindVision device index when multiple cameras (default: 0)")
    p.add_argument("--weights", type=Path, default=Path("../Training_Code/best.pt"),
                   help="Trained YOLO weights (default: ../Training_Code/best.pt)")
    p.add_argument("--roi-file", type=Path, default=Path("../Training_Code/roi.json"))
    p.add_argument("--no-roi", action="store_true")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--roll-id", default="ROLL-001")
    p.add_argument("--api-url", default=None, help="Ingest endpoint; omit for --dry-run")
    p.add_argument("--buffer", type=Path, default=Path("event_buffer.jsonl"))
    p.add_argument("--debounce-window", type=int, default=3)
    p.add_argument("--debounce-hits", type=int, default=2)
    p.add_argument("--stream-port", type=int, default=8090,
                   help="MJPEG live-feed port (0 to disable; default: 8090)")
    p.add_argument("--stream-width", type=int, default=960,
                   help="Downscale width for the live feed (default: 960)")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = run forever)")
    p.add_argument("--dry-run", action="store_true", help="Print events instead of/as well as POSTing")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    roi = None if args.no_roi else load_roi(args.roi_file)

    src_kw = {"roi": roi}
    if args.source == "mindvision":
        src_kw["exposure_ms"] = args.mv_exposure_ms
        src_kw["dev_index"] = args.mv_device
    source = build_source(args.source, **src_kw)

    detector = build_detector("yolo", weights=args.weights,
                              conf=args.conf, imgsz=args.imgsz)

    debouncer = Debouncer(args.debounce_window, args.debounce_hits)
    shipper = EventShipper(args.api_url, args.buffer)

    broadcaster = None
    if args.stream_port:
        broadcaster = FrameBroadcaster()
        start_stream_server(broadcaster, args.stream_port)
        print(f"[edge] live feed: http://127.0.0.1:{args.stream_port}/stream.mjpg")

    print(f"[edge] source={args.source} roll={args.roll_id} "
          f"api={'dry-run' if not args.api_url else args.api_url}")

    frame_id = 0
    fails = 0
    fps = 0.0
    fps_t = time.monotonic()
    t0 = time.monotonic()
    try:
        for frame in source.frames():
            detections = debouncer.filter(detector.detect(frame))
            event = FrameEvent(roll_id=args.roll_id, frame_id=frame_id,
                               detections=detections)

            if event.verdict == "FAIL":
                fails += 1

            now = time.monotonic()
            fps = 1.0 / (now - fps_t) if now > fps_t else fps
            fps_t = now

            if broadcaster is not None:
                broadcaster.publish(
                    annotate(frame, detections, event.verdict, fps, args.stream_width))

            if args.dry_run or not args.api_url:
                summary = ", ".join(f"{d.cls}:{d.confidence}" for d in detections) or "-"
                print(f"[frame {frame_id:04d}] {event.verdict:4s} "
                      f"defects={event.defect_count} ({summary})")
            if args.api_url:
                shipper.send(event.to_dict())

            frame_id += 1
            if args.max_frames and frame_id >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\n[edge] interrupted")
    except CameraError as e:
        raise SystemExit(f"[camera] {e}")

    dt = time.monotonic() - t0
    avg = frame_id / dt if dt > 0 else 0
    print(f"[edge] done: {frame_id} frames, {fails} FAIL verdicts, {avg:.1f} fps avg")


if __name__ == "__main__":
    main()
