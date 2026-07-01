"""Lightweight MJPEG stream server for the live inspection feed.

The edge service pushes annotated frames (with bounding boxes) into a
`FrameBroadcaster`; the dashboard embeds the feed as
`<img src="http://<edge-host>:8090/stream.mjpg">`. Runs in a daemon thread so
it never blocks the inference loop. Zero third-party deps (stdlib http.server).
"""
from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

_BOUNDARY = "magicqcframe"


class FrameBroadcaster:
    """Holds the most recent JPEG frame; readers get the latest available."""

    def __init__(self, jpeg_quality: int = 70):
        self._jpeg: bytes | None = None
        self._lock = threading.Condition()
        self._seq = 0
        self._quality = jpeg_quality

    def publish(self, frame_bgr) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr,
                               [cv2.IMWRITE_JPEG_QUALITY, self._quality])
        if not ok:
            return
        with self._lock:
            self._jpeg = buf.tobytes()
            self._seq += 1
            self._lock.notify_all()

    def wait_for(self, last_seq: int, timeout: float = 5.0):
        """Block until a frame newer than last_seq exists; returns (jpeg, seq)."""
        with self._lock:
            if self._seq == last_seq:
                self._lock.wait(timeout)
            return self._jpeg, self._seq


class _Handler(BaseHTTPRequestHandler):
    broadcaster: FrameBroadcaster = None  # set on the server class

    def log_message(self, *args):  # silence default request logging
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")

    def do_GET(self):
        if self.path.startswith("/stream.mjpg"):
            self.send_response(200)
            self._cors()
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header(
                "Content-Type",
                f"multipart/x-mixed-replace; boundary={_BOUNDARY}",
            )
            self.end_headers()
            last = 0
            try:
                while True:
                    jpeg, last = self.broadcaster.wait_for(last)
                    if jpeg is None:
                        continue
                    self.wfile.write(f"--{_BOUNDARY}\r\n".encode())
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.end_headers()
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass  # viewer disconnected
        elif self.path in ("/", "/health"):
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"MagicQC inspection stream. See /stream.mjpg")
        else:
            self.send_response(404)
            self.end_headers()


def start_stream_server(broadcaster: FrameBroadcaster, port: int = 8090):
    """Start the MJPEG server in a daemon thread; returns the server."""
    handler = type("_BoundHandler", (_Handler,), {"broadcaster": broadcaster})
    server = ThreadingHTTPServer(("0.0.0.0", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
