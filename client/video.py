"""Independent, latest-frame JPEG transport. Never reads joints or sends actions."""

import http.client
import json
import threading
import time
from urllib.parse import urlsplit
from client.protocol import WIDTH, HEIGHT


class CameraPublisher:
    def __init__(self, remote, source, stream_id, fps=15, width=960):
        if not 0 < fps <= 30 or not 160 <= width <= 1280:
            raise ValueError("Invalid preview rate or dimensions")
        self.remote, self.source, self.stream_id = remote, source, stream_id
        self.fps, self.width = fps, width
        self.stop_event = threading.Event()
        self.thread = None
        self.connection = None
        self.last_error = None
        self.sent = 0
        self.last_upload_ms = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name="camera-uplink", daemon=True)
        self.thread.start()

    def encode(self, rgb):
        import cv2
        import numpy as np

        frame = np.frombuffer(rgb, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
        if self.width != WIDTH:
            frame = cv2.resize(
                frame,
                (self.width, round(self.width * HEIGHT / WIDTH)),
                interpolation=cv2.INTER_AREA,
            )
        ok, encoded = cv2.imencode(
            ".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 78]
        )
        if not ok:
            raise RuntimeError("Camera JPEG encoding failed")
        return encoded.tobytes()

    def upload(self, jpeg, metadata):
        if self.connection is None:
            url = urlsplit(self.remote.url)
            cls = (
                http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
            )
            self.connection = cls(url.hostname, url.port, timeout=2)
        headers = {
            "Content-Type": "image/jpeg",
            "X-MultiVLA-Camera": json.dumps(metadata, separators=(",", ":")),
            "Connection": "keep-alive",
        }
        if self.remote.token:
            headers["Authorization"] = "Bearer " + self.remote.token
        self.connection.request("POST", "/api/camera", body=jpeg, headers=headers)
        response = self.connection.getresponse()
        response.read(4096)
        if response.status != 200:
            raise RuntimeError("Camera upload HTTP " + str(response.status))

    def _run(self):
        previous = None
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                frame = self.source.latest_image()
                if frame is None or frame[2] == previous:
                    self.stop_event.wait(0.005)
                    continue
                rgb, captured, frame_id, stats = frame
                if started - captured > 0.5:
                    self.stop_event.wait(0.03)
                    continue
                jpeg = self.encode(rgb)
                encoded = time.monotonic()
                metadata = {
                    "stream_id": self.stream_id,
                    "frame_id": frame_id,
                    "capture_fps": stats["capture_fps"],
                    "target_fps": self.fps,
                    "camera_age_ms": round((encoded - captured) * 1000, 2),
                    "jpeg_ms": round((encoded - started) * 1000, 2),
                    "previous_upload_ms": self.last_upload_ms,
                }
                self.upload(jpeg, metadata)
                self.last_upload_ms = round((time.monotonic() - encoded) * 1000, 2)
                previous = frame_id
                self.sent += 1
                self.last_error = None
            except Exception as exc:
                self.last_error = str(exc)
                if self.connection is not None:
                    self.connection.close()
                    self.connection = None
                self.stop_event.wait(0.25)
            self.stop_event.wait(max(0, 1 / self.fps - (time.monotonic() - started)))

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
        if self.connection is not None:
            self.connection.close()
            self.connection = None
