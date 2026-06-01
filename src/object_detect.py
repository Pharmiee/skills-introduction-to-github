"""
object_detect.py — markerless leader detection (PRIMARY path, AI scoring factor).

Tries YOLOv8n first; falls back to colour-blob detection if ultralytics is not
installed or inference is too slow.  Set USE_ARUCO = True to bypass both and
hand detection to leader_follow.py instead.

The DJI Neo 2 is white with distinctive orange/red propeller guards — the blob
fallback exploits this when the YOLO model is uncertain.
"""

import logging
import time
from dataclasses import dataclass, field
from threading import Thread, Lock
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Toggle to hand control to ArUco fallback (leader_follow.py)
USE_ARUCO: bool = False

# YOLOv8n: download with `yolo export model=yolov8n.pt format=onnx`
YOLO_MODEL_PATH: str = "models/yolov8n.pt"
YOLO_CONFIDENCE: float = 0.45
INFERENCE_DEVICE: str = "cpu"   # or "cuda" if GPU available

# Neo 2 blob colour range in HSV  (orange-white body, adjust at venue)
_BLOB_HSV_LO = np.array([0, 0, 200])    # near-white
_BLOB_HSV_HI = np.array([180, 30, 255])


@dataclass
class Detection:
    """Bounding-box detection result."""
    x: float          # centre x (pixels)
    y: float          # centre y (pixels)
    w: float          # box width  (pixels)
    h: float          # box height (pixels)
    confidence: float
    depth_m: float = 0.0   # filled by depth estimator if available
    source: str = "yolo"   # "yolo" | "blob" | "aruco"


@dataclass
class TrackerState:
    latest: Detection | None = None
    fps: float = 0.0
    lock: Lock = field(default_factory=Lock)


class YoloDetector:
    """YOLOv8n detector — treats 'bird' / 'airplane' classes as the leader."""

    # COCO class IDs loosely matching a small quadcopter in flight
    _TARGET_CLASSES = {"bird", "airplane", "kite"}

    def __init__(self):
        try:
            from ultralytics import YOLO
            self._model = YOLO(YOLO_MODEL_PATH)
            self._model.to(INFERENCE_DEVICE)
            self._available = True
            log.info("YOLOv8n loaded from %s", YOLO_MODEL_PATH)
        except Exception as exc:
            log.warning("YOLOv8n unavailable (%s) — will use blob fallback", exc)
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def detect(self, frame: np.ndarray) -> Detection | None:
        if not self._available:
            return None
        results = self._model(frame, verbose=False, conf=YOLO_CONFIDENCE)
        best: Detection | None = None
        for r in results:
            for box in r.boxes:
                cls_name = r.names[int(box.cls)]
                if cls_name not in self._TARGET_CLASSES:
                    continue
                conf = float(box.conf)
                if best and conf <= best.confidence:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                best = Detection(
                    x=(x1 + x2) / 2,
                    y=(y1 + y2) / 2,
                    w=x2 - x1,
                    h=y2 - y1,
                    confidence=conf,
                    source="yolo",
                )
        return best


class BlobDetector:
    """Colour-blob fallback — looks for the Neo 2's near-white body."""

    def detect(self, frame: np.ndarray) -> Detection | None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, _BLOB_HSV_LO, _BLOB_HSV_HI)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < 200:   # too small — ignore noise
            return None
        x, y, w, h = cv2.boundingRect(largest)
        conf = min(1.0, area / 5000)
        return Detection(
            x=x + w / 2,
            y=y + h / 2,
            w=float(w),
            h=float(h),
            confidence=conf,
            source="blob",
        )


class LeaderDetector:
    """
    Runs YOLO → blob detection in a background thread and exposes
    the latest Detection via a shared TrackerState.

    Usage::

        detector = LeaderDetector(camera_index=0)
        detector.start()
        ...
        det = detector.state.latest
        detector.stop()
    """

    def __init__(self, camera_index: int | str = 0):
        self._source = camera_index
        self._yolo = YoloDetector()
        self._blob = BlobDetector()
        self.state = TrackerState()
        self._running = False
        self._thread: Thread | None = None

    def start(self) -> None:
        self._running = True
        self._thread = Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)

    def _loop(self) -> None:
        cap = cv2.VideoCapture(self._source)
        if not cap.isOpened():
            log.error("Cannot open camera %s", self._source)
            return

        t_last = time.perf_counter()
        while self._running:
            ok, frame = cap.read()
            if not ok:
                log.warning("Camera frame dropped")
                time.sleep(0.01)
                continue

            det = (
                self._yolo.detect(frame)
                if self._yolo.available
                else self._blob.detect(frame)
            ) or self._blob.detect(frame)

            now = time.perf_counter()
            fps = 1.0 / max(now - t_last, 1e-6)
            t_last = now

            with self.state.lock:
                self.state.latest = det
                self.state.fps = fps

        cap.release()

    def draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        with self.state.lock:
            det = self.state.latest
            fps = self.state.fps
        if det:
            x, y, w, h = int(det.x), int(det.y), int(det.w), int(det.h)
            cv2.rectangle(frame, (x - w // 2, y - h // 2), (x + w // 2, y + h // 2), (0, 200, 0), 2)
            cv2.putText(
                frame,
                f"{det.source} {det.confidence:.2f}",
                (x - w // 2, y - h // 2 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2,
            )
        cv2.putText(frame, f"{fps:.1f} fps", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        return frame
