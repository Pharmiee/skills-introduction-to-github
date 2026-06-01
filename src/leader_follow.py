"""
leader_follow.py — ArUco-based leader tracking (FALLBACK path).

The DJI Neo 2 carries an ArUco marker.  A single USB/WiFi camera streams
frames to the laptop; this module detects the marker and returns the
estimated pose of the leader in the camera frame, which swarm_sync.py
converts to a world-frame follow offset.

Switch between primary (object_detect.py) and this fallback via:
    object_detect.USE_ARUCO = True   # in object_detect.py, or:
    leader_follow.ENABLED = True     # this module drives the pose pipeline
"""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Set to False when object_detect.py (YOLO) is the active path
ENABLED: bool = False


@dataclass
class CameraConfig:
    """
    Intrinsics for the tracking camera.
    Run scripts/calibrate_camera.py to generate these values.
    """
    matrix: np.ndarray = None
    dist_coeffs: np.ndarray = None
    marker_id: int = 0          # ArUco marker ID on the Neo 2
    marker_size_m: float = 0.15  # Physical side length in metres

    def __post_init__(self):
        if self.matrix is None:
            # Placeholder values — MUST be replaced with calibrated data
            self.matrix = np.array([
                [800.0,   0.0, 320.0],
                [  0.0, 800.0, 240.0],
                [  0.0,   0.0,   1.0],
            ], dtype=np.float64)
        if self.dist_coeffs is None:
            self.dist_coeffs = np.zeros((5, 1), dtype=np.float64)


@dataclass
class LeaderPose:
    """Estimated 6-DOF pose of the leader drone in the camera frame."""
    x: float        # metres — right
    y: float        # metres — down
    z: float        # metres — forward (depth)
    roll: float     # degrees
    pitch: float    # degrees
    yaw: float      # degrees
    confidence: float = 1.0


class ArUcoTracker:
    """
    Detect a single ArUco marker and estimate its pose.

    Usage::

        tracker = ArUcoTracker(CameraConfig())
        pose = tracker.process_frame(frame)
        if pose:
            # use pose.x, pose.z etc.
    """

    DICT = cv2.aruco.DICT_4X4_50

    def __init__(self, config: CameraConfig):
        self._cfg = config
        aruco_dict = cv2.aruco.getPredefinedDictionary(self.DICT)
        params = cv2.aruco.DetectorParameters()
        self._detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    def process_frame(self, frame: np.ndarray) -> LeaderPose | None:
        """
        Detect the configured marker in frame and return its pose.
        Returns None if the marker is not visible.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)

        if ids is None:
            return None

        # Find the target marker ID
        for i, mid in enumerate(ids.flatten()):
            if mid != self._cfg.marker_id:
                continue

            rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(
                [corners[i]],
                self._cfg.marker_size_m,
                self._cfg.matrix,
                self._cfg.dist_coeffs,
            )
            t = tvec[0][0]
            r = np.degrees(rvec[0][0])
            return LeaderPose(
                x=float(t[0]),
                y=float(t[1]),
                z=float(t[2]),
                roll=float(r[0]),
                pitch=float(r[1]),
                yaw=float(r[2]),
            )

        return None

    def draw_overlay(self, frame: np.ndarray, pose: LeaderPose) -> np.ndarray:
        """Draw detection overlay onto frame (for debug window)."""
        # Re-detect to get corners for drawing (cheap; this is debug only)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        cv2.putText(
            frame,
            f"z={pose.z:.2f}m  yaw={pose.yaw:.1f}deg",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        return frame


class VideoSource:
    """Thin wrapper around cv2.VideoCapture with reconnect logic."""

    def __init__(self, source: int | str = 0):
        self._source = source
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera source: {source}")

    def read(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        if not ok:
            log.warning("Camera read failed — attempting reconnect")
            self._cap.release()
            self._cap = cv2.VideoCapture(self._source)
            ok, frame = self._cap.read()
        return frame if ok else None

    def release(self) -> None:
        self._cap.release()
