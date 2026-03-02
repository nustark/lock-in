"""
Focus Monitor — detects whether the user is looking at the screen.
If they look away too long, an annoying video plays in an always-on-top window.
"""

import signal
import shutil
import subprocess
import threading
import time
from enum import Enum, auto
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
VIDEO_PATH = Path(__file__).parent / "assets" / "annoying3.mp4"
MODEL_PATH = Path(__file__).parent / "face_landmarker.task"

GRACE_PERIOD_SECS = 1.5   # unfocused before video starts
REFOCUS_HOLD_SECS = 0.5   # focused before video stops
YAW_THRESHOLD = 30.0  # degrees left/right
PITCH_THRESHOLD = 25.0  # degrees up/down
NO_FACE_TIMEOUT = 1.0   # seconds with no face = distracted
TARGET_FPS = 20    # reduces CPU load
SHOW_PREVIEW = True  # small webcam window with overlay

# Stable landmark indices: nose tip, chin, left eye, right eye, left mouth, right mouth
LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]

# Canonical 3-D face model (mm)
FACE_3D = np.array([
    [0.0,    0.0,    0.0],    # nose tip
    [0.0,   -330.0, -65.0],   # chin
    [-225.0, 170.0, -135.0],  # left eye corner
    [225.0,  170.0, -135.0],  # right eye corner
    [-150.0, -150.0, -125.0],  # left mouth corner
    [150.0, -150.0, -125.0],  # right mouth corner
], dtype=np.float64)


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------
class State(Enum):
    """
    Represents the user's current focus state. Transitions: FOCUSED → GRACE → DISTRACTED → FOCUSED.
    """
    FOCUSED = auto()
    GRACE = auto()   # unfocused but grace period not yet expired
    DISTRACTED = auto()


# ---------------------------------------------------------------------------
# VideoPlayer
# ---------------------------------------------------------------------------
class VideoPlayer:
    """
    Manages an ffplay subprocess for looped video playback.
    Thread-safe: start/stop can be called from any thread.
    """

    def __init__(self, video_path: Path) -> None:
        self._path = str(video_path)
        self._process: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        """
        Launch ffplay in a new subprocess; does nothing if already playing.
        """
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return  # already playing
            self._process = subprocess.Popen(
                [
                    "ffplay",
                    "-loop", "0",
                    "-alwaysontop",
                    "-loglevel", "quiet",
                    self._path,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def stop(self) -> None:
        """
        Terminate the ffplay subprocess, killing it forcefully if it doesn't exit in time.
        """
        with self._lock:
            if self._process is None:
                return
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self._process.kill()
            self._process = None

    def is_playing(self) -> bool:
        """
        Return True if the ffplay process is currently running.
        """
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def cleanup(self) -> None:
        """
        Alias for stop(); called on monitor shutdown.
        """
        self.stop()


# ---------------------------------------------------------------------------
# Head-pose helpers
# ---------------------------------------------------------------------------
def _build_camera_matrix(w: int, h: int) -> np.ndarray:
    """
    Build a simple pinhole camera matrix using frame width as the focal length.
    """
    focal = float(w)
    return np.array([
        [focal, 0,     w / 2.0],
        [0,     focal, h / 2.0],
        [0,     0,     1.0],
    ], dtype=np.float64)


def _solve_pose(
    landmarks,
    frame_w: int,
    frame_h: int,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> tuple[float | None, float | None]:
    """
    Estimate head pitch and yaw (degrees) from 2-D face landmarks via solvePnP. Returns (None, None) on failure.
    """
    face_2d = np.array(
        [
            [landmarks[i].x * frame_w, landmarks[i].y * frame_h]
            for i in LANDMARK_INDICES
        ],
        dtype=np.float64,
    )

    ok, rvec, _ = cv2.solvePnP(
        FACE_3D, face_2d, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return None, None

    rmat, _ = cv2.Rodrigues(rvec)
    # Decompose rotation matrix to Euler angles
    sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    if sy > 1e-6:
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        yaw = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        yaw = 0.0

    return pitch, yaw


# ---------------------------------------------------------------------------
# FocusMonitor
# ---------------------------------------------------------------------------
class FocusMonitor:
    """
    Core monitor: reads webcam frames, detects head pose, drives the state machine, and controls video playback.
    """

    def __init__(self, video_path: Path) -> None:
        self._player = VideoPlayer(video_path)
        self._running = False

        # State machine
        self._state = State.FOCUSED
        self._grace_since: float | None = None    # when we first went un-focused
        self._focused_since: float | None = None  # when we started re-focusing
        self._no_face_since: float | None = None  # when face last disappeared

    # ------------------------------------------------------------------
    # State machine
    # ------------------------------------------------------------------
    def _update_state(self, face_found: bool, is_looking: bool, now: float) -> None:
        """
        Advance the FOCUSED → GRACE → DISTRACTED state machine and trigger or stop video accordingly.
        """
        looking = face_found and is_looking

        if self._state == State.FOCUSED:
            if not looking:
                if self._grace_since is None:
                    self._grace_since = now
                elif now - self._grace_since >= GRACE_PERIOD_SECS:
                    self._state = State.GRACE
            else:
                self._grace_since = None

        elif self._state == State.GRACE:
            if looking:
                self._state = State.FOCUSED
                self._grace_since = None
                self._focused_since = None
            elif now - (self._grace_since or now) >= GRACE_PERIOD_SECS:
                self._state = State.DISTRACTED
                self._player.start()

        elif self._state == State.DISTRACTED:
            if looking:
                if self._focused_since is None:
                    self._focused_since = now
                elif now - self._focused_since >= REFOCUS_HOLD_SECS:
                    self._state = State.FOCUSED
                    self._grace_since = None
                    self._focused_since = None
                    self._player.stop()
            else:
                self._focused_since = None

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        """
        Open the webcam, run the detection loop at TARGET_FPS, and clean up on exit.
        """
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError(
                "Cannot open webcam (device 0). Check camera permissions.")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        camera_matrix = _build_camera_matrix(frame_w, frame_h)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        face_landmarker = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )

        self._running = True
        frame_interval = 1.0 / TARGET_FPS
        last_frame_time = 0.0

        try:
            while self._running:
                now = time.monotonic()

                # Throttle to TARGET_FPS
                elapsed = now - last_frame_time
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
                    now = time.monotonic()
                last_frame_time = now

                ret, frame = cap.read()
                if not ret:
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                results = face_landmarker.detect(mp_image)

                face_found = False
                is_looking = False
                pitch = yaw = None

                if results.face_landmarks:
                    face_found = True
                    self._no_face_since = None
                    lms = results.face_landmarks[0]
                    pitch, yaw = _solve_pose(
                        lms, frame_w, frame_h, camera_matrix, dist_coeffs)
                    if pitch is not None and yaw is not None:
                        is_looking = abs(yaw) <= YAW_THRESHOLD and abs(
                            pitch) <= PITCH_THRESHOLD
                    else:
                        is_looking = True  # pose failed but face present — assume focused
                else:
                    if self._no_face_since is None:
                        self._no_face_since = now
                    elif now - self._no_face_since >= NO_FACE_TIMEOUT:
                        face_found = False  # treat extended absence as distracted

                self._update_state(face_found, is_looking, now)

                if SHOW_PREVIEW:
                    self._draw_overlay(frame, pitch, yaw,
                                       is_looking, face_found, now)
                    cv2.imshow("Focus Monitor", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break

        finally:
            self._running = False
            face_landmarker.close()
            cap.release()
            if SHOW_PREVIEW:
                cv2.destroyAllWindows()
            self._player.cleanup()

    def _draw_overlay(
        self,
        frame: np.ndarray,
        pitch: float | None,
        yaw: float | None,
        is_looking: bool,
        face_found: bool,
        now: float,
    ) -> None:
        """
        Draw state label, head-pose angles, look/away status, and grace/refocus countdown onto the preview frame.
        """
        state_colors = {
            State.FOCUSED:    (0, 200, 0),
            State.GRACE:      (0, 165, 255),
            State.DISTRACTED: (0, 0, 220),
        }
        color = state_colors[self._state]
        state_label = self._state.name

        cv2.putText(frame, f"State: {state_label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        if face_found and pitch is not None and yaw is not None:
            cv2.putText(frame, f"Pitch: {pitch:+.1f}  Yaw: {yaw:+.1f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            look_str = "Looking" if is_looking else "Away"
            cv2.putText(frame, look_str, (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        elif not face_found:
            cv2.putText(frame, "No face", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 255), 1)

        if self._state == State.GRACE and self._grace_since is not None:
            elapsed = now - self._grace_since
            cv2.putText(frame, f"Away: {elapsed:.1f}s / {GRACE_PERIOD_SECS}s", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)
        elif self._state == State.DISTRACTED and self._focused_since is not None:
            elapsed = now - self._focused_since
            cv2.putText(frame, f"Refocus: {elapsed:.1f}s / {REFOCUS_HOLD_SECS}s", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 1)

    def stop(self) -> None:
        """
        Signal the run loop to exit on the next iteration.
        """
        self._running = False


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    """
    Validate dependencies, wire up signal handlers, and start the focus monitor.
    """
    if shutil.which("ffplay") is None:
        raise RuntimeError(
            "ffplay not found on PATH. Install it with: brew install ffmpeg"
        )

    if not VIDEO_PATH.exists():
        raise RuntimeError(f"Video file not found: {VIDEO_PATH}")

    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found: {MODEL_PATH}\nDownload with: curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task")

    monitor = FocusMonitor(VIDEO_PATH)

    def _signal_handler(signum, frame):  # noqa: ANN001
        monitor.stop()

    signal.signal(signal.SIGINT,  _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    print("Focus Monitor started. Press 'q' in the preview window or Ctrl+C to quit.")
    monitor.run()
    print("Focus Monitor stopped.")


if __name__ == "__main__":
    main()
