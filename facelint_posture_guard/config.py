"""Central configuration for FaceLint & Posture Guard."""

from dataclasses import dataclass
from typing import Dict, Tuple

# Camera & Window
CAMERA_INDEX: int = 0
FRAME_WIDTH: int = 1280
FRAME_HEIGHT: int = 720
WINDOW_NAME: str = "FaceLint & Posture Guard"

# Calibration & Environment Checks
CALIBRATION_COUNTDOWN_SEC: float = 3.0
CALIBRATION_SAMPLE_WINDOW_SEC: float = 1.0
CALIBRATION_MIN_SAMPLES: int = 3
LOW_LIGHT_THRESHOLD: float = 45.0  # Mean grayscale value (0-255)
LOW_LIGHT_CHECK_INTERVAL_FRAMES: int = 10

# Posture Thresholds (relative to calibrated upright baseline)
SLOUCH_RATIO_THRESHOLD: float = 0.82        # Nose-to-shoulder ratio drops below 82%
CLOSE_FACE_RATIO_THRESHOLD: float = 1.25    # Face width grows above 125%
SHOULDER_TILT_THRESHOLD: float = 0.15       # Shoulder Y-diff delta > 15% of shoulder width
LANDMARK_MIN_VISIBILITY: float = 0.35

# FaceLint Thresholds
FACE_BOX_PADDING_RATIO: float = 0.10        # Expand face box by 10% on each side
FACE_BOX_CACHE_SEC: float = 1.5             # Keep last face box briefly if hand covers face
PINCH_RATIO_THRESHOLD: float = 0.35         # Thumb-index tip distance < 35% of palm size
TWO_HAND_CONVERGE_RATIO: float = 0.55       # Cross-hand fingertip distance < 55% of avg palm size

# Hold-Timer Grace Buffer (prevents 1-2 dropped frames from resetting timers)
DETECTION_GRACE_SEC: float = 0.25


@dataclass(frozen=True)
class TimingProfile:
    posture_hold_sec: float
    touch_hold_sec: float
    squeeze_hold_sec: float
    cooldown_sec: float


NORMAL_PROFILE = TimingProfile(
    posture_hold_sec=5.0,
    touch_hold_sec=1.5,
    squeeze_hold_sec=1.0,
    cooldown_sec=15.0,
)

DEMO_PROFILE = TimingProfile(
    posture_hold_sec=1.5,
    touch_hold_sec=0.8,
    squeeze_hold_sec=0.6,
    cooldown_sec=5.0,
)

# Alert Messages
MSG_FACE_TOUCH: str = "Hands off your face!"
MSG_SQUEEZE: str = "Bad habit alert: Stop squeezing or picking your skin!"
MSG_POSTURE_PREFIX: str = "Fix your posture: "

# Session Logging (timestamps & counts only; zero video or images)
LOG_FILE: str = "session_log.json"

# MediaPipe Tasks Fallback Model Bundles (used only if mp.solutions is unavailable)
MODELS_DIR: str = "models"
MODEL_URLS: Dict[str, str] = {
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    ),
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    ),
}

# Landmark Topology Indices
FINGERTIP_INDICES: Tuple[int, ...] = (4, 8, 12, 16, 20)

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

POSE_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (11, 12),  # Shoulders
    (11, 13), (13, 15),  # Left arm
    (12, 14), (14, 16),  # Right arm
    (7, 11), (8, 12),    # Ears to shoulders
    (0, 7), (0, 8),      # Nose to ears
)

# OpenCV BGR Palette
COLOR_GREEN: Tuple[int, int, int] = (76, 175, 80)
COLOR_YELLOW: Tuple[int, int, int] = (38, 198, 245)
COLOR_RED: Tuple[int, int, int] = (54, 67, 244)
COLOR_BLUE: Tuple[int, int, int] = (230, 145, 50)
COLOR_ORANGE: Tuple[int, int, int] = (0, 152, 255)
COLOR_GRAY: Tuple[int, int, int] = (110, 110, 110)
COLOR_WHITE: Tuple[int, int, int] = (255, 255, 255)
COLOR_BLACK: Tuple[int, int, int] = (20, 20, 20)
COLOR_DARK_BG: Tuple[int, int, int] = (25, 25, 28)
COLOR_CYAN: Tuple[int, int, int] = (235, 210, 80)
