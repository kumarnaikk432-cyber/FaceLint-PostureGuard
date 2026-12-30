"""MediaPipe landmark engine, calibration, Posture Guard, and FaceLint geometry."""

from dataclasses import dataclass, field
import math
import os
import statistics
import time
from typing import List, Optional, Tuple
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

import config

Point = Tuple[float, float]
PosePoint = Tuple[float, float, float]  # (x_px, y_px, visibility)
Box = Tuple[int, int, int, int]         # (x1, y1, x2, y2)


def _dist(p1: Point, p2: Point) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _midpoint(p1: Point, p2: Point) -> Point:
    return ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)


def _point_in_box(pt: Point, box: Box) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def _clamp_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> Box:
    return (
        max(0, int(round(x1))),
        max(0, int(round(y1))),
        min(w - 1, int(round(x2))),
        min(h - 1, int(round(y2))),
    )


@dataclass
class FrameLandmarks:
    pose: Optional[List[PosePoint]] = None
    hands: List[List[Point]] = field(default_factory=list)
    face: Optional[List[Point]] = None


@dataclass
class CalibrationBaseline:
    nose_to_shoulder_y: float
    shoulder_width: float
    face_width: float
    ear_width: float
    nose_to_shoulder_ratio: float
    shoulder_signed_tilt: float
    uses_face_mesh_scale: bool


@dataclass
class PostureResult:
    valid: bool
    issues: List[str] = field(default_factory=list)
    message: str = ""


@dataclass
class FaceLintResult:
    valid: bool
    face_box: Optional[Box] = None
    fingertip_in_face: bool = False
    squeeze_detected: bool = False
    squeeze_reason: str = ""
    active_tips: List[Point] = field(default_factory=list)
    highlight_pairs: List[Tuple[Point, Point]] = field(default_factory=list)


class HoldTimer:
    """Debounces boolean detections with a short grace buffer for dropped frames."""

    def __init__(self, grace_sec: float = config.DETECTION_GRACE_SEC) -> None:
        self.grace_sec = grace_sec
        self._start_time: Optional[float] = None
        self._last_true_time: Optional[float] = None

    def update(self, active: bool, now: float, threshold_sec: float) -> Tuple[bool, float]:
        if active:
            if self._start_time is None:
                self._start_time = now
            self._last_true_time = now
            elapsed = max(0.0, now - self._start_time)
            progress = min(1.0, elapsed / max(threshold_sec, 0.05))
            return elapsed >= threshold_sec, progress

        if self._last_true_time is not None and (now - self._last_true_time) <= self.grace_sec:
            start = self._start_time if self._start_time is not None else now
            elapsed = max(0.0, now - start)
            progress = min(1.0, elapsed / max(threshold_sec, 0.05))
            return False, progress

        self.reset()
        return False, 0.0

    def reset(self) -> None:
        self._start_time = None
        self._last_true_time = None


class LandmarkEngine:
    """Unified wrapper supporting classic mp.solutions and newer mp.tasks APIs."""

    def __init__(self) -> None:
        self.backend_name = ""
        self._pose = None
        self._hands = None
        self._face = None
        self._last_ts_ms = 0

        if (
            hasattr(mp, "solutions")
            and hasattr(mp.solutions, "pose")
            and hasattr(mp.solutions, "hands")
            and hasattr(mp.solutions, "face_mesh")
        ):
            self._init_solutions()
        else:
            self._init_tasks()

    def _init_solutions(self) -> None:
        self.backend_name = "mp.solutions"
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._face = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def _ensure_model(self, filename: str) -> str:
        os.makedirs(config.MODELS_DIR, exist_ok=True)
        path = os.path.join(config.MODELS_DIR, filename)
        if not os.path.exists(path):
            url = config.MODEL_URLS[filename]
            print(f"[INFO] Downloading MediaPipe model '{filename}' (one-time setup)...")
            try:
                urllib.request.urlretrieve(url, path)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not download '{filename}'. Connect to the internet once, "
                    "or install classic MediaPipe: pip install 'mediapipe>=0.10.14,<0.10.30' 'numpy<2'"
                ) from exc
        return path

    def _init_tasks(self) -> None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self.backend_name = "mp.tasks"
        pose_path = self._ensure_model("pose_landmarker_lite.task")
        hand_path = self._ensure_model("hand_landmarker.task")
        face_path = self._ensure_model("face_landmarker.task")

        self._pose = mp_vision.PoseLandmarker.create_from_options(
            mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=pose_path),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )
        self._hands = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=hand_path),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )
        self._face = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=face_path),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )

    def detect(self, frame_bgr: np.ndarray) -> FrameLandmarks:
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        output = FrameLandmarks()

        if self.backend_name == "mp.solutions":
            pose_res = self._pose.process(rgb)
            hand_res = self._hands.process(rgb)
            face_res = self._face.process(rgb)

            if pose_res.pose_landmarks:
                output.pose = [
                    (lm.x * w, lm.y * h, float(getattr(lm, "visibility", 1.0)))
                    for lm in pose_res.pose_landmarks.landmark
                ]
            if hand_res.multi_hand_landmarks:
                for hand_lms in hand_res.multi_hand_landmarks:
                    output.hands.append([(lm.x * w, lm.y * h) for lm in hand_lms.landmark])
            if face_res.multi_face_landmarks:
                output.face = [
                    (lm.x * w, lm.y * h) for lm in face_res.multi_face_landmarks[0].landmark
                ]
        else:
            ts_ms = max(self._last_ts_ms + 1, int(time.monotonic() * 1000))
            self._last_ts_ms = ts_ms
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            pose_res = self._pose.detect_for_video(mp_image, ts_ms)
            hand_res = self._hands.detect_for_video(mp_image, ts_ms)
            face_res = self._face.detect_for_video(mp_image, ts_ms)

            if pose_res.pose_landmarks:
                output.pose = [
                    (
                        lm.x * w,
                        lm.y * h,
                        float(lm.visibility) if lm.visibility is not None else 1.0,
                    )
                    for lm in pose_res.pose_landmarks[0]
                ]
            if hand_res.hand_landmarks:
                for hand_lms in hand_res.hand_landmarks:
                    output.hands.append([(lm.x * w, lm.y * h) for lm in hand_lms])
            if face_res.face_landmarks:
                output.face = [
                    (lm.x * w, lm.y * h) for lm in face_res.face_landmarks[0]
                ]

        return output

    def close(self) -> None:
        for model in (self._pose, self._hands, self._face):
            if model is not None:
                try:
                    model.close()
                except Exception:
                    pass


class PostureAnalyzer:
    """Handles baseline calibration and normalized posture checks."""

    def __init__(self) -> None:
        self._samples: List[dict] = []
        self.baseline: Optional[CalibrationBaseline] = None

    def reset_samples(self) -> None:
        self._samples.clear()

    @staticmethod
    def _extract_raw_metrics(landmarks: FrameLandmarks) -> Optional[dict]:
        pose = landmarks.pose
        if not pose or len(pose) <= 12:
            return None

        nose = pose[0]
        left_ear = pose[7]
        right_ear = pose[8]
        left_sh = pose[11]
        right_sh = pose[12]

        min_vis = config.LANDMARK_MIN_VISIBILITY
        if left_sh[2] < min_vis or right_sh[2] < min_vis or nose[2] < min_vis:
            return None

        sh_pt_l = (left_sh[0], left_sh[1])
        sh_pt_r = (right_sh[0], right_sh[1])
        shoulder_width = _dist(sh_pt_l, sh_pt_r)
        if shoulder_width < 25.0:
            return None

        shoulder_mid_y = (left_sh[1] + right_sh[1]) * 0.5
        nose_to_sh_y = shoulder_mid_y - nose[1]
        if nose_to_sh_y < 15.0:
            return None

        ear_width = _dist((left_ear[0], left_ear[1]), (right_ear[0], right_ear[1]))
        signed_tilt = (left_sh[1] - right_sh[1]) / shoulder_width

        face_width_mesh: Optional[float] = None
        if landmarks.face:
            xs = [pt[0] for pt in landmarks.face]
            width = max(xs) - min(xs)
            if width >= 25.0:
                face_width_mesh = width

        return {
            "nose_to_sh_y": nose_to_sh_y,
            "shoulder_width": shoulder_width,
            "ear_width": ear_width,
            "face_width_mesh": face_width_mesh,
            "signed_tilt": signed_tilt,
        }

    def collect_sample(self, landmarks: FrameLandmarks) -> bool:
        metrics = self._extract_raw_metrics(landmarks)
        if metrics is None:
            return False
        self._samples.append(metrics)
        return True

    def finalize_calibration(self) -> bool:
        if len(self._samples) < config.CALIBRATION_MIN_SAMPLES:
            return False

        nose_to_sh_y = statistics.median(s["nose_to_sh_y"] for s in self._samples)
        shoulder_width = statistics.median(s["shoulder_width"] for s in self._samples)
        ear_width = statistics.median(s["ear_width"] for s in self._samples)
        signed_tilt = statistics.median(s["signed_tilt"] for s in self._samples)

        mesh_widths = [s["face_width_mesh"] for s in self._samples if s["face_width_mesh"] is not None]
        if len(mesh_widths) >= config.CALIBRATION_MIN_SAMPLES:
            face_width = statistics.median(mesh_widths)
            uses_mesh = True
        elif ear_width >= 20.0:
            face_width = ear_width * 1.15
            uses_mesh = False
        else:
            face_width = shoulder_width * 0.45
            uses_mesh = False

        # Compute median ratio with consistent scale reference
        ratios = []
        for s in self._samples:
            scale = s["face_width_mesh"] if (uses_mesh and s["face_width_mesh"]) else face_width
            if scale >= 20.0:
                ratios.append(s["nose_to_sh_y"] / scale)

        if not ratios:
            return False

        self.baseline = CalibrationBaseline(
            nose_to_shoulder_y=nose_to_sh_y,
            shoulder_width=shoulder_width,
            face_width=face_width,
            ear_width=ear_width,
            nose_to_shoulder_ratio=statistics.median(ratios),
            shoulder_signed_tilt=signed_tilt,
            uses_face_mesh_scale=uses_mesh,
        )
        return True

    def analyze(self, landmarks: FrameLandmarks) -> PostureResult:
        if self.baseline is None:
            return PostureResult(valid=False)

        metrics = self._extract_raw_metrics(landmarks)
        if metrics is None:
            return PostureResult(valid=False)

        base = self.baseline
        issues: List[str] = []

        # Determine consistent distance scale for slouch normalization
        if base.uses_face_mesh_scale and metrics["face_width_mesh"] is not None:
            scale_ref = metrics["face_width_mesh"]
        elif base.ear_width >= 20.0 and metrics["ear_width"] >= 20.0:
            scale_ref = metrics["ear_width"] * (base.face_width / base.ear_width)
        else:
            scale_ref = metrics["shoulder_width"] * (base.face_width / base.shoulder_width)

        current_ratio = metrics["nose_to_sh_y"] / max(scale_ref, 20.0)
        if current_ratio < base.nose_to_shoulder_ratio * config.SLOUCH_RATIO_THRESHOLD:
            issues.append("Slouching / head forward")

        # Leaning too close (compare identical measurement sources)
        if base.uses_face_mesh_scale and metrics["face_width_mesh"] is not None:
            if metrics["face_width_mesh"] > base.face_width * config.CLOSE_FACE_RATIO_THRESHOLD:
                issues.append("Leaning too close")
        elif base.ear_width >= 20.0 and metrics["ear_width"] >= 20.0:
            if metrics["ear_width"] > base.ear_width * config.CLOSE_FACE_RATIO_THRESHOLD:
                issues.append("Leaning too close")

        # Tilted / uneven shoulders relative to baseline angle
        tilt_delta = abs(metrics["signed_tilt"] - base.shoulder_signed_tilt)
        if tilt_delta > config.SHOULDER_TILT_THRESHOLD:
            issues.append("Shoulders tilted")

        return PostureResult(
            valid=True,
            issues=issues,
            message=", ".join(issues),
        )


class FaceLintAnalyzer:
    """Detects face-touching and pinch / pimple-squeezing gestures near the face."""

    def __init__(self) -> None:
        self._last_face_box: Optional[Box] = None
        self._last_face_time: float = 0.0

    def _compute_face_box(
        self, landmarks: FrameLandmarks, frame_w: int, frame_h: int, now: float
    ) -> Optional[Box]:
        raw_box: Optional[Tuple[float, float, float, float]] = None

        if landmarks.face:
            xs = [pt[0] for pt in landmarks.face]
            ys = [pt[1] for pt in landmarks.face]
            raw_box = (min(xs), min(ys), max(xs), max(ys))
        elif landmarks.pose and len(landmarks.pose) > 8:
            # Fallback approximation when a hand briefly blocks the face mesh
            if self._last_face_box is not None and (now - self._last_face_time) <= config.FACE_BOX_CACHE_SEC:
                return self._last_face_box
            nose, l_ear, r_ear = landmarks.pose[0], landmarks.pose[7], landmarks.pose[8]
            ear_span = _dist((l_ear[0], l_ear[1]), (r_ear[0], r_ear[1]))
            if ear_span >= 25.0:
                cx = (l_ear[0] + r_ear[0]) * 0.5
                cy = nose[1]
                raw_box = (
                    cx - ear_span * 0.55,
                    cy - ear_span * 0.70,
                    cx + ear_span * 0.55,
                    cy + ear_span * 0.70,
                )

        if raw_box is None:
            if self._last_face_box is not None and (now - self._last_face_time) <= config.FACE_BOX_CACHE_SEC:
                return self._last_face_box
            return None

        box_w = raw_box[2] - raw_box[0]
        box_h = raw_box[3] - raw_box[1]
        if box_w < 20.0 or box_h < 20.0:
            return None

        pad_x = box_w * config.FACE_BOX_PADDING_RATIO
        pad_y = box_h * config.FACE_BOX_PADDING_RATIO
        expanded = _clamp_box(
            raw_box[0] - pad_x,
            raw_box[1] - pad_y,
            raw_box[2] + pad_x,
            raw_box[3] + pad_y,
            frame_w,
            frame_h,
        )
        self._last_face_box = expanded
        self._last_face_time = now
        return expanded

    @staticmethod
    def _palm_size(hand: List[Point]) -> float:
        wrist_to_mid_mcp = _dist(hand[0], hand[9])
        index_to_pinky_mcp = _dist(hand[5], hand[17])
        return max(wrist_to_mid_mcp, index_to_pinky_mcp, 1.0)

    def analyze(
        self, landmarks: FrameLandmarks, frame_w: int, frame_h: int, now: float
    ) -> FaceLintResult:
        face_box = self._compute_face_box(landmarks, frame_w, frame_h, now)
        if face_box is None:
            return FaceLintResult(valid=False)

        active_tips: List[Point] = []
        tips_per_hand_in_face: List[List[Point]] = []
        palm_sizes: List[float] = []
        highlight_pairs: List[Tuple[Point, Point]] = []
        squeeze_detected = False
        squeeze_reason = ""

        for hand in landmarks.hands:
            palm = self._palm_size(hand)
            palm_sizes.append(palm)

            in_face_tips: List[Point] = []
            for idx in config.FINGERTIP_INDICES:
                tip = hand[idx]
                if _point_in_box(tip, face_box):
                    in_face_tips.append(tip)
                    active_tips.append(tip)
            tips_per_hand_in_face.append(in_face_tips)

            # Single-hand pinch gesture inside face region (thumb tip + index tip)
            thumb_tip = hand[4]
            index_tip = hand[8]
            pinch_mid = _midpoint(thumb_tip, index_tip)
            pinch_dist = _dist(thumb_tip, index_tip)

            if (
                pinch_dist < palm * config.PINCH_RATIO_THRESHOLD
                and (_point_in_box(thumb_tip, face_box) or _point_in_box(index_tip, face_box))
                and _point_in_box(pinch_mid, face_box)
            ):
                squeeze_detected = True
                squeeze_reason = "Pinch gesture on face"
                highlight_pairs.append((thumb_tip, index_tip))

        # Two-hand converging fingertips inside face region
        if len(tips_per_hand_in_face) >= 2 and tips_per_hand_in_face[0] and tips_per_hand_in_face[1]:
            avg_palm = (palm_sizes[0] + palm_sizes[1]) * 0.5
            best_dist = float("inf")
            best_pair: Optional[Tuple[Point, Point]] = None
            for pt_a in tips_per_hand_in_face[0]:
                for pt_b in tips_per_hand_in_face[1]:
                    d = _dist(pt_a, pt_b)
                    if d < best_dist:
                        best_dist = d
                        best_pair = (pt_a, pt_b)

            if best_pair is not None and best_dist < avg_palm * config.TWO_HAND_CONVERGE_RATIO:
                squeeze_detected = True
                squeeze_reason = "Both hands converging on face"
                highlight_pairs.append(best_pair)

        return FaceLintResult(
            valid=True,
            face_box=face_box,
            fingertip_in_face=bool(active_tips),
            squeeze_detected=squeeze_detected,
            squeeze_reason=squeeze_reason,
            active_tips=active_tips,
            highlight_pairs=highlight_pairs,
        )


def draw_overlays(
    frame: np.ndarray,
    landmarks: FrameLandmarks,
    facelint: FaceLintResult,
    severity: str,
) -> None:
    """Draws toggleable skeleton lines, face region box, and hand highlights."""
    if landmarks.pose:
        for a, b in config.POSE_CONNECTIONS:
            if a < len(landmarks.pose) and b < len(landmarks.pose):
                pa, pb = landmarks.pose[a], landmarks.pose[b]
                if pa[2] >= config.LANDMARK_MIN_VISIBILITY and pb[2] >= config.LANDMARK_MIN_VISIBILITY:
                    cv2.line(
                        frame,
                        (int(pa[0]), int(pa[1])),
                        (int(pb[0]), int(pb[1])),
                        config.COLOR_CYAN,
                        2,
                        cv2.LINE_AA,
                    )
        for idx in (0, 7, 8, 11, 12):
            if idx < len(landmarks.pose) and landmarks.pose[idx][2] >= config.LANDMARK_MIN_VISIBILITY:
                pt = (int(landmarks.pose[idx][0]), int(landmarks.pose[idx][1]))
                cv2.circle(frame, pt, 4, config.COLOR_WHITE, -1, cv2.LINE_AA)

    if facelint.face_box is not None:
        if severity == "squeeze":
            box_color = config.COLOR_RED
        elif facelint.fingertip_in_face:
            box_color = config.COLOR_YELLOW
        else:
            box_color = config.COLOR_GREEN
        x1, y1, x2, y2 = facelint.face_box
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)

    for hand in landmarks.hands:
        for a, b in config.HAND_CONNECTIONS:
            pt_a = (int(hand[a][0]), int(hand[a][1]))
            pt_b = (int(hand[b][0]), int(hand[b][1]))
            cv2.line(frame, pt_a, pt_b, (210, 210, 210), 1, cv2.LINE_AA)
        for idx in config.FINGERTIP_INDICES:
            tip = (int(hand[idx][0]), int(hand[idx][1]))
            cv2.circle(frame, tip, 4, config.COLOR_CYAN, -1, cv2.LINE_AA)

    for tip in facelint.active_tips:
        color = config.COLOR_RED if facelint.squeeze_detected else config.COLOR_YELLOW
        cv2.circle(frame, (int(tip[0]), int(tip[1])), 7, color, -1, cv2.LINE_AA)

    for pt_a, pt_b in facelint.highlight_pairs:
        pa = (int(pt_a[0]), int(pt_a[1]))
        pb = (int(pt_b[0]), int(pt_b[1]))
        cv2.line(frame, pa, pb, config.COLOR_RED, 3, cv2.LINE_AA)
