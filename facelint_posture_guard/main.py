"""FaceLint & Posture Guard: real-time webcam loop, HUD, controls, and session logger."""

from datetime import datetime
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from alerts import AlertManager
import config
from detectors import (
    FaceLintAnalyzer,
    HoldTimer,
    LandmarkEngine,
    PostureAnalyzer,
    draw_overlays,
)


def _format_mm_ss(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


class SessionLogger:
    """Logs habit alert timestamps and counts to local JSON (zero video/images)."""

    def __init__(self, filepath: str = config.LOG_FILE) -> None:
        self.filepath = filepath
        self.started_at = datetime.now()
        self.counts: Dict[str, int] = {
            "posture": 0,
            "face_touch": 0,
            "squeeze": 0,
        }
        self.events: List[Dict[str, str]] = []

    def record(self, alert_type: str, detail: str) -> None:
        if alert_type in self.counts:
            self.counts[alert_type] += 1
        self.events.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "type": alert_type,
                "detail": detail,
            }
        )

    def save_and_print(self) -> None:
        ended_at = datetime.now()
        duration_sec = round((ended_at - self.started_at).total_seconds(), 1)
        summary = {
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "ended_at": ended_at.isoformat(timespec="seconds"),
            "duration_sec": duration_sec,
            "counts": self.counts,
            "total_alerts": sum(self.counts.values()),
            "events": self.events,
        }

        history: List[dict] = []
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                    if isinstance(loaded, list):
                        history = loaded
            except Exception:
                history = []

        history.append(summary)
        try:
            with open(self.filepath, "w", encoding="utf-8") as fh:
                json.dump(history, fh, indent=2)
            saved_msg = f"Saved to {os.path.abspath(self.filepath)}"
        except Exception as exc:
            saved_msg = f"Could not write log file: {exc}"

        print("\n=== FaceLint & Posture Guard — Session Summary ===")
        print(f"Duration       : {_format_mm_ss(duration_sec)} ({duration_sec}s)")
        print(f"Posture Alerts : {self.counts['posture']}")
        print(f"Face Touches   : {self.counts['face_touch']}")
        print(f"Squeeze Alerts : {self.counts['squeeze']}")
        print(f"Total Alerts   : {summary['total_alerts']}")
        print(saved_msg)
        print("==================================================\n")


def _open_webcam() -> cv2.VideoCapture:
    if sys.platform == "win32":
        cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(config.CAMERA_INDEX)


def _draw_filled_alpha_rect(
    frame: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    alpha: float = 0.72,
) -> None:
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(frame.shape[1], pt2[0]), min(frame.shape[0], pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def _draw_badge(
    frame: np.ndarray,
    text: str,
    x_right: int,
    y_center: int,
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = config.COLOR_WHITE,
) -> int:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.50
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 10, 6
    x2 = x_right
    x1 = x2 - (tw + pad_x * 2)
    y1 = y_center - (th // 2 + pad_y)
    y2 = y_center + (th // 2 + pad_y)
    cv2.rectangle(frame, (x1, y1), (x2, y2), bg_color, -1, cv2.LINE_AA)
    cv2.putText(frame, text, (x1 + pad_x, y2 - pad_y), font, scale, text_color, thickness, cv2.LINE_AA)
    return x1 - 8


def _draw_hud(
    frame: np.ndarray,
    banner_color: Tuple[int, int, int],
    banner_text_color: Tuple[int, int, int],
    headline: str,
    subtext: str,
    hold_progress: float,
    progress_color: Tuple[int, int, int],
    counts: Dict[str, int],
    clean_streak_sec: float,
    demo_mode: bool,
    muted: bool,
    low_light: bool,
    toast_text: str,
    calib_remaining: Optional[float] = None,
) -> None:
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Top status banner
    banner_h = 66
    _draw_filled_alpha_rect(frame, (0, 0), (w, banner_h), banner_color, alpha=0.86)
    cv2.putText(frame, headline, (18, 30), font, 0.78, banner_text_color, 2, cv2.LINE_AA)
    if subtext:
        cv2.putText(frame, subtext, (18, 54), font, 0.54, banner_text_color, 1, cv2.LINE_AA)

    # Top-right status badges
    rx = w - 16
    if muted:
        rx = _draw_badge(frame, "MUTED", rx, banner_h // 2, config.COLOR_GRAY, config.COLOR_WHITE)
    if demo_mode:
        rx = _draw_badge(frame, "DEMO MODE", rx, banner_h // 2, config.COLOR_ORANGE, config.COLOR_BLACK)
    if low_light:
        _draw_badge(frame, "LOW LIGHT", rx, banner_h // 2, config.COLOR_YELLOW, config.COLOR_BLACK)

    # Thin hold-timer progress bar below banner
    if hold_progress > 0.0:
        bar_h = 6
        cv2.rectangle(frame, (0, banner_h), (w, banner_h + bar_h), config.COLOR_DARK_BG, -1)
        fill_w = int(w * min(1.0, hold_progress))
        cv2.rectangle(frame, (0, banner_h), (fill_w, banner_h + bar_h), progress_color, -1)

    # Calibration countdown center overlay
    if calib_remaining is not None:
        cx, cy = w // 2, h // 2
        _draw_filled_alpha_rect(frame, (cx - 210, cy - 80), (cx + 210, cy + 75), config.COLOR_DARK_BG, 0.80)
        prompt_text = "Sit Upright & Look Forward"
        (ptw, _), _ = cv2.getTextSize(prompt_text, font, 0.72, 2)
        cv2.putText(
            frame,
            prompt_text,
            (cx - ptw // 2, cy - 35),
            font,
            0.72,
            config.COLOR_WHITE,
            2,
            cv2.LINE_AA,
        )
        count_label = str(max(1, int(np.ceil(calib_remaining))))
        (ctw, _), _ = cv2.getTextSize(count_label, font, 2.0, 4)
        cv2.putText(
            frame,
            count_label,
            (cx - ctw // 2, cy + 32),
            font,
            2.0,
            config.COLOR_CYAN,
            4,
            cv2.LINE_AA,
        )
        prog = 1.0 - max(0.0, calib_remaining / config.CALIBRATION_COUNTDOWN_SEC)
        cv2.rectangle(frame, (cx - 170, cy + 50), (cx + 170, cy + 60), config.COLOR_GRAY, -1)
        cv2.rectangle(
            frame,
            (cx - 170, cy + 50),
            (cx - 170 + int(340 * prog), cy + 60),
            config.COLOR_CYAN,
            -1,
        )

    # Temporary status toast
    if toast_text:
        (tw, _), _ = cv2.getTextSize(toast_text, font, 0.58, 2)
        tx = (w - tw) // 2
        ty = h - 78
        _draw_filled_alpha_rect(frame, (tx - 16, ty - 28), (tx + tw + 16, ty + 12), config.COLOR_DARK_BG, 0.85)
        cv2.putText(frame, toast_text, (tx, ty), font, 0.58, config.COLOR_CYAN, 2, cv2.LINE_AA)

    # Bottom counters + shortcuts bar
    footer_y = h - 46
    _draw_filled_alpha_rect(frame, (0, footer_y), (w, h), config.COLOR_DARK_BG, alpha=0.80)
    stats_text = (
        f"Posture: {counts['posture']}   |   "
        f"Face Touch: {counts['face_touch']}   |   "
        f"Squeeze: {counts['squeeze']}   |   "
        f"Clean Streak: {_format_mm_ss(clean_streak_sec)}"
    )
    cv2.putText(frame, stats_text, (16, h - 18), font, 0.56, config.COLOR_WHITE, 1, cv2.LINE_AA)

    keys_text = "[C] Calibrate  [D] Demo  [M] Mute  [L] Landmarks  [P] Pause  [Q] Quit"
    (kw, _), _ = cv2.getTextSize(keys_text, font, 0.45, 1)
    if kw + 490 < w:
        cv2.putText(frame, keys_text, (w - kw - 14, h - 18), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)


def main() -> int:
    print("[INFO] Starting FaceLint & Posture Guard (local processing only)...")
    try:
        engine = LandmarkEngine()
        print(f"[INFO] MediaPipe backend loaded: {engine.backend_name}")
    except Exception as exc:
        print(f"[ERROR] Failed to initialize MediaPipe: {exc}")
        return 1

    cap = _open_webcam()
    if not cap.isOpened():
        print("[ERROR] Could not open webcam (index 0).")
        print("        Check that no other app is using the camera and camera permissions are enabled.")
        engine.close()
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    posture_analyzer = PostureAnalyzer()
    facelint_analyzer = FaceLintAnalyzer()
    alerts = AlertManager()
    logger = SessionLogger()

    posture_timer = HoldTimer()
    touch_timer = HoldTimer()
    squeeze_timer = HoldTimer()

    show_landmarks = True
    demo_mode = False
    paused = False
    low_light = False
    frame_count = 0
    read_failures = 0

    now = time.monotonic()
    calibrating = True
    calib_start = now
    calib_failed = False
    posture_analyzer.reset_samples()

    streak_elapsed = 0.0
    last_tick = now

    toast_text = ""
    toast_until = 0.0

    def show_toast(message: str, duration: float = 2.0) -> None:
        nonlocal toast_text, toast_until
        toast_text = message
        toast_until = time.monotonic() + duration

    def reset_hold_timers() -> None:
        posture_timer.reset()
        touch_timer.reset()
        squeeze_timer.reset()

    def start_calibration() -> None:
        nonlocal calibrating, calib_start, calib_failed
        calibrating = True
        calib_failed = False
        calib_start = time.monotonic()
        posture_analyzer.reset_samples()
        reset_hold_timers()
        show_toast("Calibration started: sit upright")

    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                read_failures += 1
                if read_failures > 30:
                    print("[ERROR] Webcam feed lost after repeated read failures.")
                    break
                time.sleep(0.03)
                continue
            read_failures = 0

            frame = cv2.flip(frame, 1)  # Natural mirror view
            h, w = frame.shape[:2]
            now = time.monotonic()
            dt = max(0.0, now - last_tick)
            last_tick = now
            frame_count += 1

            # Periodic low-light check
            if frame_count % config.LOW_LIGHT_CHECK_INTERVAL_FRAMES == 1:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                low_light = cv2.mean(gray)[0] < config.LOW_LIGHT_THRESHOLD

            profile = config.DEMO_PROFILE if demo_mode else config.NORMAL_PROFILE

            # Run landmark detection unless paused
            if not paused:
                landmarks = engine.detect(frame)
                facelint_res = facelint_analyzer.analyze(landmarks, w, h, now)
            else:
                landmarks = None
                facelint_res = None

            # State machine & HUD parameters
            banner_color = config.COLOR_GREEN
            banner_text_color = config.COLOR_WHITE
            headline = "Good Posture & Hands Clear"
            subtext = "Monitoring active"
            hold_progress = 0.0
            progress_color = config.COLOR_YELLOW
            severity = "clear"
            calib_remaining: Optional[float] = None

            if paused:
                banner_color = config.COLOR_GRAY
                headline = "Monitoring Paused"
                subtext = "Press [P] to resume"
            elif calibrating:
                banner_color = config.COLOR_BLUE
                elapsed_cal = now - calib_start
                calib_remaining = max(0.0, config.CALIBRATION_COUNTDOWN_SEC - elapsed_cal)
                headline = "Calibrating Upright Baseline..."
                subtext = "Sit straight with shoulders relaxed"

                if landmarks is not None and elapsed_cal >= (
                    config.CALIBRATION_COUNTDOWN_SEC - config.CALIBRATION_SAMPLE_WINDOW_SEC
                ):
                    posture_analyzer.collect_sample(landmarks)

                if elapsed_cal >= config.CALIBRATION_COUNTDOWN_SEC:
                    calibrating = False
                    calib_remaining = None
                    if posture_analyzer.finalize_calibration():
                        calib_failed = False
                        streak_elapsed = 0.0
                        alerts.reset_cooldowns()
                        show_toast("Baseline calibrated!")
                    else:
                        calib_failed = True
                        show_toast("Calibration failed: check lighting & framing", 3.0)
            else:
                streak_elapsed += dt
                posture_res = posture_analyzer.analyze(landmarks) if landmarks is not None else None

                # Handle missing landmarks gracefully
                missing_pose = posture_res is None or not posture_res.valid
                missing_face = facelint_res is None or not facelint_res.valid

                squeeze_active = bool(facelint_res and facelint_res.squeeze_detected)
                touch_active = bool(facelint_res and facelint_res.fingertip_in_face)
                posture_bad = bool(posture_res and posture_res.issues)

                squeeze_fire, squeeze_prog = squeeze_timer.update(
                    squeeze_active, now, profile.squeeze_hold_sec
                )
                touch_fire, touch_prog = touch_timer.update(
                    touch_active and not squeeze_active, now, profile.touch_hold_sec
                )
                posture_fire, posture_prog = posture_timer.update(
                    posture_bad, now, profile.posture_hold_sec
                )

                # Highest-severity alert wins banner + triggers non-blocking notifications
                if squeeze_fire:
                    fired = alerts.trigger(
                        "squeeze",
                        "FaceLint — High Alert",
                        config.MSG_SQUEEZE,
                        now,
                        profile.cooldown_sec,
                    )
                    touch_timer.reset()
                    if fired:
                        logger.record("squeeze", facelint_res.squeeze_reason if facelint_res else "Squeeze")
                        streak_elapsed = 0.0
                    banner_color = config.COLOR_RED
                    headline = "BAD HABIT ALERT: Stop Picking / Squeezing!"
                    subtext = facelint_res.squeeze_reason if facelint_res else "Squeeze gesture detected"
                    severity = "squeeze"
                    hold_progress = 1.0
                    progress_color = config.COLOR_RED

                elif touch_fire:
                    fired = alerts.trigger(
                        "face_touch",
                        "FaceLint — Warning",
                        config.MSG_FACE_TOUCH,
                        now,
                        profile.cooldown_sec,
                    )
                    if fired:
                        logger.record("face_touch", "Fingertip remained inside face region")
                        streak_elapsed = 0.0
                    banner_color = config.COLOR_YELLOW
                    banner_text_color = config.COLOR_BLACK
                    headline = "Hands Off Your Face!"
                    subtext = "Avoid touching your skin while working"
                    severity = "warning"
                    hold_progress = 1.0
                    progress_color = config.COLOR_YELLOW

                elif posture_fire and posture_res is not None:
                    alert_msg = f"{config.MSG_POSTURE_PREFIX}{posture_res.message}."
                    fired = alerts.trigger(
                        "posture",
                        "Posture Guard — Warning",
                        alert_msg,
                        now,
                        profile.cooldown_sec,
                    )
                    if fired:
                        logger.record("posture", posture_res.message)
                        streak_elapsed = 0.0
                    banner_color = config.COLOR_YELLOW
                    banner_text_color = config.COLOR_BLACK
                    headline = "Fix Your Posture!"
                    subtext = posture_res.message
                    severity = "warning"
                    hold_progress = 1.0
                    progress_color = config.COLOR_YELLOW

                elif squeeze_active:
                    banner_color = config.COLOR_RED
                    headline = "Squeeze Gesture Detected — Hold Stopping..."
                    subtext = facelint_res.squeeze_reason if facelint_res else ""
                    severity = "squeeze"
                    hold_progress = squeeze_prog
                    progress_color = config.COLOR_RED

                elif touch_active or posture_bad:
                    banner_color = config.COLOR_YELLOW
                    banner_text_color = config.COLOR_BLACK
                    if touch_active and posture_bad and posture_res is not None:
                        headline = "Hands Near Face & Check Posture"
                        subtext = posture_res.message
                        hold_progress = max(touch_prog, posture_prog)
                    elif touch_active:
                        headline = "Hand Inside Face Zone..."
                        subtext = "Move hands away to avoid FaceLint alert"
                        hold_progress = touch_prog
                    else:
                        headline = "Posture Drifting..."
                        subtext = posture_res.message if posture_res else ""
                        hold_progress = posture_prog
                    severity = "warning"
                    progress_color = config.COLOR_YELLOW

                elif calib_failed:
                    banner_color = config.COLOR_GRAY
                    headline = "Calibration Incomplete"
                    subtext = "Face & shoulders not clearly seen — press [C] to retry"
                elif missing_pose or missing_face:
                    banner_color = config.COLOR_GRAY
                    headline = "Subject Partially Out of Frame"
                    subtext = "Keep face and shoulders visible to camera"
                else:
                    subtext = "Demo delays active (fast)" if demo_mode else "Standard timers active"

            # Draw landmarks if enabled
            if show_landmarks and landmarks is not None and facelint_res is not None:
                draw_overlays(frame, landmarks, facelint_res, severity)

            active_toast = toast_text if now < toast_until else ""
            _draw_hud(
                frame=frame,
                banner_color=banner_color,
                banner_text_color=banner_text_color,
                headline=headline,
                subtext=subtext,
                hold_progress=hold_progress,
                progress_color=progress_color,
                counts=logger.counts,
                clean_streak_sec=streak_elapsed,
                demo_mode=demo_mode,
                muted=alerts.muted,
                low_light=low_light,
                toast_text=active_toast,
                calib_remaining=calib_remaining,
            )

            cv2.imshow(config.WINDOW_NAME, frame)

            # Keyboard shortcuts
            raw_key = cv2.waitKey(1) & 0xFF
            key_char = chr(raw_key).lower() if 0 < raw_key < 128 else ""
            if key_char == "q" or raw_key == 27:
                break
            elif key_char == "c":
                paused = False
                start_calibration()
            elif key_char == "d":
                demo_mode = not demo_mode
                reset_hold_timers()
                show_toast("Demo Mode ON (fast alerts)" if demo_mode else "Demo Mode OFF (normal alerts)")
            elif key_char == "m":
                alerts.muted = not alerts.muted
                show_toast("Audio Muted" if alerts.muted else "Audio Unmuted")
            elif key_char == "l":
                show_landmarks = not show_landmarks
                show_toast("Landmarks ON" if show_landmarks else "Landmarks OFF")
            elif key_char == "p":
                paused = not paused
                reset_hold_timers()
                show_toast("Paused" if paused else "Resumed")

            # Clean exit if user closes the window with X
            try:
                if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        alerts.close()
        engine.close()
        cap.release()
        cv2.destroyAllWindows()
        logger.save_and_print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
