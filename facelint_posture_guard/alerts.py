"""Non-blocking alert worker with cooldowns, voice/sound fallbacks, and desktop popups."""

import queue
import sys
import threading
from typing import Dict, Optional, Tuple

try:
    import pyttsx3
except Exception:
    pyttsx3 = None

try:
    from plyer import notification as plyer_notification
except Exception:
    plyer_notification = None

if sys.platform == "win32":
    try:
        import winsound
    except Exception:
        winsound = None
else:
    winsound = None


AlertItem = Optional[Tuple[str, str, str]]  # (alert_type, title, message)


class AlertManager:
    """Dispatches voice, beep, and desktop notifications on a dedicated daemon thread."""

    def __init__(self) -> None:
        self.muted: bool = False
        self._last_alert_time: Dict[str, float] = {}
        self._queue: "queue.Queue[AlertItem]" = queue.Queue()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def _init_tts(self):
        if pyttsx3 is None:
            return None
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
            engine.setProperty("volume", 0.9)
            return engine
        except Exception:
            return None

    def _play_fallback_beep(self, alert_type: str) -> None:
        if winsound is not None:
            try:
                if alert_type == "squeeze":
                    winsound.Beep(950, 220)
                    winsound.Beep(1150, 220)
                elif alert_type == "face_touch":
                    winsound.Beep(780, 180)
                else:
                    winsound.Beep(620, 200)
                return
            except Exception:
                pass
        # Cross-platform terminal bell fallback
        print("\a", end="", flush=True)

    def _send_desktop_notification(self, title: str, message: str) -> None:
        if plyer_notification is None:
            return
        try:
            plyer_notification.notify(
                title=title,
                message=message,
                app_name="FaceLint & Posture Guard",
                timeout=4,
            )
        except Exception:
            pass

    def _worker_loop(self) -> None:
        # pyttsx3 stays confined to a single thread for Windows SAPI5 stability
        tts_engine = self._init_tts()

        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break

            alert_type, title, message = item
            try:
                self._send_desktop_notification(title, message)

                if not self.muted:
                    spoken = False
                    if tts_engine is not None:
                        try:
                            tts_engine.say(message)
                            tts_engine.runAndWait()
                            spoken = True
                        except Exception:
                            tts_engine = None
                    if not spoken:
                        self._play_fallback_beep(alert_type)
            finally:
                self._queue.task_done()

    def can_trigger(self, alert_type: str, now: float, cooldown_sec: float) -> bool:
        last_time = self._last_alert_time.get(alert_type)
        if last_time is None:
            return True
        return (now - last_time) >= cooldown_sec

    def trigger(
        self,
        alert_type: str,
        title: str,
        message: str,
        now: float,
        cooldown_sec: float,
    ) -> bool:
        """Queues alert if outside cooldown; returns True when fired."""
        if not self.can_trigger(alert_type, now, cooldown_sec):
            return False

        self._last_alert_time[alert_type] = now
        self._queue.put((alert_type, title, message))
        return True

    def reset_cooldowns(self) -> None:
        self._last_alert_time.clear()

    def close(self) -> None:
        self._queue.put(None)
        self._worker.join(timeout=1.5)
