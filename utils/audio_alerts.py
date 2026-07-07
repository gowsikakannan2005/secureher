"""Thread-safe audio alert manager with per-type cooldown timers."""

import logging
import os
import platform
import threading
import time

from config import ALERT_COOLDOWN_SECONDS

logger = logging.getLogger(__name__)

_AUDIO_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "audio")
LONE_WOMAN_WAV = os.path.join(_AUDIO_DIR, "lone_woman_alert.wav")
HIGH_RISK_WAV = os.path.join(_AUDIO_DIR, "high_risk_alert.wav")

ALERT_MESSAGES = {
    "lone_woman": "Warning. Lone woman detected.",
    "surrounded": "High risk situation detected.",
}

ALERT_FILES = {
    "lone_woman": LONE_WOMAN_WAV,
    "surrounded": HIGH_RISK_WAV,
}


class AudioAlertManager:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.last_lone_alert_time = 0.0
        self.last_surrounded_alert_time = 0.0
        self.last_alert_timestamp = None
        self.last_alert_message = ""
        self._lock = threading.Lock()
        self._backend = None
        self._sounds = {}
        self._init_audio()

    def _init_audio(self):
        try:
            import pygame
            pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
            for key, path in ALERT_FILES.items():
                if os.path.exists(path):
                    self._sounds[key] = pygame.mixer.Sound(path)
            self._backend = "pygame"
            return
        except Exception as exc:
            logger.info("pygame init failed (%s), trying fallback", exc)

        if platform.system() == "Windows":
            self._backend = "winsound"
        else:
            self._backend = "log"

    def set_enabled(self, enabled):
        with self._lock:
            self.enabled = enabled

    def check_and_play(self, alerts):
        if not self.enabled or not alerts:
            return

        now = time.time()
        for alert in alerts:
            alert_lower = alert.lower()
            if "lone woman" in alert_lower:
                self._try_play("lone_woman", now)
            elif "surrounded" in alert_lower:
                self._try_play("surrounded", now)

    def _try_play(self, alert_type, now):
        with self._lock:
            if not self.enabled:
                return
            if alert_type == "lone_woman":
                last_time = self.last_lone_alert_time
            else:
                last_time = self.last_surrounded_alert_time

            if now - last_time < ALERT_COOLDOWN_SECONDS:
                return

            if alert_type == "lone_woman":
                self.last_lone_alert_time = now
            else:
                self.last_surrounded_alert_time = now

            self.last_alert_timestamp = now
            self.last_alert_message = ALERT_MESSAGES.get(alert_type, alert_type)

        threading.Thread(
            target=self._play_sound,
            args=(alert_type,),
            daemon=True,
        ).start()

    def _play_sound(self, alert_type):
        path = ALERT_FILES.get(alert_type)
        if not path or not os.path.exists(path):
            logger.info("Audio alert: %s", ALERT_MESSAGES.get(alert_type))
            return

        try:
            if self._backend == "pygame" and alert_type in self._sounds:
                self._sounds[alert_type].play()
            elif self._backend == "winsound":
                import winsound
                winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            else:
                logger.info("Audio alert: %s", ALERT_MESSAGES.get(alert_type))
        except Exception as exc:
            logger.warning("Failed to play alert %s: %s", alert_type, exc)

    def get_last_alert_display(self):
        if self.last_alert_timestamp is None:
            return "None", ""
        ts = time.strftime("%H:%M:%S", time.localtime(self.last_alert_timestamp))
        return ts, self.last_alert_message
