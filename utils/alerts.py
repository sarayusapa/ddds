"""Alert system — plays sound and overlays status on frame."""
import cv2
import numpy as np
import threading
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import ALERT_SOUND


class AlertManager:
    def __init__(self):
        self._sound_available = False
        try:
            import pygame
            pygame.mixer.init()
            if ALERT_SOUND.exists():
                self._sound = pygame.mixer.Sound(str(ALERT_SOUND))
                self._sound_available = True
        except Exception:
            pass

    def play(self):
        if self._sound_available:
            threading.Thread(target=self._sound.play, daemon=True).start()

    def draw_alert(self, frame: np.ndarray, message: str, color=(0, 0, 255)):
        cv2.putText(frame, message, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 4)


def draw_status(frame: np.ndarray, result: dict):
    conf = result.get("drowsy_conf", 0.0)
    state = "DROWSY" if result.get("is_drowsy") else "ALERT"
    color = (0, 0, 255) if result.get("is_drowsy") else (0, 255, 0)
    cv2.putText(frame, f"{state} ({conf:.2f})", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
