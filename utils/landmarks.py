"""dlib face detection and 68-point landmark utilities."""
import dlib
import numpy as np
import cv2
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DLIB_LANDMARK_MODEL

# dlib 68-point landmark indices
# Left eye:  36-41, Right eye: 42-47
# Mouth:     48-67  (outer: 48-59, inner: 60-67)
LEFT_EYE_IDX = list(range(36, 42))
RIGHT_EYE_IDX = list(range(42, 48))
MOUTH_IDX = list(range(48, 68))


class FaceAnalyzer:
    def __init__(self):
        self.detector = dlib.get_frontal_face_detector()
        if not DLIB_LANDMARK_MODEL.exists():
            raise FileNotFoundError(
                f"dlib landmark model not found at {DLIB_LANDMARK_MODEL}\n"
                "Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2\n"
                "Extract and place in assets/"
            )
        self.predictor = dlib.shape_predictor(str(DLIB_LANDMARK_MODEL))

    def detect_faces(self, gray: np.ndarray) -> list:
        return self.detector(gray, 0)

    def get_landmarks(self, gray: np.ndarray, face) -> np.ndarray:
        shape = self.predictor(gray, face)
        return np.array([[p.x, p.y] for p in shape.parts()])

    def crop_eye(self, frame: np.ndarray, landmarks: np.ndarray, side: str, pad: int = 5):
        idx = LEFT_EYE_IDX if side == "left" else RIGHT_EYE_IDX
        pts = landmarks[idx]
        return _crop_region(frame, pts, pad)

    def crop_mouth(self, frame: np.ndarray, landmarks: np.ndarray, pad: int = 5):
        pts = landmarks[MOUTH_IDX]
        return _crop_region(frame, pts, pad)


def _crop_region(frame: np.ndarray, pts: np.ndarray, pad: int) -> np.ndarray:
    x1, y1 = pts.min(axis=0) - pad
    x2, y2 = pts.max(axis=0) + pad
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return frame[y1:y2, x1:x2]
