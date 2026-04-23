"""Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) calculations."""
import numpy as np
from utils.landmarks import LEFT_EYE_IDX, RIGHT_EYE_IDX, MOUTH_IDX


def eye_aspect_ratio(landmarks: np.ndarray, side: str) -> float:
    """
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    Drops toward 0 as the eye closes.
    """
    idx = LEFT_EYE_IDX if side == "left" else RIGHT_EYE_IDX
    pts = landmarks[idx]
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C) if C > 0 else 0.0


def mouth_aspect_ratio(landmarks: np.ndarray) -> float:
    """
    MAR = vertical mouth opening / horizontal width.
    Increases when the driver yawns.
    """
    pts = landmarks[MOUTH_IDX]
    # Outer lip: 48-59 (12 pts). Use indices relative to slice:
    # horizontal: pts[0] (left corner) to pts[6] (right corner)
    # vertical: pts[2]-pts[10], pts[3]-pts[9], pts[4]-pts[8]
    A = np.linalg.norm(pts[2] - pts[10])
    B = np.linalg.norm(pts[3] - pts[9])
    C = np.linalg.norm(pts[4] - pts[8])
    D = np.linalg.norm(pts[0] - pts[6])
    return (A + B + C) / (3.0 * D) if D > 0 else 0.0
