"""Unit tests for EAR/MAR geometry."""
import numpy as np
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.ear_mar import eye_aspect_ratio, mouth_aspect_ratio
from utils.landmarks import LEFT_EYE_IDX, RIGHT_EYE_IDX, MOUTH_IDX


def _make_landmarks(n=68):
    return np.zeros((n, 2), dtype=float)


def _set_eye(landmarks, idx_list, open_height=10.0):
    """Set eye landmarks to an open eye shape."""
    pts = landmarks.copy()
    # Horizontal span: pts[0] to pts[3]
    pts[idx_list[0]] = [0, 5]
    pts[idx_list[3]] = [20, 5]
    # Vertical points
    pts[idx_list[1]] = [5, 5 + open_height]
    pts[idx_list[2]] = [10, 5 + open_height]
    pts[idx_list[4]] = [10, 5 - open_height]
    pts[idx_list[5]] = [5, 5 - open_height]
    return pts


class TestEAR:
    def test_open_eye_ear_high(self):
        lm = _make_landmarks()
        lm = _set_eye(lm, LEFT_EYE_IDX, open_height=10.0)
        ear = eye_aspect_ratio(lm, "left")
        assert ear > 0.25, f"Open eye EAR should be >0.25, got {ear:.3f}"

    def test_closed_eye_ear_low(self):
        lm = _make_landmarks()
        lm = _set_eye(lm, LEFT_EYE_IDX, open_height=0.5)
        ear = eye_aspect_ratio(lm, "left")
        assert ear < 0.1, f"Closed eye EAR should be <0.1, got {ear:.3f}"

    def test_both_sides(self):
        lm = _make_landmarks()
        lm = _set_eye(lm, LEFT_EYE_IDX, open_height=10.0)
        lm = _set_eye(lm, RIGHT_EYE_IDX, open_height=10.0)
        left = eye_aspect_ratio(lm, "left")
        right = eye_aspect_ratio(lm, "right")
        assert abs(left - right) < 0.01


class TestMAR:
    def test_closed_mouth_mar_low(self):
        lm = _make_landmarks()
        # Outer lip flat
        for i, idx in enumerate(MOUTH_IDX[:12]):
            angle = 2 * np.pi * i / 12
            lm[idx] = [20 * np.cos(angle), 1 * np.sin(angle)]
        mar = mouth_aspect_ratio(lm)
        assert mar < 0.3, f"Closed mouth MAR should be low, got {mar:.3f}"

    def test_open_mouth_mar_high(self):
        lm = _make_landmarks()
        for i, idx in enumerate(MOUTH_IDX[:12]):
            angle = 2 * np.pi * i / 12
            lm[idx] = [20 * np.cos(angle), 15 * np.sin(angle)]
        mar = mouth_aspect_ratio(lm)
        assert mar > 0.4, f"Open mouth MAR should be high, got {mar:.3f}"
