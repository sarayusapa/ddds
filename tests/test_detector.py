"""Integration test for DrowsinessDetector using a blank frame (no face)."""
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import MODEL_PATH


@pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason="Model weights not found — run training first",
)
class TestDetector:
    def setup_method(self):
        from inference.detector import DrowsinessDetector
        self.detector = DrowsinessDetector(device="cpu")

    def test_blank_frame_no_face(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = self.detector.process_frame(frame)
        assert result["face_found"] is False
        assert result["alert"] is False

    def test_result_keys(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = self.detector.process_frame(frame)
        expected = {"face_found", "drowsy_conf", "is_drowsy", "alert", "face_rect"}
        assert expected == set(result.keys())

    def test_counter_resets_on_no_face(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(5):
            self.detector.process_frame(frame)
        assert self.detector.frame_count == 0
