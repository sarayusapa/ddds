"""Core drowsiness detector — face detection + ViT classification."""
import cv2
import numpy as np
import torch
from torchvision import transforms
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import IMG_SIZE, MODEL_PATH, DROWSY_CONF, CONSEC_FRAMES
from models.cnn import load_model

_FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

PREPROCESS = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


class DrowsinessDetector:
    """
    Per-frame inference. Call process_frame() in a loop.

    Class index convention (matches ImageFolder alphabetical sort):
      0 = alert, 1 = drowsy
    """

    def __init__(self, device: str = "cpu", drowsy_idx: int = 1):
        self.device = device
        self.drowsy_idx = drowsy_idx
        self.face_cascade = cv2.CascadeClassifier(_FACE_CASCADE_PATH)
        self.model = load_model(str(MODEL_PATH), device=device)
        self.frame_count = 0

    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Returns dict with keys:
          face_found, drowsy_conf, is_drowsy, alert, face_rect
        """
        result = {
            "face_found": False,
            "drowsy_conf": 0.0,
            "is_drowsy": False,
            "alert": False,
            "face_rect": None,
        }

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )

        if len(faces) == 0:
            self.frame_count = 0
            return result

        result["face_found"] = True
        x, y, w, h = faces[0]
        result["face_rect"] = (x, y, w, h)

        conf = self._classify(frame[y : y + h, x : x + w])
        result["drowsy_conf"] = conf

        is_drowsy = conf >= DROWSY_CONF
        result["is_drowsy"] = is_drowsy

        self.frame_count = self.frame_count + 1 if is_drowsy else 0
        result["alert"] = self.frame_count >= CONSEC_FRAMES

        return result

    def _classify(self, roi: np.ndarray) -> float:
        tensor = PREPROCESS(roi).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)
        return probs[0, self.drowsy_idx].item()
