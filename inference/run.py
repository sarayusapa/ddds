"""
Live webcam inference.

Usage:
  python inference/run.py
  python inference/run.py --source path/to/video.mp4
  python inference/run.py --device mps
"""
import argparse
import cv2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.detector import DrowsinessDetector
from utils.alerts import AlertManager, draw_status


def run(source=0, device="cpu"):
    detector = DrowsinessDetector(device=device)
    alert_mgr = AlertManager()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Cannot open source: {source}")
        return

    print("Running — press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = detector.process_frame(frame)

        if result["face_found"] and result["face_rect"] is not None:
            x, y, w, h = result["face_rect"]
            box_color = (0, 0, 255) if result["is_drowsy"] else (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)

        draw_status(frame, result)

        if result["alert"]:
            alert_mgr.draw_alert(frame, "DROWSINESS ALERT!")
            alert_mgr.play()
        elif not result["face_found"]:
            alert_mgr.draw_alert(frame, "No face detected", color=(128, 128, 128))

        cv2.imshow("Driver Drowsiness Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=0)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()
    source = args.source if not str(args.source).isdigit() else int(args.source)
    run(source=source, device=args.device)
