"""Run real-time colored-ball detection on a webcam or video stream."""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "models" / "ball_yolo26n.pt"


def parse_args():
    ap = argparse.ArgumentParser(description="Real-time colored-ball webcam detector")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Path to YOLO weights (.pt)")
    ap.add_argument("--source", default="0", help="Camera index (e.g. 0) or video file path")
    ap.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    ap.add_argument("--device", default=None, help="Device: 'cpu', '0', etc. (auto if omitted)")
    ap.add_argument("--no-display", action="store_true", help="Run without opening a GUI window")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    return ap.parse_args()


def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}")

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    model = YOLO(str(weights))
    frame_count = 0
    t_prev = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_count += 1

            predict_kwargs = dict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                verbose=False,
            )
            if args.device is not None:
                predict_kwargs["device"] = args.device

            results = model.predict(**predict_kwargs)
            annotated = results[0].plot()

            now = time.perf_counter()
            fps = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )

            if not args.no_display:
                cv2.imshow("Ball Detector (press q or Esc to quit)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
