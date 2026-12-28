"""Run real-time colored-ball detection on a webcam or video stream."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from ball_tracker import (MOVING, WEAK_CONF, BallTracker, accepted_boxes, load_config,
                          save_config)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "models" / "ball_yolo26n.pt"
DEFAULT_CONFIG = ROOT / "ball_config.json"


def parse_args():
    ap = argparse.ArgumentParser(description="Real-time colored-ball webcam detector")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Path to YOLO weights (.pt)")
    ap.add_argument("--source", default="0", help="Camera index (e.g. 0) or video file path")
    ap.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (weaker boxes need a solid ball colour)")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    ap.add_argument("--device", default=None, help="Device: 'cpu', '0', etc. (auto if omitted)")
    ap.add_argument("--no-display", action="store_true", help="Run without opening a GUI window")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Ball size and calibration file")
    ap.add_argument("--ball-diameter-cm", type=float, default=None,
                    help="Real ball diameter in cm (saved to the config; calibrate again after)")
    ap.add_argument("--calib-distance-cm", type=float, default=50.0,
                    help="Ball distance in cm when pressing 'c' to calibrate")
    ap.add_argument("--json", action="store_true", help="Print the ball state as one JSON line per frame")
    args = ap.parse_args()
    if args.ball_diameter_cm is not None and args.ball_diameter_cm <= 0:
        ap.error("--ball-diameter-cm must be positive")
    if args.calib_distance_cm <= 0:
        ap.error("--calib-distance-cm must be positive")
    return args


def draw_state(image, state):
    """Write distance and motion on the frame."""
    if state.distance_m is None:
        lines = ["Ball: LOST"]
    else:
        rough = "" if state.calibrated else " (NOT CALIBRATED)"
        lines = [f"Distance: {state.distance_m * 100:.0f} cm{rough}", f"Ball: {state.motion}"]
        if state.motion == MOVING:
            lines[1] += f" {state.direction}  {state.speed_mps * 100:.0f} cm/s"
        if not state.detected:
            lines[1] += " (PREDICTED)"
            x1, y1, x2, y2 = map(int, state.box)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 165, 255), 2)
        if state.clipped:
            lines.append("Ball partly out of view")
    for i, text in enumerate(lines):
        cv2.putText(image, text, (12, 65 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(image, text, (12, 65 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


def calibrate(tracker, args, image_width):
    """Handle the 'c' key: ball held still at --calib-distance-cm."""
    focal = tracker.calibrate(args.calib_distance_cm / 100, image_width)
    if focal is None:
        print("Calibration failed: keep the ball visible and still, then press c again.")
        return
    save_config(tracker.config, args.config)
    print(f"Calibrated: focal = {focal:.0f} px, saved to {args.config}")
    if not 0.6 < focal / image_width < 2.0:
        print("WARNING: unusual focal length. Check the ball diameter and the calibration distance.")


def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = ROOT / weights
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}")

    config = load_config(args.config)
    if args.ball_diameter_cm is not None and args.ball_diameter_cm / 100 != config.ball_diameter_m:
        config.ball_diameter_m = args.ball_diameter_cm / 100
        config.focal_px = 0.0  # the old calibration belonged to the old diameter
        save_config(config, args.config)
    tracker = BallTracker(config)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    model = YOLO(str(weights))
    on_gpu = torch.cuda.is_available() and args.device != "cpu"
    print("Running on:", torch.cuda.get_device_name(0) if on_gpu else "CPU (slow)", file=sys.stderr)
    frame_count = 0
    t_prev = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # Video files carry their own clock; a live camera uses real time.
            if isinstance(source, int):
                stamp = time.time()
            else:
                stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            frame_count += 1

            predict_kwargs = dict(
                source=frame,
                imgsz=args.imgsz,
                conf=min(args.conf, WEAK_CONF),
                iou=args.iou,
                verbose=False,
            )
            if args.device is not None:
                predict_kwargs["device"] = args.device

            results = model.predict(**predict_kwargs)
            detections = results[0].boxes.data[:, :5].tolist()  # x1, y1, x2, y2, confidence
            keep = accepted_boxes(frame, detections, args.conf)
            detections = [detections[i] for i in keep]
            annotated = results[0][keep].plot() if keep else frame.copy()

            height, width = frame.shape[:2]
            state = tracker.update(detections, (width, height), stamp)
            draw_state(annotated, state)
            if args.json:
                print(json.dumps(state.to_dict()), flush=True)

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
                cv2.imshow("Ball Detector (c = calibrate, q or Esc = quit)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    calibrate(tracker, args, width)

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
