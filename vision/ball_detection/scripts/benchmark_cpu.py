"""Benchmark CPU FPS@640 (batch 1) inference."""
import argparse
import csv
import json
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IN_JSON = ROOT / "reports" / "fps_benchmark.json"
OUT_JSON = ROOT / "reports" / "fps_benchmark.json"
OUT_CSV = ROOT / "reports" / "fps_benchmark.csv"
CPU_WARMUP = 10
CPU_ITERS = 60


def bench_cpu(weights, image, warmup=CPU_WARMUP, iters=CPU_ITERS):
    model = YOLO(str(weights))
    for _ in range(warmup):
        model.predict(source=image, imgsz=640, conf=0.25, iou=0.7, device="cpu", verbose=False)
    times_ms = []
    t_all = time.perf_counter()
    for _ in range(iters):
        t0 = time.perf_counter()
        model.predict(source=image, imgsz=640, conf=0.25, iou=0.7, device="cpu", verbose=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    wall = time.perf_counter() - t_all
    mean_ms = statistics.mean(times_ms)
    med_ms = statistics.median(times_ms)
    p95_ms = sorted(times_ms)[int(0.95 * len(times_ms)) - 1]
    return {
        "cpu_mean_ms": round(mean_ms, 3),
        "cpu_median_ms": round(med_ms, 3),
        "cpu_p95_ms": round(p95_ms, 3),
        "cpu_fps_mean": round(1000.0 / mean_ms, 2),
        "cpu_fps_median": round(1000.0 / med_ms, 2),
        "cpu_fps_wall": round(iters / wall, 2),
        "cpu_warmup": warmup,
        "cpu_iters": iters,
        "cpu_threads": torch.get_num_threads(),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark CPU FPS@640 for YOLO models")
    parser.add_argument("--weights", default="models/ball_yolo26n.pt", help="Weights path relative to repo root or absolute")
    parser.add_argument("--image", default=None, help="Optional image path (uses a synthetic 640x640 frame if omitted and no val images exist)")
    parser.add_argument("--warmup", type=int, default=CPU_WARMUP)
    parser.add_argument("--iters", type=int, default=CPU_ITERS)
    args = parser.parse_args()

    if IN_JSON.exists():
        doc = json.loads(IN_JSON.read_text(encoding="utf-8"))
        rows = doc.get("rows", [])
    else:
        w_path = Path(args.weights) if Path(args.weights).is_absolute() else (ROOT / args.weights)
        doc = {"rows": [{"key": w_path.stem, "weights": str(w_path)}]}
        rows = doc["rows"]

    if args.image:
        image = cv2.imread(args.image)
        assert image is not None, f"Could not read image: {args.image}"
        img_label = args.image
    else:
        val_dir = ROOT / "data" / "final" / "images" / "val"
        imgs = sorted(val_dir.glob("*.jpg")) if val_dir.exists() else []
        if imgs:
            image = cv2.imread(str(imgs[0]))
            assert image is not None
            img_label = str(imgs[0])
        else:
            import numpy as np
            image = np.zeros((640, 640, 3), dtype=np.uint8)
            img_label = "synthetic_640x640"

    print("CPU benchmark image", img_label, image.shape, "threads", torch.get_num_threads(),
          "cpu_count", os.cpu_count(), "processor", platform.processor(), flush=True)
    for row in rows:
        key = row["key"]
        weights = Path(row["weights"])
        if not weights.is_absolute():
            weights = ROOT / weights
        assert weights.exists(), weights
        print("CPU_START", key, flush=True)
        r = bench_cpu(weights, image, warmup=args.warmup, iters=args.iters)
        row.update(r)
        print("CPU_DONE", key, json.dumps(r), flush=True)

    doc["cpu_method"] = (
        "Ultralytics YOLO.predict batch=1, imgsz=640, conf=0.25, iou=0.7, PyTorch CPU (device='cpu'), "
        f"warmup={args.warmup}, iters={args.iters}; preprocess+inference+NMS; "
        f"CPU={platform.processor()}, os.cpu_count={os.cpu_count()}, torch.get_num_threads={torch.get_num_threads()}"
    )
    doc["cpu_benchmarked_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("CPU_FPS_DONE", len(rows), flush=True)


if __name__ == "__main__":
    main()
