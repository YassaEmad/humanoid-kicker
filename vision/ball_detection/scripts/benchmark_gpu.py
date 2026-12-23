"""Benchmark single-image inference FPS@640 on GPU."""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "reports" / "fps_benchmark.json"
OUT_CSV = ROOT / "reports" / "fps_benchmark.csv"


def bench_one(weights, key, label, image, warmup=25, iters=200):
    model = YOLO(str(weights))
    try:
        n_params = int(sum(p.numel() for p in model.model.parameters()))
    except Exception:
        n_params = None
    # Warmup
    for _ in range(warmup):
        model.predict(source=image, imgsz=640, conf=0.25, iou=0.7, device=0, verbose=False)
    torch.cuda.synchronize()
    times_ms = []
    t_all = time.perf_counter()
    for _ in range(iters):
        t0 = time.perf_counter()
        model.predict(source=image, imgsz=640, conf=0.25, iou=0.7, device=0, verbose=False)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    wall = time.perf_counter() - t_all
    mean_ms = statistics.mean(times_ms)
    med_ms = statistics.median(times_ms)
    p95_ms = sorted(times_ms)[int(0.95 * len(times_ms)) - 1]
    return {
        "key": key,
        "label": label,
        "weights": str(weights),
        "weights_bytes": weights.stat().st_size,
        "n_params": n_params,
        "imgsz": 640,
        "batch": 1,
        "conf": 0.25,
        "iou": 0.7,
        "warmup": warmup,
        "iters": iters,
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(med_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "fps_mean": round(1000.0 / mean_ms, 2),
        "fps_median": round(1000.0 / med_ms, 2),
        "fps_wall": round(iters / wall, 2),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark GPU FPS@640 for YOLO models")
    parser.add_argument("--weights", default="models/ball_yolo26n.pt", help="Weights path relative to repo root or absolute")
    parser.add_argument("--image", default=None, help="Optional image path (uses a synthetic 640x640 frame if omitted and no val images exist)")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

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

    assert torch.cuda.is_available(), "CUDA not available"
    print("benchmark image", img_label, image.shape, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0), flush=True)

    models = [
        (args.weights, Path(args.weights).stem, "Selected model"),
    ]
    rows = []
    for rel, key, label in models:
        p = Path(rel) if Path(rel).is_absolute() else (ROOT / rel)
        if not p.exists():
            print("MISSING", rel, flush=True)
            continue
        r = bench_one(p, key, label, image, warmup=args.warmup, iters=args.iters)
        rows.append(r)
        print(json.dumps(r), flush=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"method": "Ultralytics YOLO.predict batch=1, imgsz=640, conf=0.25, iou=0.7, PyTorch GPU; preprocess+inference+NMS, cuda synchronize per iteration", "rows": rows}, indent=1), encoding="utf-8")
    if rows:
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print("FPS_DONE", len(rows), flush=True)


if __name__ == "__main__":
    main()
