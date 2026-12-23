# Colored-Ball Detector (YOLO26n)

Single-class (`ball`) object detector trained with Ultralytics YOLO26 for robotic colored-ball detection. The included model ([models/ball_yolo26n.pt](models/ball_yolo26n.pt), 2.53M parameters, 5.44 MB) is a YOLO26n student distilled from a YOLO26m teacher and retrained with COCO negative (empty-label) images to suppress background false positives.

## Repository Contents

- `models/ball_yolo26n.pt` — Final small YOLO26n model (distilled + trained with COCO negatives)
- `scripts/webcam.py` — Real-time webcam / video inference script
- `scripts/train.py` — Training script (`train` / `val` only; refuses to overwrite existing runs)
- `scripts/eval_test.py` — Frozen test-set evaluation script
- `scripts/eval_coco_negatives.py` — Old-vs-new evaluation on ball val, val negatives, and held-out negatives
- `scripts/benchmark_gpu.py` — GPU FPS@640 single-image benchmark
- `scripts/benchmark_cpu.py` — CPU FPS@640 single-image benchmark
- `tools/test_labeler/` — Local browser-based manual bounding-box labeler (no model predictions loaded)
- `data.yaml` — Dataset configuration template using relative paths
- `requirements.txt` — Python dependencies
- `LICENSE` — GNU AGPL-3.0 (matching Ultralytics YOLO)

## Installation

1. Create and activate a Python virtual environment (Python 3.10+ recommended):

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   For GPU training or CUDA inference, install the CUDA build of PyTorch matching your driver before or alongside `requirements.txt`.

## Usage

### Run on Webcam

```bash
python scripts/webcam.py --weights models/ball_yolo26n.pt --source 0 --conf 0.25
```

Press `q` or `Esc` to quit. Use `--source path/to/video.mp4` for a video file, or `--device cpu` to force CPU inference.

### Benchmark FPS@640

```bash
python scripts/benchmark_cpu.py --weights models/ball_yolo26n.pt
python scripts/benchmark_gpu.py --weights models/ball_yolo26n.pt
```

If `data/final/images/val` is not present and `--image` is omitted, both benchmark scripts fall back to a synthetic `640x640` frame to measure inference + NMS overhead.

### Train

Place your YOLO-format dataset under `data/` matching `data.yaml` (`images/train`, `images/val`, `labels/train`, `labels/val`), then run:

```bash
python scripts/train.py --run-name ball_yolo26n_run --weights yolo26n.pt --data data.yaml --epochs 60 --batch 8
```

### Evaluate

When the corresponding dataset and split manifests are present:

```bash
python scripts/eval_coco_negatives.py
python scripts/eval_test.py
```

### Manual Labeler Tool

```bash
python tools/test_labeler/label_server.py
```

Or on Windows, double-click `tools/test_labeler/start_test_labeler.bat`. Opens at `http://127.0.0.1:8765/`.

## Results

### Latest Old-vs-New Comparison (Distilled YOLO26n + COCO Negatives)

Evaluated with `scripts/eval_coco_negatives.py` (`imgsz=640`, `iou=0.7`, Ultralytics `val` at `conf=0.001`, fixed-threshold diagnostics at `conf>=0.25` and `conf>=0.10`, greedy matching at `IoU>=0.5`; frozen test set was not used):

| Metric | `small_yolo26n_old` (no COCO neg) | `small_yolo26n_with_coco_neg` (`models/ball_yolo26n.pt`) |
|---|---:|---:|
| Ball val P / R (130 imgs, 206 boxes) | 0.9993 / 1.0000 | **0.9996 / 1.0000** |
| Ball val mAP50 / mAP50-95 | 1.0000 / 0.9653 | 1.0000 / 0.9599 |
| Ball val FP / FN (`conf>=0.25`) | 7 / 0 | **6 / 0** |
| Ball val far / mid / near recall (`IoU>=0.5`) | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| Combined val P / R (160 imgs: 130 ball + 30 neg) | 0.9770 / 1.0000 | **0.9996 / 1.0000** |
| Combined val mAP50 / mAP50-95 | 0.9977 / 0.9628 | **1.0000** / 0.9600 |
| Val negatives FP boxes / images (`conf>=0.25`, 30 imgs) | 25 / 14 | **0 / 0** |
| Val negatives FP boxes / images (`conf>=0.10`, 30 imgs) | 40 / 18 | **0 / 0** |
| Held-out negatives FP boxes / images (`conf>=0.25`, 40 imgs) | 27 / 13 | **3 / 2** |
| Held-out negatives FP boxes / images (`conf>=0.10`, 40 imgs) | 38 / 18 | **3 / 2** |

Adding 130 COCO negative images during training reduced false positives on the 40 held-out negative images from 27 boxes (13/40 images) down to 3 boxes (2/40 images) at `conf>=0.25`, while maintaining 1.000 recall across far, mid, and near ball distances on validation.

### Speed Reference (YOLO26n, 2.53M params, 5.45 MB)

Measured on a laptop (RTX 4050 Laptop GPU 6 GB / PyTorch CPU with 8 threads, `batch=1`, `imgsz=640`, `conf=0.25`, `iou=0.7`, preprocess + inference + NMS):

- **GPU:** ~67.4 FPS mean (14.84 ms/image, overhead-bound at batch=1)
- **CPU:** 27.90 FPS mean (35.85 ms/image, 43.20 ms p95)

## Limitations

- **Same capture session:** Training, validation, and test images were captured in the same session (same cameras, lighting, and setup). Reported accuracy is in-distribution only and does not measure generalization to new environments.
- **Indoor only:** All ball training data is indoor (desk, indoor floor, sofa/fabric) across 8 ball colors. Outdoor lighting, unseen ball colors/materials (e.g., orange balls), and tiny/ambiguous balls (<~15 px) are not covered.
- **Not tested on the robot:** The model has not been tested on the target robot hardware, the robot's own camera, under real motion blur, or inside the robot's control loop. Benchmark and calibrate confidence thresholds on the actual robot before deployment.

## License

This project uses **Ultralytics YOLO**, which is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE) for details.
