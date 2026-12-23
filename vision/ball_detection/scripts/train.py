"""Train one final-dataset detector on train, select on val only (frozen test is not touched here)."""
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils import YAML

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data.yaml"


def count_split_images(data_yaml, split="val"):
    cfg = YAML.load(str(Path(data_yaml)))
    root = Path(cfg.get("path", Path(data_yaml).parent))
    val = cfg[split]
    paths = val if isinstance(val, list) else [val]
    n = 0
    for item in paths:
        p = Path(item)
        if not p.is_absolute():
            p = root / p
        if p.is_dir():
            n += sum(1 for x in p.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"})
        elif p.suffix.lower() == ".txt":
            n += sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    return n


def extract_metrics(rd):
    keys = {
        "precision": "metrics/precision(B)",
        "recall": "metrics/recall(B)",
        "mAP50": "metrics/mAP50(B)",
        "mAP50_95": "metrics/mAP50-95(B)",
    }
    out = {}
    for k, src in keys.items():
        v = rd.get(src)
        out[k] = None if v is None else round(float(v), 6)
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--distill", default=None)
    ap.add_argument("--freeze", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr0", type=float, default=0.0005)
    ap.add_argument("--optimizer", default="AdamW")
    ap.add_argument("--description", default="")
    args = ap.parse_args()

    run_name = args.run_name
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    assert data_path.exists(), data_path
    weights = ROOT / args.weights if not Path(args.weights).is_absolute() else Path(args.weights)
    run_dir = ROOT / "runs" / args.run_name
    if run_dir.exists():
        raise SystemExit(f"refusing to overwrite existing run dir {run_dir}")
    assert weights.exists(), weights
    assert torch.cuda.is_available(), "CUDA not available"
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0), flush=True)
    print("RUN", args.run_name, "WEIGHTS", weights, "DATA", data_path, "DISTILL", args.distill, "FREEZE", args.freeze, flush=True)

    train_args = dict(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=640,
        optimizer=args.optimizer,
        lr0=args.lr0,
        freeze=args.freeze,
        patience=args.patience,
        batch=args.batch,
        workers=args.workers,
        device=0,
        seed=0,
        pretrained=True,
        plots=True,
        verbose=True,
    )
    if args.distill:
        distill = ROOT / args.distill if not Path(args.distill).is_absolute() else Path(args.distill)
        assert distill.exists(), distill
        train_args["distill_model"] = str(distill)

    model = YOLO(str(weights))
    t0 = time.time()
    model.train(project=str(ROOT / "runs"), name=args.run_name, exist_ok=False, **train_args)
    train_sec = time.time() - t0
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    print(f"TRAIN_DONE train_sec={train_sec:.1f} best_exists={best_pt.exists()} last_exists={last_pt.exists()}", flush=True)

    res_csv = run_dir / "results.csv"
    rows = []
    if res_csv.exists():
        with res_csv.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    fkeys = {k.strip(): v for k, v in (rows[-1] if rows else {}).items()}

    def row_metric(name):
        try:
            return round(float(fkeys.get(name)), 6)
        except (TypeError, ValueError):
            return None

    final_epoch_metrics = {
        "precision": row_metric("metrics/precision(B)"),
        "recall": row_metric("metrics/recall(B)"),
        "mAP50": row_metric("metrics/mAP50(B)"),
        "mAP50_95": row_metric("metrics/mAP50-95(B)"),
    }

    best_val = YOLO(str(best_pt)).val(
        data=str(data_path), split="val", imgsz=640, batch=8, workers=4, device=0,
        project=str(ROOT / "runs"), name=args.run_name + "_val_best", exist_ok=False, verbose=True,
    )
    best_metrics = extract_metrics(best_val.results_dict)
    last_val = YOLO(str(last_pt)).val(
        data=str(data_path), split="val", imgsz=640, batch=8, workers=4, device=0,
        project=str(ROOT / "runs"), name=args.run_name + "_val_last", exist_ok=False, verbose=False,
    )
    last_metrics = extract_metrics(last_val.results_dict)

    best_row = None
    if rows:
        try:
            best_row = max(rows, key=lambda r: float(r.get("metrics/mAP50-95(B)", "nan")))
        except ValueError:
            best_row = None

    report = {
        "run_name": args.run_name,
        "description": args.description,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_init": str(weights),
        "model_init_sha256": sha256_file(weights),
        "distill_model": str(ROOT / args.distill) if args.distill else None,
        "distill_model_sha256": sha256_file(ROOT / args.distill) if args.distill else None,
        "data": str(data_path),
        "run_dir": str(run_dir),
        "train_args": train_args,
        "training_time_sec": round(train_sec, 1),
        "training_time_min": round(train_sec / 60.0, 2),
        "epochs_completed": len(rows),
        "final_epoch": int(float(fkeys["epoch"])) if fkeys.get("epoch") not in (None, "") else None,
        "best_epoch_by_map50_95": int(float(best_row["epoch"])) if best_row and best_row.get("epoch") not in (None, "") else None,
        "best_epoch_time_sec": round(float(best_row["time"]), 1) if best_row and best_row.get("time") not in (None, "") else None,
        "final_epoch_val_metrics": final_epoch_metrics,
        "best_pt_path": str(best_pt),
        "best_pt_sha256": sha256_file(best_pt),
        "best_pt_val_metrics": best_metrics,
        "last_pt_path": str(last_pt),
        "last_pt_sha256": sha256_file(last_pt),
        "last_pt_val_metrics": last_metrics,
        "val_images": count_split_images(data_path, "val"),
        "val_instances": int(getattr(best_val, "nt_per_class", [0])[0]) if hasattr(best_val, "nt_per_class") else None,
        "selection_rule": "best.pt = Ultralytics best fitness on val during training; last.pt = final epoch. Frozen test NOT evaluated here.",
    }
    report["best_pt_val_metrics"].update({} )
    out = ROOT / "reports" / f"{args.run_name}_report.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("FINAL_TRAIN_REPORT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
