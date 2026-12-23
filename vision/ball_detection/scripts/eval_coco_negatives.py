"""Compare old vs new small YOLO26n on val, val negatives, and 40 held-out COCO negatives.

Frozen test is never loaded. Reports Ultralytics val metrics on the original 130-image
ball val and on the 160-image combined val, far-ball recall on the original ball val,
and false-positive counts on 30 val negatives and 40 held-out negatives.
"""
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "data" / "final"
CNEG = ROOT / "data" / "coco_negatives"
COMBINED = ROOT / "data" / "final_coco_negatives"
EVAL_DIR = ROOT / "reports" / "coco_neg_eval"
RUN_ROOT = EVAL_DIR / "runs"

MODELS = [
    ("small_yolo26n_old", "runs/small_yolo26n_distilled/weights/best.pt",
     "Old small YOLO26n distilled (no COCO negatives)"),
    ("small_yolo26n_with_coco_neg", "models/ball_yolo26n.pt",
     "New small YOLO26n distilled retrained with 130 train COCO negatives"),
]

METRIC_KEYS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "mAP50": "metrics/mAP50(B)",
    "mAP50_95": "metrics/mAP50-95(B)",
}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def extract_metrics(rd):
    rd = {k.strip(): v for k, v in rd.items()}
    return {k: (None if rd.get(src) is None else round(float(rd[src]), 6)) for k, src in METRIC_KEYS.items()}


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_image(gt_boxes, preds, iou_thr=0.5):
    matched_gt = [False] * len(gt_boxes)
    tp, fp, ious = 0, 0, []
    for pr in sorted(preds, key=lambda x: -x["conf"]):
        best_i, best_iou = -1, iou_thr
        for gi, g in enumerate(gt_boxes):
            if matched_gt[gi]:
                continue
            v = box_iou(g, pr["xyxy"])
            if v >= best_iou:
                best_i, best_iou = gi, v
        if best_i >= 0:
            matched_gt[best_i] = True
            tp += 1
            ious.append(best_iou)
        else:
            fp += 1
    return {"tp": tp, "fp": fp, "fn": len(gt_boxes) - tp, "ious": ious}


def load_ball_val():
    rows = [r for r in csv.DictReader(open(ROOT / "labels_report.csv", encoding="utf-8")) if r["split"] == "val"]
    assert len(rows) == 130, len(rows)
    out = []
    for r in rows:
        stem = Path(r["filename"]).stem
        img_p = FINAL / "images" / "val" / f"{stem}.jpg"
        lab_p = FINAL / "labels" / "val" / f"{stem}.txt"
        assert img_p.exists() and lab_p.exists(), (img_p, lab_p)
        im = cv2.imread(str(img_p))
        h, w = im.shape[:2]
        boxes = []
        for raw in lab_p.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            _, cx, cy, bw, bh = raw.split()
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        out.append({
            "filename": Path(r["filename"]).name,
            "stem": stem,
            "img_path": str(img_p),
            "boxes": boxes,
            "distance": r["distance"],
            "case": r["case"],
            "color": r["color"],
            "surface": r["surface"],
        })
    assert sum(len(r["boxes"]) for r in out) == 206
    return out


def build_ballval_yaml(ball_rows):
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    lst = EVAL_DIR / "val_ball_images.txt"
    lst.write_text("\n".join(r["img_path"] for r in ball_rows) + "\n", encoding="utf-8")
    yml = EVAL_DIR / "val_ball.yaml"
    yml.write_text(
        f"path: {ROOT.as_posix()}\n"
        "train: reports/coco_neg_eval/val_ball_images.txt\n"
        "val: reports/coco_neg_eval/val_ball_images.txt\n"
        "names:\n  0: ball\n",
        encoding="utf-8",
    )
    return yml


def predictions_for(model, paths, conf=0.25):
    res_iter = model.predict(
        source=paths, imgsz=640, conf=conf, iou=0.7, device=0, verbose=False, stream=True, batch=8,
    )
    out = {}
    for p, res in zip(paths, res_iter):
        boxes = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.detach().cpu().numpy().tolist()
            confs = res.boxes.conf.detach().cpu().numpy().tolist()
            clss = res.boxes.cls.detach().cpu().numpy().astype(int).tolist()
            for b, c, cl in zip(xyxy, confs, clss):
                if cl == 0:
                    boxes.append({"xyxy": [float(x) for x in b], "conf": float(c)})
        out[str(p)] = boxes
    return out


def summarize_negatives(model, rows, conf):
    paths = [r["img_path"] for r in rows]
    preds = predictions_for(model, paths, conf=conf)
    per_img = []
    for r in rows:
        p = preds[r["img_path"]]
        per_img.append({
            "file_name": r["file_name"], "coco_id": r["coco_id"], "group": r["group"],
            "split": r["split"], "n_pred": len(p),
            "max_conf": round(max([x["conf"] for x in p], default=0.0), 4),
            "preds": [{"conf": round(x["conf"], 4), "xyxy": [round(v, 1) for v in x["xyxy"]]} for x in p],
        })
    total = sum(x["n_pred"] for x in per_img)
    imgs_fp = sum(1 for x in per_img if x["n_pred"] > 0)
    by_group = defaultdict(lambda: {"n_images": 0, "n_images_with_fp": 0, "fp_boxes": 0})
    for x in per_img:
        g = by_group[x["group"]]
        g["n_images"] += 1
        g["n_images_with_fp"] += int(x["n_pred"] > 0)
        g["fp_boxes"] += x["n_pred"]
    return {
        "conf": conf,
        "n_images": len(rows),
        "n_fp_boxes": total,
        "n_images_with_fp": imgs_fp,
        "fraction_images_with_fp": round(imgs_fp / len(rows), 4) if rows else 0.0,
        "fp_per_image": round(total / len(rows), 4) if rows else 0.0,
        "by_group": {k: dict(v) for k, v in sorted(by_group.items())},
        "per_image": per_img,
    }


def aggregate_match(ball_rows, preds_by_path):
    matches = []
    per_image = []
    for r in ball_rows:
        pr = preds_by_path[r["img_path"]]
        m = match_image(r["boxes"], pr)
        matches.append((r, m))
        per_image.append({
            "filename": r["filename"], "distance": r["distance"], "case": r["case"],
            "color": r["color"], "surface": r["surface"], "n_gt": len(r["boxes"]),
            "n_pred": len(pr), "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
            "mean_iou_tp": round(float(np.mean(m["ious"])), 4) if m["ious"] else None,
        })

    def agg(sub):
        gt_n = tp = fp = fn = 0
        ious = []
        for r, m in sub:
            gt_n += len(r["boxes"])
            tp += m["tp"]
            fp += m["fp"]
            fn += m["fn"]
            ious.extend(m["ious"])
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        return {
            "n_images": len(sub), "n_gt": gt_n, "n_pred": tp + fp, "tp": tp, "fp": fp, "fn": fn,
            "recall_conf025_iou50": round(rec, 4),
            "precision_conf025_iou50": round(prec, 4),
            "mean_iou_tp": round(float(np.mean(ious)), 4) if ious else None,
        }

    out = {"overall": agg(matches), "by_distance": {}}
    for dist in ["far", "mid", "near"]:
        out["by_distance"][dist] = agg([x for x in matches if x[0]["distance"] == dist])
    return out, per_image


def main():
    start = datetime.now(timezone.utc)
    assert torch.cuda.is_available(), "CUDA not available"
    ball_rows = load_ball_val()
    val_ball_yaml = build_ballval_yaml(ball_rows)
    neg_manifest = list(csv.DictReader(open(ROOT / "reports" / "coco_negatives_manifest.csv", encoding="utf-8")))
    val_neg = []
    hold_neg = []
    for r in neg_manifest:
        sp = r["split"]
        if sp not in {"val", "holdout"}:
            continue
        img_p = CNEG / "images" / sp / r["file_name"]
        assert img_p.exists(), img_p
        lab_p = CNEG / "labels" / sp / (Path(r["file_name"]).stem + ".txt")
        assert lab_p.exists() and lab_p.stat().st_size == 0, lab_p
        row = dict(r)
        row["img_path"] = str(img_p)
        (val_neg if sp == "val" else hold_neg).append(row)
    assert len(val_neg) == 30 and len(hold_neg) == 40, (len(val_neg), len(hold_neg))
    assert len(list((FINAL / "images" / "val").glob("*.jpg"))) == 130
    assert len(list((COMBINED / "images" / "val").glob("*.jpg"))) == 160
    assert len(list((COMBINED / "labels" / "val").glob("*.txt"))) == 160
    assert not (COMBINED / "images" / "test").exists()

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    print("COCO_NEG_EVAL_START", start.strftime("%Y-%m-%dT%H:%M:%SZ"),
          "ball_val", len(ball_rows), "val_neg", len(val_neg), "holdout", len(hold_neg), flush=True)

    results = []
    for key, rel_weights, label in MODELS:
        wp = ROOT / rel_weights
        assert wp.exists(), wp
        print("EVAL_MODEL", key, wp, flush=True)
        model = YOLO(str(wp))

        # A) Ultralytics val on original 130-image ball val.
        vb = model.val(data=str(val_ball_yaml), split="val", imgsz=640, conf=0.001, iou=0.7,
                       batch=8, workers=4, device=0, project=str(RUN_ROOT), name=f"{key}_ballval",
                       exist_ok=False, plots=False, verbose=False)
        ball_val_metrics = extract_metrics(vb.results_dict)

        # B) Ultralytics val on full 160-image combined val (130 ball + 30 empty negatives).
        vf = model.val(data=str(COMBINED / "data.yaml"), split="val", imgsz=640, conf=0.001, iou=0.7,
                       batch=8, workers=4, device=0, project=str(RUN_ROOT), name=f"{key}_combinedval",
                       exist_ok=False, plots=False, verbose=False)
        combined_val_metrics = extract_metrics(vf.results_dict)

        # C) Fixed conf=0.25 ball-val pass for far recall and matching.
        ball_paths = [r["img_path"] for r in ball_rows]
        ball_preds = predictions_for(model, ball_paths, conf=0.25)
        match_summary, match_per_image = aggregate_match(ball_rows, ball_preds)

        # D) Negative false positives at conf=0.25 (primary) and 0.10 (sensitivity).
        val_neg_025 = summarize_negatives(model, val_neg, 0.25)
        val_neg_010 = summarize_negatives(model, val_neg, 0.10)
        hold_025 = summarize_negatives(model, hold_neg, 0.25)
        hold_010 = summarize_negatives(model, hold_neg, 0.10)

        out = {
            "model_key": key,
            "model_label": label,
            "weights": str(wp),
            "weights_sha256": sha256_file(wp),
            "ball_val_130_metrics_conf0001": ball_val_metrics,
            "combined_val_160_metrics_conf0001": combined_val_metrics,
            "ball_val_130_conf025_matching_iou50": match_summary,
            "ball_val_per_image_conf025": match_per_image,
            "val_negatives_30": {
                "conf_0.25": {k: v for k, v in val_neg_025.items() if k != "per_image"},
                "conf_0.10": {k: v for k, v in val_neg_010.items() if k != "per_image"},
                "per_image_conf_0.25": val_neg_025["per_image"],
            },
            "holdout_negatives_40": {
                "conf_0.25": {k: v for k, v in hold_025.items() if k != "per_image"},
                "conf_0.10": {k: v for k, v in hold_010.items() if k != "per_image"},
                "per_image_conf_0.25": hold_025["per_image"],
                "per_image_conf_0.10": hold_010["per_image"],
            },
        }
        (ROOT / "reports" / f"coco_neg_eval_{key}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        results.append(out)
        print("MODEL_DONE", key,
              "ballval", ball_val_metrics,
              "combined", combined_val_metrics,
              "far", match_summary["by_distance"]["far"],
              "hold025", out["holdout_negatives_40"]["conf_0.25"]["n_fp_boxes"],
              "hold010", out["holdout_negatives_40"]["conf_0.10"]["n_fp_boxes"], flush=True)

    old, new = results[0], results[1]
    table_rows = []
    for r in results:
        k = r["model_key"]
        bm = r["ball_val_130_metrics_conf0001"]
        cm = r["combined_val_160_metrics_conf0001"]
        far = r["ball_val_130_conf025_matching_iou50"]["by_distance"]["far"]
        mid = r["ball_val_130_conf025_matching_iou50"]["by_distance"]["mid"]
        near = r["ball_val_130_conf025_matching_iou50"]["by_distance"]["near"]
        ov = r["ball_val_130_conf025_matching_iou50"]["overall"]
        h25 = r["holdout_negatives_40"]["conf_0.25"]
        h10 = r["holdout_negatives_40"]["conf_0.10"]
        vn25 = r["val_negatives_30"]["conf_0.25"]
        vn10 = r["val_negatives_30"]["conf_0.10"]
        table_rows.append({
            "model_key": k,
            "ball_val_P": bm["precision"], "ball_val_R": bm["recall"],
            "ball_val_mAP50": bm["mAP50"], "ball_val_mAP50_95": bm["mAP50_95"],
            "combined_val160_P": cm["precision"], "combined_val160_R": cm["recall"],
            "combined_val160_mAP50": cm["mAP50"], "combined_val160_mAP50_95": cm["mAP50_95"],
            "ball_val_conf025_fp": ov["fp"], "ball_val_conf025_fn": ov["fn"],
            "far_images": far["n_images"], "far_gt": far["n_gt"], "far_tp": far["tp"],
            "far_fp": far["fp"], "far_fn": far["fn"], "far_recall_iou50": far["recall_conf025_iou50"],
            "mid_recall_iou50": mid["recall_conf025_iou50"], "near_recall_iou50": near["recall_conf025_iou50"],
            "val_neg30_fp_boxes_conf025": vn25["n_fp_boxes"], "val_neg30_images_fp_conf025": vn25["n_images_with_fp"],
            "val_neg30_fp_boxes_conf010": vn10["n_fp_boxes"], "val_neg30_images_fp_conf010": vn10["n_images_with_fp"],
            "holdout40_fp_boxes_conf025": h25["n_fp_boxes"], "holdout40_images_fp_conf025": h25["n_images_with_fp"],
            "holdout40_fp_boxes_conf010": h10["n_fp_boxes"], "holdout40_images_fp_conf010": h10["n_images_with_fp"],
        })
    with open(ROOT / "reports" / "coco_neg_eval_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        w.writeheader()
        w.writerows(table_rows)

    summary = {
        "evaluated_at_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": "Ultralytics val: conf=0.001, iou=0.7, imgsz=640, batch=8. Fixed-threshold diagnostics: one predict pass conf>=0.25 (and conf>=0.10 sensitivity), iou=0.7, greedy matching IoU>=0.5. Original ball val = 130 images / 206 boxes; combined val = 160 images (130 ball + 30 empty-negatives). Held-out negatives = 40 images, never trained, never used for checkpoint selection.",
        "ball_val_source": "data/final/images/val (original val split, 130 images)",
        "combined_val_dataset": "data/final_coco_negatives/data.yaml (val 160 images)",
        "val_negatives_source": "data/coco_negatives/images/val (30 empty-label COCO negatives)",
        "holdout_negatives_source": "data/coco_negatives/images/holdout (40 empty-label COCO negatives, never trained)",
        "frozen_test_used": False,
        "old_model": {"key": old["model_key"], "weights": old["weights"], "sha256": old["weights_sha256"]},
        "new_model": {"key": new["model_key"], "weights": new["weights"], "sha256": new["weights_sha256"]},
        "comparison_table": table_rows,
    }
    (ROOT / "reports" / "coco_neg_eval_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("COCO_NEG_EVAL_DONE elapsed_sec", round(time.time() - start.timestamp(), 1), flush=True)
    print(json.dumps(table_rows, indent=1), flush=True)


if __name__ == "__main__":
    main()
