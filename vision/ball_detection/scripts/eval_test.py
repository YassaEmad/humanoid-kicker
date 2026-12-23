"""ONE-TIME final evaluation of selected models on the frozen 107-image manual test split.

Produces overall Ultralytics validation metrics, fixed-operating-point (conf>=0.25, IoU>=0.5) matching
diagnostics with group breakdowns, and per-group AP via subset validation (same frozen test images).
No hyperparameters or model selections are changed after running this script.
"""
import csv
import hashlib
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "data" / "final"
GROUPS_DIR = ROOT / "reports" / "test_eval_groups"
RUN_ROOT = ROOT / "reports" / "test_eval_runs"

MODELS = [
    ("ball_yolo26n", "models/ball_yolo26n.pt", "Small YOLO26n (distilled + COCO negatives)"),
]

GROUPS = [
    ("case", "case", ["1", "2"]),
    ("color", "ball_color", ["dark blue", "green", "light blue", "multi-colored", "pink", "purple", "red", "yellow"]),
    ("surface", "surface", ["desk", "indoor_floor", "other"]),
    ("distance", "distance", ["far", "mid", "near"]),
    ("bg_similar", "bg_similar_to_ball", ["no", "yes"]),
]

METRIC_KEYS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "mAP50": "metrics/mAP50(B)",
    "mAP50_95": "metrics/mAP50-95(B)",
}


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_frozen():
    rows = list(csv.DictReader(open(ROOT / "reports" / "frozen_test_files.csv", encoding="utf-8")))
    assert len(rows) == 107
    for r in rows:
        p = FINAL / "labels" / "test" / f"{Path(r['filename']).stem}.txt"
        assert p.exists(), p
        assert sha256_file(p) == r["label_sha256"], f"frozen test label changed: {r['filename']}"
    meta = json.loads((ROOT / "reports" / "frozen_test_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(ROOT / "reports" / "frozen_test_files.txt") == meta["test_list_txt_sha256"]
    return rows, meta


def extract_metrics(rd):
    rd = {k.strip(): v for k, v in rd.items()}
    return {k: (None if rd.get(src) is None else round(float(rd[src]), 6)) for k, src in METRIC_KEYS.items()}


def build_group_files(rows):
    GROUPS_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for bname, field, values in GROUPS:
        for val in values:
            sub = [r for r in rows if r[field] == val]
            if not sub:
                continue
            sl = f"{bname}_{slug(val)}"
            imgs = []
            for r in sub:
                stem = Path(r["filename"]).stem
                p = FINAL / "images" / "test" / f"{stem}.jpg"
                assert p.exists(), p
                imgs.append(p.as_posix())
            lst = GROUPS_DIR / f"{sl}.txt"
            lst.write_text("\n".join(imgs) + "\n", encoding="utf-8")
            yml = GROUPS_DIR / f"{sl}.yaml"
            yml.write_text(
                f"path: {ROOT.as_posix()}\n"
                f"train: reports/test_eval_groups/{sl}.txt\n"
                f"val: reports/test_eval_groups/{sl}.txt\n"
                f"test: reports/test_eval_groups/{sl}.txt\n"
                "names:\n  0: ball\n",
                encoding="utf-8",
            )
            out.append({"breakdown": bname, "field": field, "group": val, "slug": sl, "n_images": len(sub),
                        "n_gt": sum(int(r["n_boxes"]) for r in sub), "yaml": str(yml)})
    return out


def load_gt_boxes(rows):
    gt = {}
    for r in rows:
        stem = Path(r["filename"]).stem
        img_p = FINAL / "images" / "test" / f"{stem}.jpg"
        im = cv2.imread(str(img_p))
        assert im is not None, img_p
        h, w = im.shape[:2]
        boxes = []
        for raw in (FINAL / "labels" / "test" / f"{stem}.txt").read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            _, cx, cy, bw, bh = raw.split()
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        gt[r["filename"]] = {"img_path": str(img_p), "width": w, "height": h, "boxes": boxes, "meta": r}
    return gt


def box_iou(a, b):
    # a, b: [x1,y1,x2,y2]
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_image(gt_boxes, preds, iou_thr=0.5):
    # greedy: highest-confidence predictions first, match to unmatched GT with highest IoU >= thr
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
    fn = len(gt_boxes) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "ious": ious, "matched_gt": matched_gt}


def aggregate(matches, rows_by_file):
    gt_n = tp = fp = fn = 0
    all_ious = []
    for fname, m in matches.items():
        gt_n += m["gt_n"]
        tp += m["tp"]
        fp += m["fp"]
        fn += m["fn"]
        all_ious.extend(m["ious"])
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n_images": len(matches),
        "n_gt": gt_n,
        "n_pred": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall_conf025_iou50": round(rec, 4),
        "precision_conf025_iou50": round(prec, 4),
        "f1_conf025_iou50": round(f1, 4),
        "mean_iou_tp": round(float(np.mean(all_ious)), 4) if all_ious else None,
    }


def main():
    start = datetime.now(timezone.utc)
    rows, meta = load_frozen()
    assert torch.cuda.is_available()
    print("TEST_EVAL_START", start.strftime("%Y-%m-%dT%H:%M:%SZ"), "frozen images", len(rows), "cuda", torch.cuda.get_device_name(0), flush=True)
    group_files = build_group_files(rows)
    gt = load_gt_boxes(rows)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)

    all_models = []
    all_breakdown_rows = []
    for key, rel_weights, label in MODELS:
        wp = ROOT / rel_weights
        if not wp.exists():
            print("MISSING_MODEL", key, wp, flush=True)
            continue
        print("EVAL_MODEL", key, wp, flush=True)
        model = YOLO(str(wp))
        # 1) Official Ultralytics val on the frozen test split (once)
        full_val = model.val(
            data=str(FINAL / "data.yaml"), split="test", imgsz=640, conf=0.001, iou=0.7, batch=8, workers=4, device=0,
            project=str(RUN_ROOT), name=f"{key}_full", exist_ok=False, plots=True, verbose=False,
        )
        overall_metrics = extract_metrics(full_val.results_dict)
        overall_metrics["fitness"] = None
        try:
            overall_metrics["fitness"] = round(float(full_val.fitness), 6)
        except Exception:
            pass

        # 2) One prediction pass at operating threshold conf=0.25, iou=0.7 for per-image matching
        paths = [v["img_path"] for v in gt.values()]
        pred_results = model.predict(
            source=paths, imgsz=640, conf=0.25, iou=0.7, device=0, verbose=False, stream=True, batch=8,
        )
        preds_by_fn = {}
        for fn, res in zip(gt.keys(), pred_results):
            boxes = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.detach().cpu().numpy().tolist()
                confs = res.boxes.conf.detach().cpu().numpy().tolist()
                clss = res.boxes.cls.detach().cpu().numpy().astype(int).tolist()
                for b, c, cl in zip(xyxy, confs, clss):
                    if cl == 0:
                        boxes.append({"xyxy": [float(x) for x in b], "conf": float(c)})
            preds_by_fn[fn] = boxes

        matches = {}
        per_image = []
        for fn, info in gt.items():
            preds = preds_by_fn[fn]
            m = match_image(info["boxes"], preds, iou_thr=0.5)
            matches[fn] = {"gt_n": len(info["boxes"]), "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "ious": m["ious"]}
            per_image.append({
                "filename": fn, "scene_id": info["meta"]["scene_id"], "case": info["meta"]["case"],
                "ball_color": info["meta"]["ball_color"], "surface": info["meta"]["surface"],
                "distance": info["meta"]["distance"], "bg_similar_to_ball": info["meta"]["bg_similar_to_ball"],
                "n_gt": len(info["boxes"]), "n_pred": len(preds), "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                "mean_iou_tp": round(float(np.mean(m["ious"])), 4) if m["ious"] else None,
                "preds": preds,
            })

        # 3) Per-group AP via subset validation on the frozen test images (no new model selection)
        ap_by_slug = {}
        for g in group_files:
            res = model.val(
                data=g["yaml"], split="test", imgsz=640, conf=0.001, iou=0.7, batch=8, workers=0, device=0,
                project=str(RUN_ROOT), name=f"{key}_{g['slug']}", exist_ok=False, plots=False, verbose=False,
            )
            ap_by_slug[g["slug"]] = extract_metrics(res.results_dict)

        # 4) Combine fixed-conf matching + subset AP per group
        breakdown_rows = []
        overall_match = aggregate(matches, gt)
        overall_row = {
            "model_key": key, "model_label": label, "breakdown": "overall", "group": "all",
            "n_images": len(rows), "n_gt": overall_match["n_gt"], "n_pred": overall_match["n_pred"],
            "tp_conf025": overall_match["tp"], "fp_conf025": overall_match["fp"], "fn_conf025": overall_match["fn"],
            "recall_conf025_iou50": overall_match["recall_conf025_iou50"],
            "precision_conf025_iou50": overall_match["precision_conf025_iou50"],
            "f1_conf025_iou50": overall_match["f1_conf025_iou50"],
            "mean_iou_tp": overall_match["mean_iou_tp"],
            "val_P": overall_metrics["precision"], "val_R": overall_metrics["recall"],
            "val_mAP50": overall_metrics["mAP50"], "val_mAP50_95": overall_metrics["mAP50_95"],
            "note": "",
        }
        breakdown_rows.append(overall_row)
        for g in group_files:
            sub_files = [r["filename"] for r in rows if r[g["field"]] == g["group"]]
            sub_matches = {fn: matches[fn] for fn in sub_files}
            mm = aggregate(sub_matches, gt)
            ap = ap_by_slug.get(g["slug"], {})
            note = "few images/boxes; AP and recall unstable" if (g["n_images"] < 8 or g["n_gt"] < 8) else ""
            breakdown_rows.append({
                "model_key": key, "model_label": label, "breakdown": g["breakdown"], "group": g["group"],
                "n_images": g["n_images"], "n_gt": mm["n_gt"], "n_pred": mm["n_pred"],
                "tp_conf025": mm["tp"], "fp_conf025": mm["fp"], "fn_conf025": mm["fn"],
                "recall_conf025_iou50": mm["recall_conf025_iou50"],
                "precision_conf025_iou50": mm["precision_conf025_iou50"],
                "f1_conf025_iou50": mm["f1_conf025_iou50"],
                "mean_iou_tp": mm["mean_iou_tp"],
                "val_P": ap.get("precision"), "val_R": ap.get("recall"),
                "val_mAP50": ap.get("mAP50"), "val_mAP50_95": ap.get("mAP50_95"),
                "note": note,
            })

        model_out = {
            "model_key": key, "model_label": label, "weights": str(wp), "weights_sha256": sha256_file(wp),
            "overall_test_metrics": overall_metrics,
            "overall_conf025_iou50_matching": overall_match,
            "overall_test_speed_ms_per_image_from_val": {k: round(float(v), 3) for k, v in (getattr(full_val, "speed", None) or {}).items()},
            "breakdown": breakdown_rows,
            "per_image": per_image,
        }
        (ROOT / "reports" / f"test_eval_{key}.json").write_text(json.dumps(model_out, indent=1), encoding="utf-8")
        all_models.append(model_out)
        all_breakdown_rows.extend(breakdown_rows)
        print("MODEL_DONE", key, "overall", overall_metrics, "match", overall_match, flush=True)

    # Combined summary
    summary = {
        "evaluated_at_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "test_split": {
            "frozen_list": "reports/frozen_test_files.txt",
            "n_images": len(rows), "n_test_total": 162, "fraction": round(len(rows) / 162, 4),
            "n_boxes": sum(int(r["n_boxes"]) for r in rows),
            "frozen_meta": meta,
        },
        "protocol": "Selected checkpoint per model is best.pt (selected on val only during training). "
                    "Test was evaluated once here, after all training finished, with no subsequent tuning. "
                    "mAP/P/R from Ultralytics val (conf=0.001, IoU=0.7, imgsz 640, batch 8). "
                    "Matching diagnostics use one prediction pass at conf>=0.25, IoU>=0.5 greedy matching. "
                    "Per-group AP is computed via Ultralytics val on the frozen test subset for that group.",
        "models": [{k: v for k, v in m.items() if k != "per_image"} for m in all_models],
        "breakdown_rows": all_breakdown_rows,
    }
    (ROOT / "reports" / "test_eval_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if all_breakdown_rows:
        with open(ROOT / "reports" / "test_eval_breakdown.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_breakdown_rows[0].keys()))
            w.writeheader()
            w.writerows(all_breakdown_rows)
    print("TEST_EVAL_DONE models", len(all_models), "elapsed_sec", round(time.time() - start.timestamp(), 1), flush=True)


if __name__ == "__main__":
    main()
