"""
RF-DETR Baseline Evaluation on VisDrone2019-DET-test-dev
=========================================================

Evaluates the pretrained RF-DETR Medium model (COCO weights) against
VisDrone GT annotations using class-agnostic COCO mAP.

"Class-agnostic" means all GT boxes and all predicted boxes are treated as a
single "object" category.  This is the right metric for the Oracle Mask
experiment, where the research question is:

  "Can the backbone skip background patches and still *find* all objects?"

(i.e., localization ability, not classification accuracy).

Usage
-----
    cd /data/jye00001/rf-detr
    python scripts/baseline_eval.py

Output
------
  results/baseline/
    predictions_coco.json   -- raw COCO-format predictions
    baseline_results.txt    -- summary of COCO mAP metrics
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

# ── Paths ────────────────────────────────────────────────────────────────────
RFDETR_ROOT   = Path(__file__).parent.parent
DATASET_ROOT  = Path("/data/jye00001/datasets/VisDrone2019-DET-test-dev")
IMAGES_DIR    = DATASET_ROOT / "images"
ANNO_FILE     = DATASET_ROOT / "annotations" / "instances_test-dev.json"
WEIGHTS_PATH  = RFDETR_ROOT / "scripts" / "rf-detr-medium.pth"
OUTPUT_DIR    = RFDETR_ROOT / "results" / "baseline"

# ── Eval settings ────────────────────────────────────────────────────────────
INFERENCE_THRESHOLD = 0.01   # keep almost everything for proper mAP curve
MAX_DETS            = 500    # VisDrone images are dense; default COCO=100 is too low
BATCH_SIZE          = 4      # reduce to 2 or 1 if OOM
RESOLUTION          = 640    # keep same as oracle_test.py for a fair comparison

# ── Ensure rf-detr package is importable ─────────────────────────────────────
sys.path.insert(0, str(RFDETR_ROOT / "src"))


def build_class_agnostic_gt(coco_gt: COCO) -> COCO:
    """Return a new COCO object where every annotation and every category is
    collapsed to category_id = 1 ("object").

    This lets us measure pure detection / localisation quality without caring
    whether the COCO-pretrained model predicts "car" vs "person" etc.
    """
    dataset = {
        "info":        coco_gt.dataset.get("info", {}),
        "licenses":    coco_gt.dataset.get("licenses", []),
        "images":      coco_gt.dataset["images"],
        "categories":  [{"id": 1, "name": "object", "supercategory": "object"}],
        "annotations": [
            {**ann, "category_id": 1}
            for ann in coco_gt.dataset["annotations"]
        ],
    }
    coco_agnostic = COCO()
    coco_agnostic.dataset = dataset
    coco_agnostic.createIndex()
    return coco_agnostic


def run_inference(model, image_paths: list[Path], image_ids: list[int]) -> list[dict]:
    """Run batched inference and return a flat list of COCO-format predictions.

    Every predicted box is mapped to category_id=1 ("object") so predictions
    align with the class-agnostic GT built above.
    """
    results = []
    for i in tqdm(range(0, len(image_paths), BATCH_SIZE), desc="Inference"):
        batch_paths = image_paths[i : i + BATCH_SIZE]
        batch_ids   = image_ids[i : i + BATCH_SIZE]

        pil_images = [Image.open(p).convert("RGB") for p in batch_paths]
        orig_sizes = [(img.height, img.width) for img in pil_images]

        # model.predict() returns a list of sv.Detections objects
        detections_list = model.predict(pil_images, threshold=INFERENCE_THRESHOLD)

        if not isinstance(detections_list, list):
            detections_list = [detections_list]

        for det, img_id, (oh, ow) in zip(detections_list, batch_ids, orig_sizes):
            if det is None or len(det) == 0:
                continue

            # sv.Detections.xyxy are in the original image pixel coordinates
            boxes      = det.xyxy           # [N, 4]  x1 y1 x2 y2
            scores     = det.confidence     # [N]
            # class_id is ignored — we force category_id = 1

            for (x1, y1, x2, y2), score in zip(boxes, scores):
                x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
                w = x2 - x1
                h = y2 - y1
                if w <= 0 or h <= 0:
                    continue
                results.append({
                    "image_id":    img_id,
                    "category_id": 1,
                    "bbox":        [round(x1, 2), round(y1, 2),
                                    round(w, 2),  round(h, 2)],
                    "score":       round(float(score), 4),
                })

    return results


def evaluate(coco_gt: COCO, predictions: list[dict], max_dets: int = MAX_DETS):
    """Run COCOeval and return the evaluator.

    pycocotools' summarize() hardcodes maxDets=100 when computing stats[0]
    (the primary AP@IoU=0.50:0.95 metric).  100 must therefore always be
    present in the list.  max_dets (500) is appended so that AP/AR metrics
    for stats[1-11] use the higher limit appropriate for dense VisDrone scenes.
    """
    coco_dt = coco_gt.loadRes(predictions)
    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    # Keep 100 so pycocotools can compute stats[0]; add max_dets for the rest.
    max_dets_list = [1, 10, 100] if max_dets == 100 else [1, 10, 100, max_dets]
    evaluator.params.maxDets = max_dets_list
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return evaluator


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("RF-DETR Medium — VisDrone Baseline Evaluation")
    print("=" * 60)
    print(f"  Dataset     : {DATASET_ROOT}")
    print(f"  Annotations : {ANNO_FILE}")
    print(f"  Weights     : {WEIGHTS_PATH}")
    print(f"  Resolution  : {RESOLUTION}")
    print(f"  Max dets    : {MAX_DETS}")
    print(f"  Output dir  : {OUTPUT_DIR}")
    print()

    # ── 1. Load model ─────────────────────────────────────────────────────
    print("[1/4] Loading model...")
    from rfdetr import RFDETRMedium
    model = RFDETRMedium(
        pretrain_weights=str(WEIGHTS_PATH),
        resolution=RESOLUTION,
    )
    model.model.model.eval()
    print("      Model loaded.")

    # ── 2. Load COCO GT ───────────────────────────────────────────────────
    print("[2/4] Loading COCO annotations...")
    coco_gt_orig = COCO(str(ANNO_FILE))
    coco_gt      = build_class_agnostic_gt(coco_gt_orig)
    img_ids      = sorted(coco_gt.imgs.keys())
    image_paths  = [IMAGES_DIR / coco_gt.imgs[i]["file_name"] for i in img_ids]
    print(f"      {len(img_ids)} images, {len(coco_gt.anns)} annotations")

    # ── 3. Run inference ──────────────────────────────────────────────────
    print("[3/4] Running inference...")
    predictions = run_inference(model, image_paths, img_ids)
    print(f"      {len(predictions)} predictions collected")

    pred_path = OUTPUT_DIR / "predictions_coco.json"
    with open(pred_path, "w") as f:
        json.dump(predictions, f)
    print(f"      Saved to {pred_path}")

    if not predictions:
        print("ERROR: No predictions produced. Check threshold or model.")
        return

    # ── 4. Evaluate ───────────────────────────────────────────────────────
    print("[4/4] Running COCO evaluation (class-agnostic)...")
    evaluator = evaluate(coco_gt, predictions)

    # Stat indices (from COCOeval.summarize, with maxDets=[1,10,100,500]):
    # 0  AP @ IoU=0.50:0.95 | all    | maxDets=100  ← hardcoded by pycocotools
    # 1  AP @ IoU=0.50      | all    | maxDets=500  (last in list)
    # 2  AP @ IoU=0.75      | all    | maxDets=500
    # 3  AP @ IoU=0.50:0.95 | small  | maxDets=500
    # 4  AP @ IoU=0.50:0.95 | medium | maxDets=500
    # 5  AP @ IoU=0.50:0.95 | large  | maxDets=500
    # 6  AR @ maxDets=1   (first in list)
    # 7  AR @ maxDets=10  (second in list)
    # 8  AR @ maxDets=500 (last in list)
    # 9  AR @ IoU=0.50:0.95 | small  | maxDets=500
    # 10 AR @ IoU=0.50:0.95 | medium | maxDets=500
    # 11 AR @ IoU=0.50:0.95 | large  | maxDets=500
    stats = evaluator.stats

    summary = f"""
RF-DETR Medium — VisDrone Baseline Results (class-agnostic)
============================================================
Dataset       : VisDrone2019-DET-test-dev
Images        : {len(img_ids)}
GT annotations: {len(coco_gt.anns)}
Predictions   : {len(predictions)}
Resolution    : {RESOLUTION}x{RESOLUTION}
Weights       : {WEIGHTS_PATH.name}
Max dets      : {MAX_DETS}

COCO Metrics:
  mAP  @IoU=0.50:0.95 (all sizes)  : {stats[0]:.4f}
  mAP  @IoU=0.50      (all sizes)  : {stats[1]:.4f}
  mAP  @IoU=0.75      (all sizes)  : {stats[2]:.4f}
  mAP  @IoU=0.50:0.95 (small  <32²): {stats[3]:.4f}
  mAP  @IoU=0.50:0.95 (medium)     : {stats[4]:.4f}
  mAP  @IoU=0.50:0.95 (large  >96²): {stats[5]:.4f}
  mAR  @maxDets=1                  : {stats[6]:.4f}
  mAR  @maxDets=10                 : {stats[7]:.4f}
  mAR  @maxDets={MAX_DETS}              : {stats[8]:.4f}
  mAR  @IoU=0.50:0.95 (small)      : {stats[9]:.4f}
  mAR  @IoU=0.50:0.95 (medium)     : {stats[10]:.4f}
  mAR  @IoU=0.50:0.95 (large)      : {stats[11]:.4f}
"""
    print(summary)

    results_path = OUTPUT_DIR / "baseline_results.txt"
    with open(results_path, "w") as f:
        f.write(summary)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
