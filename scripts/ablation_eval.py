"""
RF-DETR Layer-wise Oracle Mask Ablation on VisDrone2019-DET-test-dev
=====================================================================

Sweeps target backbone layers and applies oracle patch masks during inference.
For each layer, computes class-agnostic COCO mAP and theoretical backbone MACs.

Usage
-----
    cd /data/jye00001/rf-detr
    python scripts/ablation_eval.py
"""

import json
import math
import sys
from pathlib import Path

import torch
import torchvision.transforms.functional as TVF
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

# ── Paths ────────────────────────────────────────────────────────────────────
RFDETR_ROOT = Path(__file__).parent.parent
DATASET_ROOT = Path("/data/jye00001/datasets/VisDrone2019-DET-test-dev")
IMAGES_DIR = DATASET_ROOT / "images"
ANNO_FILE = DATASET_ROOT / "annotations" / "instances_test-dev.json"
WEIGHTS_PATH = RFDETR_ROOT / "scripts" / "rf-detr-medium.pth"
OUTPUT_DIR = RFDETR_ROOT / "results" / "baseline"

# ── Eval settings ────────────────────────────────────────────────────────────
INFERENCE_THRESHOLD = 0.01
MAX_DETS = 500
BATCH_SIZE = 4
RESOLUTION = 640
PATCH_SIZE = 16
TEST_LAYERS = [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
TOTAL_BACKBONE_MACS = 36.92
TOTAL_BACKBONE_LAYERS = 12

# ── Ensure rf-detr package is importable ─────────────────────────────────────
sys.path.insert(0, str(RFDETR_ROOT / "src"))


def build_class_agnostic_gt(coco_gt: COCO) -> COCO:
    """Return a COCO object with all annotations collapsed to category_id=1."""
    dataset = {
        "info": coco_gt.dataset.get("info", {}),
        "licenses": coco_gt.dataset.get("licenses", []),
        "images": coco_gt.dataset["images"],
        "categories": [{"id": 1, "name": "object", "supercategory": "object"}],
        "annotations": [{**ann, "category_id": 1} for ann in coco_gt.dataset["annotations"]],
    }
    coco_agnostic = COCO()
    coco_agnostic.dataset = dataset
    coco_agnostic.createIndex()
    return coco_agnostic


def evaluate(coco_gt: COCO, predictions: list[dict], max_dets: int = MAX_DETS) -> COCOeval:
    """Run COCO evaluation with explicit maxDets=[1, 10, 100, 500]."""
    coco_dt = coco_gt.loadRes(predictions)
    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    evaluator.params.maxDets = [1, 10, 100, max_dets]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return evaluator


def generate_batch_oracle_masks(
    batch_ids: list[int],
    coco_gt: COCO,
    image_sizes: list[tuple[int, int]],
    patch_size: int = 16,
    resolution: int = 640,
) -> torch.Tensor:
    """Generate boolean oracle masks [B, H_p, W_p] from GT boxes for a batch.

    Args:
        batch_ids: COCO image ids in the current batch.
        coco_gt: COCO object containing GT annotations.
        image_sizes: Original (height, width) per image in batch.
        patch_size: Patch size used by the backbone.
        resolution: Inference resize resolution (square).
    """
    grid_h = resolution // patch_size
    grid_w = resolution // patch_size
    batch_masks = torch.zeros((len(batch_ids), grid_h, grid_w), dtype=torch.bool)

    for batch_idx, (img_id, (orig_h, orig_w)) in enumerate(zip(batch_ids, image_sizes)):
        if orig_h <= 0 or orig_w <= 0:
            continue
        ann_ids = coco_gt.getAnnIds(imgIds=[int(img_id)])
        anns = coco_gt.loadAnns(ann_ids)

        for ann in anns:
            x, y, w, h = ann.get("bbox", [0, 0, 0, 0])
            if w <= 0 or h <= 0:
                continue

            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(orig_w), x + w)
            y2 = min(float(orig_h), y + h)
            if x2 <= x1 or y2 <= y1:
                continue

            gx1 = int(math.floor((x1 / orig_w) * grid_w))
            gy1 = int(math.floor((y1 / orig_h) * grid_h))
            gx2 = int(math.ceil((x2 / orig_w) * grid_w) - 1)
            gy2 = int(math.ceil((y2 / orig_h) * grid_h) - 1)

            gx1 = max(0, min(grid_w - 1, gx1))
            gy1 = max(0, min(grid_h - 1, gy1))
            gx2 = max(0, min(grid_w - 1, gx2))
            gy2 = max(0, min(grid_h - 1, gy2))
            if gx2 < gx1 or gy2 < gy1:
                continue

            batch_masks[batch_idx, gy1 : gy2 + 1, gx1 : gx2 + 1] = True

    return batch_masks


def generate_uniform_masks(batch_size: int, resolution: int = 640, patch_size: int = 16) -> torch.Tensor:
    """Generate alternating keep/drop masks with exactly 50% token keep ratio."""
    grid_h = resolution // patch_size
    grid_w = resolution // patch_size
    flat_mask = torch.zeros(grid_h * grid_w, dtype=torch.bool)
    flat_mask[::2] = True
    uniform_mask = flat_mask.view(grid_h, grid_w)
    return uniform_mask.unsqueeze(0).expand(batch_size, -1, -1).clone()


def preprocess_batch(
    pil_images: list[Image.Image],
    device: torch.device,
    means: list[float],
    stds: list[float],
    resolution: int = RESOLUTION,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Resize+normalize a batch into [B, 3, resolution, resolution]."""
    batch_tensors = []
    orig_sizes = []
    for img in pil_images:
        rgb = img.convert("RGB")
        orig_sizes.append((rgb.height, rgb.width))
        tensor = TVF.to_tensor(rgb)  # [0, 1]
        tensor = TVF.resize(tensor, [resolution, resolution])
        tensor = TVF.normalize(tensor, means, stds)
        batch_tensors.append(tensor)
    return torch.stack(batch_tensors).to(device), orig_sizes


def postprocess_raw_outputs(
    outputs: dict[str, torch.Tensor],
    batch_ids: list[int],
    orig_sizes: list[tuple[int, int]],
    score_threshold: float = INFERENCE_THRESHOLD,
) -> list[dict]:
    """Convert raw DETR outputs to class-agnostic COCO-format predictions."""
    pred_logits = outputs["pred_logits"]  # [B, Q, C]
    pred_boxes = outputs["pred_boxes"]  # [B, Q, 4] normalized cxcywh

    probs = torch.softmax(pred_logits, dim=-1)
    probs = probs[..., :-1] if probs.shape[-1] > 1 else probs
    scores, _ = probs.max(dim=-1)  # [B, Q]

    predictions: list[dict] = []
    batch_size = pred_logits.shape[0]
    for b in range(batch_size):
        img_id = int(batch_ids[b])
        orig_h, orig_w = orig_sizes[b]
        keep = scores[b] > score_threshold
        selected_boxes = pred_boxes[b, keep]
        selected_scores = scores[b, keep]

        for box, score in zip(selected_boxes, selected_scores):
            cx, cy, w, h = box.tolist()
            x1 = (cx - 0.5 * w) * orig_w
            y1 = (cy - 0.5 * h) * orig_h
            x2 = (cx + 0.5 * w) * orig_w
            y2 = (cy + 0.5 * h) * orig_h

            x1 = max(0.0, min(float(orig_w), x1))
            y1 = max(0.0, min(float(orig_h), y1))
            x2 = max(0.0, min(float(orig_w), x2))
            y2 = max(0.0, min(float(orig_h), y2))
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 0 or bh <= 0:
                continue

            predictions.append(
                {
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "score": round(float(score.item()), 4),
                }
            )
    return predictions


def run_layer_sweep(
    raw_model: torch.nn.Module,
    coco_gt: COCO,
    image_paths: list[Path],
    img_ids: list[int],
    means: list[float],
    stds: list[float],
    device: torch.device,
) -> None:
    """Run layer-wise oracle ablation, print summary, and append to output log."""
    layer_macs = TOTAL_BACKBONE_MACS / TOTAL_BACKBONE_LAYERS
    log_path = OUTPUT_DIR / "uniform_drop_sweep_results.txt"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("RF-DETR Uniform Token Dropping (50%) Sweep Results\n")
        f.write("=" * 72 + "\n\n")

    for layer_idx in TEST_LAYERS:
        predictions: list[dict] = []
        active_sum = 0.0
        active_count = 0

        for i in tqdm(range(0, len(image_paths), BATCH_SIZE), desc=f"Layer {layer_idx}"):
            batch_paths = image_paths[i : i + BATCH_SIZE]
            batch_ids = img_ids[i : i + BATCH_SIZE]

            pil_images = [Image.open(p).convert("RGB") for p in batch_paths]
            img_tensors, orig_sizes = preprocess_batch(
                pil_images=pil_images,
                device=device,
                means=means,
                stds=stds,
                resolution=RESOLUTION,
            )
            # batch_masks = generate_batch_oracle_masks(
            #     batch_ids=batch_ids,
            #     coco_gt=coco_gt,
            #     image_sizes=orig_sizes,
            #     patch_size=PATCH_SIZE,
            #     resolution=RESOLUTION,
            # )
            batch_masks = generate_uniform_masks(
                batch_size=len(batch_ids),
                resolution=RESOLUTION,
                patch_size=PATCH_SIZE,
            ).to(device)
            active_sum += float(batch_masks.sum().item())
            active_count += int(batch_masks.numel())

            with torch.no_grad():
                outputs = raw_model(img_tensors, oracle_mask=batch_masks, drop_layer_idx=layer_idx)

            predictions.extend(
                postprocess_raw_outputs(
                    outputs=outputs,
                    batch_ids=batch_ids,
                    orig_sizes=orig_sizes,
                    score_threshold=INFERENCE_THRESHOLD,
                )
            )

            for img in pil_images:
                img.close()

        if not predictions:
            print(f"[Layer {layer_idx}] No predictions generated; skipping evaluation.")
            continue

        evaluator = evaluate(coco_gt, predictions, max_dets=MAX_DETS)
        stats = evaluator.stats

        active_ratio = (active_sum / active_count) if active_count > 0 else 0.0
        theory_macs = (layer_idx * layer_macs) + ((TOTAL_BACKBONE_LAYERS - layer_idx) * layer_macs * active_ratio)
        saving_pct = (1.0 - (theory_macs / TOTAL_BACKBONE_MACS)) * 100.0

        summary = (
            f"\n[Layer {layer_idx}]\n"
            f"  mAP@0.50:0.95 : {stats[0]:.4f}\n"
            f"  mAP@0.50      : {stats[1]:.4f}\n"
            f"  Active Ratio  : {active_ratio:.4f} ({active_ratio * 100.0:.2f}%)\n"
            f"  Theory MACs   : {theory_macs:.4f} GMac\n"
            f"  Saving        : {saving_pct:.2f}%\n"
            f"  Predictions   : {len(predictions)}\n"
        )
        print(summary)

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(summary + "\n")

        pred_path = OUTPUT_DIR / f"ablation_predictions_layer_{layer_idx}.json"
        with open(pred_path, "w", encoding="utf-8") as f:
            json.dump(predictions, f)

    print(f"\nAblation sweep log saved to: {log_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("RF-DETR Medium — Uniform Token Dropping (50%)")
    print("=" * 72)
    print(f"  Dataset     : {DATASET_ROOT}")
    print(f"  Annotations : {ANNO_FILE}")
    print(f"  Weights     : {WEIGHTS_PATH}")
    print(f"  Resolution  : {RESOLUTION}")
    print(f"  Patch size  : {PATCH_SIZE}")
    print(f"  Max dets    : {MAX_DETS}")
    print(f"  Test layers : {TEST_LAYERS}")
    print(f"  Output dir  : {OUTPUT_DIR}")
    print()

    print("[1/3] Loading model...")
    from rfdetr import RFDETRMedium

    model = RFDETRMedium(
        pretrain_weights=str(WEIGHTS_PATH),
        resolution=RESOLUTION,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_model = model.model.model.eval().to(device)
    print(f"      Raw model loaded on {device}.")

    print("[2/3] Loading COCO annotations...")
    coco_gt_orig = COCO(str(ANNO_FILE))
    coco_gt = build_class_agnostic_gt(coco_gt_orig)
    img_ids = sorted(coco_gt.imgs.keys())
    image_paths = [IMAGES_DIR / coco_gt.imgs[i]["file_name"] for i in img_ids]
    print(f"      {len(img_ids)} images, {len(coco_gt.anns)} annotations")

    print("[3/3] Running layer-wise ablation sweep...")
    run_layer_sweep(
        raw_model=raw_model,
        coco_gt=coco_gt,
        image_paths=image_paths,
        img_ids=img_ids,
        means=model.means,
        stds=model.stds,
        device=device,
    )


if __name__ == "__main__":
    main()
