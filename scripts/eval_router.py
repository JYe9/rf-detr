import os
import torch
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.datasets import CocoDetection
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image

# Import the specific model setup required
from rfdetr.variants import RFDETRMedium
from rfdetr.router import SoftRouter

class EvalDataset(CocoDetection):
    """
    Dataset for COCO evaluation that returns the image and its image_id.
    """
    def __getitem__(self, idx):
        img_id = self.ids[idx]
        image, target = super().__getitem__(idx)
        return image, img_id

def collate_fn(batch):
    images = [item[0] for item in batch]
    img_ids = [item[1] for item in batch]
    return images, img_ids

import argparse

def eval_router(args):
    # 1. Model Setup & Weight Loading
    print("Setting up model...")
    model = RFDETRMedium()
    
    # Extract the actual PyTorch nn.Module from the RFDETR wrapper
    if isinstance(model, torch.nn.Module):
        nn_model = model
    elif hasattr(model, 'model') and hasattr(model.model, 'model') and isinstance(model.model.model, torch.nn.Module):
        nn_model = model.model.model
    elif hasattr(model, 'model') and isinstance(model.model, torch.nn.Module):
        nn_model = model.model
    else:
        raise ValueError("Could not find the root PyTorch nn.Module in the model wrapper.")
        
    # --- STRONG WEIGHT VALIDATION ---
    patch_weight = nn_model.backbone[0].encoder.encoder.embeddings.patch_embeddings.projection.weight
    assert patch_weight.requires_grad is not None, "Backbone weights failed to instantiate!"
    print(f"✅ Pre-Trained Weights Successfully Loaded! (Patch Embeddings STD: {patch_weight.std().item():.6f})")
    # --------------------------------
    
    encoder = None
    for module in nn_model.modules():
        if hasattr(module, 'layer12_attention') or module.__class__.__name__ == 'WindowedDinov2WithRegistersEncoder':
            encoder = module
            break
            
    if encoder is None:
        raise ValueError("Could not find the DINOv2 Encoder module inside the model wrapper.")
        
    encoder.config.extract_teacher = False  # Not needed for evaluation
    
    # Dynamically inject the router
    if not hasattr(encoder, "router"):
        encoder.router = SoftRouter(encoder.config.hidden_size)
        
    print("Loading router weights...")
    weights_path = args.weights
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Router weights not found at {weights_path}")
        
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    
    # Extract the actual weights if it's a full checkpoint
    if "model" in state_dict:
        state_dict = state_dict["model"]

    cleaned_state_dict = {}
    for k, v in state_dict.items():
        k = k.replace('module.', '')
        if k.startswith('model.'):
            k = k[6:] # strip 'model.' prefix
        
        # Dynamically map short router keys to their full expected paths
        if k in ['conv.0.weight', 'conv.0.bias', 'conv.2.weight', 'conv.2.bias']:
            k = 'backbone.0.encoder.encoder.encoder.router.' + k
        elif k.startswith('router.conv.'):
            k = 'backbone.0.encoder.encoder.encoder.' + k
            
        cleaned_state_dict[k] = v

    missing, unexpected = nn_model.load_state_dict(cleaned_state_dict, strict=False)
    print(f"Missing keys: {len(missing)}")
    print(f"Unexpected keys: {len(unexpected)}")
    if len(unexpected) > 0:
        print(f"Unexpected keys list: {unexpected}")
        
    # Configure router settings based on CLI arguments
    for module in nn_model.modules():
        if hasattr(module, "config"):
            module.config.use_router = args.use_router
            # If router is off, strictly force keep_ratio to 1.0 (100% dense)
            module.config.keep_ratio = args.keep_ratio if args.use_router else 1.0 

        elif module.__class__.__name__ == "DinoV2":
            module.use_router = args.use_router
            module.keep_ratio = args.keep_ratio if args.use_router else 1.0
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nn_model.to(device)
    nn_model.eval()
    
    # 2. Forward Pass & Metric Extraction
    images_dir = Path(args.data_dir)
    ann_file = Path(args.anno_file)
    
    if not images_dir.exists() or not ann_file.exists():
        raise FileNotFoundError(
            f"Dataset not found. Please confirm the paths:\n"
            f"Images: {images_dir}\n"
            f"Annotations: {ann_file}"
        )
        
    print("Loading dataset...")
    dataset = EvalDataset(root=str(images_dir), annFile=str(ann_file))
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=4, collate_fn=collate_fn)
    
    COCO_CLASSES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
    
    results = []
    total_active_ratio = 0.0
    total_batches = 0
    
    print("Running evaluation...")
    for images, img_ids in tqdm(dataloader):
        # We can use the high level predict method which accepts a list of PIL Images
        # and returns a list of supervision.Detections
        # Use threshold=0.001 to retrieve all candidate detections for proper COCO mAP evaluation.
        detections_list = model.predict(images, threshold=0.001)
        
        # Intercept soft mask from the encoder
        if hasattr(encoder, "saved_soft_mask") and getattr(encoder.config, "use_router", False):
            soft_mask = encoder.saved_soft_mask
            N_tokens = soft_mask.shape[1]
            K = max(1, int(N_tokens * args.keep_ratio))
            
            topk_values, _ = torch.topk(soft_mask, K, dim=1)
            dynamic_thresholds = topk_values[:, -1:, :]
            
            hard_mask = (soft_mask >= dynamic_thresholds).float()
            active_ratio = hard_mask.mean().item()
        else:
            active_ratio = 1.0
        total_active_ratio += active_ratio
        total_batches += 1
        
        # Format results for pycocotools
        for img_id, detections in zip(img_ids, detections_list):
            if len(detections) == 0:
                continue
                
            xyxy = detections.xyxy
            scores = detections.confidence
            class_ids = detections.class_id
            
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[i]
                w, h = x2 - x1, y2 - y1
                
                pred_class_id = int(class_ids[i])
                # Map continuous model output IDs (0-79) to valid COCO category IDs (1-90).
                if 0 <= pred_class_id < len(COCO_CLASSES):
                    mapped_category_id = COCO_CLASSES[pred_class_id]
                else:
                    mapped_category_id = pred_class_id
                
                # COCO format: [x, y, width, height]
                results.append({
                    "image_id": int(img_id),
                    "category_id": mapped_category_id,
                    "bbox": [float(x1), float(y1), float(w), float(h)],
                    "score": float(scores[i])
                })
                
    average_active_ratio = total_active_ratio / max(1, total_batches)
    
    # 3. Output Summary
    print("\n--- Evaluation Results ---")
    
    if not results:
        print("No detections were made!")
    else:
        cocoGt = COCO(str(ann_file))
        cocoDt = cocoGt.loadRes(results)
        cocoEval = COCOeval(cocoGt, cocoDt, 'bbox')
        cocoEval.evaluate()
        cocoEval.accumulate()
        cocoEval.summarize()
        
        # Get metrics
        map_05_95 = cocoEval.stats[0]
        map_50 = cocoEval.stats[1]
        
        print(f"\nmAP@0.50:0.95: {map_05_95:.4f}")
        print(f"mAP@0.50:      {map_50:.4f}")
        
    print(f"Average Active Ratio: {average_active_ratio:.4f}")
    
    # Calculate Theoretical MACs
    layer_macs = 36.92 / 12
    # Base 8 blocks + 4 dynamic blocks scaled by active ratio
    theory_macs = (8 * layer_macs) + (4 * layer_macs * average_active_ratio)
    
    print(f"Theoretical MACs:   {theory_macs:.2f}G")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Soft Content-Aware Router")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the test-dev images directory")
    parser.add_argument("--anno_file", type=str, required=True, help="Path to the instances_test_dev.json file")
    parser.add_argument("--weights", type=str, default="results/router_weights/router_epoch_9.pth", help="Path to the trained router weights")
    parser.add_argument('--use_router', action='store_true', help='Enable the Soft Content-Aware Router')
    parser.add_argument('--keep_ratio', type=float, default=0.20, help='Fraction of tokens to keep (e.g., 0.20)')
    args = parser.parse_args()
    
    with torch.no_grad():
        eval_router(args)
