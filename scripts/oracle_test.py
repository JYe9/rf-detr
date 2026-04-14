import torch
import numpy as np
import supervision as sv
from PIL import Image
from rfdetr import RFDETRMedium
from pathlib import Path
import torch.nn as nn
import supervision as sv

# --- Helper: Robust Model Extractor ---
def find_pytorch_module(obj, depth=0, max_depth=5):
    if isinstance(obj, nn.Module):
        return obj
    if depth >= max_depth:
        return None
    for attr_name in dir(obj):
        if attr_name.startswith('__'): continue
        try:
            attr_value = getattr(obj, attr_name)
            if isinstance(attr_value, nn.Module):
                return attr_value
            elif hasattr(attr_value, '__dict__'):
                found = find_pytorch_module(attr_value, depth+1, max_depth)
                if found: return found
        except Exception: pass
    return None

# --- Helper: VisDrone TXT to Mask ---
def get_oracle_mask_from_txt(txt_path, img_w=640, img_h=640, patch_size=16):
    hp, wp = img_h // patch_size, img_w // patch_size
    mask = torch.zeros((hp, wp), dtype=torch.bool)
    
    if not Path(txt_path).exists():
        print(f"Warning: {txt_path} not found. Returning empty mask.")
        return mask.unsqueeze(0)
    
    with open(txt_path, 'r') as f:
        lines = f.readlines()
    for line in lines:
        data = line.strip().split()
        if not data: continue
        cls, xc, yc, w, h = map(float, data)
        x1, y1 = (xc - w/2) * img_w, (yc - h/2) * img_h
        x2, y2 = (xc + w/2) * img_w, (yc + h/2) * img_h
        px1, py1 = int(max(0, x1 / patch_size)), int(max(0, y1 / patch_size))
        px2, py2 = int(min(wp-1, x2 / patch_size)), int(min(hp-1, y2 / patch_size))
        mask[py1:py2+1, px1:px2+1] = True
    return mask.unsqueeze(0) # [1, 40, 40]

# --- Main Script ---
IMG_PATH = "./VisDrone.jpg"
TXT_PATH = "./VisDrone.txt" 
RESOLUTION = 640
PATCH_SIZE = 16

print("1. Loading RF-DETR Model...")
model_wrapper = RFDETRMedium(resolution=RESOLUTION)

raw_model = find_pytorch_module(model_wrapper)
if raw_model is None:
    print("Error: Could not find raw PyTorch module!")
    exit()

raw_model.eval().cuda()
print(f"Success: Found core model: {type(raw_model).__name__}")

image_pil = Image.open(IMG_PATH).convert("RGB")
img_resized = image_pil.resize((RESOLUTION, RESOLUTION))
img_tensor = torch.from_numpy(np.array(img_resized)).permute(2, 0, 1).float()
img_tensor = (img_tensor / 255.0).unsqueeze(0).cuda()

# mask = get_oracle_mask_from_txt(TXT_PATH, RESOLUTION, RESOLUTION, PATCH_SIZE).cuda()
mask = torch.zeros((1, 40, 40), dtype=torch.bool).cuda()

print("2. Running Oracle Inference...")
try:
    with torch.no_grad():
        results = raw_model(img_tensor, oracle_mask=mask)
    print("Inference completed successfully!")
except TypeError as e:
    print(f"\n[CRITICAL ERROR] {e}")
    print("Reason: The top-level Model forward() does not accept 'oracle_mask' yet.")
    print("Please follow the next step to modify LWDETR forward.")

mask_np = (mask[0].cpu().numpy() * 255).astype(np.uint8)
Image.fromarray(mask_np).save("debug_mask.jpg")
print("Saved debug_mask.jpg. Please check if white areas cover objects.")

num_total = mask.numel()
num_active = mask.sum().item()
active_ratio = (num_active / num_total) * 100

total_backbone_macs = 36.92 
theory_macs = total_backbone_macs * (num_active / num_total)

print(f"\n--- Theoretical Efficiency Analysis ---")
print(f"Total Tokens: {num_total}")
print(f"Active (Foreground) Tokens: {num_active}")
print(f"Token Activation Ratio: {active_ratio:.2f}%")
print(f"Baseline Backbone MACs: {total_backbone_macs:.2f} GMac")
print(f"Theoretical Oracle MACs: {theory_macs:.2f} GMac")
print(f"Potential Compute Saving: {100 - active_ratio:.2f}%")

def visualize_results(image_pil, results, output_name="oracle_prediction.jpg"):
    # 1. Extract predictions (DETR-style models usually return a dict)
    # pred_logits: [Batch, Num_Queries, Num_Classes]
    # pred_boxes:  [Batch, Num_Queries, 4] (normalized cx, cy, w, h)
    prob = results['pred_logits'].softmax(-1)[0, :, :-1]
    scores, labels = prob.max(-1)
    
    # Filter low-confidence predictions
    keep = scores > 0.3
    boxes = results['pred_boxes'][0, keep]
    labels = labels[keep]
    scores = scores[keep]

    # 2. Map coordinates: [0, 1] -> pixel [x1, y1, x2, y2]
    img_w, img_h = image_pil.size
    boxes_pixels = []
    for box in boxes:
        cx, cy, w, h = box.cpu().numpy()
        x1 = (cx - w/2) * img_w
        y1 = (cy - h/2) * img_h
        x2 = (cx + w/2) * img_w
        y2 = (cy + h/2) * img_h
        boxes_pixels.append([x1, y1, x2, y2])
    
    if len(boxes_pixels) == 0:
        print("No objects detected with current mask.")
        return

    # 3. Draw boxes with Supervision
    detections = sv.Detections(
        xyxy=np.array(boxes_pixels),
        class_id=labels.cpu().numpy(),
        confidence=scores.cpu().numpy()
    )
    
    annotated_image = sv.BoxAnnotator().annotate(
        scene=np.array(image_pil).copy(), 
        detections=detections
    )
    
    Image.fromarray(annotated_image).save(output_name)
    print(f"Visualization saved as {output_name}")

# Called at end of this script
visualize_results(image_pil, results)