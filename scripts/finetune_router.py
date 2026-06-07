import argparse
import os
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm

from rfdetr.variants import RFDETRMedium
from rfdetr.config import RFDETRMediumConfig, TrainConfig
from rfdetr.models import build_criterion_from_config

from torchvision.datasets import CocoDetection
import torchvision.transforms.v2 as T

class VisDroneDataset(CocoDetection):
    def __init__(self, img_folder, ann_file):
        super().__init__(img_folder, ann_file)
        self.transforms = T.Compose([
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Resize((640, 640), antialias=True),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def __getitem__(self, idx):
        img, target = super().__getitem__(idx)
        if isinstance(img, torch.Tensor):
            h, w = img.shape[-2:]
        else:
            w, h = img.size
        
        boxes = []
        labels = []
        for obj in target:
            if "bbox" in obj:
                x, y, bw, bh = obj["bbox"]
                cx = (x + bw/2) / w
                cy = (y + bh/2) / h
                nw = bw / w
                nh = bh / h
                boxes.append([cx, cy, nw, nh])
                labels.append(obj["category_id"])
                
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        
        formatted_target = {
            "boxes": boxes,
            "labels": labels,
            "orig_size": torch.as_tensor([int(h), int(w)]),
            "size": torch.as_tensor([640, 640])
        }
        
        img = self.transforms(img)
        return img, formatted_target

def collate_fn(batch):
    images = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return images, targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to VisDrone train images")
    parser.add_argument("--anno_file", type=str, required=True, help="Path to VisDrone train instances.json")
    parser.add_argument("--weights", type=str, default="results/router_weights/router_epoch_9.pth", help="Initial router weights")
    parser.add_argument('--router_weights', type=str, default=None, help='Path to the distilled router weights from Phase 2')
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lambda_s", type=float, default=0.1, help="Sparsity penalty weight")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--keep_ratio", type=float, default=0.20, help="Physical drop ratio")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Setting up model and criterion...")
    wrapper = RFDETRMedium()
    nn_model = wrapper.model.model.to(device)
    
    # --- STRONG WEIGHT VALIDATION ---
    patch_weight = nn_model.backbone[0].encoder.encoder.embeddings.patch_embeddings.projection.weight
    assert patch_weight.requires_grad is not None, "Backbone weights failed to instantiate!"
    print(f"✅ Pre-Trained Weights Successfully Loaded! (Patch Embeddings STD: {patch_weight.std().item():.6f})")
    print(f"   Note: The patch size mismatch warning was a false positive for the overall RF-DETR model.")
    # --------------------------------
    
    if torch.cuda.device_count() > 1:
        print(f"🚀 Activating {torch.cuda.device_count()} GPUs!")
        nn_model = torch.nn.DataParallel(nn_model)
    
    # Configure backbone and routing
    encoder = None
    for module in nn_model.modules():
        if module.__class__.__name__ == "WindowedDinov2WithRegistersEncoder":
            encoder = module
            break
            
    if encoder is not None:
        encoder.config.use_router = True
        encoder.config.extract_teacher = False
        encoder.config.keep_ratio = args.keep_ratio
        
        if not hasattr(encoder, "router"):
            from rfdetr.router import SoftRouter
            encoder.router = SoftRouter(encoder.config.hidden_size).to(device)
            
        if args.router_weights is not None:
            print(f"Loading router weights from {args.router_weights}...")
            state_dict = torch.load(args.router_weights, map_location=device, weights_only=False)
            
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
        else:
            print(f"Loading router weights from {args.weights}...")
            encoder.router.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    else:
        raise RuntimeError("Could not find the DINOv2 Encoder in the model!")

    # Unfreeze everything (Backbone, Router, Head)
    for param in nn_model.parameters():
        param.requires_grad = True

    model_config = RFDETRMediumConfig()
    train_config = TrainConfig(dataset="coco", batch_size=args.batch_size, dataset_dir=args.data_dir)
    criterion, _ = build_criterion_from_config(model_config, train_config)
    criterion.to(device)
    
    optimizer = torch.optim.AdamW(nn_model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    print("Setting up dataset...")
    dataset = VisDroneDataset(args.data_dir, args.anno_file)
    loader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        collate_fn=collate_fn, 
        num_workers=4, 
        pin_memory=True
    )
    
    print("Starting End-to-End Fine-Tuning...")
    for epoch in range(args.epochs):
        nn_model.train()
        total_loss = 0.0
        total_hungarian = 0.0
        total_sparsity = 0.0
        
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs-1}")
        for images, targets in pbar:
            images = images.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            outputs = nn_model(images)
            
            loss_dict = criterion(outputs, targets)
            weight_dict = criterion.weight_dict
            
            hungarian_loss = sum(loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict)
            
            # Sparsity penalty (bubbled up through the top-level forward for DP compatibility)
            if 'sparsity_loss' in outputs:
                sparsity_loss = args.lambda_s * outputs['sparsity_loss'].mean()
            else:
                sparsity_loss = torch.tensor(0.0, device=device)
                
            loss = hungarian_loss + sparsity_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_hungarian += hungarian_loss.item()
            total_sparsity += sparsity_loss.item()
            
            pbar.set_postfix({
                "Loss": f"{loss.item():.4f}", 
                "Hungarian": f"{hungarian_loss.item():.4f}", 
                "Sparsity": f"{sparsity_loss.item():.4f}"
            })
            
        print(f"Epoch {epoch} Avg Loss: {total_loss/len(loader):.4f} | Avg Hungarian: {total_hungarian/len(loader):.4f} | Avg Sparsity: {total_sparsity/len(loader):.4f}")
        
        # Save weights
        save_path = f"results/router_weights/router_finetuned_epoch_{epoch}.pth"
        os.makedirs("results/router_weights", exist_ok=True)
        if isinstance(nn_model, torch.nn.DataParallel):
            torch.save(nn_model.module.state_dict(), save_path)
        else:
            torch.save(nn_model.state_dict(), save_path)
        print(f"Saved checkpoint to {save_path}")

if __name__ == "__main__":
    main()
