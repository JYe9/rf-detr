import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from pathlib import Path
import argparse

# Import the specific model setup required
from rfdetr.variants import RFDETRMedium
from torchvision.datasets import CocoDetection

class CocoDistillDataset(CocoDetection):
    """
    Dataset for COCO that returns (image, dummy_label) for distillation training.
    """
    def __init__(self, root, ann_file, transform=None):
        super().__init__(root, ann_file)
        self.transform = transform
        
    def __getitem__(self, idx):
        img, _ = super().__getitem__(idx)
        if self.transform:
            img = self.transform(img)
        return img, 0

class VisDroneImageOnlyDataset(Dataset):
    """
    A minimal dataset to load VisDrone images for self-supervised Distillation.
    No JSON annotation file required.
    """
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.image_files = list(self.data_dir.glob("*.jpg"))
        if len(self.image_files) == 0:
            raise FileNotFoundError(f"No JPG images found in {self.data_dir}")
            
    def __len__(self):
        return len(self.image_files)
        
    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, 0  # Return dummy label

def train_router(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Setting up model...")
    # 1. Model Setup & Freezing
    model = RFDETRMedium()
    
    # 2. Robust Module Access (For Flags & Attention)
    
    # Extract the actual PyTorch nn.Module from the RFDETR wrapper
    if isinstance(model, torch.nn.Module):
        nn_model = model
    elif hasattr(model, 'model') and hasattr(model.model, 'model') and isinstance(model.model.model, torch.nn.Module):
        nn_model = model.model.model
    elif hasattr(model, 'model') and isinstance(model.model, torch.nn.Module):
        nn_model = model.model
    else:
        raise ValueError("Could not find the root PyTorch nn.Module in the model wrapper.")
        
    encoder = None
    for module in nn_model.modules():
        # Find the modified encoder by checking for the specific attribute you added or expect
        if hasattr(module, 'layer12_attention') or module.__class__.__name__ == 'WindowedDinov2WithRegistersEncoder':
            encoder = module
            break
            
    if encoder is None:
        raise ValueError("Could not find the DINOv2 Encoder module inside the model wrapper.")
        
    # Force use_router = True but bypass physical Top-K dropping by setting keep_ratio = 1.0
    for module in nn_model.modules():
        if hasattr(module, "config"):
            module.config.use_router = True
            module.config.keep_ratio = 1.0
        elif module.__class__.__name__ == "DinoV2":
            module.use_router = True
            module.keep_ratio = 1.0
            
    encoder.config.extract_teacher = True
    
    # Instantiate the SoftRouter natively on the encoder if it doesn't exist
    if not hasattr(encoder, "router"):
        from rfdetr.router import SoftRouter
        encoder.router = SoftRouter(encoder.config.hidden_size)
    
    nn_model.to(device)
    
    # 1. Robust Unfreezing & Optimizer Setup
    router_params = []
    for name, param in nn_model.named_parameters():
        if "router" in name:
            param.requires_grad = True
            router_params.append(param)
        else:
            param.requires_grad = False
            
    optimizer = torch.optim.AdamW(
        router_params, 
        lr=1e-4, 
        weight_decay=1e-4
    )
    
    # DataLoader setup
    print("Setting up DataLoader...")
    
    transform = transforms.Compose([
        transforms.Resize((640, 640)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = CocoDistillDataset(root=args.data_dir, ann_file=args.anno_file, transform=transform)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True)
    
    os.makedirs("results/router_weights", exist_ok=True)
    
    nn_model.train() # The router requires training mode for any normalizations, backbone is frozen
    print("Starting Distillation Training...")
    
    for epoch in range(args.epochs):
        for step, (images, _) in enumerate(dataloader):
            images = images.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            # LWDETR will automatically parse this standard tensor representation
            _ = nn_model(images)
            
            # 2. Extract soft_mask and teacher_mask
            # These are stored directly on the encoder object by our hooks
            soft_mask = encoder.saved_soft_mask  # Shape: [B_win, N, 1]
            layer12_attention = encoder.layer12_attention # Shape: [B_win, Num_Heads, Seq_Len, Seq_Len]
            
            num_non_spatial = 1 + encoder.config.num_register_tokens
            
            # Extract attention weights of the CLS token (index 0) to all spatial patches
            # Shape: [B_win, Num_Heads, N]
            attn_cls_to_spatial = layer12_attention[:, :, 0, num_non_spatial:]
            
            # Average across heads -> [B_win, N]
            attn_avg = attn_cls_to_spatial.mean(dim=1)
            
            # Min-Max normalize per batch item (from 0.0 to 1.0)
            attn_min = attn_avg.min(dim=1, keepdim=True)[0]
            attn_max = attn_avg.max(dim=1, keepdim=True)[0]
            attn_norm = (attn_avg - attn_min) / (attn_max - attn_min + 1e-8)
            
            # Reshape to [B_win, N, 1] and detach
            teacher_mask = attn_norm.unsqueeze(-1).detach()
            
            # 3. Loss Functions
            L_where = F.binary_cross_entropy(soft_mask, teacher_mask)
            L_sparsity = soft_mask.mean()
            
            loss = L_where + args.lambda_s * L_sparsity
            
            loss.backward()
            optimizer.step()
            
            # 4. Logging
            if step % 50 == 0:
                print(f"Epoch [{epoch}/{args.epochs}] Step [{step}/{len(dataloader)}] "
                      f"Total Loss: {loss.item():.4f} "
                      f"L_where: {L_where.item():.4f} "
                      f"L_sparsity: {L_sparsity.item():.4f}")
                      
        # Save checkpoint
        ckpt_path = f"results/router_weights/router_epoch_{epoch}.pth"
        torch.save(encoder.router.state_dict(), ckpt_path)
        print(f"Saved checkpoint to {ckpt_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Soft Content-Aware Router")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the training images directory")
    parser.add_argument("--anno_file", type=str, required=True, help="Path to the COCO annotations JSON file")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--lambda_s", type=float, default=0.5, help="Sparsity penalty weight")
    args = parser.parse_args()
    
    train_router(args)
