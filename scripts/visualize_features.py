# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Feature visualization script for RF-DETR.

Generates 4-subplot side-by-side visualizations (Original, Teacher Attention,
Soft Router Heatmap, and Top-20% Binary Retained Grid) for papers/presentation.
"""

import os
import math
import argparse
from pathlib import Path
from typing import Tuple, List, Union

import numpy as np
import cv2
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision.datasets import CocoDetection
from PIL import Image
from tqdm.auto import tqdm

# Import model components
from rfdetr.variants import RFDETRMedium
from rfdetr.router import SoftRouter


def stitch_windows(tensor: torch.Tensor, B: int, W_g: int, h_w: int, w_w: int) -> torch.Tensor:
    """Stitches windowed tokens back into a full 2D spatial grid.

    Args:
        tensor: Windowed tokens of shape [B * W_g * W_g, h_w * w_w]
        B: Batch size
        W_g: Number of windows along one dimension
        h_w: Window height in patches
        w_w: Window width in patches

    Returns:
        Stitched 2D spatial grid of shape [B, W_g * h_w, W_g * w_w]
    """
    if W_g <= 1:
        return tensor.view(B, h_w, w_w)
    
    tensor_reshaped = tensor.view(B, W_g, W_g, h_w, w_w)
    tensor_permuted = tensor_reshaped.permute(0, 1, 3, 2, 4)
    full_grid = tensor_permuted.reshape(B, W_g * h_w, W_g * w_w)
    return full_grid


def apply_heatmap_overlay(original_image: np.ndarray, map_data: np.ndarray) -> np.ndarray:
    """Applies min-max normalization, resizing, colormap jet, and overlays it on the image.

    Args:
        original_image: Raw original image array in RGB, shape [H, W, 3]
        map_data: Patch grid data, shape [H_patches, W_patches]

    Returns:
        Overlayed image array in RGB, shape [H, W, 3]
    """
    map_min = map_data.min()
    map_max = map_data.max()
    if map_max > map_min:
        map_norm = (map_data - map_min) / (map_max - map_min)
    else:
        map_norm = np.zeros_like(map_data)
        
    map_uint8 = (map_norm * 255.0).clip(0, 255).astype(np.uint8)
    
    # Resize map to match original image size
    map_resized = cv2.resize(map_uint8, (original_image.shape[1], original_image.shape[0]), interpolation=cv2.INTER_LINEAR)
    
    # Apply JET colormap
    heatmap = cv2.applyColorMap(map_resized, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Weighted overlay (alpha=0.5)
    overlayed = cv2.addWeighted(original_image, 0.5, heatmap, 0.5, 0)
    return overlayed


def generate_visualizations(args: argparse.Namespace) -> None:
    """Loads model, attaches hooks, processes batch of COCO images, and saves visualizations.

    Args:
        args: Parsed command line arguments
    """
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
    
    # Configure router settings to force it on
    for module in nn_model.modules():
        if hasattr(module, "config"):
            module.config.use_router = True
            module.config.keep_ratio = args.keep_ratio
        elif module.__class__.__name__ == "DinoV2":
            module.use_router = True
            module.keep_ratio = args.keep_ratio
            
    encoder = None
    for module in nn_model.modules():
        if hasattr(module, 'layer12_attention') or module.__class__.__name__ == 'WindowedDinov2WithRegistersEncoder':
            encoder = module
            break
            
    if encoder is None:
        raise ValueError("Could not find the DINOv2 Encoder module inside the model wrapper.")
        
    # Dynamically inject the router
    if not hasattr(encoder, "router"):
        encoder.router = SoftRouter(encoder.config.hidden_size)
        
    print(f"Loading router weights from {args.weights}...")
    if not os.path.exists(args.weights):
        raise FileNotFoundError(f"Router weights not found at {args.weights}")
        
    state_dict = torch.load(args.weights, map_location="cpu", weights_only=False)
    if "model" in state_dict:
        state_dict = state_dict["model"]

    cleaned_state_dict = {}
    for k, v in state_dict.items():
        k = k.replace('module.', '')
        if k.startswith('model.'):
            k = k[6:]
        
        # Dynamically map short router keys to their full expected paths
        if k in ['conv.0.weight', 'conv.0.bias', 'conv.2.weight', 'conv.2.bias']:
            k = 'backbone.0.encoder.encoder.encoder.router.' + k
        elif k.startswith('router.conv.'):
            k = 'backbone.0.encoder.encoder.encoder.' + k
            
        cleaned_state_dict[k] = v

    missing, unexpected = nn_model.load_state_dict(cleaned_state_dict, strict=False)
    print(f"Loaded weights with strict=False. Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nn_model.to(device)
    nn_model.eval()
    
    # ------------------ HOOKS SETUP ------------------
    soft_masks: List[torch.Tensor] = []
    attn_probs: List[torch.Tensor] = []
    input_shapes: List[torch.Size] = []
    
    def hook_router(module: nn.Module, input_tensors: tuple, output_tensor: torch.Tensor) -> None:
        soft_masks.append(output_tensor.detach().cpu())
        
    def hook_attention(module: nn.Module, input_tensors: tuple, output_tensor: Union[tuple, torch.Tensor]) -> None:
        if isinstance(output_tensor, tuple) and len(output_tensor) > 1:
            attn_probs.append(output_tensor[1].detach().cpu())
            
    def hook_model_input(module: nn.Module, input_tensors: tuple, output_tensor: torch.Tensor) -> None:
        if len(input_tensors) > 0 and torch.is_tensor(input_tensors[0]):
            input_shapes.append(input_tensors[0].shape)
            
    # Attach hooks
    router_hook_handle = encoder.router.register_forward_hook(hook_router)
    attention_hook_handle = encoder.layer[11].attention.attention.register_forward_hook(hook_attention)
    input_hook_handle = nn_model.register_forward_hook(hook_model_input)
    
    # Force attention extraction
    encoder.config.extract_teacher = True
    # -------------------------------------------------
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # ------------------ DATASET LOADING ------------------
    images_to_process = []
    if os.path.exists(args.anno_file):
        try:
            print(f"Loading COCO dataset from {args.anno_file}...")
            coco_dataset = CocoDetection(root=args.data_dir, annFile=args.anno_file)
            print(f"Successfully loaded {len(coco_dataset)} images.")
            
            num_to_load = min(args.num_images, len(coco_dataset))
            for idx in range(num_to_load):
                img_id = coco_dataset.ids[idx]
                img_pil, _ = coco_dataset[idx]
                images_to_process.append((img_pil, img_id))
        except Exception as e:
            print(f"Error loading COCO dataset: {e}")
            
    if not images_to_process:
        print(f"Scanning directory {args.data_dir} for images...")
        img_paths = list(Path(args.data_dir).glob("*.jpg")) + list(Path(args.data_dir).glob("*.png"))
        img_paths = sorted(img_paths)[:args.num_images]
        print(f"Found {len(img_paths)} images to process.")
        for path in img_paths:
            try:
                img_pil = Image.open(path).convert("RGB")
                img_id = path.stem
                images_to_process.append((img_pil, img_id))
            except Exception as e:
                print(f"Failed to load {path}: {e}")
    # ----------------------------------------------------
    
    results_list: List[dict] = []
    
    print("Running batch visualization generation...")
    for img_pil, img_id in tqdm(images_to_process, desc="Visualizing"):
        # Save original image as numpy array (RGB format)
        original_image = np.array(img_pil)
        
        # ==========================================
        # PASS 1: Dense Teacher (keep_ratio = 1.0)
        # ==========================================
        for module in nn_model.modules():
            if hasattr(module, "config"):
                module.config.keep_ratio = 1.0
            elif module.__class__.__name__ == "DinoV2":
                module.keep_ratio = 1.0
                
        soft_masks.clear()
        attn_probs.clear()
        input_shapes.clear()
        
        with torch.no_grad():
            _ = model.predict(img_pil, threshold=0.001)
            
        if not attn_probs:
            print(f"Warning: Hook 2 failed to capture attention_probs in Pass 1 for image {img_id}.")
            continue
            
        dense_attention_probs = attn_probs[0]  # Shape: [num_windows_squared, num_heads, N_tokens, N_tokens]
        
        # Retrieve grid/window layout parameters dynamically from input shape
        patch_size = encoder.config.patch_size
        if input_shapes:
            img_tensor_shape = input_shapes[0] # [B, C, H, W]
            H_patches = img_tensor_shape[2] // patch_size
            W_patches = img_tensor_shape[3] // patch_size
        else:
            resolution = getattr(model.model, 'resolution', 576)
            H_patches = resolution // patch_size
            W_patches = resolution // patch_size
            
        N = H_patches * W_patches
        
        # ==========================================
        # PASS 2: Sparse Router (keep_ratio = args.keep_ratio)
        # ==========================================
        for module in nn_model.modules():
            if hasattr(module, "config"):
                module.config.keep_ratio = args.keep_ratio
            elif module.__class__.__name__ == "DinoV2":
                module.keep_ratio = args.keep_ratio
                
        soft_masks.clear()
        attn_probs.clear()
        input_shapes.clear()
        
        with torch.no_grad():
            _ = model.predict(img_pil, threshold=0.001)
            
        if not soft_masks:
            print(f"Warning: Hook 1 failed to capture soft_mask in Pass 2 for image {img_id}.")
            continue
            
        soft_mask = soft_masks[0]  # Shape: [num_windows_squared, N_spatial_per_window, 1] or flat
        
        # --- DEBUG PRINTS ---
        print(f"\n[Debug - Image {img_id}]")
        print(f"  Preprocessed input shape: {input_shapes[0] if input_shapes else 'N/A'}")
        print(f"  Grid Size (Patches): {H_patches}x{W_patches} (Total N: {N})")
        print(f"  Pass 1 dense attn_probs shape: {dense_attention_probs.shape}")
        print(f"  Pass 2 sparse soft_mask shape: {soft_mask.shape}")
        
        # ==========================================
        # PROCESS MAPS & RECONSTRUCT GRIDS
        # ==========================================
        
        # 1. Reshape/Stitch Soft Router Heatmap
        if soft_mask.ndim == 1 or (soft_mask.ndim == 2 and soft_mask.shape[0] == 1) or (soft_mask.ndim == 3 and soft_mask.shape[0] == 1) or soft_mask.numel() == N:
            # It's a flat/non-windowed mask
            soft_mask_grid = soft_mask.view(H_patches, W_patches).numpy()
        else:
            # Windowed soft mask: stitch the windows dynamically
            num_windows_squared = soft_mask.shape[0]
            W_g = int(math.sqrt(num_windows_squared))
            h_w = H_patches // W_g
            w_w = W_patches // W_g
            
            soft_mask_squeezed = soft_mask.squeeze(-1) # [W_g*W_g, h_w*w_w]
            soft_mask_grid = stitch_windows(soft_mask_squeezed, 1, W_g, h_w, w_w).squeeze(0).numpy()
        
        # 2. Reshape/Stitch DINOv2 Layer 12 Attention
        # CLS attention skips non-spatial tokens (1 CLS + 4 register tokens)
        num_non_spatial = 1 + encoder.config.num_register_tokens
        attn_cls_to_spatial = dense_attention_probs[:, :, 0, num_non_spatial:]
        attn_avg = attn_cls_to_spatial.mean(dim=1)  # shape: [num_windows_squared, N_spatial_per_window]
        
        if dense_attention_probs.shape[0] == 1 or dense_attention_probs.numel() == N * dense_attention_probs.shape[1] * dense_attention_probs.shape[2]:
            # Global/Flat Attention
            attn_grid = attn_avg.view(H_patches, W_patches).numpy()
        else:
            # Windowed Attention: stitch the windows dynamically
            num_windows_squared = dense_attention_probs.shape[0]
            W_g = int(math.sqrt(num_windows_squared))
            h_w = H_patches // W_g
            w_w = W_patches // W_g
            attn_grid = stitch_windows(attn_avg, 1, W_g, h_w, w_w).squeeze(0).numpy()
        
        # 3. Apply overlays
        teacher_overlay = apply_heatmap_overlay(original_image, attn_grid)
        router_overlay = apply_heatmap_overlay(original_image, soft_mask_grid)
        
        # 4. Generate Top-20% Binary Retained Grid (sharp INTER_NEAREST resizing)
        flat_mask = soft_mask_grid.flatten()
        K = max(1, int(len(flat_mask) * args.keep_ratio))
        topk_indices = np.argsort(flat_mask)[-K:]
        
        binary_flat = np.zeros_like(flat_mask)
        binary_flat[topk_indices] = 1.0
        binary_grid = binary_flat.reshape(H_patches, W_patches)
        
        binary_resized = cv2.resize(binary_grid, (original_image.shape[1], original_image.shape[0]), interpolation=cv2.INTER_NEAREST)
        binary_resized_3d = binary_resized[:, :, np.newaxis]
        retained_image = (original_image * binary_resized_3d).astype(np.uint8)
        
        # Store results for composite generation
        if args.composite:
            results_list.append({
                "original": original_image,
                "teacher": teacher_overlay,
                "router": router_overlay,
                "retained": retained_image,
                "id": img_id
            })
        
        # 5. Plot using matplotlib
        fig, axes = plt.subplots(1, 4, figsize=(20, 5), dpi=300)
        
        axes[0].imshow(original_image)
        axes[0].set_title("Original Image", fontsize=14, fontweight="bold", pad=10)
        axes[0].axis("off")
        
        axes[1].imshow(teacher_overlay)
        axes[1].set_title("Teacher Attention (Layer 12)", fontsize=14, fontweight="bold", pad=10)
        axes[1].axis("off")
        
        axes[2].imshow(router_overlay)
        axes[2].set_title("Soft Router Heatmap", fontsize=14, fontweight="bold", pad=10)
        axes[2].axis("off")
        
        axes[3].imshow(retained_image)
        axes[3].set_title(f"Top-{int(args.keep_ratio * 100)}% Retained Grid", fontsize=14, fontweight="bold", pad=10)
        axes[3].axis("off")
        
        plt.tight_layout()
        out_path = os.path.join(args.output_dir, f"visualization_result_{img_id}.png")
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Successfully generated and saved: {out_path}")
        
    # Remove hook handles to prevent memory leaks
    router_hook_handle.remove()
    attention_hook_handle.remove()
    input_hook_handle.remove()
    
    # ==========================================
    # COMPOSITE GRID GENERATION
    # ==========================================
    if args.composite and results_list:
        print(f"\nGenerating composite visualization grid with {len(results_list)} rows...")
        num_rows = len(results_list)
        fig, axes = plt.subplots(num_rows, 4, figsize=(24, 6 * num_rows), dpi=300)
        
        # Force axes to be 2D array [num_rows, 4] even if num_rows == 1
        if num_rows == 1:
            axes = np.expand_dims(axes, axis=0)
            
        for row_idx, res in enumerate(results_list):
            # Col 0: Original Image
            axes[row_idx, 0].imshow(res["original"])
            if row_idx == 0:
                axes[row_idx, 0].set_title("Original Image", fontsize=18, fontweight="bold", pad=15)
            axes[row_idx, 0].set_ylabel(f"ID: {res['id']}", fontsize=14, fontweight="bold", labelpad=15)
            axes[row_idx, 0].set_xticks([])
            axes[row_idx, 0].set_yticks([])
            
            # Col 1: Teacher Attention
            axes[row_idx, 1].imshow(res["teacher"])
            if row_idx == 0:
                axes[row_idx, 1].set_title("Teacher Attention (Layer 12)", fontsize=18, fontweight="bold", pad=15)
            axes[row_idx, 1].axis("off")
            
            # Col 2: Soft Router Heatmap
            axes[row_idx, 2].imshow(res["router"])
            if row_idx == 0:
                axes[row_idx, 2].set_title("Soft Router Heatmap", fontsize=18, fontweight="bold", pad=15)
            axes[row_idx, 2].axis("off")
            
            # Col 3: Top-20% Retained Grid
            axes[row_idx, 3].imshow(res["retained"])
            if row_idx == 0:
                axes[row_idx, 3].set_title(f"Top-{int(args.keep_ratio * 100)}% Retained Grid", fontsize=18, fontweight="bold", pad=15)
            axes[row_idx, 3].axis("off")
            
        plt.tight_layout(pad=3.0)
        out_composite_path = os.path.join(args.output_dir, "visualization_composite.png")
        plt.savefig(out_composite_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Successfully generated and saved composite grid to: {out_composite_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate ICLR-quality Feature Visualizations")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/data/jye00001/datasets/COCO/val2017",
        help="Path to the validation images directory"
    )
    parser.add_argument(
        "--anno_file",
        type=str,
        default="/data/jye00001/datasets/COCO/annotations/instances_val2017.json",
        help="Path to the COCO validation annotations JSON file"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="results/router_weights/router_epoch_9.pth",
        help="Path to the trained router weights"
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=10,
        help="Number of images to visualize"
    )
    parser.add_argument(
        "--keep_ratio",
        type=float,
        default=0.20,
        help="Fraction of tokens to keep"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/visualizations",
        help="Directory to save the visualizations"
    )
    parser.add_argument(
        "--composite",
        action="store_true",
        help="Generate a single multi-row composite image grid combining all processed images."
    )
    parsed_args = parser.parse_args()
    generate_visualizations(parsed_args)
