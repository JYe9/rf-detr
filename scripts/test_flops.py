import torch
from ptflops import get_model_complexity_info
from rfdetr import RFDETRMedium

def find_pytorch_module(obj, depth=0, max_depth=3):
    """
    Recursively find a torch.nn.Module inside a wrapped object.
    """
    if isinstance(obj, torch.nn.Module):
        return obj
    if depth >= max_depth:
        return None
        
    for attr_name in dir(obj):
        # Skip Python dunder methods to avoid errors
        if attr_name.startswith('__'):
            continue
        try:
            attr_value = getattr(obj, attr_name)
            if isinstance(attr_value, torch.nn.Module):
                print(f"[Success] Found PyTorch module inside attribute: '.{attr_name}'")
                return attr_value
            # If still a custom object, recurse deeper
            elif hasattr(attr_value, '__dict__'):
                found = find_pytorch_module(attr_value, depth+1, max_depth)
                if found:
                    print(f"[Success] Found PyTorch module nested inside: '.{attr_name}'")
                    return found
        except Exception:
            pass
    return None

def measure_baseline_complexity():
    print("1. Initializing RFDETRMedium wrapper...")
    # Initialize the model
    model_wrapper = RFDETRMedium(resolution=640)
    
    print("2. Extracting raw PyTorch model...")
    pytorch_model = find_pytorch_module(model_wrapper)
    
    if pytorch_model is None:
        print("[Error] Could not find the internal torch.nn.Module!")
        print("Available attributes in wrapper are:")
        print([a for a in dir(model_wrapper) if not a.startswith('__')])
        return

    # 3. Set model to evaluation mode
    pytorch_model.eval()

    # 4. Define input shape (Channels, Height, Width)
    input_shape = (3, 640, 640)
    print(f"3. Calculating FLOPs for dummy tensor of shape {input_shape}...")
    
    try:
        # Compute theoretical complexity with a dummy tensor
        macs, params = get_model_complexity_info(
            pytorch_model, 
            input_shape, 
            as_strings=True,            
            print_per_layer_stat=True,  
            verbose=False  # Suppress verbose low-level output for a cleaner terminal
        )
        
        print("\n" + "="*55)
        print(" Baseline Measurement Results (RF-DETR Medium)")
        print("="*55)
        print(f"{'Computational complexity (MACs):':<35} {macs}")
        print(f"{'Number of parameters:':<35} {params}")
        print("="*55)
        print("Note: 1 MAC (Multiply-Accumulate) ≈ 2 FLOPs.")
        
    except Exception as e:
        print(f"\n[Error] ptflops failed during tracing: {e}")

if __name__ == "__main__":
    measure_baseline_complexity()