import torch
import os
import sys

def test_ts(ts_path):
    print(f"Loading {ts_path}...")
    model = torch.jit.load(ts_path)
    
    # Generate some noise to process
    x = torch.randn(1, 1, 44100)
    
    print("Running forward pass...")
    with torch.no_grad():
        y = model(x)
    
    mean_abs = y.abs().mean().item()
    max_abs = y.abs().max().item()
    
    print(f"Output Mean Abs: {mean_abs}")
    print(f"Output Max Abs: {max_abs}")
    
    if mean_abs < 1e-8:
        print("\nFAILURE: Model produces silence!")
    elif mean_abs < 1e-4:
        print("\nWARNING: Model produces very low volume. Might be untrained.")
    else:
        print("\nSUCCESS: Model produces sound!")

if __name__ == "__main__":
    ts_path = "exports/tiny_v3_final.ts"
    test_ts(ts_path)
