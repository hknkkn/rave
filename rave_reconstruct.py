import torch
import torchaudio
import os
import sys
import argparse

# Add current directory to path
sys.path.append(os.getcwd())
import rave

def reconstruct(model_path, input_path, output_path, device='cpu'):
    print(f"Loading model: {model_path}")
    if model_path.endswith('.ts'):
        model = torch.jit.load(model_path).to(device)
        is_scripted = True
    else:
        # Load from checkpoint
        model = rave.RAVE.load_from_checkpoint(model_path).to(device)
        model.eval()
        is_scripted = False

    print(f"Loading audio: {input_path}")
    x, sr = torchaudio.load(input_path)
    
    # Get model params (assume 44100Hz if scripted, or check model)
    target_sr = 44100 
    
    # Resample if needed
    if sr != target_sr:
        print(f"Resampling from {sr} to {target_sr}")
        x = torchaudio.transforms.Resample(sr, target_sr)(x)
    
    # Handle channels (RAVE tiny uses 1 channel)
    if x.shape[0] > 1:
        x = x.mean(0, keepdim=True)
    
    x = x.unsqueeze(0).to(device) # Add batch dim
    
    print("Processing...")
    with torch.no_grad():
        if is_scripted:
            # Scripted models registered with nn_tilde use encode/decode
            z = model.encode(x)
            y = model.decode(z)
        else:
            y = model(x)
    
    y = y.squeeze(0).cpu() # Remove batch dim
    
    print(f"Saving to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torchaudio.save(output_path, y, target_sr)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    
    device = 'cuda' if args.gpu and torch.cuda.is_available() else 'cpu'
    reconstruct(args.model, args.input, args.output, device)
