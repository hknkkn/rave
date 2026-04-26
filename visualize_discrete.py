import torch
import torchaudio
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os
import sys

def visualize():
    model_path = "exports/tiny_v3_final.ts"
    audio_path = "drum_stems_tiny/drums_01.wav"
    
    print(f"Loading model: {model_path}")
    model = torch.jit.load(model_path)
    
    # 1. Inspect Codebook
    print("Extracting codebook...")
    state_dict = model.state_dict()
    codebook_tensor = state_dict['encoder.rvq.layers.0._codebook.embed']
    codebook = codebook_tensor.detach().cpu().numpy()
    print(f"Codebook Shape: {codebook.shape}") # Should be (1024, 128)
    
    # 2. PCA Visualization
    print("Computing PCA...")
    pca = PCA(n_components=2)
    codebook_2d = pca.fit_transform(codebook)
    
    plt.figure(figsize=(10, 8))
    plt.scatter(codebook_2d[:, 0], codebook_2d[:, 1], alpha=0.5, s=10, c=range(len(codebook)), cmap='viridis')
    plt.colorbar(label='Index ID')
    plt.title("RAVE Codebook PCA Projection (1024 entries, 128D -> 2D)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.savefig("reconstructions/codebook_pca.png")
    print("Saved PCA plot to reconstructions/codebook_pca.png")
    
    # 3. Heatmap of first 100 entries
    plt.figure(figsize=(12, 6))
    plt.imshow(codebook[:100, :].T, aspect='auto', cmap='magma')
    plt.title("Heatmap of first 100 Codebook Vectors (128 Dimensions)")
    plt.xlabel("Index ID")
    plt.ylabel("Latent Dimension")
    plt.savefig("reconstructions/codebook_heatmap.png")
    print("Saved Heatmap to reconstructions/codebook_heatmap.png")

    # 4. Latent Flow Verification
    print(f"Processing audio: {audio_path}")
    x, sr = torchaudio.load(audio_path)
    if sr != 44100:
        x = torchaudio.transforms.Resample(sr, 44100)(x)
    if x.shape[0] > 1:
        x = x.mean(0, keepdim=True)
    
    # Take 1 second of audio
    x = x[:, :44100]
    
    with torch.no_grad():
        indices = model.encode(x.unsqueeze(0))
    
    indices_np = indices.squeeze().cpu().numpy()
    print(f"Input samples: {x.shape[1]}")
    print(f"Generated latent indices shape: {indices_np.shape}")
    print(f"Calculated Ratio: {x.shape[1] / len(indices_np):.1f}x")
    
    # Plot indices over time
    plt.figure(figsize=(15, 4))
    plt.step(range(len(indices_np)), indices_np, where='post')
    plt.title("Discrete Latent Indices over 1 Second of Drum Audio")
    plt.xlabel("Latent Frame (1 frame = 512 samples)")
    plt.ylabel("Index ID (0-1023)")
    plt.grid(True, alpha=0.3)
    plt.savefig("reconstructions/latent_flow.png")
    print("Saved Latent Flow plot to reconstructions/latent_flow.png")

    print("\n--- Summary ---")
    print(f"The model produces 1 index every {x.shape[1] / len(indices_np):.0f} samples.")
    print(f"Each index is an integer between {indices_np.min()} and {indices_np.max()}.")
    print("Reconstruction artifacts are likely due to mapping 44,100 samples into only ~86 discrete integers per second!")

if __name__ == "__main__":
    os.makedirs("reconstructions", exist_ok=True)
    visualize()
