import gin
import torch
import rave
import os
import numpy as np
import librosa
import glob
import random
import matplotlib.pyplot as plt

def verify_codebook(ckpt_path):
    print(f"Loading checkpoint: {ckpt_path}")
    
    # 1. Setup Gin
    rave_path = os.path.abspath('rave')
    gin.add_config_file_search_path(rave_path)
    gin.add_config_file_search_path(os.path.join(rave_path, 'configs'))
    
    base_config = 'rave/configs/transformer_ears.gin'
    if os.path.exists(base_config):
        gin.parse_config_file(base_config)
    
    run_config = rave.core.search_for_config(ckpt_path)
    if run_config:
        gin.parse_config_file(run_config)
    
    # 2. Instantiate Model
    print("Instantiating RAVE model...")
    model = rave.RAVE()
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    
    # 3. Aggregate REAL audio from random test tracks
    wav_files = glob.glob('/data/download/musdb18-hq/test/*/mixture.wav')
    if not wav_files:
        wav_files = glob.glob('ears_training_data/*.wav')

    if not wav_files:
        print("ERROR: No .wav files found!")
        return

    num_tracks = min(5, len(wav_files)) # Reduced to 5 for full song processing to save time/RAM
    selected_files = random.sample(wav_files, num_tracks)
    print(f"Aggregating statistics for {num_tracks} random tracks (FULL SONGS)...")
    
    global_indices = []
    total_duration = 0
    total_frames = 0
    
    for i in range(num_tracks):
        f = selected_files[i]
        song_name = os.path.basename(os.path.dirname(f))
        print(f" - Processing: {song_name}")
        
        # Load full song
        audio, sr = librosa.load(f, sr=44100, mono=True)
        duration = len(audio) / sr
        total_duration += duration
        
        x = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0).float()
        
        with torch.no_grad():
            z = model.encode(x)
            _, _, indices = model.encoder.rvq(z)
            global_indices.append(indices.cpu())
            total_frames += indices.shape[2]
            
    # 4. Calculate Specs
    num_quantizers = global_indices[0].shape[1]
    codebook_size = model.encoder.rvq.layers[0].codebook_size
    fps = total_frames / total_duration
    
    print("-" * 55)
    print(f"GLOBAL RESULTS FOR {ckpt_path}")
    print(f"Internal Latent Dim:   {model.latent_size}")
    print(f"Discrete Latent Size:  {num_quantizers} (Tokens per frame)")
    print(f"Empirical Frame Rate:  {fps:.2f} Hz")
    print(f"Codebook Size:         {codebook_size}")
    print("-" * 55)
    
    for i in range(num_quantizers):
        # Flatten all tracks for this quantizer
        q_indices = np.concatenate([idx[0, i].numpy() for idx in global_indices])
        unique_codes, counts = np.unique(q_indices, return_counts=True)
        utilization = (len(unique_codes) / codebook_size) * 100
        
        # --- STATISTICAL ANALYSIS ---
        # Normalize counts to get probabilities for entropy
        probs = counts / np.sum(counts)
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        # Max entropy for 1024 codes is log2(1024) = 10
        normalized_entropy = entropy / np.log2(codebook_size)
        
        # Calculate Variance of the counts (across ALL 1024 possible codes)
        full_counts = np.zeros(codebook_size)
        for code, count in zip(unique_codes, counts):
            full_counts[code] = count
        variance = np.var(full_counts)
        
        print(f"Quantizer {i+1} Utilization: {utilization:.2f}% ({len(unique_codes)}/{codebook_size} codes)")
        print(f"  - Shannon Entropy:   {entropy:.2f} bits (Ideal max: 10.0)")
        print(f"  - Distribution Evenness: {normalized_entropy:.4f} (1.0 is perfectly flat)")
        print(f"  - Token Count Variance:  {variance:.2f}")
        
        # Calculate Top 10
        sort_idx = np.argsort(-counts)
        print(f"  Top 10 tokens (Quantizer {i+1}):")
        for j in range(min(10, len(unique_codes))):
            idx = sort_idx[j]
            percentage = (counts[idx] / len(q_indices)) * 100
            print(f"    - Token #{unique_codes[idx]:<4}: {percentage:>5.2f}% usage")
            
        # --- PLOTTING DISTRIBUTION ---
        plt.figure(figsize=(12, 4))
        plt.bar(range(codebook_size), full_counts, width=1.0, color='royalblue', alpha=0.7)
        plt.title(f"Token Distribution - Q{i+1} (Evenness: {normalized_entropy:.2f})")
        plt.xlabel("Token Index")
        plt.ylabel("Frequency")
        plt.xlim(0, codebook_size)
        plt.grid(axis='y', linestyle='--', alpha=0.6)
        
        out_plot = f"codebook_distribution_Q{i+1}.png"
        plt.savefig(out_plot)
        plt.close()
        print(f"  Saved distribution plot to: {out_plot}")
        
    print("-" * 55)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        verify_codebook(sys.argv[1])
    else:
        print("Usage: python3 verify_final.py path/to/your/checkpoint.ckpt")
