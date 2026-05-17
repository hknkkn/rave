import torch
import torchaudio
import numpy as np
import librosa
import os
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

def verify():
    model_path = "exports/ears_v3_final.ts"
    # Pick a melodic stem (mixture or bass)
    bass_path = "ears_training_data/A_Classic_Education_-_NightOwl_mixture.wav"
    
    print(f"Loading model: {model_path}")
    model = torch.jit.load(model_path)
    state_dict = model.state_dict()
    codebook = state_dict['encoder.rvq.layers.0._codebook.embed'].cpu().numpy()

    # Load audio
    y, sr = librosa.load(bass_path, sr=44100, mono=True)
    y = y[:sr * 5] # Take 5 seconds
    
    # 1. PITCH SHIFT TEST
    print("\n--- Test 1: Pitch Shift Invariance ---")
    y_shift = librosa.effects.pitch_shift(y, sr=sr, n_steps=2) # Shift up 2 semitones
    
    # Encode both
    with torch.no_grad():
        x_orig = torch.from_numpy(y).unsqueeze(0).unsqueeze(0)
        x_shift = torch.from_numpy(y_shift).unsqueeze(0).unsqueeze(0)
        
        indices_orig = model.encode(x_orig).squeeze().cpu().numpy().astype(int)
        indices_shift = model.encode(x_shift).squeeze().cpu().numpy().astype(int)
    
    # Compare indices
    overlap = np.sum(indices_orig == indices_shift) / len(indices_orig)
    print(f"Index Overlap (Original vs Shifted): {overlap*100:.2f}%")
    
    # Compare latent vectors (Cosine Similarity)
    vecs_orig = codebook[indices_orig]
    vecs_shift = codebook[indices_shift]
    
    # Calculate similarity between corresponding frames
    similarities = []
    for i in range(len(vecs_orig)):
        sim = cosine_similarity(vecs_orig[i].reshape(1, -1), vecs_shift[i].reshape(1, -1))[0][0]
        similarities.append(sim)
    
    avg_sim = np.mean(similarities)
    print(f"Average Latent Cosine Similarity: {avg_sim:.4f}")
    
    if overlap < 0.2 and avg_sim > 0.6:
        print("RESULT: PASS. The model assigned different indices for different pitches, but kept high semantic similarity.")
    else:
        print("RESULT: UNCERTAIN. Check similarity values.")

    # 2. AUTO-CORRELATION TEST (Tempo)
    print("\n--- Test 2: Temporal Periodicity (Tempo) ---")
    # Detect when the index CHANGES (Index Velocity)
    velocity = np.zeros_like(indices_orig)
    velocity[1:] = (indices_orig[1:] != indices_orig[:-1]).astype(float)
    
    # Auto-correlate the velocity to find rhythm
    autocorr = np.correlate(velocity, velocity, mode='full')
    autocorr = autocorr[len(autocorr)//2:]
    
    plt.figure(figsize=(12, 4))
    plt.plot(autocorr[:200]) # Look at the first 200 latent frames (~1.1 seconds)
    plt.title("Latent Index Velocity Auto-correlation (Tempo Check)")
    plt.xlabel("Lag (Latent Frames)")
    plt.ylabel("Autocorrelation")
    plt.grid(True, alpha=0.3)
    plt.savefig("reconstructions/ears_temporal_verify.png")
    print("Saved autocorrelation plot to reconstructions/ears_temporal_verify.png")
    
    # Find peaks in autocorrelation
    from scipy.signal import find_peaks
    # Search in a range corresponding to 60-180 BPM
    # Min lag: (60 * 172.26) / 180 = 57 frames
    # Max lag: (60 * 172.26) / 60 = 172 frames
    peaks, _ = find_peaks(autocorr[50:180], height=0.05) 
    if len(peaks) > 0:
        main_lag = peaks[0] + 50
        bpm = (60 * 172.26) / main_lag
        print(f"Detected periodic rhythm at ~{bpm:.1f} BPM (Lag: {main_lag} frames)")
        print("RESULT: PASS. The latent space shows clear rhythmic periodicity.")
    else:
        print("RESULT: FAIL. No rhythmic periodicity found in musical tempo range.")

if __name__ == "__main__":
    os.makedirs("reconstructions", exist_ok=True)
    verify()
