import torch
import torchaudio
import os
import glob
from tqdm import tqdm
import numpy as np
import librosa

def extract_with_shifts():
    ears_path = "exports/ears_tinyplus.ts"
    drum_path = "exports/tiny_drummer_v3_latest.ts"
    src_dir = "/data/download/musdb18-hq/"
    dst_dir = "/data/train/traven-ears-in-ears-out"
    
    os.makedirs(dst_dir, exist_ok=True)
    
    print("Loading models to GPU...")
    ears_model = torch.jit.load(ears_path).cuda()
    #drum_model = torch.jit.load(drum_path).cuda()
    drum_model = ears_model
    
    song_dirs = [d for d in glob.glob(os.path.join(src_dir, "*/*")) if os.path.isdir(d)]
    
    print(f"Extracting latents with pitch augmentation for {len(song_dirs)} songs...")
    
    for song_path in tqdm(song_dirs):
        song_name = os.path.basename(song_path).replace(" ", "_")
        mix_file = os.path.join(song_path, "mixture.wav")
        drum_file = os.path.join(song_path, "drums.wav")
        
        if not (os.path.exists(mix_file) and os.path.exists(drum_file)):
            continue
            
        try:
            # Load original audio
            mix_np, sr = librosa.load(mix_file, sr=44100, mono=True)
            drums_np, _ = librosa.load(drum_file, sr=44100, mono=True)
            
            # Create shifted versions of the mixture
            # Using 1 semitone up/down
            mix_p1 = librosa.effects.pitch_shift(mix_np, sr=sr, n_steps=1)
            mix_m1 = librosa.effects.pitch_shift(mix_np, sr=sr, n_steps=-1)
            
            # Convert to tensors
            mix_orig = torch.from_numpy(mix_np).unsqueeze(0).unsqueeze(0).cuda()
            mix_p1_t = torch.from_numpy(mix_p1).unsqueeze(0).unsqueeze(0).cuda()
            mix_m1_t = torch.from_numpy(mix_m1).unsqueeze(0).unsqueeze(0).cuda()
            drums_orig = torch.from_numpy(drums_np).unsqueeze(0).unsqueeze(0).cuda()
            
            # Encode in chunks
            chunk_size = 44100 * 20
            ears_orig_indices = []
            ears_p1_indices = []
            ears_m1_indices = []
            drum_indices = []
            
            with torch.no_grad():
                for i in range(0, mix_orig.shape[-1], chunk_size):
                    end = i + chunk_size
                    if mix_orig.shape[-1] - i < 1024: break
                    
                    # Original
                    e_orig = ears_model.encode(mix_orig[..., i:end])
                    d_orig = drum_model.encode(drums_orig[..., i:end])
                    
                    # Shifted
                    e_p1 = ears_model.encode(mix_p1_t[..., i:end])
                    e_m1 = ears_model.encode(mix_m1_t[..., i:end])
                    
                    ears_orig_indices.append(e_orig.squeeze().cpu().numpy())
                    ears_p1_indices.append(e_p1.squeeze().cpu().numpy())
                    ears_m1_indices.append(e_m1.squeeze().cpu().numpy())
                    drum_indices.append(d_orig.squeeze().cpu().numpy())
            
            if not ears_orig_indices: continue
            
            # Save all 3 versions
            np.savez(
                os.path.join(dst_dir, f"{song_name}_latent_pair.npz"),
                ears=np.concatenate(ears_orig_indices).astype(np.int16),
                ears_p1=np.concatenate(ears_p1_indices).astype(np.int16),
                ears_m1=np.concatenate(ears_m1_indices).astype(np.int16),
                drummer=np.concatenate(drum_indices).astype(np.int16)
            )
            
        except Exception as e:
            print(f"Error processing {song_name}: {e}")

if __name__ == "__main__":
    extract_with_shifts()
