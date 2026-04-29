import os
import glob
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm
import random

def mix_rms(a, b):
    """Mix two audio signals with equal RMS contribution."""
    rms_a = np.sqrt(np.mean(a**2))
    rms_b = np.sqrt(np.mean(b**2))
    if rms_a == 0 and rms_b == 0:
        return np.zeros_like(a)
    elif rms_a == 0:
        return b
    elif rms_b == 0:
        return a
    # Scale to equal RMS
    scale_a = 1.0 / rms_a
    scale_b = 1.0 / rms_b
    # Average the scaled signals
    return (scale_a * a + scale_b * b) / 2.0

def prepare_ears():
    src_dir = "/data/download/musdb18-hq/train/"
    dst_dir = "ears_training_data"
    os.makedirs(dst_dir, exist_ok=True)

    song_dirs = [d for d in glob.glob(os.path.join(src_dir, "*")) if os.path.isdir(d)]
    random.shuffle(song_dirs)
    # Use all available (up to 100)
    selected_songs = song_dirs[:100]

    print(f"Preparing data for {len(selected_songs)} songs...")

    for song_path in tqdm(selected_songs):
        song_name = os.path.basename(song_path).replace(" ", "_")
        
        # Load all stems
        stems = {}
        #for s in ['mixture', 'bass', 'drums', 'other']:
        for s in ['mixture']:
            p = os.path.join(song_path, f"{s}.wav")
            if os.path.exists(p):
                y, _ = librosa.load(p, sr=44100, mono=True)
                stems[s] = y

        # Combinations to create
        combos = [
            ('mixture', stems.get('mixture')),
            ('bass_only', stems.get('bass')),
            ('drums_only', stems.get('drums')),
            ('other_only', stems.get('other')),
        ]
        
        # Bass + Drums
        if 'bass' in stems and 'drums' in stems:
            min_l = min(len(stems['bass']), len(stems['drums']))
            combos.append(('bass_drums', mix_rms(stems['bass'][:min_l], stems['drums'][:min_l])))
            
        # Other + Drums
        if 'other' in stems and 'drums' in stems:
           min_l = min(len(stems['other']), len(stems['drums']))
           combos.append(('other_drums', mix_rms(stems['other'][:min_l], stems['drums'][:min_l])))

        # Save with silence removal
        for name, audio in combos:
            if audio is None: continue
            
            # top_db=45 is tighter than before to minimize silence
            # intervals = librosa.effects.split(audio, top_db=45)

            out_name = f"{song_name}_{name}.wav"
            sf.write(os.path.join(dst_dir, out_name), audio, 44100)
            
            # for i, (start, end) in enumerate(intervals):
            #     # Keep segments longer than 1 second
            #     if (end - start) > 44100 * 1.0:
            #         out_name = f"{song_name}_{name}_pt{i}.wav"
            #         sf.write(os.path.join(dst_dir, out_name), audio[start:end], 44100)

if __name__ == "__main__":
    prepare_ears()
