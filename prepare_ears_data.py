import os
import glob
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm
import random

def prepare_ears():
    src_dir = "/data/download/musdb18-hq/" #train/"
    dst_dir = "ears_training_data"
    os.makedirs(dst_dir, exist_ok=True)

    song_dirs = [d for d in glob.glob(os.path.join(src_dir, "*/*")) if os.path.isdir(d)]
    random.shuffle(song_dirs)
    # Use all available (up to 100)
    selected_songs = song_dirs #[:100]

    print(f"Preparing data for {len(selected_songs)} songs...")

    for song_path in tqdm(selected_songs):
        song_name = os.path.basename(song_path).replace(" ", "_")
        
        # Load all stems
        stems = {}
        for s in ['mixture', 'bass', 'drums', 'other']:
        #for s in ['mixture']:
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
            combos.append(('bass_drums', stems['bass'][:min_l] + stems['drums'][:min_l]))
            
        # Other + Drums
        if 'other' in stems and 'drums' in stems:
           min_l = min(len(stems['other']), len(stems['drums']))
           combos.append(('other_drums', stems['other'][:min_l] + stems['drums'][:min_l]))

        # Level Validation
        mix_peak = np.abs(stems.get('mixture')).max() if stems.get('mixture') is not None else 0
        for name, audio in combos:
            if audio is None: continue
            audio_peak = np.abs(audio).max()
            if audio_peak > 1.0:
                print(f"Warning: {song_name} {name} is clipping! Peak: {audio_peak:.4f}")
            elif mix_peak > 0 and audio_peak > mix_peak * 1.1:
                # Allow a small 10% margin, but warn if significantly louder
                print(f"Warning: {song_name} {name} is louder than original mix. Mix Peak: {mix_peak:.4f}, Custom Peak: {audio_peak:.4f}")

        # Save with silence removal
        for name, audio in combos:
            if audio is None: continue
            
            #out_name = f"{song_name}_{name}.wav"
            #sf.write(os.path.join(dst_dir, out_name), audio, 44100)

            intervals = librosa.effects.split(audio, top_db=45)
            
            # Merge intervals if the silence between them is <= 250ms
            min_silence_samples = int(44100 * 0.25)
            merged_intervals = []
            for start, end in intervals:
                if not merged_intervals:
                    merged_intervals.append([start, end])
                else:
                    prev_start, prev_end = merged_intervals[-1]
                    if start - prev_end <= min_silence_samples:
                        # Merge with previous interval
                        merged_intervals[-1][1] = end
                    else:
                        merged_intervals.append([start, end])

            for i, (start, end) in enumerate(merged_intervals):
                # Keep segments longer than 1 second
                if (end - start) > 44100 * 1.0:
                    out_name = f"{song_name}_{name}_pt{i}.wav"
                    sf.write(os.path.join(dst_dir, out_name), audio[start:end], 44100)

if __name__ == "__main__":
    prepare_ears()
