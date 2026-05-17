import os
import glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import numpy as np

def get_scalars(log_dir, tag):
    event_files = glob.glob(os.path.join(log_dir, "events.out.tfevents.*"))
    if not event_files:
        return [], []
    event_file = sorted(event_files)[-1]
    
    ea = EventAccumulator(event_file)
    ea.Reload()
    
    actual_tag = None
    for t in ea.Tags()['scalars']:
        if tag in t:
            actual_tag = t
            break
            
    if not actual_tag:
        return [], []
        
    events = ea.Scalars(actual_tag)
    steps = [e.step for e in events]
    values = [e.value for e in events]
    return steps, values

def compare_versions(v_a, v_b):
    dir_a = f"runs/transformer_ears_03997896df/{v_a}"
    dir_b = f"runs/transformer_ears_03997896df/{v_b}"
    
    print(f"Comparing {v_a} to {v_b}")
    for tag in ['regularization', 'fullband_spectral_distance', 'loss_dis']:
        steps_a, vals_a = get_scalars(dir_a, tag)
        steps_b, vals_b = get_scalars(dir_b, tag)
        
        if not vals_a or not vals_b:
            continue
            
        print(f"\n--- {tag} ---")
        print(f"{v_a} (Total events: {len(steps_a)}, Last step: {steps_a[-1]}):")
        print(f"  Last value: {vals_a[-1]:.4f}")
        
        if len(vals_a) >= 30:
            window_x = (np.array(steps_a[-30:]) - steps_a[-30]) / max((steps_a[-1] - steps_a[-30]), 1)
            slope_a, _ = np.polyfit(window_x, vals_a[-30:], 1)
            print(f"  Last 30-points slope: {slope_a:.4f} (Positive = Drifting UP, Negative = Trending DOWN)")
            
        print(f"{v_b} (Total events: {len(steps_b)}, Last step: {steps_b[-1]}):")
        print(f"  Last value: {vals_b[-1]:.4f}")
        
        if len(vals_b) >= 30:
            window_x = (np.array(steps_b[-30:]) - steps_b[-30]) / max((steps_b[-1] - steps_b[-30]), 1)
            slope_b, _ = np.polyfit(window_x, vals_b[-30:], 1)
            print(f"  Last 30-points slope: {slope_b:.4f} (Positive = Drifting UP, Negative = Trending DOWN)")

if __name__ == '__main__':
    compare_versions("version_2", "version_5")
