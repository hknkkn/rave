import os
import glob
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import pandas as pd
import numpy as np

def analyze_logs(log_dir):
    event_files = glob.glob(os.path.join(log_dir, "events.out.tfevents.*"))
    if not event_files:
        print(f"No event files found in {log_dir}")
        return

    event_file = sorted(event_files)[-1]
    print(f"Analyzing: {event_file}")

    ea = EventAccumulator(event_file)
    ea.Reload()

    tags = ea.Tags()['scalars']
    
    target_tags = [
        'fullband_multiscale_stft_distance',
        'fullband_spectral_distance',
        'multiband_spectral_distance',
        'adversarial',
        'feature_matching',
        'loss_dis',
        'pred_real',
        'pred_fake',
        'regularization',
        'beta_factor'
    ]

    results = {}
    for tag in target_tags:
        actual_tag = None
        for t in tags:
            if tag in t:
                actual_tag = t
                break
        
        if actual_tag:
            events = ea.Scalars(actual_tag)
            if len(events) >= 2:
                # Sample last 30 points
                window = events[-30:]
                steps = np.array([e.step for e in window])
                values = np.array([e.value for e in window])
                
                # Calculate simple linear trend (slope)
                # Normalize steps to 0-1 for easier slope interpretation
                x = (steps - steps[0]) / (steps[-1] - steps[0] + 1e-10)
                slope, intercept = np.polyfit(x, values, 1)
                
                results[actual_tag] = {
                    'step': window[-1].step,
                    'latest': window[-1].value,
                    'window_avg': np.mean(values),
                    'trend_slope': slope,
                    'status': 'UP ↗' if slope > 0.05 else ('DOWN ↘' if slope < -0.05 else 'STABLE →')
                }

    if not results:
        print("No matching tags found.")
        return

    df = pd.DataFrame.from_dict(results, orient='index')
    print("\nTREND ANALYSIS (Last 30 data points):")
    print(df[['latest', 'window_avg', 'trend_slope', 'status']])

if __name__ == "__main__":
    if len(sys.argv) > 1:
        analyze_logs(sys.argv[1])
    else:
        analyze_logs("runs/transformer_ears_03997896df/version_2")
