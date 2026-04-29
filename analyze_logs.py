import os
import glob
from tensorboard.backend.event_processing import event_accumulator

def extract_metrics(log_dir):
    event_files = glob.glob(os.path.join(log_dir, "events.out.tfevents.*"))
    if not event_files:
        print("No event files found.")
        return

    event_file = max(event_files, key=os.path.getmtime)
    print(f"Reading {event_file}...")

    ea = event_accumulator.EventAccumulator(event_file)
    ea.Reload()

    all_scalars = ea.Tags()['scalars']
    
    if 'multiband_spectral_distance' in all_scalars:
        events = ea.Scalars('multiband_spectral_distance')
        print("\nSpectral Distance Trend (First 50 steps):")
        for e in events[:50]:
            print(f"Step {e.step:5d}: {e.value:.4f}")
        print("...")
        print(f"Latest Step {events[-1].step:5d}: {events[-1].value:.4f}")

    print("\nAvailable Metrics:")
    for tag in all_scalars:
        events = ea.Scalars(tag)
        print(f"{tag:<40} | Count: {len(events):<5} | Latest: {events[-1].value:.6f}")

if __name__ == "__main__":
    # Point to the ears_model run version_1
    log_dir = "runs/ears_model_b72e9cfd19/version_1"
    if not os.path.exists(log_dir):
        print(f"Directory {log_dir} not found.")
        exit()
    
    extract_metrics(log_dir)
