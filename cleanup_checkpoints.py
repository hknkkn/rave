import os
import glob
import re

def cleanup_checkpoints():
    run_dirs = glob.glob('runs/transformer_ears_*')
    total_deleted = 0
    total_size_freed = 0
    
    for run_dir in run_dirs:
        version_dirs = glob.glob(os.path.join(run_dir, 'version_*'))
        for v_dir in version_dirs:
            ckpt_dir = os.path.join(v_dir, 'checkpoints')
            if not os.path.exists(ckpt_dir):
                continue
            
            ckpts = glob.glob(os.path.join(ckpt_dir, '*.ckpt'))
            if not ckpts:
                continue
                
            # Always keep 'best.ckpt' and 'last.ckpt' if they exist
            protected = [f for f in ckpts if os.path.basename(f) in ['best.ckpt', 'last.ckpt']]
            candidates = [f for f in ckpts if os.path.basename(f) not in ['best.ckpt', 'last.ckpt']]
            
            if not candidates:
                continue
                
            def extract_number(f):
                basename = os.path.basename(f)
                nums = re.findall(r'\d+', basename)
                if nums:
                    return int(nums[0])
                return -1

            # Sort by the extracted epoch/step number
            candidates.sort(key=extract_number)
            
            # Keep the one with the highest number
            latest_ckpt = candidates[-1]
            to_delete = candidates[:-1]
            
            print(f"\n[{v_dir}]")
            print(f"  Keeping protected: {[os.path.basename(p) for p in protected]}")
            print(f"  Keeping latest:    {os.path.basename(latest_ckpt)}")
            
            for f in to_delete:
                size = os.path.getsize(f)
                total_size_freed += size
                total_deleted += 1
                print(f"  Deleting:          {os.path.basename(f)} ({(size / (1024*1024)):.1f} MB)")
                os.remove(f)

    print(f"\nCleanup complete. Deleted {total_deleted} files, freed {total_size_freed / (1024*1024*1024):.2f} GB.")

if __name__ == "__main__":
    cleanup_checkpoints()
