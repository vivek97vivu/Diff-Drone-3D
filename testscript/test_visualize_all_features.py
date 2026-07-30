#!/usr/bin/env python3
"""
Visualization script: verification of new features

text：
1. validation visualize_eval.py text
2. text episode（num_episodes=1, timesteps=20），validationtext
3. Output verificationresulttext viz_results text

text：
  python testscript/test_visualize_all_features.py
"""

import os
import sys
import subprocess
import tempfile
from pathlib import Path

# comment
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

def run_visualize_with_features():
    """text，text"""
    
    checkpoint = PROJECT_ROOT / "checkpoints" / "checkpoint_final.pth"
    output_dir = PROJECT_ROOT / "viz_results" / "test_all_features"
    
    if not checkpoint.exists():
        print(f"[ERROR] Checkpoint not found: {checkpoint}")
        return False
    
    # comment
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")
    
    # comment：comment
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "visualize_eval.py"),
        "--checkpoint", str(checkpoint),
        "--output_dir", str(output_dir),
        "--num_episodes", "1",           # comment 1 comment episode
        "--timesteps", "20",             # comment 20 comment（comment）
        "--batch_size", "2",
        "--random_scene",                # commentscene
        "--enable_dynamic_obstacles",    # Feature 2: commentobstacle
        "--num_dynamic_obstacles_min", "1",
        "--num_dynamic_obstacles_max", "3",
        "--drone_mesh_path", str(PROJECT_ROOT / "data" / "base_model" / "drone.obj"),  # Feature 3: dronecomment
        "--n_drones_per_group", "2",
        "--no_video",  # comment（comment）
    ]
    
    print(f"[INFO] Running command:")
    print(" ".join(cmd))
    print()
    
    try:
        result = subprocess.run(cmd, timeout=300, capture_output=False, text=True)
        if result.returncode != 0:
            print(f"[ERROR] visualize_eval.py failed with return code {result.returncode}")
            return False
        print("\n[PASS] visualize_eval.py completed successfully")
        return True
    except subprocess.TimeoutExpired:
        print("[ERROR] visualize_eval.py timed out")
        return False
    except Exception as e:
        print(f"[ERROR] Failed to run visualize_eval.py: {e}")
        return False

def check_output_files(output_dir):
    """text"""
    output_dir = Path(output_dir)
    if not output_dir.exists():
        print(f"[WARN] Output directory does not exist: {output_dir}")
        return False
    
    files = list(output_dir.glob("**/*"))
    print(f"\n[INFO] Generated files in {output_dir}:")
    for f in sorted(files):
        if f.is_file():
            size_mb = f.stat().st_size / 1024 / 1024
            print(f"  - {f.name}: {size_mb:.2f} MB")
    
    return len(files) > 0

def main():
    """text"""
    print("=" * 60)
    print("textvalidation：text")
    print("=" * 60)
    
    print("\n[TEST] text visualize_eval.py text...")
    import subprocess
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "visualize_eval.py"), "--help"],
        capture_output=True, text=True, timeout=10
    )
    
    required_params = [
        "--enable_dynamic_obstacles",
        "--num_dynamic_obstacles_min",
        "--num_dynamic_obstacles_max",
        "--drone_mesh_path",
        "--n_drones_per_group",
    ]
    
    help_text = result.stdout + result.stderr
    for param in required_params:
        if param not in help_text:
            print(f"[ERROR] Missing parameter in --help: {param}")
            return False
    print("[PASS] All required parameters present in --help")
    
    print("\n[TEST] text（text）...")
    if not run_visualize_with_features():
        return False
    
    print("\n[TEST] text...")
    output_dir = PROJECT_ROOT / "viz_results" / "test_all_features"
    check_output_files(output_dir)
    
    print("\n" + "=" * 60)
    print("✅ textvalidationtext：text")
    print("=" * 60)
    return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n[FATAL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
