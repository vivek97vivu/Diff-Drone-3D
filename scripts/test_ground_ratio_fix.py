"""
validation ground_ratio text: text ground_ratio=0.3 (BUG) vs ground_ratio=0.6 (text) textSR
text checkpoint, text ground_ratio text 5 text episode, textSR
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import argparse

def run_test(ground_ratio, ckpt_path, config_path, gpu, n_episodes=5):
    """text ground_ratio textntextepisode, textSR"""
    from train import DroneTrainer, _ArgParser
    
    # comment
    parser = _ArgParser(fromfile_prefix_chars='@')
    # comment train.py comment parse_args comment
    from train import parse_args as _parse
    sys.argv = [
        'train.py',
        f'@{config_path}',
        '--save_dir', '/tmp/test_gr_fix',
        '--gpu', str(gpu),
        '--resume', ckpt_path,
        f'--ground_ratio', str(ground_ratio),
        '--num_iters', '1',
        '--batch_size', '16',  # commentbatchcommentRTX 3060
    ]
    args = _parse()
    
    trainer = DroneTrainer(args)
    
    srs = []
    for ep in range(n_episodes):
        with torch.no_grad():
            _, metrics, _, extra = trainer.run_episode(iteration=0)
        sr = metrics['success_rate']
        srs.append(sr)
        print(f"  Episode {ep+1}: SR={sr:.2%}")
    
    avg_sr = sum(srs) / len(srs)
    print(f"  -> textSR = {avg_sr:.2%} (ground_ratio={ground_ratio})")
    
    # Cleanup
    del trainer
    torch.cuda.empty_cache()
    
    return avg_sr


if __name__ == '__main__':
    GPU = 1  # RTX 3060
    
    # commentcheckpoint (comment: commentground_ratiochange)
    ckpt = 'checkpoints/single_run_20260322/checkpoint_final.pth'
    config = 'configs/single_agent.args'
    
    if not os.path.exists(ckpt):
        print(f"Checkpoint text: {ckpt}")
        sys.exit(1)
    
    print(f"=" * 60)
    print(f"textExperiment: ground_ratio=0.3 (BUG) vs 0.6 (text)")
    print(f"Checkpoint: {ckpt}")
    print(f"=" * 60)
    
    print(f"\n--- ground_ratio=0.3 (BUG: 70%textobstacle) ---")
    sr_bug = run_test(0.3, ckpt, config, GPU, n_episodes=5)
    
    print(f"\n--- ground_ratio=0.6 (text: 40%text, 60%text) ---")
    sr_fix = run_test(0.6, ckpt, config, GPU, n_episodes=5)
    
    print(f"\n{'='*60}")
    print(f"resulttext:")
    print(f"  ground_ratio=0.3 (BUG):  SR = {sr_bug:.2%}")
    print(f"  ground_ratio=0.6 (text): SR = {sr_fix:.2%}")
    print(f"  text: {sr_fix - sr_bug:+.2%}")
    print(f"{'='*60}")
