#!/usr/bin/env python3
"""
text loss_v textanalysistext。

text mse / decomposed / adaptive text:
  1. loss text
  2. text
  3. text、text、text/text

text，text GPU，text CPU text。
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np

torch.set_grad_enabled(True)

# ============================================================
# 1. commentscene
# ============================================================
def make_scenario(name, T=60, B=1, window_size=30):
    """
    text。text (v_history_avg, target_slice, description)。
    text shape: (T', B, 3), T' = T - window_size。
    """
    T_prime = T - window_size
    
    if name == 'ideal':
        # comment：v comment target
        target = torch.tensor([2.0, 0.0, -0.5]).expand(T_prime, B, 3).clone()
        v_avg = target.clone()
        desc = "text (v == target)"
    
    elif name == 'excess_speed':
        # comment：commentvelocity3.0 > commentvelocity2.0，comment
        target = torch.tensor([2.0, 0.0, 0.0]).expand(T_prime, B, 3).clone()
        v_avg = torch.tensor([3.0, 0.0, 0.0]).expand(T_prime, B, 3).clone()
        desc = "text (v_fwd=3 > target_speed=2)"
    
    elif name == 'climb_drift':
        # comment+comment：comment，commentvelocitycommentZcomment
        target = torch.tensor([2.0, 0.0, 0.0]).expand(T_prime, B, 3).clone()
        v_avg = torch.tensor([2.0, 0.5, 1.5]).expand(T_prime, B, 3).clone()
        desc = "text (targettext, vtextZ=1.5)"
    
    elif name == 'overshoot':
        # comment+comment：comment2m/s，comment5m/scomment
        target = torch.tensor([1.5, 1.0, -0.3]).expand(T_prime, B, 3).clone()
        v_avg = torch.tensor([3.75, 2.5, -0.75]).expand(T_prime, B, 3).clone()  # 2.5x speed
        desc = "text2.5text (text, text)"
    
    elif name == 'perpendicular':
        # comment：commentX，commentY
        target = torch.tensor([2.0, 0.0, 0.0]).expand(T_prime, B, 3).clone()
        v_avg = torch.tensor([0.5, 2.0, 0.0]).expand(T_prime, B, 3).clone()
        desc = "text (text→X, text→Y)"
    
    elif name == 'backward':
        # comment：commentX，comment-X
        target = torch.tensor([2.0, 0.0, 0.0]).expand(T_prime, B, 3).clone()
        v_avg = torch.tensor([-1.0, 0.0, 0.3]).expand(T_prime, B, 3).clone()
        desc = "text (text→+X, text→-X)"
    
    elif name == 'terminal_brake':
        # comment：commentvelocitycomment(0.2)，commentvelocity2.0
        target = torch.tensor([0.15, 0.1, 0.0]).expand(T_prime, B, 3).clone()
        v_avg = torch.tensor([1.5, 0.5, 0.5]).expand(T_prime, B, 3).clone()
        desc = "text (target_speed≈0.18, v≈1.66)"
    
    else:
        raise ValueError(f"Unknown scenario: {name}")
    
    return v_avg, target, desc


# ============================================================
# 2. comment loss comment（comment loss.py comment，commentincludes）
# ============================================================
def compute_loss_mse(v_avg, target_slice):
    """MSE text (text)"""
    delta_v = (v_avg - target_slice).norm(p=2, dim=-1)
    loss_v = F.smooth_l1_loss(delta_v, torch.zeros_like(delta_v))
    loss_lateral = torch.tensor(0.0)  # MSEcomment，comment
    return loss_v, loss_lateral, {'delta_v_mean': delta_v.mean().item()}


def compute_loss_decomposed(v_avg, target_slice):
    """text (text: text)"""
    target_speed = target_slice.norm(p=2, dim=-1)
    target_unit = target_slice / (target_speed.unsqueeze(-1) + 1e-6)
    v_fwd = (v_avg * target_unit).sum(dim=-1)
    
    loss_v = F.smooth_l1_loss(v_fwd, target_speed)
    
    v_perp = v_avg - v_fwd.unsqueeze(-1) * target_unit
    loss_lateral = F.smooth_l1_loss(
        v_perp.norm(p=2, dim=-1),
        torch.zeros(v_perp.shape[:-1], device=v_perp.device))
    
    return loss_v, loss_lateral, {
        'v_fwd': v_fwd.mean().item(),
        'speed_error': (v_fwd - target_speed).mean().item(),
        '||v_perp||': v_perp.norm(p=2, dim=-1).mean().item(),
    }


def compute_loss_adaptive(v_avg, target_slice, decay_rate=2.0):
    """text (text: text + brake + lateral)"""
    target_speed = target_slice.norm(p=2, dim=-1)
    target_unit = target_slice / (target_speed.unsqueeze(-1) + 1e-6)
    v_fwd = (v_avg * target_unit).sum(dim=-1)
    
    loss_v_fwd = F.smooth_l1_loss(v_fwd, target_speed)
    
    alpha = torch.exp(-decay_rate * target_speed)
    v_total = v_avg.norm(p=2, dim=-1)
    brake_elem = F.smooth_l1_loss(v_total, torch.zeros_like(v_total), reduction='none')
    loss_v_brake = (alpha * brake_elem).mean()
    
    loss_v = loss_v_fwd + loss_v_brake
    
    v_perp = v_avg - v_fwd.unsqueeze(-1) * target_unit
    loss_lateral = F.smooth_l1_loss(
        v_perp.norm(p=2, dim=-1),
        torch.zeros(v_perp.shape[:-1], device=v_perp.device))
    
    return loss_v, loss_lateral, {
        'v_fwd': v_fwd.mean().item(),
        'speed_error': (v_fwd - target_speed).mean().item(),
        'alpha': alpha.mean().item(),
        'loss_v_fwd': loss_v_fwd.item(),
        'loss_v_brake': loss_v_brake.item(),
        '||v_perp||': v_perp.norm(p=2, dim=-1).mean().item(),
    }


# ============================================================
# 3. commentanalysis
# ============================================================
def compute_gradient(loss_fn, v_avg_orig, target_slice, **kwargs):
    """text loss text v_avg text。text (grad_norm, grad_components)"""
    v_avg = v_avg_orig.clone().detach().requires_grad_(True)
    loss_v, loss_lat, _ = loss_fn(v_avg, target_slice, **kwargs)
    # comment coef_v=1.0, coef_lateral=0.5 comment
    total = loss_v + 0.5 * loss_lat
    total.backward()
    grad = v_avg.grad.clone()
    return grad.norm().item(), grad.mean(dim=(0,1)).tolist()


# ============================================================
# 4. commentanalysiscomment
# ============================================================
def main():
    scenarios = ['ideal', 'excess_speed', 'climb_drift', 'overshoot', 
                 'perpendicular', 'backward', 'terminal_brake']
    
    modes = {
        'MSE': (compute_loss_mse, {}),
        'Decomposed': (compute_loss_decomposed, {}),
        'Adaptive': (compute_loss_adaptive, {'decay_rate': 2.0}),
    }
    
    print("=" * 100)
    print("text loss_v textanalysis")
    print("=" * 100)
    print(f"{'':4s}text: coef_v=1.0, coef_lateral=0.5 (adaptive/decomposed)")
    print(f"{'':4s}MSE text，loss_lateral text 0\n")
    
    for scenario_name in scenarios:
        v_avg, target_slice, desc = make_scenario(scenario_name)
        
        target_speed = target_slice.norm(p=2, dim=-1).mean().item()
        v_speed = v_avg.norm(p=2, dim=-1).mean().item()
        
        print(f"\n{'─' * 100}")
        print(f"scene: {desc}")
        print(f"  target_speed={target_speed:.3f} m/s, ||v||={v_speed:.3f} m/s")
        print(f"  target=[{target_slice[0,0].tolist()}], v=[{v_avg[0,0].tolist()}]")
        print(f"{'─' * 100}")
        
        header = f"{'text':12s} | {'loss_v':>10s} | {'loss_lat':>10s} | {'text':>10s} | {'∇norm':>10s} | {'∇v text (x,y,z)':>30s} | text"
        print(header)
        print("-" * len(header) + "-" * 20)
        
        for mode_name, (fn, kwargs) in modes.items():
            loss_v, loss_lat, details = fn(v_avg.clone(), target_slice.clone(), **kwargs)
            weighted = loss_v.item() + 0.5 * loss_lat.item()
            
            grad_norm, grad_dir = compute_gradient(fn, v_avg, target_slice, **kwargs)
            grad_str = f"({grad_dir[0]:+.4f}, {grad_dir[1]:+.4f}, {grad_dir[2]:+.4f})"
            
            detail_str = ", ".join(f"{k}={v:.4f}" for k,v in details.items())
            
            print(f"{mode_name:12s} | {loss_v.item():10.4f} | {loss_lat.item():10.4f} | {weighted:10.4f} | {grad_norm:10.4f} | {grad_str:>30s} | {detail_str}")
    
    # ============================================================
    # 5. comment
    # ============================================================
    print("\n" + "=" * 100)
    print("text")
    print("=" * 100)
    
    # excess_speed scenecomment
    v_avg, target_slice, _ = make_scenario('excess_speed')
    
    mse_v, _, _ = compute_loss_mse(v_avg, target_slice)
    dec_v, dec_lat, _ = compute_loss_decomposed(v_avg, target_slice)
    ada_v, ada_lat, ada_d = compute_loss_adaptive(v_avg, target_slice, decay_rate=2.0)
    
    print(f"\n1. excess_speed (v_fwd=3 > target=2):")
    print(f"   MSE:        loss_v={mse_v.item():.4f}  → text ⚡")
    print(f"   Decomposed: loss_v={dec_v.item():.4f}  → relutext，text0text ❌")
    print(f"   Adaptive:   loss_v={ada_v.item():.4f}  → relutext+text0.002text ❌")
    print(f"   → result: Adaptive/Decomposed text，text!")
    
    # climb_drift
    v_avg, target_slice, _ = make_scenario('climb_drift')
    mse_v, _, _ = compute_loss_mse(v_avg, target_slice)
    ada_v, ada_lat, _ = compute_loss_adaptive(v_avg, target_slice, decay_rate=2.0)
    
    print(f"\n2. climb_drift (targettext, vtextZ=1.5):")
    print(f"   MSE:        loss_v={mse_v.item():.4f} (includestext+text)")
    print(f"   Adaptive:   loss_v={ada_v.item():.4f} + 0.5*{ada_lat.item():.4f} = {ada_v.item()+0.5*ada_lat.item():.4f}")
    print(f"   → MSE text，text 1.0")
    print(f"   → Adaptive text 0.5 text，text")
    
    # overshoot
    v_avg, target_slice, _ = make_scenario('overshoot')
    mse_v, _, _ = compute_loss_mse(v_avg, target_slice)
    ada_v, ada_lat, ada_d = compute_loss_adaptive(v_avg, target_slice, decay_rate=2.0)
    
    print(f"\n3. overshoot (2.5x target speed, text):")
    print(f"   MSE:        loss_v={mse_v.item():.4f}  → text")
    print(f"   Adaptive:   loss_v_fwd={ada_d['loss_v_fwd']:.4f}, loss_v_brake={ada_d['loss_v_brake']:.4f}")
    print(f"               loss_v={ada_v.item():.4f} → text (relutext+textalpha≈0)")
    
    # terminal_brake
    v_avg, target_slice, _ = make_scenario('terminal_brake')
    mse_v, _, _ = compute_loss_mse(v_avg, target_slice)
    ada_v, ada_lat, ada_d = compute_loss_adaptive(v_avg, target_slice, decay_rate=2.0)
    
    print(f"\n4. terminal_brake (target_speed≈0.18, ||v||≈1.66):")
    print(f"   MSE:        loss_v={mse_v.item():.4f}")
    print(f"   Adaptive:   loss_v={ada_v.item():.4f} (alpha={ada_d['alpha']:.4f}, brake={ada_d['loss_v_brake']:.4f})")
    print(f"   → text")
    
    print(f"\n{'=' * 100}")
    print("text:")
    print("  [text] Adaptive/Decomposed text: smooth_l1(v_fwd, target_speed)")
    print("           text, text MSE texttrainingtext。")
    print("  [validation] text100texttraining: ga 6.19→2.82 (2.2xtext), lateral 0.35→0.10 (text)")
    print("  [text] coef_ground_affinity text 1.0 (text0.1text)")
    print("=" * 100)


if __name__ == '__main__':
    main()
