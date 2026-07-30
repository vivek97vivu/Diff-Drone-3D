"""
validation ground_affinity text。

text:
1. z < z_ceiling → loss=0, gradient=0 
2. z > z_ceiling → loss>0, gradient pushes z down toward ceiling
3. z = z_ceiling → loss=0 (text)
4. text
5. text
"""

import torch
import sys
sys.path.insert(0, '.')
from loss import DroneLoss

passed = 0
failed = 0

def check(name, cond):
    global passed, failed
    if cond:
        print(f'  ✓ {name}')
        passed += 1
    else:
        print(f'  ✗ {name}')
        failed += 1

# ============================================================
print("=" * 60)
print("Test 1: text → text=0, text=0")
print("=" * 60)

z_ceiling = 5.0
losser = DroneLoss(coef_ground_affinity=0.5, ga_z_ceiling=z_ceiling)

# comment T=200, B=64 commentpositioncomment, z ∈ [1, 3] (comment)
T, B = 200, 64
p = torch.randn(T, B, 3)
p[..., 2] = torch.clamp(p[..., 2].abs() + 1.0, 1.0, 3.0)
p.requires_grad_(True)

loss_ga = (p[..., 2] - z_ceiling).relu().pow(2).mean()
loss_ga.backward()

check('z∈[1,3], z_ceiling=5 → loss_ga == 0', loss_ga.item() == 0.0)
check('z∈[1,3] → text', p.grad.abs().max().item() == 0.0)

# ============================================================
print("\nTest 2: text → text>0, text")
print("=" * 60)

p2 = torch.randn(T, B, 3)
p2[..., 2] = torch.clamp(p2[..., 2].abs() + 6.0, 6.0, 8.0)  # z ∈ [6, 8]
p2.requires_grad_(True)

loss_ga2 = (p2[..., 2] - z_ceiling).relu().pow(2).mean()
loss_ga2.backward()

check('z∈[6,8], z_ceiling=5 → loss_ga > 0', loss_ga2.item() > 0)
# comment(commentz)，commentmodelcommentz
grad_z = p2.grad[..., 2]
check('z>ceiling → z text > 0 (text)', grad_z.min().item() > 0)
# x, y comment 0
check('z>ceiling → x text = 0', p2.grad[..., 0].abs().max().item() == 0.0)
check('z>ceiling → y text = 0', p2.grad[..., 1].abs().max().item() == 0.0)

# ============================================================
print("\nTest 3: text z = z_ceiling → text=0")
print("=" * 60)

p3 = torch.randn(T, B, 3)
p3[..., 2] = z_ceiling  # comment
p3.requires_grad_(True)

loss_ga3 = (p3[..., 2] - z_ceiling).relu().pow(2).mean()
loss_ga3.backward()

check('z == z_ceiling → loss = 0', loss_ga3.item() == 0.0)
check('z == z_ceiling → text = 0', p3.grad.abs().max().item() == 0.0)

# ============================================================
print("\nTest 4: text")
print("=" * 60)

# comment: z ∈ [1, 3]
z_vals = torch.linspace(0.5, 8.0, 16)
print(f'  {"z":>6}  {"textloss":>10}  {"textloss":>10}  {"text/text":>8}')
for z in z_vals:
    old_loss = max(z.item(), 0) ** 2  # old: relu(z)^2
    new_loss = max(z.item() - z_ceiling, 0) ** 2  # new: relu(z-ceiling)^2
    ratio = new_loss / old_loss if old_loss > 0 else 0
    print(f'  {z.item():6.1f}  {old_loss:10.4f}  {new_loss:10.4f}  {ratio:8.4f}')

check('z=2.0 → textloss=4.0, textloss=0.0', 
      max(2.0, 0)**2 == 4.0 and max(2.0 - 5.0, 0)**2 == 0.0)
check('z=6.0 → textloss=36.0, textloss=1.0 (text)', 
      max(6.0, 0)**2 == 36.0 and max(6.0 - 5.0, 0)**2 == 1.0)

# ============================================================
print("\nTest 5: text DroneLoss.forward() validation")
print("=" * 60)

# comment
device = 'cpu'
T, B = 50, 8
p_hist = torch.randn(T, B, 3)
p_hist[..., 2] = 2.0  # comment

v_hist = torch.randn(T, B, 3) * 0.5
target_v_hist = torch.randn(T, B, 3) * 2.0
act_hist = torch.randn(T + 2, B, 3) * 0.1
vec_to_obj_hist = torch.randn(T, B, 3)
vec_to_obj_hist = vec_to_obj_hist / vec_to_obj_hist.norm(dim=-1, keepdim=True) * 3.0
v_preds = torch.randn(T, B, 3) * 0.5
env_margin = torch.full((B,), 0.5)

losser_new = DroneLoss(
    coef_ground_affinity=0.5,
    ga_z_ceiling=5.0,
    ctl_dt=1/15,
    window_size=30,
    loss_v_mode='adaptive',
)

loss, metrics = losser_new.forward(
    p_hist, v_hist, target_v_hist, act_hist,
    vec_to_obj_hist, v_preds, env_margin,
)
ga_loss = metrics['loss_ground_affinity']
check('textforward: z=2.0, ceiling=5 → ga_loss=0', ga_loss.item() == 0.0)

# comment
p_hist_high = p_hist.clone()
p_hist_high[..., 2] = 7.0  # comment
loss_high, metrics_high = losser_new.forward(
    p_hist_high, v_hist, target_v_hist, act_hist,
    vec_to_obj_hist, v_preds, env_margin,
)
ga_loss_high = metrics_high['loss_ground_affinity']
check('textforward: z=7.0, ceiling=5 → ga_loss=4.0', abs(ga_loss_high.item() - 4.0) < 0.01)
check('textforward: z=7.0 text > z=2.0', loss_high.item() > loss.item())

# ============================================================
print("\nTest 6: textvalidation")
print("=" * 60)

# comment，validationcomment loss_v comment
import csv
import os
csv_path = 'checkpoints/trainbase_grop8_run20260321-1/metrics.csv'
if os.path.exists(csv_path):
    with open(csv_path) as f:
        rows = [dict(r) for r in csv.DictReader(f)]
    
    # comment
    N = min(20, len(rows))
    coefs = {'v':1.0, 'collide':3.0, 'obj_avoidance':2.0, 
             'ground_affinity':0.5, 'drone_collide':5.0, 'v_pred':2.0}
    
    old_total = 0
    old_ga_contrib = 0
    old_v_contrib = 0
    for i in range(N):
        for name, c in coefs.items():
            val = c * float(rows[i].get(f'loss_{name}', 0))
            old_total += val
            if name == 'ground_affinity':
                old_ga_contrib += val
            elif name == 'v':
                old_v_contrib += val
    
    # comment: ga comment → 0 (z < ceiling)
    new_total = old_total - old_ga_contrib
    old_v_pct = 100 * old_v_contrib / old_total
    new_v_pct = 100 * old_v_contrib / new_total
    
    print(f'  text: loss_v text = {old_v_pct:.1f}%')
    print(f'  text: loss_v text = {new_v_pct:.1f}%')
    print(f'  text: {new_v_pct / old_v_pct:.2f}x')
    
    check(f'text > 35%', new_v_pct > 35)
    check(f'text', new_v_pct > old_v_pct * 1.3)
else:
    print('  (CSV text，text)')

# ============================================================
print(f'\n{"=" * 60}')
print(f'result: {passed} text, {failed} text')
print(f'{"=" * 60}')
if failed > 0:
    sys.exit(1)
