"""
text：validationtext，analysis SR text。

text：
1. BUG: collision_history text (T,S,B) text compute_navigation_metrics_torch text
2. text  
3. initialtext inter_drone distancetext（text"textcollision"）
4. loss_drone_collide text
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn.functional as F

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

print("=" * 70)
print("TEST 1: collision_history text BUG validation")
print("=" * 70)

# comment: T=200comment, S=5comment, B=64drone
T, S, B = 200, 5, 64
# comment 10% comment(comment,comment,drone)commentcollision
collision_history_3d = torch.rand(T, S, B, device=device) < 0.10

print(f"collision_history shape: {collision_history_3d.shape}")
print(f"collisiontext: {collision_history_3d.float().mean():.3f}")

# comment (BUG): .any(dim=0) on (T, S, B) → (S, B)
collision_free_buggy = ~collision_history_3d.any(dim=0)  # (S, B)
print(f"\n[BUG] collision_free shape: {collision_free_buggy.shape}  ← text ({B},) text ({S}, {B})")

# comment reached_target comment (B,)
reached_target = torch.ones(B, device=device, dtype=torch.bool)
success_buggy = collision_free_buggy & reached_target  # broadcasts to (S, B)
sr_buggy = success_buggy.float().mean().item()
print(f"[BUG] SR (inflated): {sr_buggy:.3f}")

# comment: flatten(0,1) then .any(dim=0)
collision_free_correct = ~collision_history_3d.flatten(0, 1).any(dim=0)  # (B,)
success_correct = collision_free_correct & reached_target  # (B,)
sr_correct = success_correct.float().mean().item()
print(f"[CORRECT] collision_free shape: {collision_free_correct.shape}")
print(f"[CORRECT] SR: {sr_correct:.3f}")
print(f"text: SR_buggy - SR_correct = {sr_buggy - sr_correct:.3f}")

# comment：commentcollision
collision_only_substep3 = torch.zeros(T, S, B, device=device, dtype=torch.bool)
collision_only_substep3[50, 3, :32] = True  # 50% dronecommentt=50,s=3collisioncomment

cf_bug = ~collision_only_substep3.any(dim=0)  # (S, B) — s=3 comment 32 comment False，comment True
cf_correct = ~collision_only_substep3.flatten(0, 1).any(dim=0)  # (B,) — comment 32 comment False
sr_bug = (cf_bug & reached_target).float().mean().item()
sr_correct2 = (cf_correct & reached_target).float().mean().item()
print(f"\ntext（50%dronetext1textcollision）:")
print(f"  BUG SR:     {sr_bug:.3f}  (4/5textTrue → text)")
print(f"  CORRECT SR: {sr_correct2:.3f}")

print("\n" + "=" * 70)
print("TEST 2: inter_drone textdistance vs margin")
print("=" * 70)

# comment n_drones_per_group=8, batch=64, margin comment 0.3-0.8
B = 64
G = 8
n_groups = B // G
margin = torch.rand(B, device=device) * 0.5 + 0.3  # [0.3, 0.8]

# comment = 1.0m (comment)
# comment：comment，commentdistance = commentdistance = 1.0
spawn_inter_dist = 1.0

margin_grouped = margin[:n_groups * G].view(n_groups, G)
# commentdronecomment margin comment
margin_sum_max = (margin_grouped.max(dim=1).values + margin_grouped.max(dim=1).values).max().item()
margin_sum_avg = (margin_grouped.mean(dim=1) * 2).mean().item()
margin_sum_min = (margin_grouped.min(dim=1).values + margin_grouped.min(dim=1).values).min().item()

print(f"spawn_inter_distance: {spawn_inter_dist:.1f}m (text/text)")
print(f"margin_sum — min: {margin_sum_min:.2f}, avg: {margin_sum_avg:.2f}, max: {margin_sum_max:.2f}")
print(f"textdistance min = {spawn_inter_dist - margin_sum_max:.2f}m")
print(f"textdistance avg = {spawn_inter_dist - margin_sum_avg:.2f}m")
if spawn_inter_dist - margin_sum_max < 0:
    print(f"⚠️  textcollision! textdistancetext")
else:
    print(f"✓ textdistancetext")

# comment
recommended = margin_sum_max + 0.5
print(f"\ntext min_spawn_inter_distance: ≥ {recommended:.1f}m")

print("\n" + "=" * 70)
print("TEST 3: drone_collide textanalysis")
print("=" * 70)

ctl_dt = 1.0 / 15  # ~0.0667s
coef_drone_collide = 5.0

# scene1：comment (distance ≈ 0)
dist = torch.tensor([0.0, 0.05, 0.1, 0.3, 0.5, 1.0], device=device)
softplus_val = F.softplus(dist.mul(-32))
print("softplus(-32*d) textdistancetext:")
for d, s in zip(dist.tolist(), softplus_val.tolist()):
    print(f"  d={d:.2f}m → softplus = {s:.4f}")

# scene2: commentdronecomment 1 m/s (comment)
v_rel = 1.0  # m/s
v_to_drone = max(v_rel / ctl_dt, 1.0)  # ≈ 15
dist_at_contact = 0.0
loss_per_pair = F.softplus(torch.tensor(-32 * dist_at_contact)).item() * v_to_drone
print(f"\ntextcollisionscene:")
print(f"  v_rel=1.0 m/s → v_to_drone = {v_to_drone:.1f}")
print(f"  dist=0.0 → loss_per_pair = {loss_per_pair:.2f}")
print(f"  coef * loss = {coef_drone_collide * loss_per_pair:.2f}")

# scene3: commentdistancecomment (dist=0.3)
dist_near = 0.3
loss_near = F.softplus(torch.tensor(-32 * dist_near)).item() * v_to_drone
print(f"\ntextdistancetextcollision:")
print(f"  dist=0.3m → loss_per_pair = {loss_near:.4f}")
print(f"  coef * loss = {coef_drone_collide * loss_near:.4f}")

print("\n" + "=" * 70)
print("TEST 4: text")
print("=" * 70)

# comment (commenttrainingcomment)
# comment: coef_v=1.0, coef_v_pred=2.0, coef_collide=3.0, coef_obj_avoidance=2.0
# coef_d_acc=0.01, coef_d_jerk=0.001, coef_ground_affinity=0.5, coef_lateral=0.5
# coef_drone_collide=5.0 (default)
print(f"{'text':<25} {'text':>6} {'text':>12} {'text':>12} {'text':>8}")
print("-" * 70)

# comment (from first few iters in training log):
# L=3.158 = total, v=0.115/1.0, collide=0.060/3.0=0.020, obj_avoidance=0.127/2.0=0.064
items = [
    ('loss_v (adaptive)', 1.0, 0.115),
    ('loss_v_pred', 2.0, 1.5),  # comment
    ('loss_collide', 3.0, 0.020),
    ('loss_obj_avoidance', 2.0, 0.064),
    ('loss_drone_collide', 5.0, 0.50),   # comment: commentdistance
    ('loss_d_acc', 0.01, 10.0),
    ('loss_d_jerk', 0.001, 50.0),
    ('loss_ground_affinity', 0.5, 0.0),  # comment：comment=0
    ('loss_lateral', 0.5, 0.15),
]
total = sum(c * v for _, c, v in items)
for name, coef, raw in items:
    weighted = coef * raw
    pct = weighted / total * 100
    print(f"{name:<25} {coef:>6.3f} {raw:>12.4f} {weighted:>12.4f} {pct:>7.1f}%")
print("-" * 70)
print(f"{'text':<25} {'':>6} {'':>12} {total:>12.4f} {'100.0':>7}%")

# comment
collide_weighted = 5.0 * 0.50
v_weighted = 1.0 * 0.115
print(f"\n⚠️  drone_collide text ({collide_weighted:.2f}) text loss_v ({v_weighted:.3f}) text {collide_weighted/v_weighted:.0f} text")
print("   → text drone_collide text，text")

print("\n" + "=" * 70)
print("TEST 5: loss.py text success_rate textvalidation")
print("=" * 70)

distance = torch.randn(T, S, B, device=device) * 0.5 + 1.0  # comment > 0
distance[10, 2, 5] = -0.1  # comment1commentcollision
sr_internal = torch.all(distance.flatten(0, 1) > 0).float().item()
print(f"shape: {distance.shape}, collisiontext: 1/{distance.numel()}")
print(f"loss.py text success_rate = {sr_internal:.0f}  ← text1textcollisiontext0")
print("(text train.py text compute_navigation_metrics_torch textresulttext)")

print("\n✅ text")
