import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
"""
Numerical analysis of training log data
=============================================
Mathematical analysis of training trajectory logs.
"""
import numpy as np

# commenttrainingcomment (comment12comment)
data = [
    # (iter, L_total, loss_v, loss_collide, loss_obj_avoidance, SR, AR)
    (1,  3.132, 0.130, 0.204, 0.165, 0.36, 0.52),
    (2,  2.515, 0.161, 0.149, 0.150, 0.38, 0.50),
    (3,  2.064, 0.258, 0.101, 0.117, 0.39, 0.50),
    (4,  1.950, 0.362, 0.084, 0.107, 0.34, 0.42),
    (5,  2.102, 0.467, 0.078, 0.101, 0.29, 0.35),
    (6,  2.063, 0.572, 0.075, 0.099, 0.25, 0.30),
    (7,  2.001, 0.689, 0.064, 0.089, 0.22, 0.27),
    (8,  2.044, 0.824, 0.068, 0.088, 0.20, 0.23),
    (9,  2.069, 0.917, 0.073, 0.087, 0.17, 0.21),
    (10, 2.042, 0.992, 0.066, 0.081, 0.16, 0.19),
    (11, 2.034, 1.055, 0.063, 0.079, 0.14, 0.17),
    (12, 2.023, 1.100, 0.062, 0.077, 0.13, 0.16),
]

# Loss coefficients from user's command
coefs = {
    'v': 1.0, 'v_pred': 2.0, 'collide': 3.0, 'obj_avoidance': 2.0,
    'lateral': 0.5, 'drone_collide': 5.0,
    'd_acc': 0.01, 'd_jerk': 0.001, 'ground_affinity': 0.001,
}

print("=" * 80)
print("1. Weighted Loss Contribution Analysis (Estimated)")
print("=" * 80)
print(f"\n{'iter':>4s} {'L_total':>8s} {'v_wt':>8s} {'coll_wt':>9s} {'obj_wt':>8s} {'safety':>8s} {'nav':>8s} {'ratio':>6s} {'SR':>6s}")
print("-" * 80)

for row in data:
    it, L, lv, lc, lo, sr, ar = row
    v_weighted = coefs['v'] * lv
    coll_weighted = coefs['collide'] * lc
    obj_weighted = coefs['obj_avoidance'] * lo
    
    # Estimate implicit loss terms from total loss
    known_sum = v_weighted + coll_weighted + obj_weighted
    hidden = L - known_sum  # v_pred + drone_collide + lateral + d_acc + d_jerk + g_affinity
    
    safety_total = coll_weighted + obj_weighted  # comment drone_collide (comment)
    nav_total = v_weighted
    ratio = safety_total / max(nav_total, 1e-8)
    
    print(f"{it:4d} {L:8.3f} {v_weighted:8.3f} {coll_weighted:9.3f} {obj_weighted:8.3f} "
          f"{safety_total:8.3f} {nav_total:8.3f} {ratio:5.1f}x  {sr:5.0%}")

print(f"\n  hidden = L - (v_wt + coll_wt + obj_wt) includes: v_pred(2.0×), drone_collide(5.0×), lateral(0.5×), etc.")

print("\n" + "=" * 80)
print("2. Loss Change Rate Analysis")
print("=" * 80)
d = np.array(data)
iters = d[:, 0]
L_total = d[:, 1]
loss_v = d[:, 2]
loss_collide = d[:, 3]
loss_obj = d[:, 4]
SR = d[:, 5]

# Regression Analysis
from numpy.polynomial import polynomial as P
coef_v_trend = np.polyfit(iters, loss_v, 1)
coef_c_trend = np.polyfit(iters, loss_collide, 1)
coef_o_trend = np.polyfit(iters, loss_obj, 1)
coef_sr_trend = np.polyfit(iters, SR, 1)

print(f"\n  loss_v slope:       {coef_v_trend[0]:+.4f}/iter  (initial={loss_v[0]:.3f}, final={loss_v[-1]:.3f}, change={loss_v[-1]-loss_v[0]:+.3f})")
print(f"  loss_collide slope: {coef_c_trend[0]:+.4f}/iter  (initial={loss_collide[0]:.3f}, final={loss_collide[-1]:.3f}, change={loss_collide[-1]-loss_collide[0]:+.3f})")
print(f"  loss_obj slope:     {coef_o_trend[0]:+.4f}/iter  (initial={loss_obj[0]:.3f}, final={loss_obj[-1]:.3f}, change={loss_obj[-1]-loss_obj[0]:+.3f})")
print(f"  SR slope:           {coef_sr_trend[0]:+.4f}/iter  (initial={SR[0]:.1%}, final={SR[-1]:.1%})")

# Weighted change
delta_v_weighted = (loss_v[-1] - loss_v[0]) * coefs['v']
delta_coll_weighted = (loss_collide[-1] - loss_collide[0]) * coefs['collide']  
delta_obj_weighted = (loss_obj[-1] - loss_obj[0]) * coefs['obj_avoidance']

print(f"\n  textchangetext:")
print(f"    Δ(v × 1.0) = {delta_v_weighted:+.3f}  (↑ text)")
print(f"    Δ(collide × 3.0) = {delta_coll_weighted:+.3f}  (↓ text)")
print(f"    Δ(obj_avoidance × 2.0) = {delta_obj_weighted:+.3f}  (↓ text)")
print(f"    text L change: {L_total[-1] - L_total[0]:+.3f}")

print(f"\n  text: collide text {abs(delta_coll_weighted):.3f}, obj text {abs(delta_obj_weighted):.3f}")
print(f"        v text {delta_v_weighted:.3f}, text ({abs(delta_coll_weighted)+abs(delta_obj_weighted):.3f}) < vtext ({delta_v_weighted:.3f})")
print(f"        text L text → text")

print("\n" + "=" * 80)
print("3. text: text v_loss text?")
print("=" * 80)

# comment hidden loss comment
hidden_start = L_total[0] - (loss_v[0]*1 + loss_collide[0]*3 + loss_obj[0]*2)
hidden_end = L_total[-1] - (loss_v[-1]*1 + loss_collide[-1]*3 + loss_obj[-1]*2)
print(f"\n  text(v_pred+drone_collide+lateral+...) initial={hidden_start:.3f}, final={hidden_end:.3f}")
print(f"  textchange: {hidden_end - hidden_start:+.3f}")
print(f"  text L text: initial={hidden_start/L_total[0]:.0%}, final={hidden_end/L_total[-1]:.0%}")

print(f"""
  --- text ---
  
  ★ text: text「text-text text」
  
  ① v_loss text (0.13 → 1.10): 
     modeltext/textcollision，velocitytext
  
  ② collide + obj_avoidance text:
     modeltext（text）
  
  ③ SR text (36% → 13%):
     SR = collision_free AND reached_target
     modeltext → reached_target text → SR text
  
  ④ text (v_pred=2.0×, drone_collide=5.0×) text:
     drone_collide(coef=5.0!) text，
     text
  
  ★ text: text >> text
     collide(3.0) + obj_avoidance(2.0) + drone_collide(5.0) = 10.0  [text]
     v(1.0) + lateral(0.5)                                  = 1.5   [text]
     text:text = 6.67:1
  
  ★ text, adaptive v loss text brake text:
     alpha = exp(-2.0 * target_speed)
     text target_speed < 1.0 text alpha > 0.14, brake text
     textmodeltexttrainingtext，text，
     modeltextpositiontext"text"
  
  ★ text, text checkpoint textobstacletextdronecollision:
     enable_dynamic_obstacles=True + n_drones_per_group=8
     textcollisiontext, modeltext,
     text
""")

print("=" * 80)
print("4. text")
print("=" * 80)
print("""
  text A: text
  - text coef_drone_collide: 5.0 → 1.0 (text,text)
  - text coef_collide: 3.0 → 1.5
  - text coef_v: 1.0 → 2.0
  - text:text text 10:1.5 text 4.5:2.5 = 1.8:1
  
  text B: text (GradNorm)
  - text,text
  
  text C: texttraining
  - Phase 1: text drone_collide text dynamic_obs, 
    textmodeltext deployment text
  - Phase 2: text
  
  ★ text: text A + C text
    text + texttraining 50-100 iter textmodel,
    text + drone_collide
""")
