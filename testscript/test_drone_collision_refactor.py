"""
validationtextcollisiontext：
1. inter_drone_vec_subdivided text L2 text = ellipsoid_distance - drone_bounding_radius
2. combined_vec_to_nearest textscenetext
3. text drone_collide text 0
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from loss import DroneLoss

def test_ellipsoid_distance():
    """text inter_drone_vec_subdivided textdistancetext"""
    from drone_env import DroneSimulator
    
    device = torch.device('cuda:0')
    B = 8
    G = 4  # 4 drones per group, 2 groups
    
    env = DroneSimulator(
        batch_size=B,
        device=device,
        mesh_path='./data/sample/sample4.obj',
        image_size=(48, 64),
        focal_length=500.0,
        num_samples=1000,
        n_drones_per_group=G,
        drone_mesh_path='./data/base_model/drone.obj',
    )
    
    # commentposition：comment1comment4comment，comment2comment4comment
    env.p = torch.zeros(B, 3, device=device)
    env.v = torch.zeros(B, 3, device=device)
    
    # comment0: 4commentdrone
    env.p[0] = torch.tensor([0.0, 0.0, 0.0])
    env.p[1] = torch.tensor([2.0, 0.0, 0.0])
    env.p[2] = torch.tensor([0.0, 3.0, 0.0])
    env.p[3] = torch.tensor([0.0, 0.0, 1.0])  # Zcomment，commentdistancecomment 2*1=2
    
    # comment1: 4commentdrone (comment0)
    env.p[4] = torch.tensor([10.0, 10.0, 0.0])
    env.p[5] = torch.tensor([12.0, 10.0, 0.0])
    env.p[6] = torch.tensor([10.0, 13.0, 0.0])
    env.p[7] = torch.tensor([10.0, 10.0, 1.0])
    
    drone_r = env.drone_bounding_radius
    print(f"Drone bounding radius: {drone_r:.4f}")
    
    # comment 1 comment (n_subdiv=1 ... comment2) commentscene
    # velocitycomment0，commentpositioncomment
    vecs = env.inter_drone_vec_subdivided(n_subdiv=2, dt=1/15)  # (2, B, 3)
    
    # commentresult (comment v=0)
    vec_norms = vecs[0].norm(dim=-1)  # (B,)
    
    # comment drone 0 comment：
    # to drone 1: dx=2, dy=0, dz=0 → ell_dist = sqrt(4) = 2.0
    # to drone 2: dx=0, dy=3, dz=0 → ell_dist = sqrt(9) = 3.0
    # to drone 3: dx=0, dy=0, dz=1 → ell_dist = sqrt(4*1) = 2.0
    # comment = drone 1 comment drone 3 (comment 2.0)
    expected_0 = 2.0 - drone_r
    
    # drone 3 (Zcomment): comment drone 0
    # dx=0, dy=0, dz=-1 → ell_dist = sqrt(4*1) = 2.0
    expected_3 = 2.0 - drone_r
    
    print(f"\nDrone 0: vec_norm = {vec_norms[0].item():.4f}, expected ≈ {expected_0:.4f}")
    print(f"Drone 3: vec_norm = {vec_norms[3].item():.4f}, expected ≈ {expected_3:.4f}")
    
    # validationcomment
    eps = 1e-3
    assert abs(vec_norms[0].item() - expected_0) < eps, \
        f"Drone 0 distancetext: {vec_norms[0].item()} vs {expected_0}"
    assert abs(vec_norms[3].item() - expected_3) < eps, \
        f"Drone 3 distancetext: {vec_norms[3].item()} vs {expected_3}"
    
    print("\n✓ textdistancetext")
    
    # validation Z comment：drone 3 comment drone 0 comment Euclidean distancecomment 1.0，
    # comment ellipsoid distancecomment 2.0 → vec_norm comment 2.0 - r, comment 1.0 - r
    euclidean_to_nearest = 1.0
    ellipsoid_to_nearest = 2.0
    assert vec_norms[3].item() > euclidean_to_nearest, \
        f"Ztext: norm={vec_norms[3].item()} <= euclidean={euclidean_to_nearest}"
    print(f"✓ Z text (norm={vec_norms[3].item():.4f} > euclidean={euclidean_to_nearest})")
    
    return True


def test_no_double_counting():
    """text drone_collide text 0，text"""
    losser = DroneLoss()
    assert losser.coefs['drone_collide'] == 0.0, \
        f"drone_collide text 0.0, text {losser.coefs['drone_collide']}"
    
    # comment forward: inter_drone_dist_history=None comment loss_drone_collide=0
    T, B = 20, 8
    device = torch.device('cuda:0')
    
    p = torch.randn(T, B, 3, device=device)
    v = torch.randn(T, B, 3, device=device)
    target_v = torch.randn(T, B, 3, device=device)
    act = torch.randn(T, B, 3, device=device)
    vec_to_obj = torch.randn(T, 10, B, 3, device=device)  # comment (T, S=10, B, 3)
    v_preds = torch.randn(T, B, 3, device=device)
    margin = torch.rand(B, device=device) * 0.5 + 0.3
    
    _, metrics = losser.forward(
        p_history=p,
        v_history=v,
        target_vel_history=target_v,
        act_history=act,
        vec_to_obj_history=vec_to_obj,
        v_preds=v_preds,
        env_margin=margin,
        inter_drone_dist_history=None,
    )
    
    assert metrics['loss_drone_collide'].item() == 0.0, \
        f"text inter_drone_dist_history text loss_drone_collide text 0, text {metrics['loss_drone_collide'].item()}"
    
    print("\n✓ drone_collide text 0, text")
    return True


def test_subdiv_count():
    """validationtext 10（text）"""
    from drone_env import DroneSimulator
    device = torch.device('cuda:0')
    
    env = DroneSimulator(
        batch_size=4,
        device=device,
        mesh_path='./data/sample/sample4.obj',
        image_size=(48, 64),
        focal_length=500.0,
        num_samples=1000,
    )
    env.reset()
    
    vecs = env.combined_vec_to_nearest(dt=1/15)
    S = vecs.shape[0]
    assert S == 10, f"text 10, text {S}"
    
    print(f"\n✓ text = {S} (text)")
    return True


if __name__ == '__main__':
    print("=" * 60)
    print("textcollisiontextvalidationtext")
    print("=" * 60)
    
    test_subdiv_count()
    test_no_double_counting()
    test_ellipsoid_distance()
    
    print("\n" + "=" * 60)
    print("text ✓")
    print("=" * 60)
