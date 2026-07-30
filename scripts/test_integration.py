"""
Integration Test：validationtextscenetextdronetext。

text：
1. DroneRenderer text (set_dynamic_meshes / render_mesh / full_obstacle_pcd)
2. DroneRendererVariant text
3. DroneSimulator dronetext (_compose_drone_meshes)
4. DroneSimulator textobstacle (randomize_dynamic_obstacles / step)
5. combined_vec_to_nearest includesdronetextcollision
6. trainingtext inter_drone_dist_history text loss
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', type=int, default=0)
    return p.parse_args()

def test_renderer_dynamic_meshes(device):
    """text DroneRenderer text"""
    print("\n=== Test 1: DroneRenderer text ===")
    from drone_renderer import DroneRenderer

    renderer = DroneRenderer(
        mesh_path='./data/sample/sample.obj',
        device=device,
        image_size=(48, 64),
        focal_length=50.0,
        num_samples=1000,
        subdivide_times=0,
    )

    # comment：comment
    base_mesh = renderer.render_mesh
    base_pcd = renderer.full_obstacle_pcd
    print(f"  text mesh verts: {base_mesh.verts_packed().shape[0]}")
    print(f"  text PCD shape: {base_pcd.shape}")
    assert renderer.render_mesh is renderer.mesh, "text render_mesh text mesh"
    assert renderer.full_obstacle_pcd is renderer.obstacle_pcd, "textPCDtext obstacle_pcd"

    # comment
    from pytorch3d.utils import ico_sphere
    from pytorch3d.renderer import TexturesVertex
    from pytorch3d.structures import Meshes

    sphere = ico_sphere(level=2, device=device)
    verts = sphere.verts_list()[0]
    sphere.textures = TexturesVertex(verts_features=torch.ones(1, verts.shape[0], 3, device=device))
    # comment (2, 0, 0)
    sphere_shifted = Meshes(
        verts=[verts + torch.tensor([2.0, 0.0, 0.0], device=device)],
        faces=[sphere.faces_packed()],
        textures=sphere.textures,
    )

    # comment PCD for dynamic obstacle (OBJ coords)
    fake_pcd = torch.randn(1, 100, 3, device=device)

    renderer.set_dynamic_meshes([sphere_shifted], [fake_pcd])

    rm = renderer.render_mesh
    fpcd = renderer.full_obstacle_pcd
    print(f"  text render_mesh verts: {rm.verts_packed().shape[0]}")
    print(f"  text full_obstacle_pcd shape: {fpcd.shape}")
    assert rm.verts_packed().shape[0] > base_mesh.verts_packed().shape[0], "text"
    assert fpcd.shape[1] == base_pcd.shape[1] + 100, "textPCDtextincludestext"

    # comment
    renderer.clear_dynamic_meshes()
    assert renderer.render_mesh is renderer.mesh, "text mesh"
    assert renderer.full_obstacle_pcd is renderer.obstacle_pcd, "textPCDtext"

    print("  ✓ PASS")


def test_variant_proxy(device):
    """text DroneRendererVariant text"""
    print("\n=== Test 2: DroneRendererVariant text ===")
    from drone_renderer import DroneRenderer
    from pytorch3d.utils import ico_sphere
    from pytorch3d.renderer import TexturesVertex
    from pytorch3d.structures import Meshes

    renderer = DroneRenderer(
        mesh_path='./data/sample/sample.obj',
        device=device,
        image_size=(48, 64),
        focal_length=50.0,
        num_samples=1000,
        subdivide_times=0,
    )
    variant = renderer.create_variant(image_size=(96, 128), hfov_deg=90.0)

    # validation variant comment
    assert variant.mesh is renderer.mesh
    assert variant.render_mesh is renderer.render_mesh
    assert variant.obstacle_pcd is renderer.obstacle_pcd
    assert variant.full_obstacle_pcd is renderer.full_obstacle_pcd

    # comment variant comment
    sphere = ico_sphere(level=1, device=device)
    verts = sphere.verts_list()[0]
    sphere.textures = TexturesVertex(verts_features=torch.ones(1, verts.shape[0], 3, device=device))
    renderer.set_dynamic_meshes([sphere])

    assert variant.render_mesh.verts_packed().shape[0] > renderer.mesh.verts_packed().shape[0], \
        "variant.render_mesh textincludestext"

    # comment
    from pytorch3d.renderer import look_at_view_transform
    R, T = look_at_view_transform(dist=5.0, elev=30, azim=0, device=device)
    rgb, depth = variant.render(R, T)
    assert rgb is not None and depth is not None
    print(f"  variant text RGB shape: {rgb.shape}, Depth shape: {depth.shape}")

    renderer.clear_dynamic_meshes()
    print("  ✓ PASS")


def test_drone_mesh_rendering(device):
    """text DroneSimulator textdronetext"""
    print("\n=== Test 3: dronetext ===")
    from drone_env import DroneSimulator

    # comment drone mesh comment
    drone_mesh_path = './data/base_model/drone.obj'
    if not os.path.exists(drone_mesh_path):
        print(f"  [SKIP] dronetext: {drone_mesh_path}")
        return

    env = DroneSimulator(
        batch_size=4,
        dt=1/15,
        mesh_path='./data/sample/sample.obj',
        image_size=(48, 64),
        focal_length=50.0,
        device=device,
        num_samples=1000,
        subdivide_times=0,
        drone_mesh_path=drone_mesh_path,
        n_drones_per_group=4,  # comment
    )
    env.reset()

    # comment render_mesh
    base_verts = env.renderer.mesh.verts_packed().shape[0]
    _, depth = env.render(camera_pitch=10.0, return_tensor=True, return_rgb=False, return_depth=True)

    # render() comment _update_render_scene()，commentdronecomment
    rm_verts = env.renderer.render_mesh.verts_packed().shape[0]
    print(f"  textscenetext: {base_verts}")
    print(f"  text (text4textdrone): {rm_verts}")
    assert rm_verts > base_verts, "textscene"
    print(f"  text shape: {depth.shape}")
    assert depth.shape == (4, 48, 64), f"textshapetext(4,48,64), text{depth.shape}"

    # hires variant commentdronecommentscene
    hires = env.renderer.create_variant(image_size=(96, 128), hfov_deg=90.0)
    R_cam, T_cam = env.renderer.compute_view_matrix(
        p_ros=env.p, R_ros=env.R, camera_pitch_deg=10.0,
    )
    rgb_hi, depth_hi = hires.render(R_cam, T_cam)
    assert rgb_hi.shape == (4, 96, 128, 3)
    assert depth_hi.shape == (4, 96, 128)
    print(f"  text: RGB {rgb_hi.shape}, Depth {depth_hi.shape}")

    print("  ✓ PASS")


def test_dynamic_obstacles(device):
    """textobstacletext"""
    print("\n=== Test 4: textobstacle ===")
    from drone_env import DroneSimulator

    env = DroneSimulator(
        batch_size=2,
        dt=1/15,
        mesh_path='./data/sample/sample.obj',
        image_size=(48, 64),
        focal_length=50.0,
        device=device,
        num_samples=1000,
        subdivide_times=0,
        enable_dynamic_obstacles=True,
        num_dynamic_obstacles_range=(3, 3),
        dynamic_obstacle_speed_range=(-1.0, 1.0),
        dynamic_obstacle_scale_range=(0.3, 0.5),
    )
    env.reset()

    # commentobstacle
    env.randomize_dynamic_obstacles(arena_range=5.0)
    assert len(env._dynamic_obstacles) == 3, f"text3textobstacle, text{len(env._dynamic_obstacles)}"

    # commentincludescommentobstacle
    _, depth0 = env.render(camera_pitch=10.0, return_tensor=True, return_rgb=False, return_depth=True)
    fpcd0 = env.renderer.full_obstacle_pcd.shape[1]
    print(f"  full_obstacle_pcd text: {fpcd0} (textobstacle)")
    assert fpcd0 > env.renderer.obstacle_pcd.shape[1], "full_obstacle_pcd text static obstacle_pcd"

    # commentpositioncommentchange
    pos_before = [obs.position.clone() for obs in env._dynamic_obstacles]
    env.step(
        act_cmd=torch.zeros(2, 3, device=device),
        target_pos_vector=torch.ones(2, 3, device=device),
        dt=1/15,
    )
    pos_after = [obs.position.clone() for obs in env._dynamic_obstacles]
    any_moved = False
    for pb, pa in zip(pos_before, pos_after):
        if not torch.allclose(pb, pa, atol=1e-6):
            any_moved = True
    assert any_moved, "step() textobstaclepositiontextchange"
    print("  ✓ textobstaclepositiontext step() text")

    # comment
    env.clear_dynamic_obstacles()
    assert len(env._dynamic_obstacles) == 0
    assert env.renderer.full_obstacle_pcd is env.renderer.obstacle_pcd
    print("  ✓ PASS")


def test_combined_vec_to_nearest(device):
    """text combined_vec_to_nearest textobstacletextdronetextcollision"""
    print("\n=== Test 5: combined_vec_to_nearest ===")
    from drone_env import DroneSimulator

    env = DroneSimulator(
        batch_size=4,
        dt=1/15,
        mesh_path='./data/sample/sample.obj',
        image_size=(48, 64),
        focal_length=50.0,
        device=device,
        num_samples=1000,
        subdivide_times=0,
        n_drones_per_group=4,
    )
    env.reset()

    # commentobstacle
    vecs_obs = env.vec_to_obj_subdivided(dt=1/15)
    print(f"  vec_to_obj_subdivided shape: {vecs_obs.shape}")

    # comment (commentdronecomment)
    vecs_combined = env.combined_vec_to_nearest(dt=1/15)
    print(f"  combined_vec_to_nearest shape: {vecs_combined.shape}")
    assert vecs_combined.shape == vecs_obs.shape

    # dronecommentdistance
    drone_dist, drone_vec = env.inter_drone_distances()
    print(f"  inter_drone_distances: min={drone_dist.min():.3f}, max={drone_dist.max():.3f}")

    # comment n_drones_per_group=1 comment，combined comment obs-only
    env2 = DroneSimulator(
        batch_size=4, dt=1/15,
        mesh_path='./data/sample/sample.obj',
        image_size=(48, 64), focal_length=50.0,
        device=device, num_samples=1000, subdivide_times=0,
        n_drones_per_group=1,
    )
    env2.reset()
    env2.p = env.p.clone()
    env2.v = env.v.clone()
    vecs_single = env2.combined_vec_to_nearest(dt=1/15)
    vecs_obs_single = env2.vec_to_obj_subdivided(dt=1/15)
    assert torch.allclose(vecs_single, vecs_obs_single, atol=1e-5), \
        "n_drones_per_group=1 text combined text obs-only"
    print("  ✓ n_drones_per_group=1 text combined == obs-only")

    print("  ✓ PASS")


def test_loss_inter_drone(device):
    """text inter_drone_dist_history text loss"""
    print("\n=== Test 6: Loss inter_drone_dist_history ===")
    from loss import DroneLoss

    losser = DroneLoss(coef_drone_collide=5.0)

    T, B = 10, 4
    p = torch.randn(T, B, 3, device=device) * 0.1
    v = torch.randn(T, B, 3, device=device) * 0.5
    target_v = torch.randn(T, B, 3, device=device)
    acts = torch.randn(T + 2, B, 3, device=device)
    vecs = torch.randn(T, B, 3, device=device)
    vecs = vecs / vecs.norm(dim=-1, keepdim=True) * 2.0  # commentobstacle
    v_preds = torch.randn(T, B, 3, device=device)
    margin = torch.full((B,), 0.3, device=device)

    # comment inter_drone_dist comment
    loss1, m1 = losser.forward(p, v, target_v, acts, vecs, v_preds, margin)
    assert m1['loss_drone_collide'].item() == 0.0, "text inter_drone text loss_drone_collide text 0"

    # comment inter_drone_dist comment
    drone_dist = torch.rand(T, B, device=device) * 0.5  # commentdistance
    loss2, m2 = losser.forward(p, v, target_v, acts, vecs, v_preds, margin,
                       inter_drone_dist_history=drone_dist)
    assert m2['loss_drone_collide'].item() > 0, "textdistance inter_drone text loss_drone_collide text > 0"
    print(f"  loss_drone_collide: {m2['loss_drone_collide'].item():.4f}")

    print("  ✓ PASS")


def test_base_model_loading(device):
    """text data/base_model/ text"""
    print("\n=== Test 7: text ===")
    from drone_env import DroneSimulator, _OBSTACLE_SHAPES

    env = DroneSimulator(
        batch_size=2, dt=1/15,
        mesh_path='./data/sample/sample.obj',
        image_size=(48, 64), focal_length=50.0,
        device=device, num_samples=1000, subdivide_times=0,
    )

    for name in _OBSTACLE_SHAPES:
        mesh = env._load_base_mesh(name)
        verts = mesh.verts_packed()
        # comment
        centroid = verts.mean(dim=0)
        assert centroid.abs().max().item() < 0.05, f"{name}: text, text{centroid}"
        max_r = verts.norm(dim=1).max().item()
        assert abs(max_r - 1.0) < 0.01, f"{name}: text1.0, text{max_r}"
        print(f"  {name}: {verts.shape[0]} verts, text={max_r:.3f}")

    # comment
    m1 = env._load_base_mesh('text')
    m2 = env._load_base_mesh('text')
    assert m1 is m2, "text"
    print("  ✓ textvalidationtext")
    print("  ✓ PASS")


def test_motion_patterns(device):
    """textobstacletext"""
    print("\n=== Test 8: text ===")
    from drone_renderer_dynamic import DynamicObstacle, MOTION_MODES
    from pytorch3d.utils import ico_sphere
    from pytorch3d.renderer import TexturesVertex

    sphere = ico_sphere(level=1, device=device)
    verts = sphere.verts_list()[0]
    sphere.textures = TexturesVertex(verts_features=torch.ones(1, verts.shape[0], 3, device=device))

    dt = 1/30
    n_steps = 60  # 2 comment

    for mode in MOTION_MODES:
        params = {}
        vel = torch.tensor([0.5, 0.0, 0.3], device=device)
        ang_vel = torch.tensor([0.0, 1.0, 0.0], device=device)

        if mode in ('sinusoidal', 'pendulum'):
            params = {'amplitude': 1.5, 'frequency': 0.5, 'phase': 0.0}
        elif mode in ('circular', 'figure8'):
            params = {
                'plane_u': torch.tensor([1.0, 0.0, 0.0], device=device),
                'plane_v': torch.tensor([0.0, 0.0, 1.0], device=device),
                'frequency': 0.3,
            }
            if mode == 'circular':
                params['radius'] = 1.0
            else:
                params['amplitude_u'] = 1.0
                params['amplitude_v'] = 0.5

        obs = DynamicObstacle(
            mesh=sphere, position=torch.zeros(3, device=device),
            velocity=vel, angular_velocity=ang_vel, scale=0.5,
            num_pcd_samples=100, device=device,
            motion_mode=mode, motion_params=params,
        )

        positions = [obs.position.clone()]
        for _ in range(n_steps):
            obs.step(dt)
            positions.append(obs.position.clone())

        p_start = positions[0]
        # comment（comment）
        max_disp = max((p - p_start).norm().item() for p in positions[1:])

        if mode == 'static':
            assert max_disp < 1e-5, f"static text, text{max_disp}"
        else:
            assert max_disp > 0.01, f"{mode} text, text{max_disp}"

        # comment
        m = obs.get_transformed_mesh()
        assert m.verts_packed().shape[0] > 0
        pcd = obs.get_transformed_pcd()
        assert pcd.shape == (1, 100, 3)

        print(f"  {mode:12s}: text={max_disp:.3f}m, mesh verts={m.verts_packed().shape[0]}")

    print("  ✓ PASS")


def test_randomize_with_all_shapes(device):
    """text randomize_dynamic_obstacles text"""
    print("\n=== Test 9: text+text ===")
    from drone_env import DroneSimulator

    env = DroneSimulator(
        batch_size=2, dt=1/15,
        mesh_path='./data/sample/sample.obj',
        image_size=(48, 64), focal_length=50.0,
        device=device, num_samples=1000, subdivide_times=0,
        enable_dynamic_obstacles=True,
        num_dynamic_obstacles_range=(8, 8),
        dynamic_obstacle_speed_range=(-1.0, 1.0),
        dynamic_obstacle_scale_range=(0.2, 0.6),
    )
    env.reset()

    # comment，validationcomment
    all_modes_seen = set()
    for ep in range(5):
        env.randomize_dynamic_obstacles(arena_range=5.0)
        assert len(env._dynamic_obstacles) == 8
        for obs in env._dynamic_obstacles:
            all_modes_seen.add(obs.motion_mode)

        # comment
        _, depth = env.render(camera_pitch=10.0, return_tensor=True, return_rgb=False, return_depth=True)
        assert depth.shape == (2, 48, 64)

        # comment
        for _ in range(10):
            env.step(
                act_cmd=torch.zeros(2, 3, device=device),
                target_pos_vector=torch.ones(2, 3, device=device),
                dt=1/15,
            )

    print(f"  5 episodes, text: {all_modes_seen}")
    assert len(all_modes_seen) >= 3, f"text3text, text{len(all_modes_seen)}"
    print(f"  text: {len(env._base_mesh_cache)} text")
    print("  ✓ PASS")


def main():
    args = parse_args()
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    test_renderer_dynamic_meshes(device)
    test_variant_proxy(device)
    test_drone_mesh_rendering(device)
    test_dynamic_obstacles(device)
    test_combined_vec_to_nearest(device)
    test_loss_inter_drone(device)
    test_base_model_loading(device)
    test_motion_patterns(device)
    test_randomize_with_all_shapes(device)

    print("\n" + "=" * 50)
    print("  text ✓")
    print("=" * 50)


if __name__ == '__main__':
    main()
