#!/usr/bin/env python3
"""
textvalidationtext：validationtext。

text：
  1. numpy texttrainingtext（drone_env, drone_renderer, drone_renderer_dynamic, scene_generator）
  2. DynamicObstacle text list/tensor text position/velocity（torch.as_tensor text）
  3. DroneRenderer text _fwd_canonical / _up_canonical text
  4. DroneLoss.forward text new_tensor text torch.tensor(0.0)
  5. drone_dynamics text uz.clone() text
  6. add_primitive_obstacle text base_model OBJ text
  7. randomize_dynamic_obstacles text torch text
  8. scene_generator text numpy text
    9. scene_generator text Python random/math
 10. train.py text model_type text，train_adaptive.py text

text:
  conda run -n pytorch python testscript/test_audit_fixes.py
  conda run -n pytorch python testscript/test_audit_fixes.py --gpu 1   # comment GPU1
"""

import sys
import os
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import torch


def test_no_numpy_in_hot_modules():
    """validation drone_renderer, drone_renderer_dynamic, drone_dynamics, loss text numpy text"""
    import drone_renderer
    import drone_renderer_dynamic
    import drone_dynamics
    import loss

    for mod_name, mod in [
        ('drone_renderer', drone_renderer),
        ('drone_renderer_dynamic', drone_renderer_dynamic),
        ('drone_dynamics', drone_dynamics),
    ]:
        src = open(mod.__file__).read()
        assert 'import numpy' not in src, f"{mod_name} textincludes numpy text"

    # scene_generator comment numpy
    import scene_generator
    src = open(scene_generator.__file__).read()
    assert 'import numpy' not in src, "scene_generator textincludes numpy text"

    print("[PASS] text numpy text")


def test_renderer_cached_vectors(device):
    """validation DroneRenderer text canonical text"""
    from drone_renderer import DroneRenderer
    r = DroneRenderer(
        mesh_path='./data/base_model/drone.obj',
        image_size=(64, 64),
        device=device,
    )
    assert hasattr(r, '_fwd_canonical'), "text _fwd_canonical"
    assert hasattr(r, '_up_canonical'), "text _up_canonical"
    assert r._fwd_canonical.device == device
    assert r._up_canonical.device == device
    print("[PASS] DroneRenderer text canonical textvalidationtext")


def test_dynamic_obstacle_accepts_list(device):
    """validation DynamicObstacle text Python list text position/velocity"""
    from drone_renderer_dynamic import DynamicSceneRenderer
    dsr = DynamicSceneRenderer(
        static_mesh_path='./data/base_model/drone.obj',
        device=device, image_size=(64, 64),
    )
    # comment list（comment AttributeError: 'list' object has no attribute 'to'）
    idx = dsr.add_primitive_obstacle(
        primitive_type='cube',
        position=[1.0, 2.0, 3.0],
        velocity=[0.1, 0.0, 0.0],
        scale=0.5,
    )
    obs = dsr.dynamic_obstacles[idx]
    assert obs.position.device == device
    assert obs.velocity.device == device
    assert obs.position.shape == (3,)
    print("[PASS] DynamicObstacle text list text")


def test_primitive_obstacle_from_obj(device):
    """validation add_primitive_obstacle text base_model OBJ text（text）"""
    from drone_renderer_dynamic import DynamicSceneRenderer
    dsr = DynamicSceneRenderer(
        static_mesh_path='./data/base_model/drone.obj',
        device=device, image_size=(64, 64),
    )
    shapes = ['sphere', 'cube', 'cylinder', 'cone', 'torus']
    for shape in shapes:
        dsr.add_primitive_obstacle(
            primitive_type=shape,
            position=[0.0, 0.0, 1.0],
            scale=0.3,
        )
    assert len(dsr.dynamic_obstacles) == len(shapes)
    print(f"[PASS] {len(shapes)} text OBJ text")


def test_randomize_dynamic_obstacles_torch_only(device):
    """validation randomize_dynamic_obstacles text torch text（text numpy）"""
    from drone_env import DroneSimulator
    from scene_generator import SceneGenerator
    sg = SceneGenerator(primitive_dir='./data/base_model', device=device, seed=0)
    sim = DroneSimulator(
        batch_size=2, device=device, scene_generator=sg,
        mesh_path='./data/base_model/drone.obj', image_size=(64, 64),
        enable_random_scene=True,
    )
    # comment torch seed controlcomment
    torch.manual_seed(42)
    sim.randomize_dynamic_obstacles(arena_range=6.0)
    n1 = len(sim._dynamic_obstacles)

    torch.manual_seed(42)
    sim.randomize_dynamic_obstacles(arena_range=6.0)
    n2 = len(sim._dynamic_obstacles)

    assert n1 == n2, f"text seed textobstacletext: {n1} vs {n2}"
    assert n1 > 0, "textobstacle"
    # commentobstaclecomment
    for obs in sim._dynamic_obstacles:
        assert obs.position.device == device
    print(f"[PASS] randomize_dynamic_obstacles text torch text (n={n1}), seed text")


def test_loss_no_torch_tensor_fallback(device):
    """validation DroneLoss text new_tensor text torch.tensor(0.0)"""
    import loss as loss_mod
    src = open(loss_mod.__file__).read()
    # comment forward comment torch.tensor(0.0
    # （comment __init__ comment）
    lines = src.split('\n')
    in_forward = False
    for i, line in enumerate(lines):
        if 'def forward(' in line:
            in_forward = True
        elif in_forward and line.strip().startswith('def '):
            in_forward = False
        if in_forward and 'torch.tensor(0.0' in line:
            raise AssertionError(f"loss.py text {i+1} text: forward text torch.tensor(0.0)")
    print("[PASS] DroneLoss.forward text new_tensor (text torch.tensor(0.0))")


def test_dynamics_no_redundant_clone():
    """validation drone_dynamics.py text uz.clone()"""
    import drone_dynamics
    src = open(drone_dynamics.__file__).read()
    assert 'uz_safe = uz.clone()' not in src, "drone_dynamics text uz.clone()"
    print("[PASS] drone_dynamics text uz.clone()")


def test_scene_generator_torch_random_only():
    """validation scene_generator text Python random/math"""
    import scene_generator
    src = open(scene_generator.__file__).read()
    assert 'import random' not in src, "scene_generator text Python random"
    assert 'from math import' not in src, "scene_generator text math"
    print("[PASS] scene_generator text torch text")


def test_scene_generator_generate_smoke(device):
    """validation SceneGenerator.generate() textscene"""
    from scene_generator import SceneGenerator

    sg = SceneGenerator(
        device=device,
        primitive_dir='./data/base_model',
        num_obstacles_range=(6, 6),
        seed=123,
    )
    scene_mesh, obstacle_info = sg.generate()
    assert scene_mesh.verts_packed().shape[0] > 0, "textscenetext0"
    assert len(obstacle_info) == 6, f"obstacletext6, text{len(obstacle_info)}"
    print("[PASS] SceneGenerator.generate() text")


def test_train_entrypoints_unified():
    """validation train.py text model_type，train_adaptive.py text"""
    train_src = open(PROJECT_ROOT / 'train.py').read()
    adaptive_src = open(PROJECT_ROOT / 'train_adaptive.py').read()
    assert '--model_type' in train_src, "train.py text --model_type text"
    assert 'Model_adaptive' in train_src, "train.py text Model_adaptive"
    assert ('model_type' in adaptive_src and 'adaptive' in adaptive_src), \
        "train_adaptive.py text adaptive model"
    print("[PASS] texttrainingtext adaptive textvalidationtext")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    device = torch.device(f'cuda:{args.gpu}')

    print("=" * 60)
    print(f"textvalidation  (device={device})")
    print("=" * 60)

    tests = [
        test_no_numpy_in_hot_modules,
        lambda: test_renderer_cached_vectors(device),
        lambda: test_dynamic_obstacle_accepts_list(device),
        lambda: test_primitive_obstacle_from_obj(device),
        lambda: test_randomize_dynamic_obstacles_torch_only(device),
        lambda: test_loss_no_torch_tensor_fallback(device),
        test_dynamics_no_redundant_clone,
        test_scene_generator_torch_random_only,
        lambda: test_scene_generator_generate_smoke(device),
        test_train_entrypoints_unified,
    ]

    passed = 0
    failed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"[FAIL] {e}")
            failed += 1

    print("\n" + "=" * 60)
    print(f"result: {passed} text, {failed} text")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)


if __name__ == '__main__':
    main()
