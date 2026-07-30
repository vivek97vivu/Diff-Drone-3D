"""
LiDAR sensorModule Verification Test

Test contents:
  1. setup() textexpectedtext
  2. depth_to_range_image text
  3. text(-1) text
  4. text cos(θ) textoptical axistext ≈ 1、edgetext > 0
  5. point cloudtext
  6. preprocess text
  7. text Model_lidar / Model_fusion text
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from lidar_sensor import LiDARSensor
from model import Model_lidar, Model_fusion, Model_bigger


def test_basic_shapes():
    """textDimension verification"""
    print(">>> test_basic_shapes")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, H, W = 4, 48, 64
    focal = 38.5

    lidar = LiDARSensor(num_beams=16, points_per_beam=64,
                        max_range=24.0, min_range=0.3, device=device)
    lidar.setup(focal_length=focal, image_height=H, image_width=W)

    # comment: comment 5m comment
    depth = torch.full((B, H, W), 5.0, device=device)

    range_img = lidar.depth_to_range_image(depth)
    assert range_img.shape == (B, 16, 64), f"shape mismatch: {range_img.shape}"
    print(f"  range_img shape: {range_img.shape}")
    print(f"  range min={range_img.min():.3f} max={range_img.max():.3f}")

    # optical axiscomment range ≈ depth (cos ≈ 1)
    center_val = range_img[0, 8, 32].item()
    assert abs(center_val - 5.0) < 0.5, f"optical axistext range={center_val}, text≈5.0"
    print(f"  optical axis range={center_val:.3f} (text≈5.0)")

    # edgecomment range > depth (cos < 1)
    edge_val = range_img[0, 0, 0].item()
    assert edge_val > 5.0, f"edge range={edge_val} text > 5.0"
    print(f"  edge range={edge_val:.3f} (> 5.0 ✓)")

    print("  PASS\n")


def test_background_propagation():
    """text(-1)text"""
    print(">>> test_background_propagation")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, H, W = 2, 48, 64
    focal = 38.5

    lidar = LiDARSensor(device=device)
    lidar.setup(focal_length=focal, image_height=H, image_width=W)

    depth = torch.full((B, H, W), -1.0, device=device)  # full background
    range_img = lidar.depth_to_range_image(depth)
    assert (range_img == -1.0).all(), "full background depth text -1 range"
    print("  full background → text -1 ✓")

    # half background
    depth2 = torch.full((B, H, W), 5.0, device=device)
    depth2[:, :H//2, :] = -1.0                # comment
    range_img2 = lidar.depth_to_range_image(depth2)
    n_invalid = (range_img2 < 0).sum().item()
    n_total = range_img2.numel()
    print(f"  half background: {n_invalid}/{n_total} text")
    assert 0 < n_invalid < n_total
    print("  PASS\n")


def test_point_cloud():
    """point cloudOutput verification"""
    print(">>> test_point_cloud")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, H, W = 2, 48, 64
    focal = 38.5

    lidar = LiDARSensor(num_beams=8, points_per_beam=32, device=device)
    lidar.setup(focal_length=focal, image_height=H, image_width=W)

    depth = torch.full((B, H, W), 3.0, device=device)
    pc = lidar.depth_to_point_cloud(depth)
    assert pc.shape == (B, 8 * 32, 3), f"point cloudtext: {pc.shape}"
    # comment ≈ 3m (range ≈ 3 / cos(θ))
    dist = pc.norm(dim=-1)
    valid = dist > 0
    assert valid.any(), "text"
    min_d = dist[valid].min().item()
    max_d = dist[valid].max().item()
    print(f"  text: [{min_d:.2f}, {max_d:.2f}]")
    assert min_d >= 2.5 and max_d <= 6.0, "distancetext"
    print("  PASS\n")


def test_preprocess():
    """preprocess Output verification"""
    print(">>> test_preprocess")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, H, W = 4, 48, 64
    focal = 38.5

    lidar = LiDARSensor(device=device)
    lidar.setup(focal_length=focal, image_height=H, image_width=W)

    depth = torch.rand(B, H, W, device=device) * 20 + 0.5  # [0.5, 20.5]
    range_img = lidar.depth_to_range_image(depth)
    x = lidar.preprocess(range_img)
    assert x.shape == (B, 1, 16, 64), f"preprocess shape: {x.shape}"
    # inverse distance: 3/0.3 - 0.6 = 9.4 (comment), 3/24 - 0.6 = -0.475 (comment)
    print(f"  text: [{x.min():.3f}, {x.max():.3f}]")
    print("  PASS\n")


def test_model_lidar():
    """Model_lidar text"""
    print(">>> test_model_lidar")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B = 4

    lidar = LiDARSensor(device=device)
    lidar.setup(focal_length=38.5, image_height=48, image_width=64)

    model = Model_lidar(dim_obs=10, dim_action=6).to(device)

    depth = torch.rand(B, 48, 64, device=device) * 20 + 0.5
    range_img = lidar.depth_to_range_image(depth)
    x = lidar.preprocess(range_img)

    state = torch.randn(B, 10, device=device)
    act, feat, hx = model(x, state, None)
    assert act.shape == (B, 6), f"action shape: {act.shape}"
    print(f"  act shape: {act.shape}, feat: {feat.shape}, hx: {hx.shape}")
    print("  PASS\n")


def test_model_fusion():
    """Model_fusion text"""
    print(">>> test_model_fusion")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B = 4

    lidar = LiDARSensor(device=device)
    lidar.setup(focal_length=38.5, image_height=48, image_width=64)

    model = Model_fusion(dim_obs=10, dim_action=6).to(device)

    depth = torch.rand(B, 48, 64, device=device) * 20 + 0.5

    # comment (comment preprocess_depth_for_model comment)
    from navigation_utils import preprocess_depth_for_model
    x_depth = preprocess_depth_for_model(depth, 0.3, 24.0)

    # LiDAR comment
    range_img = lidar.depth_to_range_image(depth)
    x_lidar = lidar.preprocess(range_img)

    state = torch.randn(B, 10, device=device)
    act, feat, hx = model(x_depth, x_lidar, state, None)
    assert act.shape == (B, 6), f"fusion action shape: {act.shape}"
    print(f"  act shape: {act.shape}, feat: {feat.shape}")
    print("  PASS\n")


def test_cos_correction_monotonicity():
    """textedgetext1"""
    print(">>> test_cos_correction_monotonicity")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    lidar = LiDARSensor(device=device)
    lidar.setup(focal_length=38.5, image_height=48, image_width=64)

    cos_corr = lidar._cos_correction.squeeze(0)  # (V, H_l)
    center_cos = cos_corr[8, 32].item()          # optical axiscomment
    corner_cos = cos_corr[0, 0].item()            # comment

    print(f"  cos(optical axis)={center_cos:.4f}  cos(text)={corner_cos:.4f}")
    # optical axiscomment cos≈1, comment cos<1 → 1/cos > 1
    assert center_cos > corner_cos, "optical axistext cos text"
    assert abs(center_cos - 1.0) < 0.05, f"optical axis cos text≈1, got {center_cos}"
    assert corner_cos > 0.5, f"text cos text, got {corner_cos}"
    print("  PASS\n")


def test_param_count_comparison():
    """textmodeltext"""
    print(">>> text")
    models = {
        'Model_bigger (depth)': Model_bigger(dim_obs=10, dim_action=6),
        'Model_lidar':          Model_lidar(dim_obs=10, dim_action=6),
        'Model_fusion':         Model_fusion(dim_obs=10, dim_action=6),
    }
    for name, m in models.items():
        n = sum(p.numel() for p in m.parameters())
        print(f"  {name}: {n:,} params ({n/1024:.1f}K)")
    print()


if __name__ == '__main__':
    test_basic_shapes()
    test_background_propagation()
    test_point_cloud()
    test_preprocess()
    test_cos_correction_monotonicity()
    test_model_lidar()
    test_model_fusion()
    test_param_count_comparison()
    print("=== ALL TESTS PASSED ===")
