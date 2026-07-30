#!/usr/bin/env python3
"""
coordinate systemtextvalidationtext

textvalidation:
1. ROS ↔ OBJ ↔ PT3D text
2. build_cam_mount_R text (pitch/roll/yaw)
3. transform_rot_ros2pt3d text _compute_drone_verts text
4. compute_view_matrix textvalidation
5. KNN text
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
torch.set_printoptions(precision=6, sci_mode=False)

from drone_renderer import (
    transform_pos_ros2pt3d, transform_rot_ros2pt3d,
    build_cam_mount_R, hfov_to_focal,
)
from scene_generator import obj_to_ros, ros_to_obj

PASS = 0
FAIL = 0

def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ✓ {name}")
    else:
        FAIL += 1
        print(f"  ✗ {name}  ← FAIL {detail}")

def allclose(a, b, atol=1e-5):
    return torch.allclose(a.float(), b.float(), atol=atol)


# ======================================================================
print("=" * 70)
print("TEST 1: positiontext ROS ↔ OBJ ↔ PT3D")
print("=" * 70)

# ROS → PT3D: (x,y,z) → (-x, z, y)
p_ros = torch.tensor([1.0, 2.0, 3.0])
p_pt3d = transform_pos_ros2pt3d(p_ros)
check("ROS→PT3D: (1,2,3)→(-1,3,2)", allclose(p_pt3d, torch.tensor([-1.0, 3.0, 2.0])))

# OBJ → ROS: same formula (x,y,z) → (-x, z, y)
p_obj = torch.tensor([1.0, 2.0, 3.0])
p_ros_from_obj = obj_to_ros(p_obj)
check("OBJ→ROS: (1,2,3)→(-1,3,2)", allclose(p_ros_from_obj, torch.tensor([-1.0, 3.0, 2.0])))

# ros_to_obj is the same function (involution)
check("ros_to_obj is obj_to_ros (text)", ros_to_obj is obj_to_ros)

# Involution: apply twice = identity
p_roundtrip = obj_to_ros(obj_to_ros(p_obj))
check("OBJ→ROS→OBJ text: f(f(x))=x", allclose(p_roundtrip, p_obj))

# OBJ→ROS→PT3D = identity (OBJ coords = PT3D coords)
p_obj_orig = torch.tensor([5.0, -3.0, 7.0])
p_via_ros = obj_to_ros(p_obj_orig)    # OBJ → ROS
p_via_pt3d = transform_pos_ros2pt3d(p_via_ros)  # ROS → PT3D
check("OBJ→ROS→PT3D = identity (OBJtext=PT3Dtext)", allclose(p_via_pt3d, p_obj_orig))

# Batch test
p_batch = torch.randn(16, 3)
p_rt = transform_pos_ros2pt3d(transform_pos_ros2pt3d(p_batch))
# ROS→PT3D→ROS? Not the same function. ROS→PT3D = (-x,z,y), PT3D→ROS = ?
# Actually transform_pos_ros2pt3d applied twice:
# (x,y,z) → (-x,z,y) → (x,y,z)? No: (-x,z,y) → (x,y,z)? 
# f(f(x,y,z)) = f(-x,z,y) = (x,y,z). YES, it's self-inverse too!
check("transform_pos_ros2pt3d text (batch)", allclose(p_rt, p_batch))

# Semantic checks
print("\n  textvalidation:")
# ROS: +X=East, +Y=North, +Z=Up
# PT3D: +X=Left(West), +Y=Up, +Z=North
p_east = torch.tensor([1., 0., 0.])  # ROS East
check("ROS East → PT3D West(-X)", allclose(transform_pos_ros2pt3d(p_east), torch.tensor([-1., 0., 0.])))
p_north = torch.tensor([0., 1., 0.])  # ROS North
check("ROS North → PT3D North(+Z)", allclose(transform_pos_ros2pt3d(p_north), torch.tensor([0., 0., 1.])))
p_up = torch.tensor([0., 0., 1.])  # ROS Up
check("ROS Up → PT3D Up(+Y)", allclose(transform_pos_ros2pt3d(p_up), torch.tensor([0., 1., 0.])))


# ======================================================================
print("\n" + "=" * 70)
print("TEST 2: text transform_rot_ros2pt3d")
print("=" * 70)

# Identity rotation
R_id = torch.eye(3).unsqueeze(0)
R_pt3d_id = transform_rot_ros2pt3d(R_id)
check("identitytext: R^T R = I", allclose(R_pt3d_id[0].T @ R_pt3d_id[0], torch.eye(3)))

# comment R_pt3d comment
M = torch.tensor([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
R_ros_test = torch.randn(1, 3, 3)
# comment R_ros_test comment (QRcomment)
R_ros_test, _ = torch.linalg.qr(R_ros_test)
R_pt3d_test = transform_rot_ros2pt3d(R_ros_test)
R_expected = M @ R_ros_test[0]  # columns = M applied to each column of R
check("transform_rot = M @ R_ros (text)",
      allclose(R_pt3d_test[0], R_expected))
check("text", allclose(R_pt3d_test[0].T @ R_pt3d_test[0], torch.eye(3)))

# commentvalidation: _compute_drone_verts comment R_pt3d.transpose
# v_world_pt3d = v_body @ R_pt3d^T + p_pt3d
# comment v_world_pt3d = v_body @ (M @ R_ros)^T + p_pt3d
#                     = v_body @ R_ros^T @ M^T + p_pt3d
# comment M = M^T, comment = v_body @ R_ros^T @ M + p_pt3d
# = ROS_to_PT3D(R_ros @ v_body^col) ... let's verify
print("\n  validation v_body @ R_pt3d^T = transform_pos(R_ros @ v_body):")
R_ros = torch.randn(1, 3, 3)
R_ros, _ = torch.linalg.qr(R_ros)  # comment
R_pt3d = transform_rot_ros2pt3d(R_ros)
v_body = torch.randn(1, 3)

# Method 1: _compute_drone_verts comment
v_world_1 = v_body @ R_pt3d.squeeze(0).T

# Method 2: comment
v_world_ros = (R_ros.squeeze(0) @ v_body.squeeze(0).unsqueeze(-1)).squeeze(-1)
v_world_2 = transform_pos_ros2pt3d(v_world_ros)

check("v_body @ R_pt3d^T == transform_pos(R_ros @ v_body)", allclose(v_world_1, v_world_2.unsqueeze(0)))


# commentvalidation: dronecomment (body X = world +Y in ROS)
print("\n  text: dronetext (body X → ROS +Y → PT3D +Z):")
# R_ros: columns = [body_X_in_world, body_Y_in_world, body_Z_in_world]
# Body X (forward) → World +Y (north)
# Body Y (left) → World -X (west)
# Body Z (up) → World +Z (up)
R_ros_north = torch.tensor([[[0., -1., 0.],
                              [1.,  0., 0.],
                              [0.,  0., 1.]]])
R_pt3d_north = transform_rot_ros2pt3d(R_ros_north)

v_fwd_body = torch.tensor([[1., 0., 0.]])  # body forward
v_fwd_pt3d = v_fwd_body @ R_pt3d_north.squeeze(0).T
# Expected: forward in ROS = +Y = north → in PT3D = +Z
check("body forward → PT3D +Z (north)", allclose(v_fwd_pt3d, torch.tensor([[0., 0., 1.]])))

v_up_body = torch.tensor([[0., 0., 1.]])  # body up
v_up_pt3d = v_up_body @ R_pt3d_north.squeeze(0).T
# Expected: up in ROS = +Z → in PT3D = +Y
check("body up → PT3D +Y (up)", allclose(v_up_pt3d, torch.tensor([[0., 1., 0.]])))


# ======================================================================
print("\n" + "=" * 70)
print("TEST 3: build_cam_mount_R textvalidation")
print("=" * 70)

# comment FLU commentcoordinate systemcomment: X=comment, Y=comment, Z=comment
# forward_canonical = [1, 0, 0]
# up_canonical      = [0, 0, 1]

fwd = torch.tensor([1., 0., 0.]).view(3, 1)
up  = torch.tensor([0., 0., 1.]).view(3, 1)

# --- Pitch ---
# comment CUDA comment: R_cam comment = commentoptical axis
# R_cam @ [1,0,0] = commentoptical axiscomment
# comment R_cam comment build_cam_mount_R comment
pitch_10 = build_cam_mount_R(pitch_deg=10.0)
look_dir = (pitch_10[0] @ fwd).squeeze()
print(f"  pitch=+10°: optical axistext(body) = [{look_dir[0]:.4f}, {look_dir[1]:.4f}, {look_dir[2]:.4f}]")
check("pitch=+10°: optical axistextZtext (text)",
      look_dir[2] > 0,
      f"z={look_dir[2].item():.4f}")

pitch_neg = build_cam_mount_R(pitch_deg=-10.0)
look_neg = (pitch_neg[0] @ fwd).squeeze()
check("pitch=-10°: optical axistextZtext (text)",
      look_neg[2] < 0,
      f"z={look_neg[2].item():.4f}")

# comment: comment R_cam comment
import math
alpha = 10.0 * math.pi / 180
ref_R_cam = torch.tensor([
    [math.cos(alpha), 0, -math.sin(alpha)],
    [0, 1, 0],
    [math.sin(alpha), 0, math.cos(alpha)],
])
our_R_mount = build_cam_mount_R(pitch_deg=10.0)[0]
check("build_cam_mount_R(pitch=10) == text R_cam(10°)",
      allclose(our_R_mount, ref_R_cam))

# comment: cam_angle=10 → commentoptical axiscomment10°
# comment CUDA kernel: ray at center pixel = R_cam @ [1,0,0]
# = [cos(10°), 0, sin(10°)] → comment10°
# comment
print(f"\n  text: pitch=+10° → text10° (text cam_angle=10 text)")
print(f"  text CUDA kernel text: ray = R_cam @ [1,0,0] = [cos(α), 0, sin(α)]")
print(f"  text pitch text = text (text), text pitch text = text (text)")

# --- Roll ---
print()
roll_10 = build_cam_mount_R(roll_deg=10.0)
up_rolled = (roll_10[0] @ up).squeeze()
print(f"  roll=+10°: uptext(body) = [{up_rolled[0]:.4f}, {up_rolled[1]:.4f}, {up_rolled[2]:.4f}]")
# roll>0 → Rx(-roll) → upcommentYcomment (commentFLUcommentY=comment, -Y=comment)
# comment up comment → comment
check("roll=+10°: uptextYtext (text)",
      up_rolled[1] > 0,
      f"y={up_rolled[1].item():.4f}")

# --- Yaw ---
yaw_10 = build_cam_mount_R(yaw_deg=10.0)
look_yawed = (yaw_10[0] @ fwd).squeeze()
print(f"  yaw=+10°: optical axistext(body) = [{look_yawed[0]:.4f}, {look_yawed[1]:.4f}, {look_yawed[2]:.4f}]")
# yaw>0 → Rz(yaw) → forwardcommentXYcomment-Ycomment (commentFLUcomment-Y=comment)
# comment
check("yaw=+10°: optical axistextYtext (text)",
      look_yawed[1] > 0,
      f"y={look_yawed[1].item():.4f}")


# ======================================================================
print("\n" + "=" * 70)
print("TEST 4: compute_view_matrix textvalidation")
print("=" * 70)

from drone_renderer import DroneRenderer

# comment
mesh_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "data", "sample", "sample4.obj")
if os.path.exists(mesh_path):
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    renderer = DroneRenderer(
        mesh_path=mesh_path,
        device=device,
        image_size=(48, 64),
        focal_length=32.0,
        num_samples=100,
        subdivide_times=0,
    )

    B = 1
    # comment, comment(+Y)
    p_ros = torch.tensor([[0., 0., 5.]], device=device)  # comment5m
    R_ros = torch.eye(3, device=device).unsqueeze(0)     # comment(identity→body X=ROS +X=east)

    # comment pitch comment (cam forward = body forward = ROS +X east)
    R_view_0, T_view_0 = renderer.compute_view_matrix(
        p_ros=p_ros, R_ros=R_ros,
        cam_mount_R=build_cam_mount_R(pitch_deg=0.0, device=device),
        cam_offset_body=torch.zeros(3, device=device),
    )

    # validation: R_view comment PT3D comment Z comment East comment (comment)
    # PyTorch3D comment: Z = comment (into screen)
    # comment East = ROS +X = PT3D -X
    # comment look_at_view_transform comment
    # comment: R_view comment World-to-View comment, comment View-to-World
    print(f"  pitch=0°, text:")
    print(f"    R_view:\n{R_view_0[0].cpu()}")
    print(f"    T_view: {T_view_0[0].cpu()}")

    # commentvalidation: comment pitch comment, comment
    R_view_up, T_view_up = renderer.compute_view_matrix(
        p_ros=p_ros, R_ros=R_ros,
        cam_mount_R=build_cam_mount_R(pitch_deg=30.0, device=device),
        cam_offset_body=torch.zeros(3, device=device),
    )
    R_view_dn, T_view_dn = renderer.compute_view_matrix(
        p_ros=p_ros, R_ros=R_ros,
        cam_mount_R=build_cam_mount_R(pitch_deg=-30.0, device=device),
        cam_offset_body=torch.zeros(3, device=device),
    )

    # View-to-World: R_v2w = R_view^T (comment R_view comment)
    # comment (View +Z) comment: R_v2w @ [0,0,1]^T = R_view^T @ [0,0,1]^T = R_view comment3comment
    cam_fwd_0_pt3d = R_view_0[0, :, 2].cpu()
    cam_fwd_up_pt3d = R_view_up[0, :, 2].cpu()
    cam_fwd_dn_pt3d = R_view_dn[0, :, 2].cpu()
    print(f"\n  text(View+Z)textPT3Dtext:")
    print(f"    pitch=0°:   {cam_fwd_0_pt3d}")
    print(f"    pitch=+30°: {cam_fwd_up_pt3d}")
    print(f"    pitch=-30°: {cam_fwd_dn_pt3d}")

    # PT3D Y comment = Up, comment cam_fwd comment Y comment → comment
    check("pitch=+30°text0°text (PT3D Ytext)",
          cam_fwd_up_pt3d[1] > cam_fwd_0_pt3d[1],
          f"Y: {cam_fwd_up_pt3d[1]:.4f} vs {cam_fwd_0_pt3d[1]:.4f}")

    check("pitch=-30°text0°text (PT3D Ytext)",
          cam_fwd_dn_pt3d[1] < cam_fwd_0_pt3d[1],
          f"Y: {cam_fwd_dn_pt3d[1]:.4f} vs {cam_fwd_0_pt3d[1]:.4f}")

    # comment: pitch=+30 comment30°comment
    # commentPT3Dcomment: forward = comment = -X, up = +Y
    # 30°comment: forward comment = cos(30°) ≈ 0.866 → along -X
    #           up comment = sin(30°) = 0.5 → along +Y
    check("pitch=+30°text: Ytext ≈ sin(30°)=0.5",
          abs(cam_fwd_up_pt3d[1].item() - 0.5) < 0.05,
          f"Y={cam_fwd_up_pt3d[1].item():.4f}, expected~0.5")
else:
    print("  text (mesh text)")


# ======================================================================
print("\n" + "=" * 70)
print("TEST 5: KNN text")
print("=" * 70)

# validation: comment ros_to_obj commentposition comment OBJ comment KNN comment,
# comment obj_to_ros comment ROS comment

# comment
v_ros = torch.tensor([2., 3., 1.])
v_obj = ros_to_obj(v_ros)
v_back = obj_to_ros(v_obj)
check("ros→obj→ros text", allclose(v_back, v_ros))

# distancecomment: ||v||_ros == ||ros_to_obj(v)||_obj
# comment, L2comment
v_test = torch.randn(100, 3)
v_transformed = ros_to_obj(v_test)
norms_orig = v_test.norm(dim=-1)
norms_trans = v_transformed.norm(dim=-1)
check("ROS→OBJ distancetext (L2text)", allclose(norms_orig, norms_trans))

# comment:
# comment OBJ comment, comment p_obj comment nn_obj comment vec_obj = nn_obj - p_obj
# comment ROS: vec_ros = obj_to_ros(vec_obj)
# comment: obj_to_ros(nn_obj) - obj_to_ros(p_obj)
# (comment)
p = torch.randn(3)
nn = torch.randn(3)
vec_direct = obj_to_ros(nn - p)
vec_indirect = obj_to_ros(nn) - obj_to_ros(p)
check("text: f(a-b) = f(a)-f(b)", allclose(vec_direct, vec_indirect))


# ======================================================================
print("\n" + "=" * 70)
print("TEST 6: OBJ→Body textvalidation")
print("=" * 70)

# comment: centered[:, [0, 2, 1]] * [1, -1, 1]
# OBJ Y-up → ROS body FLU comment

transform_mat = torch.tensor([[1., 0., 0.],
                               [0., 0., -1.],
                               [0., 1., 0.]])
# validation: OBJ Y-up comment → body Z-up
obj_up = torch.tensor([0., 1., 0.])
body_result = transform_mat @ obj_up  # comment [0, 0, 1] = body up
check("OBJ Y-up → body Z-up", allclose(body_result, torch.tensor([0., 0., 1.])))

# OBJ X → body X (comment)
obj_x = torch.tensor([1., 0., 0.])
body_x = transform_mat @ obj_x
check("OBJ X → body X (text)", allclose(body_x, torch.tensor([1., 0., 0.])))

# OBJ Z (toward viewer / out of screen) → body -Y
obj_z = torch.tensor([0., 0., 1.])
body_z = transform_mat @ obj_z
check("OBJ Z → body [0, -1, 0]", allclose(body_z, torch.tensor([0., -1., 0.])))

print(f"\n  OBJ→Body text (Rx(+90°)):") 
print(f"    body_X = obj_X (text)")
print(f"    body_Y = -obj_Z (OBJ text → text)")
print(f"    body_Z = obj_Y (OBJ text → text)")
print(f"  text: text body_X=text text OBJ modeltext")

# comment = +1 (comment)
det = torch.linalg.det(transform_mat)
check("OBJ→Body text = +1 (text)", abs(det.item() - 1.0) < 1e-6,
      f"det={det.item():.6f}")


# ======================================================================
print("\n" + "=" * 70)
print("TEST 7: text vs text")
print("=" * 70)

# comment "pitch > 0 → comment（comment）"
# comment: pitch > 0 → comment
# validation:
R_pitch30 = build_cam_mount_R(pitch_deg=30.0)
look = (R_pitch30[0] @ fwd).squeeze()
print(f"  build_cam_mount_R(pitch=30°) @ [1,0,0] = [{look[0]:.4f}, {look[1]:.4f}, {look[2]:.4f}]")
print(f"  Ztext = {look[2]:.4f} > 0 → text (text!)")
check("text: textpitchtext(text), text(text)",
      look[2] > 0,
      f"z_component={look[2]:.4f}")

# comment
print(f"\n  text:")
print(f"  text cam_angle=10 → R_cam text build_cam_mount_R(pitch=10) text")
print(f"  text CUDA text = R_cam @ [1,0,0] = [cos(α),0,sin(α)]")
print(f"  sin(α)>0 → text → text cam_angle=10 text10°")
print(f"  text: text(text), text")


# ======================================================================
print("\n" + "=" * 70)
print(f"SUMMARY: {PASS} passed, {FAIL} failed")
print("=" * 70)
if FAIL > 0:
    print("text, text!")
    sys.exit(1)
else:
    print("textcoordinate systemvalidationtext!")
