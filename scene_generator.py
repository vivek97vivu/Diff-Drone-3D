"""
Random Scene Generator Module

Provides random 3D scene composition functionality, randomly combining primitive geometries (spheres, cylinders, toruses, cones, etc.)
to generate training environments, alongside collision-safe spawn and target point sampling methods.

Design Concept:
- The reference project (DiffPhysDrone) implemented random scenes using parametric voxels/spheres/cylinders in CUDA.
- This project uses PyTorch3D mesh rendering, so scenes must be unified Meshes objects.
- All batch instances share the scene within an episode via mesh extension (extend(B)), so random scene generation per episode provides strong generalization.
- Ground floor is always present, and obstacles are randomly sampled and placed from a primitive library.
- Collision-safe spawn and target points are sampled using point cloud nearest-neighbor distance checks.

"""

import os
import torch
from pytorch3d.io import load_objs_as_meshes
from pytorch3d.structures import Meshes, join_meshes_as_scene
from pytorch3d.renderer import TexturesVertex
from pytorch3d.ops import sample_points_from_meshes


# ============================================================
# Mesh Decimation Utility
# ============================================================

def _decimate_mesh(mesh, target_faces, device=None):
    """
    Mesh decimation based on vertex clustering.

    Pure PyTorch implementation without external trimesh/open3d dependencies.
    Quantizes vertex positions onto a uniform grid, merges vertices within the same cell (using cell mean),
    and remaps faces while removing degenerate triangles.

    Used when loading primitives to pre-simplify high-poly meshes, reducing scene polygon count and rendering overhead.

    Args:
        mesh: Meshes object (single mesh)
        target_faces: Target face count
        device: Computation device

    Returns:
        Meshes: Simplified mesh preserving vertex color textures.
    """
    verts = mesh.verts_packed()           # (V, 3)
    faces = mesh.faces_packed()           # (F, 3)
    if device is None:
        device = verts.device

    num_faces = faces.shape[0]
    if num_faces <= target_faces:
        return mesh

    bbox_min = verts.min(0).values
    bbox_max = verts.max(0).values
    bbox_size = bbox_max - bbox_min
    bbox_size = bbox_size.clamp(min=1e-6)

    best_res = 4
    best_diff = float('inf')
    lo_res, hi_res = 3, 64

    for _ in range(16):
        mid_res = (lo_res + hi_res) // 2
        if mid_res <= lo_res:
            break
        cell_size = bbox_size / mid_res
        q = ((verts - bbox_min) / cell_size).long().clamp(max=mid_res - 1)
        keys = q[:, 0] * (mid_res * mid_res) + q[:, 1] * mid_res + q[:, 2]
        inv = keys.unique(return_inverse=True)[1]
        test_faces = inv[faces]
        valid = (test_faces[:, 0] != test_faces[:, 1]) & \
                (test_faces[:, 1] != test_faces[:, 2]) & \
                (test_faces[:, 0] != test_faces[:, 2])
        n_valid = valid.sum().item()
        diff = abs(n_valid - target_faces)
        if diff < best_diff:
            best_diff = diff
            best_res = mid_res
        if n_valid < target_faces:
            lo_res = mid_res
        else:
            hi_res = mid_res

    grid_res = best_res
    cell_size = bbox_size / grid_res

    quantized = ((verts - bbox_min) / cell_size).long().clamp(max=grid_res - 1)
    keys = quantized[:, 0] * (grid_res * grid_res) + quantized[:, 1] * grid_res + quantized[:, 2]

    unique_keys, inverse = keys.unique(return_inverse=True)
    num_new_verts = unique_keys.shape[0]

    new_verts = torch.zeros(num_new_verts, 3, device=device)
    counts = torch.zeros(num_new_verts, device=device)
    new_verts.scatter_add_(0, inverse.unsqueeze(-1).expand(-1, 3), verts)
    counts.scatter_add_(0, inverse, torch.ones(verts.shape[0], device=device))
    new_verts = new_verts / counts.unsqueeze(-1).clamp(min=1)

    has_texture = mesh.textures is not None
    new_colors = None
    if has_texture:
        try:
            vert_colors = mesh.textures.verts_features_packed()  # (V, C)
            new_colors = torch.zeros(num_new_verts, vert_colors.shape[1], device=device)
            new_colors.scatter_add_(0, inverse.unsqueeze(-1).expand(-1, vert_colors.shape[1]), vert_colors)
            new_colors = new_colors / counts.unsqueeze(-1).clamp(min=1)
        except Exception:
            new_colors = torch.ones(num_new_verts, 3, device=device)

    new_faces = inverse[faces]

    valid = (new_faces[:, 0] != new_faces[:, 1]) & \
            (new_faces[:, 1] != new_faces[:, 2]) & \
            (new_faces[:, 0] != new_faces[:, 2])
    new_faces = new_faces[valid]

    if new_faces.shape[0] > 0:
        sorted_faces, _ = new_faces.sort(dim=1)
        face_keys = sorted_faces[:, 0].long() * (num_new_verts + 1) ** 2 + \
                    sorted_faces[:, 1].long() * (num_new_verts + 1) + \
                    sorted_faces[:, 2].long()
        _, inv_idx, counts_f = face_keys.unique(return_inverse=True, return_counts=True)
        perm = torch.arange(new_faces.shape[0], device=device)
        first_occ = torch.full((counts_f.shape[0],), new_faces.shape[0], dtype=torch.long, device=device)
        first_occ.scatter_reduce_(0, inv_idx, perm, reduce='amin')
        new_faces = new_faces[first_occ]

    if new_faces.shape[0] == 0:
        return mesh

    used_verts = new_faces.unique()
    remap = torch.full((num_new_verts,), -1, dtype=torch.long, device=device)
    remap[used_verts] = torch.arange(used_verts.shape[0], device=device)
    new_verts = new_verts[used_verts]
    new_faces = remap[new_faces]

    if new_colors is not None:
        new_colors = new_colors[used_verts]
        textures = TexturesVertex(verts_features=new_colors.unsqueeze(0))
    else:
        textures = TexturesVertex(verts_features=torch.ones_like(new_verts).unsqueeze(0))

    return Meshes(verts=[new_verts], faces=[new_faces], textures=textures)


def _weld_scene_vertices(mesh, epsilon=1e-4):
    """
    Scene-level vertex welding: Merges duplicate vertices closer than epsilon and removes degenerate faces.

    Args:
        mesh: Meshes object (combined scene mesh)
        epsilon: Distance threshold for welding (default 1e-4)

    Returns:
        Meshes: Welded scene mesh
    """
    verts = mesh.verts_packed()
    faces = mesh.faces_packed()
    device = verts.device

    quantized = (verts / epsilon).round().long()
    keys = quantized[:, 0] * 1000003 + quantized[:, 1] * 1009 + quantized[:, 2]
    unique_keys, inverse = keys.unique(return_inverse=True)

    if unique_keys.shape[0] == verts.shape[0]:
        return mesh

    num_new = unique_keys.shape[0]
    new_verts = torch.zeros(num_new, 3, device=device)
    counts = torch.zeros(num_new, device=device)
    new_verts.scatter_add_(0, inverse.unsqueeze(-1).expand(-1, 3), verts)
    counts.scatter_add_(0, inverse, torch.ones(verts.shape[0], device=device))
    new_verts = new_verts / counts.unsqueeze(-1).clamp(min=1)

    new_colors = None
    if mesh.textures is not None:
        try:
            vert_colors = mesh.textures.verts_features_packed()
            new_colors = torch.zeros(num_new, vert_colors.shape[1], device=device)
            new_colors.scatter_add_(0, inverse.unsqueeze(-1).expand(-1, vert_colors.shape[1]), vert_colors)
            new_colors = new_colors / counts.unsqueeze(-1).clamp(min=1)
        except Exception:
            new_colors = torch.ones(num_new, 3, device=device)

    new_faces = inverse[faces]

    valid = (new_faces[:, 0] != new_faces[:, 1]) & \
            (new_faces[:, 1] != new_faces[:, 2]) & \
            (new_faces[:, 0] != new_faces[:, 2])
    new_faces = new_faces[valid]

    if new_faces.shape[0] == 0:
        return mesh

    used = new_faces.unique()
    remap = torch.full((num_new,), -1, dtype=torch.long, device=device)
    remap[used] = torch.arange(used.shape[0], device=device)
    new_verts = new_verts[used]
    new_faces = remap[new_faces]

    if new_colors is not None:
        new_colors = new_colors[used]
        textures = TexturesVertex(verts_features=new_colors.unsqueeze(0))
    else:
        textures = TexturesVertex(verts_features=torch.ones_like(new_verts).unsqueeze(0))

    return Meshes(verts=[new_verts], faces=[new_faces], textures=textures)


# ============================================================
# Coordinate System Utilities
# ============================================================

def obj_to_ros(pos):
    """
    Transforms position from OBJ coordinate system (Y-up) to ROS coordinate system (Z-up).

    Bi-directional mapping:
      OBJ (x, y, z) <-> ROS (-x, z, y)

    Args:
        pos: (..., 3) tensor position in source frame

    Returns:
        (..., 3) tensor position in target frame
    """
    x = pos[..., 0]
    y = pos[..., 1]
    z = pos[..., 2]
    return torch.stack([-x, z, y], dim=-1)

ros_to_obj = obj_to_ros


# ============================================================
# Geometry Primitives Registry
# ============================================================

DEFAULT_PRIMITIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "base_model")

PRIMITIVE_REGISTRY = {
    "sphere":   ("Sphere1_1.obj",         (0.5, 3.0),  False),
    "cylinder": ("Cylinder2_2_2.obj",   (0.5, 3.0),  False),
    "torus":    ("Torus5_5_1.obj",     (0.5, 3.0),  False),
    "cone":     ("Cone2_2_2.obj",     (0.5, 3.0),  False),
    "floor":    ("Floor.obj",          (1.0, 1.0),  True),
    "cube":     ("Cube.obj",         (0.5, 3.0),  False),
}


def _load_primitive_mesh(name, device, primitive_dir=None):
    """Loads a single primitive mesh."""
    if primitive_dir is None:
        primitive_dir = DEFAULT_PRIMITIVE_DIR

    filename, _, _ = PRIMITIVE_REGISTRY[name]
    path = os.path.join(primitive_dir, filename)

    mesh = load_objs_as_meshes([path], device=device)

    if mesh.textures is None:
        verts = mesh.verts_list()[0]
        verts_rgb = torch.ones_like(verts)[None]
        mesh.textures = TexturesVertex(verts_features=verts_rgb)

    return mesh


def _center_mesh(mesh):
    """Centers mesh at origin based on bounding box."""
    verts = mesh.verts_packed()
    center = (verts.max(0).values + verts.min(0).values) / 2.0
    new_verts = verts - center
    return mesh.update_padded(new_verts.unsqueeze(0))


def _random_rotation_matrix(device, max_tilt=torch.pi / 4, generator=None):
    """Generates random 3D rotation matrix: full yaw + restricted pitch/roll."""
    yaw = torch.rand((), device=device, generator=generator) * (2.0 * torch.pi)
    pitch = (torch.rand((), device=device, generator=generator) * 2.0 - 1.0) * max_tilt
    roll = (torch.rand((), device=device, generator=generator) * 2.0 - 1.0) * max_tilt

    cy, cp, cr = yaw.cos(), pitch.cos(), roll.cos()
    sy, sp, sr = yaw.sin(), pitch.sin(), roll.sin()

    z = torch.zeros((), device=device)
    o = torch.ones((), device=device)
    Ry = torch.stack([torch.stack([cy, z, sy]), torch.stack([z, o, z]), torch.stack([-sy, z, cy])])
    Rx = torch.stack([torch.stack([o, z, z]), torch.stack([z, cp, -sp]), torch.stack([z, sp, cp])])
    Rz = torch.stack([torch.stack([cr, -sr, z]), torch.stack([sr, cr, z]), torch.stack([z, z, o])])
    return Ry @ Rx @ Rz


def _transform_mesh(mesh, scale, rotation_y=0.0, translation=None, rotation_matrix=None):
    """Applies scaling, rotation, and translation transformations to mesh in OBJ frame."""
    verts = mesh.verts_packed()
    device = verts.device

    if isinstance(scale, (float, int)):
        scale = torch.tensor([scale, scale, scale], device=device)
    verts = verts * scale

    if rotation_matrix is not None:
        verts = verts @ rotation_matrix.T
    else:
        cos_a = torch.tensor(rotation_y).cos().item()
        sin_a = torch.tensor(rotation_y).sin().item()
        R = torch.tensor([
            [ cos_a, 0, sin_a],
            [ 0,     1, 0    ],
            [-sin_a, 0, cos_a]
        ], device=device, dtype=torch.float32)
        verts = verts @ R.T

    if translation is not None:
        verts = verts + translation

    new_mesh = mesh.update_padded(verts.unsqueeze(0))
    return new_mesh


# ============================================================
# Scene Generator Class
# ============================================================

class SceneGenerator:
    """
    Random Scene Generator.

    On each generate() call, samples primitives randomly from library, applies transformations (scale, rotate, translate),
    and joins them into a single scene Meshes object.
    """

    def __init__(self,
                 device,
                 primitive_dir=None,
                 arena_range=6.0,
                 obstacle_z_range=(0.0, 5.0),
                 num_obstacles_range=(20, 40),
                 obstacle_scale_range=(0.3, 1.5),
                 floor_scale=None,
                 include_floor=True,
                 concentration=0.0,
                 grid_jitter=True,
                 enable_3d_rotation=True,
                 max_tilt=torch.pi / 4,
                 ground_clearance=0.05,
                 ground_ratio=0.6,
                 cluster_ratio=0.3,
                 cluster_spread=1.5,
                 normalize_primitives=True,
                 max_faces_per_primitive=200,
                 weld_scene=True,
                 seed=None):
        self.device = device
        self.arena_range = arena_range
        self.obstacle_z_range = obstacle_z_range
        self.num_obstacles_range = num_obstacles_range
        self.obstacle_scale_range = obstacle_scale_range
        self.floor_scale = floor_scale
        self.include_floor = include_floor
        self.concentration = concentration
        self.grid_jitter = grid_jitter
        self.enable_3d_rotation = enable_3d_rotation
        self.max_tilt = max_tilt
        self.ground_clearance = ground_clearance
        self.ground_ratio = ground_ratio
        self.cluster_ratio = cluster_ratio
        self.cluster_spread = cluster_spread
        self.normalize_primitives = normalize_primitives
        self.max_faces_per_primitive = max_faces_per_primitive
        self.weld_scene = weld_scene

        self.generator = torch.Generator(device=device)
        if seed is not None:
            self.generator.manual_seed(seed)

        self.primitive_meshes = {}
        self.primitive_half_heights = {}
        obstacle_names = [k for k, (_, _, is_floor) in PRIMITIVE_REGISTRY.items() if not is_floor]
        for name in obstacle_names:
            centered = _center_mesh(
                _load_primitive_mesh(name, device=device, primitive_dir=primitive_dir)
            )

            if normalize_primitives:
                verts = centered.verts_packed()
                max_extent = (verts.max(0).values - verts.min(0).values).max().item()
                if max_extent > 1e-6:
                    normalized_verts = verts / max_extent
                    centered = centered.update_padded(normalized_verts.unsqueeze(0))

            if max_faces_per_primitive and max_faces_per_primitive > 0:
                n_before = centered.faces_packed().shape[0]
                if n_before > max_faces_per_primitive:
                    centered = _decimate_mesh(centered, max_faces_per_primitive, device=device)
                    n_after = centered.faces_packed().shape[0]
                    print(f"  [Decimate] {name}: {n_before} -> {n_after} faces "
                          f"({(1 - n_after/n_before)*100:.0f}% reduction)")

            self.primitive_meshes[name] = centered
            verts_y = centered.verts_packed()[:, 1]
            self.primitive_half_heights[name] = verts_y.max().item()

        if include_floor:
            floor_raw = _load_primitive_mesh(
                "floor", device=device, primitive_dir=primitive_dir
            )
            verts = floor_raw.verts_packed()
            center = (verts.min(0).values + verts.max(0).values) / 2
            center[1] = 0.0
            floor_raw = floor_raw.update_padded((verts - center).unsqueeze(0))
            self.primitive_meshes["floor"] = floor_raw

            if self.floor_scale is None:
                floor_extent = (verts.max(0).values - verts.min(0).values)[[0, 2]].max().item()
                s = 2.0 * self.arena_range * 1.2 / floor_extent
                self.floor_scale = (s, 1.0, s)

        self.obstacle_names = obstacle_names

    def _rand(self, *size):
        shape = size if size else ()
        return torch.rand(shape, device=self.device, generator=self.generator)

    def _randn(self, *size):
        shape = size if size else ()
        return torch.randn(shape, device=self.device, generator=self.generator)

    def _rand_scalar(self, low=0.0, high=1.0):
        return float((self._rand() * (high - low) + low).item())

    def _rand_int(self, low, high):
        return int(torch.randint(low, high, (), device=self.device, generator=self.generator).item())

    def _rand_bool(self, p_true):
        return bool((self._rand() < p_true).item())

    def _grid_jitter_positions(self, num_obstacles):
        """Generates grid jitter positions ensuring uniform scene coverage."""
        arena = self.arena_range
        grid_side = max(
            int(torch.ceil(torch.sqrt(torch.tensor(float(num_obstacles) * 1.2, device=self.device))).item()),
            3,
        )
        cell_size = 2.0 * arena / grid_side

        coords = torch.arange(grid_side, device=self.device, dtype=torch.float32)
        cx, cz = torch.meshgrid(coords, coords, indexing='ij')
        centers = torch.stack([
            -arena + (cx.reshape(-1) + 0.5) * cell_size,
            -arena + (cz.reshape(-1) + 0.5) * cell_size,
        ], dim=-1)

        perm = torch.randperm(centers.shape[0], device=self.device, generator=self.generator)
        selected = centers[perm[:num_obstacles]]

        jitter = (self._rand(num_obstacles, 2) * 0.8 - 0.4) * cell_size
        positions_t = (selected + jitter).clamp(-arena + 0.05, arena - 0.05)
        positions = [tuple(p.tolist()) for p in positions_t]

        while len(positions) < num_obstacles:
            px = self._rand_scalar(-arena, arena)
            pz = self._rand_scalar(-arena, arena)
            positions.append((px, pz))

        return positions

    def _random_positions(self, num_obstacles):
        """Generates random positions with optional center concentration."""
        arena = self.arena_range
        sigma = arena / 3.0
        positions = []
        for _ in range(num_obstacles):
            if self._rand_bool(self.concentration):
                tx = float(self._randn().mul(sigma).clamp(-arena, arena).item())
                tz = float(self._randn().mul(sigma).clamp(-arena, arena).item())
            else:
                tx = self._rand_scalar(-arena, arena)
                tz = self._rand_scalar(-arena, arena)
            positions.append((tx, tz))
        return positions

    @torch.no_grad()
    def generate(self, num_obstacles=None):
        """
        Generates a random 3D scene.

        Returns:
            scene_mesh (Meshes): Joined scene mesh
            obstacle_info (list): List of obstacle metadata dicts
        """
        meshes_to_join = []
        obstacle_info = []

        # Floor
        if self.include_floor and "floor" in self.primitive_meshes:
            floor_mesh = self.primitive_meshes["floor"]
            floor_scale = torch.tensor(self.floor_scale, device=self.device)
            floor_transformed = _transform_mesh(
                floor_mesh,
                scale=floor_scale,
                rotation_y=0.0,
                translation=torch.zeros(3, device=self.device)
            )
            meshes_to_join.append(floor_transformed)

        # Obstacles
        if num_obstacles is None:
            lo, hi = self.num_obstacles_range
            num_obstacles = self._rand_int(lo, hi + 1)

        n_primary = max(int(num_obstacles * (1 - self.cluster_ratio)), 1)
        n_cluster = num_obstacles - n_primary

        if self.grid_jitter:
            primary_positions = self._grid_jitter_positions(n_primary)
        else:
            primary_positions = self._random_positions(n_primary)

        height_lo, height_hi = self.obstacle_z_range
        placed_centers = []

        def _place_one(px, pz, force_grounded=None):
            name = self.obstacle_names[self._rand_int(0, len(self.obstacle_names))]
            base_mesh = self.primitive_meshes[name]
            base_verts = base_mesh.verts_packed()

            is_grounded = force_grounded if force_grounded is not None \
                else self._rand_bool(self.ground_ratio)

            s_lo, s_hi = self.obstacle_scale_range
            base_scale = self._rand_scalar(s_lo, s_hi)
            sx = base_scale * self._rand_scalar(0.7, 1.3)
            sz = base_scale * self._rand_scalar(0.7, 1.3)
            if is_grounded:
                sy = base_scale * self._rand_scalar(1.0, 3.0)
            else:
                sy = base_scale * self._rand_scalar(0.7, 1.3)
            scale = torch.tensor([sx, sy, sz], device=self.device)

            verts = base_verts * scale

            if self.enable_3d_rotation:
                R = _random_rotation_matrix(self.device, self.max_tilt, generator=self.generator)
                verts = verts @ R.T
            else:
                rot_y = self._rand() * (2.0 * torch.pi)
                cos_a = rot_y.cos()
                sin_a = rot_y.sin()
                z = torch.zeros((), device=self.device)
                o = torch.ones((), device=self.device)
                Ry = torch.stack([
                    torch.stack([cos_a, z, sin_a]),
                    torch.stack([z, o, z]),
                    torch.stack([-sin_a, z, cos_a]),
                ])
                verts = verts @ Ry.T

            y_min_local = verts[:, 1].min().item()

            if is_grounded:
                ty = self.ground_clearance - y_min_local
            else:
                min_ty = self.ground_clearance - y_min_local
                min_ty = max(min_ty, height_lo)
                ty = self._rand_scalar(min_ty, height_hi) if min_ty < height_hi else min_ty

            translation = torch.tensor([px, ty, pz], device=self.device)
            verts = verts + translation

            transformed = base_mesh.update_padded(verts.unsqueeze(0))
            meshes_to_join.append(transformed)

            half_ext = (verts.max(0).values - verts.min(0).values) / 2.0
            center = (verts.max(0).values + verts.min(0).values) / 2.0
            obstacle_info.append({
                "name": name,
                "center": center,
                "scale": scale,
                "half_extent": half_ext,
            })
            placed_centers.append((px, ty, pz))

        for px, pz in primary_positions:
            _place_one(px, pz)

        for _ in range(n_cluster):
            if placed_centers:
                parent = placed_centers[self._rand_int(0, len(placed_centers))]
                dx = self._rand_scalar(-self.cluster_spread, self.cluster_spread)
                dz = self._rand_scalar(-self.cluster_spread, self.cluster_spread)
                cx = max(-self.arena_range + 0.05,
                         min(self.arena_range - 0.05, parent[0] + dx))
                cz = max(-self.arena_range + 0.05,
                         min(self.arena_range - 0.05, parent[2] + dz))
                _place_one(cx, cz)
            else:
                px = self._rand_scalar(-self.arena_range, self.arena_range)
                pz = self._rand_scalar(-self.arena_range, self.arena_range)
                _place_one(px, pz)

        if len(meshes_to_join) == 0:
            raise ValueError("No meshes to join!")

        scene_mesh = join_meshes_as_scene(meshes_to_join)

        if self.weld_scene:
            scene_mesh = _weld_scene_vertices(scene_mesh, epsilon=1e-4)

        return scene_mesh, obstacle_info


# ============================================================
# Cross-Map Spawn/Target Point Sampling
# ============================================================

def _greedy_accept_separated(candidates, existing, min_dist):
    """Greedy acceptance selection for candidate points respecting minimum clearance."""
    C = candidates.shape[0]
    if C == 0:
        return []

    if existing.shape[0] > 0:
        d_to_ex = torch.cdist(candidates, existing)
        far_mask = d_to_ex.min(dim=1).values >= min_dist
        valid_idx = torch.where(far_mask)[0]
        if valid_idx.shape[0] == 0:
            return []
        candidates_sub = candidates[valid_idx]
    else:
        valid_idx = torch.arange(C, device=candidates.device)
        candidates_sub = candidates

    pair_dist_gpu = torch.cdist(candidates_sub, candidates_sub)
    pair_dist = pair_dist_gpu.cpu()
    Cs = pair_dist.shape[0]
    accepted_local = []
    for i in range(Cs):
        ok = True
        for j in accepted_local:
            if pair_dist[i, j].item() < min_dist:
                ok = False
                break
        if ok:
            accepted_local.append(i)

    valid_idx_cpu = valid_idx.cpu()
    return [int(valid_idx_cpu[i]) for i in accepted_local]


@torch.no_grad()
def sample_cross_map_spawn_target(
    obstacle_pcd,
    num_points,
    arena_range=6.0,
    z_range=(1.0, 3.0),
    min_clearance=1.0,
    min_inter_distance=0.0,
    max_attempts=50,
    device=None,
):
    """
    Samples cross-map spawn and target point pairs (OBJ frame, Y-up).

    Args:
        obstacle_pcd: Obstacle point cloud (OBJ frame)
        num_points: Number of point pairs (= batch size)
        arena_range: Horizontal arena boundary
        z_range: Height range (min, max) -> mapped to OBJ Y
        min_clearance: Minimum clearance distance to obstacles
        max_attempts: Maximum sampling iterations
        device: Computation device

    Returns:
        spawn_points, target_points in OBJ frame
    """
    from pytorch3d.ops import knn_points

    if device is None:
        device = obstacle_pcd.device
    if obstacle_pcd.dim() == 2:
        obstacle_pcd = obstacle_pcd.unsqueeze(0)

    height_lo, height_hi = z_range

    theta = torch.rand(num_points, device=device) * 2 * torch.pi
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)

    spawn = torch.zeros(num_points, 3, device=device)
    target = torch.zeros(num_points, 3, device=device)
    spawn_found = torch.zeros(num_points, dtype=torch.bool, device=device)
    target_found = torch.zeros(num_points, dtype=torch.bool, device=device)

    R = arena_range

    for attempt in range(max_attempts):
        progress = attempt / max(max_attempts - 1, 1)
        if progress < 0.7:
            current_clearance = min_clearance
        else:
            t = (progress - 0.7) / 0.3
            current_clearance = min_clearance * (1.0 - 0.7 * t)

        # Spawn points (negative side)
        if not spawn_found.all():
            idx = torch.where(~spawn_found)[0]
            n = idx.shape[0]
            n_cand = max(n * 8, 64)

            along = -(torch.rand(n_cand, device=device) * 0.7 + 0.2) * R
            perp = (torch.rand(n_cand, device=device) - 0.5) * 1.6 * R
            idx_rep = idx.repeat((n_cand + n - 1) // n)[:n_cand]
            cx = along * cos_t[idx_rep] - perp * sin_t[idx_rep]
            cz = along * sin_t[idx_rep] + perp * cos_t[idx_rep]
            cy = torch.rand(n_cand, device=device) * (height_hi - height_lo) + height_lo
            cx = cx.clamp(-R * 0.95, R * 0.95)
            cz = cz.clamp(-R * 0.95, R * 0.95)
            candidates = torch.stack([cx, cy, cz], dim=-1)

            dists = knn_points(candidates.unsqueeze(0), obstacle_pcd, K=1).dists.squeeze(0).squeeze(-1).sqrt()
            safe = dists > current_clearance

            if min_inter_distance > 0:
                safe_cands = candidates[safe]
                if safe_cands.shape[0] > 0:
                    existing = spawn[spawn_found]
                    accepted_idx = _greedy_accept_separated(safe_cands, existing, min_inter_distance)
                    safe_idx_rep = idx_rep[safe]
                    for ai in accepted_idx:
                        gid = safe_idx_rep[ai].item()
                        if not spawn_found[gid]:
                            spawn[gid] = safe_cands[ai]
                            spawn_found[gid] = True
            else:
                for k, global_idx in enumerate(idx):
                    mask_k = (idx_rep == global_idx) & safe
                    safe_cands = candidates[mask_k]
                    if safe_cands.shape[0] > 0 and not spawn_found[global_idx]:
                        spawn[global_idx] = safe_cands[0]
                        spawn_found[global_idx] = True

        # Target points (positive side)
        if not target_found.all():
            idx = torch.where(~target_found)[0]
            n = idx.shape[0]
            n_cand = max(n * 8, 64)

            along = (torch.rand(n_cand, device=device) * 0.7 + 0.2) * R
            perp = (torch.rand(n_cand, device=device) - 0.5) * 1.6 * R
            idx_rep = idx.repeat((n_cand + n - 1) // n)[:n_cand]
            cx = along * cos_t[idx_rep] - perp * sin_t[idx_rep]
            cz = along * sin_t[idx_rep] + perp * cos_t[idx_rep]
            cy = torch.rand(n_cand, device=device) * (height_hi - height_lo) + height_lo
            cx = cx.clamp(-R * 0.95, R * 0.95)
            cz = cz.clamp(-R * 0.95, R * 0.95)
            candidates = torch.stack([cx, cy, cz], dim=-1)

            dists = knn_points(candidates.unsqueeze(0), obstacle_pcd, K=1).dists.squeeze(0).squeeze(-1).sqrt()
            safe = dists > current_clearance

            if min_inter_distance > 0:
                safe_cands = candidates[safe]
                if safe_cands.shape[0] > 0:
                    existing = target[target_found]
                    accepted_idx = _greedy_accept_separated(safe_cands, existing, min_inter_distance)
                    safe_idx_rep = idx_rep[safe]
                    for ai in accepted_idx:
                        gid = safe_idx_rep[ai].item()
                        if not target_found[gid]:
                            target[gid] = safe_cands[ai]
                            target_found[gid] = True
            else:
                for k, global_idx in enumerate(idx):
                    mask_k = (idx_rep == global_idx) & safe
                    safe_cands = candidates[mask_k]
                    if safe_cands.shape[0] > 0 and not target_found[global_idx]:
                        target[global_idx] = safe_cands[0]
                        target_found[global_idx] = True

        if spawn_found.all() and target_found.all():
            break

    if not spawn_found.all():
        missing = ~spawn_found
        n_miss = missing.sum().item()
        print(f"[WARNING] sample_cross_map: {n_miss} spawn points using fallback")
        spawn[missing, 0] = -R * 0.7
        spawn[missing, 1] = height_hi
        spawn[missing, 2] = 0.0

    if not target_found.all():
        missing = ~target_found
        n_miss = missing.sum().item()
        print(f"[WARNING] sample_cross_map: {n_miss} target points using fallback")
        target[missing, 0] = R * 0.7
        target[missing, 1] = height_hi
        target[missing, 2] = 0.0

    return spawn, target


# ============================================================
# Safe Point Sampling
# ============================================================

@torch.no_grad()
def sample_safe_points(
    obstacle_pcd,
    num_points,
    arena_range=8.0,
    z_range=(1.0, 6.0),
    min_clearance=1.0,
    min_inter_distance=0.0,
    max_attempts=50,
    device=None,
):
    """
    Samples collision-safe locations (spawn or target points) in OBJ coordinate frame.

    Args:
        obstacle_pcd: Obstacle point cloud (OBJ frame)
        num_points: Number of required safe points
        arena_range: Horizontal sampling range
        z_range: Height sampling range (min, max)
        min_clearance: Minimum obstacle surface clearance distance
        max_attempts: Maximum sampling iterations

    Returns:
        points: (num_points, 3) safe locations in OBJ frame
    """
    from pytorch3d.ops import knn_points

    if device is None:
        device = obstacle_pcd.device

    if obstacle_pcd.dim() == 2:
        obstacle_pcd = obstacle_pcd.unsqueeze(0)

    height_lo, height_hi = z_range
    accepted = []

    for attempt in range(max_attempts):
        n_needed = num_points - len(accepted)
        if n_needed <= 0:
            break

        n_candidates = max(n_needed * 4, 64)
        candidates = torch.zeros(n_candidates, 3, device=device)
        candidates[:, 0] = (torch.rand(n_candidates, device=device) - 0.5) * 2 * arena_range
        candidates[:, 1] = torch.rand(n_candidates, device=device) * (height_hi - height_lo) + height_lo
        candidates[:, 2] = (torch.rand(n_candidates, device=device) - 0.5) * 2 * arena_range

        candidates_expanded = candidates.unsqueeze(0)
        pcd_expanded = obstacle_pcd.expand(1, -1, -1)
        result = knn_points(candidates_expanded, pcd_expanded, K=1)
        dists = result.dists.squeeze(0).squeeze(-1).sqrt()

        progress = attempt / max(max_attempts - 1, 1)
        if progress < 0.7:
            current_clearance = min_clearance
        else:
            t = (progress - 0.7) / 0.3
            current_clearance = min_clearance * (1.0 - 0.7 * t)

        safe_mask = dists > current_clearance
        safe_points = candidates[safe_mask]

        if safe_points.shape[0] > 0:
            if min_inter_distance > 0:
                existing = torch.stack(accepted) if accepted else safe_points.new_zeros(0, 3)
                idxs = _greedy_accept_separated(safe_points, existing, min_inter_distance)
                for i in idxs:
                    if len(accepted) >= num_points:
                        break
                    accepted.append(safe_points[i])
            else:
                n_take = min(safe_points.shape[0], n_needed)
                for j in range(n_take):
                    accepted.append(safe_points[j])

    if len(accepted) == 0:
        print("[WARNING] sample_safe_points: Cannot find safe points, fallback to high altitude")
        fallback = torch.zeros(num_points, 3, device=device)
        fallback[:, 0] = (torch.rand(num_points, device=device) - 0.5) * 2 * arena_range
        fallback[:, 1] = height_hi
        fallback[:, 2] = (torch.rand(num_points, device=device) - 0.5) * 2 * arena_range
        return fallback

    result = torch.stack(accepted[:num_points])

    if result.shape[0] < num_points:
        pad_n = num_points - result.shape[0]
        result = torch.cat([result, result[-1:].expand(pad_n, -1)], dim=0)

    return result


@torch.no_grad()
def sample_safe_targets(
    obstacle_pcd,
    spawn_points,
    arena_range=8.0,
    z_range=(1.5, 6.0),
    min_clearance=1.0,
    min_distance=3.0,
    max_distance=8.0,
    min_inter_distance=0.0,
    max_attempts=50,
    device=None,
):
    """
    Samples collision-safe target points around given spawn locations in OBJ frame.

    Args:
        obstacle_pcd: Obstacle point cloud (OBJ frame)
        spawn_points: Spawn point locations (OBJ frame)
        arena_range: Horizontal arena boundary
        z_range: Height sampling range
        min_clearance: Minimum clearance distance to obstacles
        min_distance: Minimum distance to spawn point
        max_distance: Maximum distance to spawn point
        max_attempts: Maximum sampling iterations

    Returns:
        targets: Safe target locations in OBJ frame
    """
    from pytorch3d.ops import knn_points

    if device is None:
        device = obstacle_pcd.device

    if obstacle_pcd.dim() == 2:
        obstacle_pcd = obstacle_pcd.unsqueeze(0)

    B = spawn_points.shape[0]
    height_lo, height_hi = z_range
    found = torch.zeros(B, dtype=torch.bool, device=device)
    targets = torch.zeros(B, 3, device=device)

    for attempt in range(max_attempts):
        n_remaining = (~found).sum().item()
        if n_remaining == 0:
            break

        remaining_mask = ~found
        remaining_spawn = spawn_points[remaining_mask]
        R = remaining_spawn.shape[0]

        angle = torch.rand(R, device=device) * 2 * torch.pi
        dist = torch.rand(R, device=device) * (max_distance - min_distance) + min_distance

        candidates = remaining_spawn.clone()
        candidates[:, 0] = candidates[:, 0] + torch.cos(angle) * dist
        candidates[:, 2] = candidates[:, 2] + torch.sin(angle) * dist
        candidates[:, 1] = candidates[:, 1] + torch.randn(R, device=device) * 2.0
        candidates[:, 1] = candidates[:, 1].clamp(height_lo, height_hi)

        candidates[:, 0] = candidates[:, 0].clamp(-arena_range, arena_range)
        candidates[:, 2] = candidates[:, 2].clamp(-arena_range, arena_range)

        candidates_expanded = candidates.unsqueeze(0)
        pcd_expanded = obstacle_pcd.expand(1, -1, -1)
        result = knn_points(candidates_expanded, pcd_expanded, K=1)
        dists = result.dists.squeeze(0).squeeze(-1).sqrt()

        progress = attempt / max(max_attempts - 1, 1)
        if progress < 0.7:
            current_clearance = min_clearance
        else:
            t = (progress - 0.7) / 0.3
            current_clearance = min_clearance * (1.0 - 0.7 * t)

        safe = dists > current_clearance

        remaining_indices = torch.where(remaining_mask)[0]
        safe_cand = candidates[safe]
        safe_rem_idx = remaining_indices[safe]
        if safe_cand.shape[0] > 0:
            if min_inter_distance > 0:
                existing = targets[found] if found.any() else safe_cand.new_zeros(0, 3)
                accepted_idxs = _greedy_accept_separated(safe_cand, existing, min_inter_distance)
                for ai in accepted_idxs:
                    idx = safe_rem_idx[ai]
                    if not found[idx]:
                        targets[idx] = safe_cand[ai]
                        found[idx] = True
            else:
                for i in range(safe_cand.shape[0]):
                    idx = safe_rem_idx[i]
                    if not found[idx]:
                        targets[idx] = safe_cand[i]
                        found[idx] = True

    if not found.all():
        n_missing = (~found).sum().item()
        print(f"[WARNING] sample_safe_targets: {n_missing}/{B} target points using fallback")
        missing_idx = torch.where(~found)[0]
        for idx in missing_idx:
            targets[idx] = spawn_points[idx].clone()
            targets[idx, 1] = height_hi

    return targets
