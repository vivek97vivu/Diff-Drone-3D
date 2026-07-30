"""
Drone Renderer Module

This module provides a PyTorch3D-based differentiable 3D renderer class `DroneRenderer`,
used to load drone mesh models and render RGB images and depth maps with support for batch rendering and coordinate system transformations.

Design Principles:
- DroneRenderer serves as a unified foundation, supporting different resolution/FOV rendering requirements.
- Shared mesh and lighting across variants via create_variant(), modifying only resolution/FOV/rasterization settings.
- Eliminates hardcoded duplication of independent HighResRenderer classes in visualization scripts.

Version: 2.0 (Unified Foundation)
"""

import torch
from pytorch3d.ops import sample_points_from_meshes, knn_points, SubdivideMeshes
from pytorch3d.io import load_objs_as_meshes
from pytorch3d.renderer import (
    RasterizationSettings,
    MeshRasterizer,
    SoftPhongShader,
    PerspectiveCameras,
    PointLights,
    TexturesVertex,
    look_at_view_transform
)

# ============================================================
# Utility Functions: FOV <-> Focal Length Conversions (GPU-safe)
# ============================================================
_PI = torch.tensor(torch.pi)  # CPU constant, used during init only

def hfov_to_focal(hfov_deg: float, image_width: int) -> float:
    """Calculates focal length (pixels) from horizontal FOV (degrees). Init call only."""
    half_rad = torch.deg2rad(torch.tensor(hfov_deg / 2.0))
    return float(image_width / 2.0 / half_rad.tan())

def focal_to_hfov(focal: float, image_width: int) -> float:
    """Calculates horizontal FOV (degrees) from focal length (pixels)."""
    return float(2.0 * torch.rad2deg(torch.atan(torch.tensor(image_width / 2.0 / focal))))

def focal_to_vfov(focal: float, image_height: int) -> float:
    """Calculates vertical FOV (degrees) from focal length (pixels)."""
    return float(2.0 * torch.rad2deg(torch.atan(torch.tensor(image_height / 2.0 / focal))))


def build_cam_mount_R(roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0, device=None, batch_size=1):
    """
    Constructs camera mounting rotation matrix in body frame.

    Rotation conventions (aeronautical convention relative to body X-forward / Y-left / Z-up):
    - pitch: positive -> camera tilted upward (looking up)
    - roll:  positive -> camera tilted left
    - yaw:   positive -> camera yawed left

    Order: R = Rz(yaw) @ Rx(-roll) @ Ry(-pitch)

    Args:
        roll_deg, pitch_deg, yaw_deg: Camera mounting angles (deg). Float or (B,) Tensor.
        device: Target computation device.
        batch_size: If angles are scalar, expands to this batch size.

    Returns:
        R_mount: (B, 3, 3) Rotation matrix
    """
    _D2R = torch.pi / 180.0

    # Auto-infer batch size if any angle parameter is a Tensor
    for _a in (roll_deg, pitch_deg, yaw_deg):
        if isinstance(_a, torch.Tensor):
            batch_size = _a.shape[0]
            break

    def _to_rad(x):
        if isinstance(x, (int, float)):
            return torch.full((batch_size,), x * _D2R, device=device)
        return x.to(device=device, dtype=torch.float32) * _D2R

    p = _to_rad(pitch_deg)   # pitch
    r = _to_rad(roll_deg)    # roll
    y = _to_rad(yaw_deg)     # yaw

    # Ry(-pitch): positive pitch -> camera looks up
    cp, sp = torch.cos(p), torch.sin(p)
    cr, sr = torch.cos(r), torch.sin(r)
    cy, sy = torch.cos(y), torch.sin(y)
    z = torch.zeros_like(p)
    o = torch.ones_like(p)

    Ry = torch.stack([cp, z, -sp, z, o, z, sp, z, cp], dim=-1).reshape(-1, 3, 3)
    Rx = torch.stack([o, z, z, z, cr, sr, z, -sr, cr], dim=-1).reshape(-1, 3, 3)
    Rz = torch.stack([cy, -sy, z, sy, cy, z, z, z, o], dim=-1).reshape(-1, 3, 3)

    return Rz @ Rx @ Ry

class DroneRenderer:
    """
    Differentiable Drone 3D Renderer Class.

    Uses PyTorch3D to load drone mesh models and perform rasterized rendering, generating RGB images and depth maps.
    Provides coordinate transformation tools from ROS quadrotor states to camera parameters required for rendering.
    Supports batched rendering for end-to-end differentiable control pipeline training.

    Attributes:
        device (torch.device): Computation device (CPU or GPU).
        image_size (tuple): Output image dimensions (H, W).
        H (int): Image height.
        W (int): Image width.
        focal_length (tuple): Camera focal length.
        principal_point (tuple): Camera principal point.
        mesh (Meshes): Loaded 3D mesh model.
        raster_settings (RasterizationSettings): Rasterization settings.
        lights (PointLights): Scene point lights.
        rasterizer (MeshRasterizer): Mesh rasterizer.
        shader (SoftPhongShader): Phong shader.
        obstacle_pcd (torch.Tensor): Sampled obstacle point cloud (1, N, 3).

    Args:
        mesh_path (str): Path to .obj mesh file.
        device (torch.device, optional): Computation device.
        image_size (tuple, optional): Output image size (H, W), default (480, 640).
        focal_length (float or tuple, optional): Camera focal length, default 500.0.
        num_samples (int, optional): Point cloud sample count, default 20000.
    """
    def __init__(self,
                 mesh_path, 
                 device=None, 
                 image_size=(480, 640), 
                 focal_length=500.0,
                 principal_point=None,
                 lights_location=[[0.0, 0.0, -3.0]],
                 num_samples=20000,
                 subdivide_times=3,
                 z_clip_value=0.3):
        """
        Initializes drone renderer.

        Loads specified mesh model, configures rendering parameters and components.

        Args:
            mesh_path (str): Path to .obj model file.
            device (torch.device, optional): Computation device.
            image_size (tuple, optional): Output image resolution (H, W), default (480, 640).
            focal_length (float or tuple, optional): Camera focal length, default 500.0.
            principal_point (tuple, optional): Principal point (cx, cy). Default image center.
            lights_location (list, optional): Light source location, default [[0, 0, -3.0]].
            num_samples (int, optional): Point cloud sample count, default 20000.
            subdivide_times (int, optional): Mesh subdivision count, default 3.
            z_clip_value (float, optional): Near plane clipping value, default 0.3.
        """
        # Set computation device
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        self.image_size = image_size  # (H, W)
        self.H, self.W = image_size
        self.mesh_path = mesh_path
        
        # Handle focal length parameters
        if isinstance(focal_length, (float, int)) or (torch.is_tensor(focal_length) and focal_length.dim() == 0):
            fl = float(focal_length)
            self.focal_length = torch.tensor([[fl, fl]], dtype=torch.float32, device=self.device)
        else:
            self.focal_length = torch.tensor([focal_length], dtype=torch.float32, device=self.device)
            
        if principal_point is None:
            self.principal_point = torch.tensor([[self.W / 2.0, self.H / 2.0]], dtype=torch.float32, device=self.device)
        else:
            self.principal_point = torch.tensor([principal_point], dtype=torch.float32, device=self.device)
        
        self.image_size_tensor = torch.tensor([[self.H, self.W]], dtype=torch.float32, device=self.device)
        
        # Save subdivision count for update_mesh calls
        self.subdivide_times = subdivide_times
        
        # Load mesh model
        self.mesh = self._load_mesh(mesh_path, subdivide_times=subdivide_times)
        
        # Configure rasterization settings
        self.raster_settings = RasterizationSettings(
            image_size=self.image_size, 
            blur_radius=0.0, 
            faces_per_pixel=1, 
            perspective_correct=True,
            z_clip_value=z_clip_value,
            bin_size=None,           # auto coarse-to-fine
            max_faces_per_bin=50000, # Prevents bin overflow
        )
        
        # Initialize lights
        self.lights = PointLights(device=self.device, location=lights_location)
        
        # Initialize renderer components
        self.rasterizer = MeshRasterizer(raster_settings=self.raster_settings)
        self.shader = SoftPhongShader(device=self.device, lights=self.lights)
        
        # Sample obstacle point cloud from mesh
        self.obstacle_pcd = sample_points_from_meshes(self.mesh, num_samples=num_samples).to(self.device)
        
        # Mesh.extend() cache to reuse across frames
        self._extended_mesh_cache = None
        self._extended_mesh_bs = 0

        # Canonical vector cache for compute_view_matrix
        self._fwd_canonical = torch.tensor([1.0, 0.0, 0.0], device=self.device).view(1, 3, 1)
        self._up_canonical = torch.tensor([0.0, 0.0, 1.0], device=self.device).view(1, 3, 1)

        # Dynamic scene composition meshes
        self._dynamic_meshes = []
        self._dynamic_pcds = []

    # ================================================================
    # Dynamic Scene Composition API
    # ================================================================

    def set_dynamic_meshes(self, meshes, pcds=None):
        """
        Sets extra dynamic meshes for composite rendering (e.g. drone bodies, dynamic obstacles).

        Args:
            meshes: list[Meshes], extra meshes to synthesize.
            pcds: list[Tensor(1, N, 3)], optional point clouds corresponding to extra meshes.
        """
        self._dynamic_meshes = meshes if meshes else []
        self._dynamic_pcds = pcds if pcds else []
        # Invalidate extend cache
        self._extended_mesh_cache = None
        self._extended_mesh_bs = 0

    def clear_dynamic_meshes(self):
        """Clears all dynamic synthetic meshes."""
        self.set_dynamic_meshes([], [])

    @property
    def render_mesh(self):
        """
        Rendering mesh: static scene + dynamic extra meshes.
        """
        if not self._dynamic_meshes:
            return self.mesh
        from pytorch3d.structures import join_meshes_as_scene
        return join_meshes_as_scene([self.mesh] + self._dynamic_meshes)

    @property
    def full_obstacle_pcd(self):
        """
        Collision detection point cloud: static obstacles + dynamic obstacle point clouds.
        """
        if not self._dynamic_pcds:
            return self.obstacle_pcd
        return torch.cat([self.obstacle_pcd] + self._dynamic_pcds, dim=1)

    def create_variant(self, image_size=None, hfov_deg=None, focal_length=None,
                       z_clip_value=0.3, max_faces_per_bin=50000):
        """
        Creates lightweight renderer variant sharing mesh / lights / obstacle_pcd.

        Args:
            image_size: (H, W) Output resolution.
            hfov_deg: Horizontal FOV (deg).
            focal_length: Explicit focal length.
            z_clip_value: Near plane clipping value.
            max_faces_per_bin: Rasterization bin capacity.

        Returns:
            DroneRendererVariant: Lightweight renderer sharing mesh.
        """
        if image_size is None:
            image_size = self.image_size
        H, W = image_size

        if focal_length is None:
            if hfov_deg is not None:
                focal_length = hfov_to_focal(hfov_deg, W)
            else:
                focal_length = float(self.focal_length[0, 0])

        return DroneRendererVariant(
            parent=self,
            image_size=image_size,
            focal_length=focal_length,
            z_clip_value=z_clip_value,
            max_faces_per_bin=max_faces_per_bin,
        )

    def _load_mesh(self, mesh_path, subdivide_times=3):
        """
        Loads 3D mesh model in .obj format and subdivides large polygons.

        Args:
            mesh_path (str): Path to mesh file.
            subdivide_times (int): Mesh subdivision level, default 3.

        Returns:
            Meshes: Loaded PyTorch3D mesh object.
        """
        mesh = load_objs_as_meshes([mesh_path], device=self.device)
        
        # Add default white texture if untextured
        if mesh.textures is None:
            verts = mesh.verts_list()[0]
            verts_rgb = torch.ones_like(verts)[None]  # Default white
            mesh.textures = TexturesVertex(verts_features=verts_rgb)
        
        # Subdivide mesh to refine geometry
        if subdivide_times > 0:
            verts_rgb = mesh.textures.verts_features_packed()  # (V, 3)
            
            for _ in range(subdivide_times):
                subdivider = SubdivideMeshes(mesh)
                mesh, verts_rgb = subdivider(mesh, feats=verts_rgb)
            
            if verts_rgb.dim() == 2:
                verts_rgb = verts_rgb[None]  # packed -> padded
            mesh.textures = TexturesVertex(verts_features=verts_rgb)
            
        return mesh

    def update_mesh(self, mesh_path, num_samples=20000, subdivide_times=None):
        """
        Updates the rendered mesh model.

        Args:
            mesh_path (str): Path to new mesh file.
            num_samples (int, optional): Re-sampled point count, default 20000.
            subdivide_times (int, optional): Mesh subdivision count.
        """
        if subdivide_times is None:
            subdivide_times = self.subdivide_times
        self.mesh_path = mesh_path
        self.mesh = self._load_mesh(mesh_path, subdivide_times=subdivide_times)
        self.obstacle_pcd = sample_points_from_meshes(self.mesh, num_samples=num_samples).to(self.device)
        self._extended_mesh_cache = None
        self._extended_mesh_bs = 0

    def render(self, R, T, return_tensor=False, return_rgb=True, return_depth=True, clean_depth=False, dt=None):
        """
        Renders RGB image and depth map for given camera poses.

        Args:
            R (torch.Tensor): Rotation matrix (World -> View), shape (3, 3) or (B, 3, 3).
            T (torch.Tensor): Translation vector (World -> View), shape (3,) or (B, 3).
            return_tensor (bool, optional): If True, returns PyTorch tensors with gradients. Default False.
            return_rgb (bool, optional): Whether to render RGB image. Default True.
            return_depth (bool, optional): Whether to render depth map. Default True.
            clean_depth (bool, optional): Clean depth map. Default False.
            dt (float, optional): Optional time step size.
            
        Returns:
            tuple: (rgb_image, depth_map)
        """
        # Ensure tensors
        if not torch.is_tensor(R):
            R = torch.tensor(R, device=self.device, dtype=torch.float32)
        if not torch.is_tensor(T):
            T = torch.tensor(T, device=self.device, dtype=torch.float32)

        # Batch handling
        is_batch = True
        if R.dim() == 2: 
            R = R.unsqueeze(0)
            is_batch = False
        if T.dim() == 1: 
            T = T.unsqueeze(0)
        
        # Instantiate cameras
        cameras = PerspectiveCameras(
            focal_length=self.focal_length,
            principal_point=self.principal_point,
            image_size=self.image_size_tensor,
            in_ndc=False,
            R=R,
            T=T,
            device=self.device
        )
        
        # Extend mesh to match batch size
        bs = len(cameras)
        if self._extended_mesh_bs != bs or self._extended_mesh_cache is None:
            self._extended_mesh_cache = self.render_mesh.extend(bs)
            self._extended_mesh_bs = bs
        meshes = self._extended_mesh_cache
        fragments = self.rasterizer(meshes, cameras=cameras)
        
        rgb_images = None
        depth_maps = None

        if return_rgb:
            images = self.shader(fragments, meshes, cameras=cameras)
            rgb_images = images[..., :3]

        if return_depth:
            depth_maps = fragments.zbuf[..., 0]

        if not is_batch:
            if rgb_images is not None:
                rgb_images = rgb_images[0]
            if depth_maps is not None:
                depth_maps = depth_maps[0]

        if return_tensor:
            if clean_depth:
                depth_maps = self.clean_depth_map(depth_maps)
            return rgb_images, depth_maps

        rgb_out = None
        depth_out = None
        if rgb_images is not None:
            rgb_out = rgb_images.detach().cpu().numpy()
        if depth_maps is not None:
            depth_out = depth_maps.detach().cpu().numpy()
        
        return rgb_out, depth_out

    def render_with_mesh(self, mesh_extended, R, T,
                         return_rgb=True, return_depth=True):
        """
        Renders directly with pre-extended mesh, skipping internal extend cache.
        Optimized for per-group rendering.
        """
        cameras = PerspectiveCameras(
            focal_length=self.focal_length,
            principal_point=self.principal_point,
            image_size=self.image_size_tensor,
            in_ndc=False, R=R, T=T, device=self.device,
        )
        fragments = self.rasterizer(mesh_extended, cameras=cameras)
        rgb_images = None
        depth_maps = None
        if return_rgb:
            images = self.shader(fragments, mesh_extended, cameras=cameras)
            rgb_images = images[..., :3]
        if return_depth:
            depth_maps = fragments.zbuf[..., 0]
        return rgb_images, depth_maps

    def compute_view_matrix(self, p_ros, R_ros, camera_pitch_deg=None,
                            cam_offset_body=None, cam_mount_R=None):
        """
        Converts ROS quadrotor states to PyTorch3D renderer view matrices (R, T).

        Args:
            p_ros (torch.Tensor): Quadrotor position (ROS World Frame ENU), shape (B, 3).
            R_ros (torch.Tensor): Quadrotor attitude matrix (Body -> ROS World), shape (B, 3, 3).
            camera_pitch_deg (float|Tensor, optional): Camera mounting pitch angle (deg).
            cam_offset_body (list or Tensor, optional): Camera offset in body frame [x, y, z].
            cam_mount_R (Tensor, optional): Camera mounting rotation matrix (3,3) or (B,3,3).

        Returns:
            tuple: (R_view, T_view) - World-to-View transforms, shapes (B,3,3), (B,3).
        """
        B = p_ros.shape[0]
        device = p_ros.device
        
        # Translation offset
        if cam_offset_body is None:
            cam_offset_body = [0.0, 0.0, 0.0]
        
        if not torch.is_tensor(cam_offset_body):
            cam_offset_body = torch.tensor(cam_offset_body, device=device, dtype=torch.float32)
        
        if cam_offset_body.dim() == 1:
            cam_offset_body = cam_offset_body.view(1, 3, 1).expand(B, -1, -1)
        elif cam_offset_body.dim() == 2:
            cam_offset_body = cam_offset_body.unsqueeze(2)
            
        p_cam_ros = p_ros + torch.bmm(R_ros, cam_offset_body).squeeze(2)
        
        # Mount rotation matrix
        if cam_mount_R is not None:
            R_mount = cam_mount_R
            if R_mount.dim() == 2:
                R_mount = R_mount.unsqueeze(0).expand(B, -1, -1)
        else:
            if camera_pitch_deg is None:
                camera_pitch_deg = 10.0
            R_mount = build_cam_mount_R(
                pitch_deg=camera_pitch_deg, device=device, batch_size=B,
            )
        
        # Compute Look At direction and Up vector in body frame
        forward_canonical = self._fwd_canonical.expand(B, -1, -1)
        up_canonical = self._up_canonical.expand(B, -1, -1)
        
        look_dir_body = torch.bmm(R_mount, forward_canonical)
        up_dir_body = torch.bmm(R_mount, up_canonical)
        
        # Transform to world frame
        p_target_ros = p_cam_ros + torch.bmm(R_ros, look_dir_body).squeeze(2)
        up_vec_ros = torch.bmm(R_ros, up_dir_body).squeeze(2)
        
        # Transform vectors to PyTorch3D World coordinates
        p_cam_pt3d = transform_pos_ros2pt3d(p_cam_ros)
        p_at_pt3d = transform_pos_ros2pt3d(p_target_ros)
        up_vec_pt3d = transform_pos_ros2pt3d(up_vec_ros)
        
        # Compute World-to-View transforms via look_at_view_transform
        R_view, T_view = look_at_view_transform(
            eye=p_cam_pt3d,
            at=p_at_pt3d,
            up=up_vec_pt3d,
            device=device
        )
        
        return R_view, T_view

    @staticmethod
    def clean_depth_map(depth, min_dist=0.2, max_dist=10.0):
        """
        Cleans depth map, setting invalid background (-1) or out-of-range pixels to NaN.

        Args:
            depth (torch.Tensor or numpy.ndarray): Input depth map.
            min_dist (float, optional): Min valid distance, default 0.2.
            max_dist (float, optional): Max valid distance, default 10.0.

        Returns:
            torch.Tensor or numpy.ndarray: Cleaned depth map.
        """
        if torch.is_tensor(depth):
            depth = depth.clone()
        else:
            depth = depth.copy()
        invalid_mask = (depth == -1) | (depth > max_dist) | (depth < min_dist)
        depth[invalid_mask] = float('nan')
        return depth


class DroneRendererVariant:
    """
    Lightweight renderer variant sharing mesh/lights/obstacle_pcd.
    """

    def __init__(self, parent, image_size, focal_length, z_clip_value=0.3,
                 max_faces_per_bin=50000):
        self.parent = parent
        self.device = parent.device
        self.image_size = image_size
        H, W = image_size

        fl = float(focal_length)
        self.focal_length = torch.tensor([[fl, fl]], dtype=torch.float32, device=self.device)
        self.principal_point = torch.tensor(
            [[W / 2.0, H / 2.0]], dtype=torch.float32, device=self.device)
        self.image_size_tensor = torch.tensor(
            [[H, W]], dtype=torch.float32, device=self.device)

        self.raster_settings = RasterizationSettings(
            image_size=image_size,
            blur_radius=0.0,
            faces_per_pixel=1,
            perspective_correct=True,
            z_clip_value=z_clip_value,
            max_faces_per_bin=max_faces_per_bin,
        )
        self.rasterizer = MeshRasterizer(raster_settings=self.raster_settings)
        self.shader = SoftPhongShader(device=self.device, lights=parent.lights)

    @property
    def mesh(self):
        return self.parent.mesh

    @property
    def render_mesh(self):
        return self.parent.render_mesh

    @property
    def obstacle_pcd(self):
        return self.parent.obstacle_pcd

    @property
    def full_obstacle_pcd(self):
        return self.parent.full_obstacle_pcd

    @property
    def lights(self):
        return self.parent.lights

    def compute_view_matrix(self, p_ros, R_ros, camera_pitch_deg=None,
                            cam_offset_body=None, cam_mount_R=None):
        """Delegates view matrix calculation to parent."""
        return self.parent.compute_view_matrix(
            p_ros, R_ros, camera_pitch_deg, cam_offset_body, cam_mount_R)

    @torch.no_grad()
    def render(self, R, T, return_tensor=True, return_rgb=True, return_depth=True, **_kw):
        """Renders without tracking gradients (default for evaluation/visualization)."""
        if not torch.is_tensor(R):
            R = torch.tensor(R, device=self.device, dtype=torch.float32)
        if not torch.is_tensor(T):
            T = torch.tensor(T, device=self.device, dtype=torch.float32)
        if R.dim() == 2:
            R = R.unsqueeze(0)
        if T.dim() == 1:
            T = T.unsqueeze(0)

        cameras = PerspectiveCameras(
            focal_length=self.focal_length,
            principal_point=self.principal_point,
            image_size=self.image_size_tensor,
            in_ndc=False, R=R, T=T, device=self.device,
        )
        mesh = self.parent.render_mesh.extend(len(cameras))
        fragments = self.rasterizer(mesh, cameras=cameras)

        rgb_images = None
        depth_maps = None
        if return_rgb:
            images = self.shader(fragments, mesh, cameras=cameras)
            rgb_images = images[..., :3]
        if return_depth:
            depth_maps = fragments.zbuf[..., 0]

        if not return_tensor:
            if rgb_images is not None:
                rgb_images = rgb_images.detach().cpu().numpy()
            if depth_maps is not None:
                depth_maps = depth_maps.detach().cpu().numpy()
        return rgb_images, depth_maps


# ============================================================
# Drone Mesh Utilities
# ============================================================

def compute_drone_safety_radius(drone_mesh_path, device=None, aero_margin=0.05):
    """
    Computes safety radius from drone mesh = bounding sphere radius + aerodynamic interference margin.

    Args:
        drone_mesh_path: Path to .obj file.
        device: Computation device.
        aero_margin: Aerodynamic interference margin (m), default 0.05.

    Returns:
        float: Safety radius (meters).
    """
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    mesh = load_objs_as_meshes([drone_mesh_path], device=device)
    verts = mesh.verts_packed()  # (V, 3)
    centroid = verts.mean(dim=0)
    bounding_radius = (verts - centroid).norm(dim=1).max().item()
    return bounding_radius + aero_margin


def load_drone_mesh(drone_mesh_path, device=None, scale=1.0, max_faces=500):
    """
    Loads drone mesh and returns Meshes object + bounding sphere information.

    Simplifies mesh if face count exceeds max_faces.

    Args:
        drone_mesh_path: Path to .obj file.
        device: Computation device.
        scale: Scale factor.
        max_faces: Maximum face count allowed before decimation. Default 500.

    Returns:
        tuple: (mesh, centroid, bounding_radius)
    """
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    mesh = load_objs_as_meshes([drone_mesh_path], device=device)
    if mesh.textures is None:
        verts = mesh.verts_list()[0]
        verts_rgb = torch.ones_like(verts)[None]
        mesh.textures = TexturesVertex(verts_features=verts_rgb)

    verts = mesh.verts_packed()
    centroid = verts.mean(dim=0)
    bounding_radius = float((verts - centroid).norm(dim=1).max().item())

    n_faces = mesh.faces_packed().shape[0]
    if max_faces and max_faces > 0 and n_faces > max_faces:
        from scene_generator import _decimate_mesh
        mesh = _decimate_mesh(mesh, max_faces, device=device)
        n_after = mesh.faces_packed().shape[0]
        print(f"  [DroneMesh] Decimated: {n_faces} -> {n_after} faces "
              f"({(1 - n_after/n_faces)*100:.0f}% reduction)")
    return mesh, centroid, bounding_radius


def transform_pos_ros2pt3d(pos):
    """
    Transforms position vector from ROS (ENU) frame to PyTorch3D rendering frame.

    ROS (ENU): +X: East, +Y: North, +Z: Up
    PyTorch3D World: +X: West, +Y: Up, +Z: North
    Mapping: (x, y, z) -> (-x, z, y)

    Args:
        pos (torch.Tensor): Position in ROS frame, shape (..., 3).

    Returns:
        torch.Tensor: Position in PyTorch3D frame, shape (..., 3).
    """
    x = pos[..., 0]
    y = pos[..., 1]
    z = pos[..., 2]
    return torch.stack([-x, z, y], dim=-1)

def transform_rot_ros2pt3d(R):
    """
    Transforms rotation matrix (Body -> World) from ROS frame to PyTorch3D frame.

    Args:
        R (torch.Tensor): Rotation matrix in ROS frame, shape (..., 3, 3).

    Returns:
        torch.Tensor: Rotation matrix in PyTorch3D frame, shape (..., 3, 3).
    """
    r0 = transform_pos_ros2pt3d(R[..., 0])  # Body X axis
    r1 = transform_pos_ros2pt3d(R[..., 1])  # Body Y axis
    r2 = transform_pos_ros2pt3d(R[..., 2])  # Body Z axis
    return torch.stack([r0, r1, r2], dim=-1)

if __name__ == "__main__":
    import os
    import matplotlib.pyplot as plt
    
    DATA_DIR = "./data"
    obj_filename = os.path.join(DATA_DIR, "sample/sample.obj")
    
    if os.path.exists(obj_filename):
        renderer = DroneRenderer(obj_filename)
        R, T = look_at_view_transform(dist=2.7, elev=0, azim=180, device=renderer.device)
        rgb, depth = renderer.render(R, T)
        clean_depth = renderer.clean_depth_map(depth)
        
        print(f"Rendered RGB shape: {rgb.shape}")
        print(f"Rendered depth shape: {depth.shape}")
        
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        if torch.is_tensor(rgb):
            plt.imshow(rgb.cpu().numpy())
        else:
            plt.imshow(rgb)
        plt.title("RGB")
        plt.subplot(1, 2, 2)
        if torch.is_tensor(clean_depth):
            plt.imshow(clean_depth.cpu().numpy(), cmap="viridis")
        else:
            plt.imshow(clean_depth, cmap="viridis")
        plt.title("Depth")
        plt.show()
    else:
        print(f"Test file not found: {obj_filename}")
