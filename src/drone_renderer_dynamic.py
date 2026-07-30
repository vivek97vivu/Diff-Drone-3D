"""
Dynamic Scene Drone Renderer Module

Extends DroneRenderer to support multi-obstacle scene composition, dynamic obstacle translation/rotation, and randomized obstacle setups.

Core Classes:
- DynamicObstacle: Single dynamic obstacle (position/velocity/rotation state).
- DynamicSceneRenderer: Inherits from DroneRenderer, supports multi-obstacle composition.
- DynamicDroneSimulator: Wraps DroneSimulator, automatically updating obstacles.

Key Features:
- Multi-mesh composition: join_meshes_as_scene merges static background with dynamic obstacles.
- Basic primitives: Built-in sphere and cube meshes.
- Custom meshes: Supports loading .obj files as obstacles.
- Obstacle dynamics: Linear and angular velocities.
- Point cloud synchronization: Real-time update of point clouds for collision detection.
- Randomization interface: randomize_obstacles() generates random scenes in one call.
"""

import torch
from typing import List, Optional, Tuple, Union

from pytorch3d.structures import Meshes, join_meshes_as_scene
from pytorch3d.ops import sample_points_from_meshes, knn_points
from pytorch3d.io import load_objs_as_meshes
from pytorch3d.renderer import (
    RasterizationSettings,
    MeshRasterizer,
    SoftPhongShader,
    PerspectiveCameras,
    PointLights,
    TexturesVertex,
)
from pytorch3d.transforms import Transform3d, Rotate, Translate

from drone_renderer import DroneRenderer

# Supported motion modes for dynamic obstacles
MOTION_MODES = ('linear', 'sinusoidal', 'circular', 'figure8', 'pendulum', 'static')


class DynamicObstacle:
    """
    Dynamic obstacle class.
    
    Encapsulates single obstacle mesh, position, velocity, and state transitions.
    """
    def __init__(self, 
                 mesh: Meshes,
                 position: torch.Tensor = None,
                 velocity: torch.Tensor = None,
                 rotation: torch.Tensor = None,
                 angular_velocity: torch.Tensor = None,
                 scale: float = 1.0,
                 num_pcd_samples: int = 500,
                 device: torch.device = None,
                 motion_mode: str = 'linear',
                 motion_params: dict = None):
        """
        Args:
            mesh: PyTorch3D Meshes object
            position: Position (3,), default origin
            velocity: Linear velocity (3,), default stationary
            rotation: Rotation matrix (3, 3), default identity
            angular_velocity: Angular velocity (3,), default no rotation
            scale: Scale factor
            num_pcd_samples: Point cloud sample count (sampled once at init, reused thereafter)
            device: Computation device
            motion_mode: Motion mode string, see MOTION_MODES
            motion_params: Motion parameters dict, see _precompute_motion
        """
        self.device = device or mesh.device
        self.original_mesh = mesh
        self.scale = scale
        
        # State initialization - ensure all tensors are on correct device
        self.position = torch.as_tensor(position, dtype=torch.float32, device=self.device) if position is not None else torch.zeros(3, device=self.device)
        self.velocity = torch.as_tensor(velocity, dtype=torch.float32, device=self.device) if velocity is not None else torch.zeros(3, device=self.device)
        self.rotation = torch.as_tensor(rotation, dtype=torch.float32, device=self.device) if rotation is not None else torch.eye(3, device=self.device)
        self.angular_velocity = torch.as_tensor(angular_velocity, dtype=torch.float32, device=self.device) if angular_velocity is not None else torch.zeros(3, device=self.device)
        
        # Cache transformed mesh
        self._transformed_mesh = None
        self._needs_update = True
        
        # Cache local frame point cloud (sampled once, only transformed later)
        self._local_pcd = sample_points_from_meshes(
            mesh, num_samples=num_pcd_samples
        ).squeeze(0) * self.scale  # (N, 3), scaled


        # Motion mode (analytical position computation, zero error accumulation)
        self.motion_mode = motion_mode
        self.motion_params = motion_params if motion_params is not None else {}
        self._initial_position = self.position.clone()
        self._initial_rotation = self.rotation.clone()
        self._elapsed_time = torch.tensor(0.0, device=self.device)
        self._precompute_motion()
        self._precompute_rotation()
        self._I3 = torch.eye(3, device=self.device)  # Cache identity matrix to avoid reconstruction per step

    # ----------------------------------------------------------------
    # Motion Mode Precomputation
    # ----------------------------------------------------------------

    def _precompute_motion(self):
        """Precomputes motion mode default parameters to avoid per-step lookup."""
        p = self.motion_params
        mode = self.motion_mode
        if mode in ('sinusoidal', 'pendulum'):
            if 'axis' not in p:
                v_n = self.velocity.norm().item()
                p['axis'] = (self.velocity / v_n) if v_n > 1e-6 else \
                    torch.tensor([1.0, 0.0, 0.0], device=self.device)
            p.setdefault('amplitude', 1.0)
            p.setdefault('frequency', 0.5)
            p.setdefault('phase', 0.0)
        elif mode in ('circular', 'figure8'):
            if 'plane_u' not in p:
                p['plane_u'] = torch.tensor([1.0, 0.0, 0.0], device=self.device)
                p['plane_v'] = torch.tensor([0.0, 0.0, 1.0], device=self.device)
            if mode == 'circular':
                p.setdefault('radius', 1.0)
            else:
                p.setdefault('amplitude_u', 1.0)
                p.setdefault('amplitude_v', 0.5)
            p.setdefault('frequency', 0.3)

    def _precompute_rotation(self):
        """Precomputes Rodrigues rotation auxiliary matrices for angular velocity."""
        omega = self.angular_velocity.norm().item()
        if omega > 1e-6:
            self._has_angular_vel = True
            self._rot_omega = omega
            ax = self.angular_velocity / omega
            K = torch.zeros(3, 3, device=self.device)
            K[0, 1], K[0, 2] = -ax[2], ax[1]
            K[1, 0], K[1, 2] = ax[2], -ax[0]
            K[2, 0], K[2, 1] = -ax[1], ax[0]
            self._rot_K = K
            self._rot_KK = K @ K
        else:
            self._has_angular_vel = False

    # ----------------------------------------------------------------
    # step
    # ----------------------------------------------------------------

    def step(self, dt: float):
        """Updates obstacle state (analytical position calculation, no accumulated drift)."""
        self._elapsed_time += dt
        t = self._elapsed_time
        mode = self.motion_mode
        p = self.motion_params
        _TWO_PI = 6.283185307179586

        if mode == 'static' and not self._has_angular_vel:
            return  # Completely static, skip

        if mode == 'linear':
            self.position = self._initial_position + self.velocity * t
        elif mode == 'sinusoidal':
            angle = p['frequency'] * _TWO_PI * t + p['phase']
            val = p['amplitude'] * angle.sin()
            self.position = self._initial_position + p['axis'] * val
        elif mode == 'circular':
            angle = p['frequency'] * _TWO_PI * t
            self.position = (self._initial_position
                             + p['radius'] * (angle.cos() * p['plane_u']
                                              + angle.sin() * p['plane_v']))
        elif mode == 'figure8':
            angle = p['frequency'] * _TWO_PI * t
            self.position = (self._initial_position
                             + p['amplitude_u'] * angle.sin() * p['plane_u']
                             + p['amplitude_v'] * (2.0 * angle).sin() * p['plane_v'])
        elif mode == 'pendulum':
            angle = p['frequency'] * _TWO_PI * t + p['phase']
            val = p['amplitude'] * angle.sin().abs()
            self.position = self._initial_position + p['axis'] * val
        # 'static' -> position unchanged

        # Analytical rotation (Rodrigues formula from initial orientation)
        if self._has_angular_vel:
            a = self._rot_omega * t
            sa, ca = a.sin(), a.cos()
            delta_R = self._I3 + sa * self._rot_K + (1.0 - ca) * self._rot_KK
            self.rotation = delta_R @ self._initial_rotation

        self._needs_update = True

    def get_transformed_mesh(self) -> Meshes:
        """Returns the transformed mesh."""
        if self._needs_update or self._transformed_mesh is None:
            self._transformed_mesh = self._apply_transform()
            self._needs_update = False
        return self._transformed_mesh
    
    def _apply_transform(self) -> Meshes:
        """Applies current transformation to mesh."""
        verts = self.original_mesh.verts_packed()  # (V, 3)
        
        # Apply scaling
        verts = verts * self.scale
        
        # Apply rotation
        verts = verts @ self.rotation.T
        
        # Apply translation
        verts = verts + self.position
        
        # Reconstruct mesh
        faces = self.original_mesh.faces_packed()
        textures = self.original_mesh.textures
        
        new_mesh = Meshes(
            verts=[verts],
            faces=[faces],
            textures=textures
        )
        return new_mesh
    
    def set_position(self, position: torch.Tensor):
        """Sets position and resets motion origin baseline."""
        self.position = position.to(self.device)
        self._initial_position = self.position.clone()
        self._elapsed_time = self._elapsed_time.new_tensor(0.0)
        self._needs_update = True
        
    def set_velocity(self, velocity: torch.Tensor):
        """Sets linear velocity."""
        self.velocity = velocity.to(self.device)

    def get_transformed_pcd(self) -> torch.Tensor:
        """Gets point cloud under current pose (reuses cached local PCD + transformation)."""
        pcd = self._local_pcd @ self.rotation.T + self.position  # (N, 3)
        return pcd.unsqueeze(0)  # (1, N, 3)


class DynamicSceneRenderer(DroneRenderer):
    """
    Dynamic Scene Renderer.
    
    Inherits from DroneRenderer, adding support for dynamic obstacles.
    """
    
    def __init__(self,
                 static_mesh_path: str,
                 device: torch.device = None,
                 image_size: Tuple[int, int] = (480, 640),
                 focal_length: float = 500.0,
                 principal_point: Tuple[float, float] = None,
                 lights_location: List[List[float]] = [[0.0, 0.0, -3.0]],
                 num_samples: int = 20000,
                 subdivide_times: int = 3):
        """
        Initializes Dynamic Scene Renderer.
        
        Args:
            static_mesh_path: Path to static background mesh
            subdivide_times: Mesh subdivision level, default 3. Solves large polygon rasterization issues.
            Other parameters match DroneRenderer.
        """
        # Call parent class initializer
        super().__init__(
            mesh_path=static_mesh_path,
            device=device,
            image_size=image_size,
            focal_length=focal_length,
            principal_point=principal_point,
            lights_location=lights_location,
            num_samples=num_samples,
            subdivide_times=subdivide_times
        )
        
        # Store static mesh
        self.static_mesh = self.mesh
        self.static_pcd = self.obstacle_pcd.clone()
        
        # Dynamic obstacles list
        self.dynamic_obstacles: List[DynamicObstacle] = []
        
        # Dynamic obstacle point cloud (for collision detection)
        self.dynamic_pcd = None
        
    def add_obstacle(self, 
                      mesh_or_path: Union[Meshes, str],
                      position: torch.Tensor = None,
                      velocity: torch.Tensor = None,
                      scale: float = 1.0,
                      num_samples: int = 1000,
                      subdivide_times: int = 0) -> int:
        """
        Adds a dynamic obstacle.
        
        Args:
            mesh_or_path: Meshes object or .obj file path
            position: Initial position
            velocity: Initial velocity
            scale: Scale factor
            num_samples: Point cloud sample count
            subdivide_times: Mesh subdivision count, default 0 (dynamic obstacles are usually small)
            
        Returns:
            Obstacle index
        """
        # Load mesh
        if isinstance(mesh_or_path, str):
            mesh = self._load_mesh(mesh_or_path, subdivide_times=subdivide_times)
        else:
            mesh = mesh_or_path
            
        # Create dynamic obstacle
        obstacle = DynamicObstacle(
            mesh=mesh,
            position=position,
            velocity=velocity,
            scale=scale,
            device=self.device
        )
        
        self.dynamic_obstacles.append(obstacle)
        
        # Update composite scene
        self._update_scene()
        
        return len(self.dynamic_obstacles) - 1
    
    def add_primitive_obstacle(self,
                               primitive_type: str = 'sphere',
                               position: torch.Tensor = None,
                               velocity: torch.Tensor = None,
                               scale: float = 1.0,
                               **kwargs) -> int:
        """
        Adds a primitive geometry obstacle.
        
        Args:
            primitive_type: 'sphere', 'cube', 'cylinder'
            position: Initial position
            velocity: Initial velocity
            scale: Scale factor
            
        Returns:
            Obstacle index
        """
        from pytorch3d.utils import ico_sphere
        import os
        
        _base_model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'base_model')
        _PRIM_MAP = {'sphere': 'Sphere1_1', 'cube': 'Cube', 'cylinder': 'Cylinder2_2_2',
                      'cone': 'Cone2_2_2', 'torus': 'Torus5_5_1'}

        prim_name = _PRIM_MAP.get(primitive_type)
        if prim_name is not None:
            obj_path = os.path.join(_base_model_dir, f'{prim_name}.obj')
            if os.path.exists(obj_path):
                from pytorch3d.io import load_objs_as_meshes
                mesh = load_objs_as_meshes([obj_path], device=self.device)
                # Center + normalize to unit bounding sphere
                verts = mesh.verts_packed()
                centroid = verts.mean(dim=0)
                verts = verts - centroid
                radius = verts.norm(dim=1).max().item()
                if radius > 1e-6:
                    verts = verts / radius
                mesh = Meshes(verts=[verts], faces=[mesh.faces_packed()], textures=mesh.textures)
            else:
                # Fallback to ico_sphere if file does not exist
                mesh = ico_sphere(level=2, device=self.device)
        elif primitive_type == 'sphere':
            level = kwargs.get('level', 2)
            mesh = ico_sphere(level=level, device=self.device)
        else:
            raise ValueError(f"Unsupported primitive type: {primitive_type}")
            
        # Add default texture
        verts = mesh.verts_list()[0]
        color = kwargs.get('color', [0.8, 0.2, 0.2])  # Default red
        verts_rgb = torch.tensor(color, device=self.device).expand(verts.shape[0], 3)[None]
        mesh.textures = TexturesVertex(verts_features=verts_rgb)
        
        return self.add_obstacle(mesh, position, velocity, scale)
    
    def remove_obstacle(self, index: int):
        """Removes obstacle at given index."""
        if 0 <= index < len(self.dynamic_obstacles):
            del self.dynamic_obstacles[index]
            self._update_scene()
            
    def clear_dynamic_obstacles(self):
        """Clears all dynamic obstacles."""
        self.dynamic_obstacles.clear()
        self._update_scene()
        
    def step_obstacles(self, dt: float):
        """
        Updates state for all dynamic obstacles.
        
        Args:
            dt: Time step size
        """
        for obstacle in self.dynamic_obstacles:
            obstacle.step(dt)
        self._update_scene()
        
    def set_obstacle_position(self, index: int, position: torch.Tensor):
        """Sets position of specific obstacle."""
        if 0 <= index < len(self.dynamic_obstacles):
            self.dynamic_obstacles[index].set_position(position)
            self._update_scene()
            
    def set_obstacle_velocity(self, index: int, velocity: torch.Tensor):
        """Sets velocity of specific obstacle."""
        if 0 <= index < len(self.dynamic_obstacles):
            self.dynamic_obstacles[index].set_velocity(velocity)
    
    def _update_scene(self):
        """Updates composite scene."""
        if len(self.dynamic_obstacles) == 0:
            # No dynamic obstacles, use static mesh
            self.mesh = self.static_mesh
            self.obstacle_pcd = self.static_pcd
            self.dynamic_pcd = None
        else:
            # Composite scene
            meshes_list = [self.static_mesh]
            dynamic_pcds = []
            
            for obstacle in self.dynamic_obstacles:
                transformed_mesh = obstacle.get_transformed_mesh()
                meshes_list.append(transformed_mesh)
                
                # Reuses cached local point cloud + transform
                pcd = obstacle.get_transformed_pcd()
                dynamic_pcds.append(pcd)
            
            # Merge all meshes
            self.mesh = join_meshes_as_scene(meshes_list)
            # Invalidate extend mesh cache as dynamic scene meshes change per step
            self._extended_mesh_cache = None
            self._extended_mesh_bs = 0
            
            # Merge point clouds
            if dynamic_pcds:
                self.dynamic_pcd = torch.cat(dynamic_pcds, dim=1)  # (1, N_total, 3)
                self.obstacle_pcd = torch.cat([self.static_pcd, self.dynamic_pcd], dim=1)
            else:
                self.obstacle_pcd = self.static_pcd
                
    def randomize_obstacles(self, 
                            num_obstacles: int = 3,
                            position_range: Tuple[float, float] = (-2.0, 2.0),
                            velocity_range: Tuple[float, float] = (-0.5, 0.5),
                            scale_range: Tuple[float, float] = (0.3, 1.0)):
        """
        Randomizes dynamic obstacle configuration.
        
        Args:
            num_obstacles: Number of obstacles
            position_range: Position range tuple
            velocity_range: Velocity range tuple
            scale_range: Scale range tuple
        """
        self.clear_dynamic_obstacles()
        
        for _ in range(num_obstacles):
            # Random position
            pos = torch.rand(3, device=self.device) * (position_range[1] - position_range[0]) + position_range[0]
            
            # Random velocity
            vel = torch.rand(3, device=self.device) * (velocity_range[1] - velocity_range[0]) + velocity_range[0]
            
            # Random scale
            scale = torch.rand(1, device=self.device).item() * (scale_range[1] - scale_range[0]) + scale_range[0]
            
            # Randomly choose shape
            primitive = ('sphere', 'cube')[torch.randint(2, (1,)).item()]
            color = torch.rand(3, device=self.device).tolist()
            
            self.add_primitive_obstacle(
                primitive_type=primitive,
                position=pos,
                velocity=vel,
                scale=scale,
                color=color
            )


class DynamicDroneSimulator:
    """
    Drone simulator supporting dynamic obstacles.
    
    Wraps DynamicSceneRenderer, providing an interface compatible with DroneSimulator.
    """
    
    def __init__(self, 
                 base_simulator,  # DroneSimulator instance
                 dynamic_renderer: DynamicSceneRenderer = None):
        """
        Args:
            base_simulator: Base DroneSimulator
            dynamic_renderer: Dynamic scene renderer (optional, created from base if omitted)
        """
        self.base = base_simulator
        
        if dynamic_renderer is not None:
            self.renderer = dynamic_renderer
            # Replace base simulator renderer
            self.base.renderer = dynamic_renderer
        else:
            # Create dynamic renderer from base simulator
            self.renderer = DynamicSceneRenderer(
                static_mesh_path=self.base.renderer.mesh_path if hasattr(self.base.renderer, 'mesh_path') else './data/sample/sample4.obj',
                device=self.base.device,
                image_size=self.base.renderer.image_size,
                focal_length=self.base.renderer.focal_length[0][0].item(),
            )
            self.base.renderer = self.renderer
            
    def step(self, *args, **kwargs):
        """Executes simulation step while updating dynamic obstacles."""
        # Update dynamic obstacles
        dt = kwargs.get('dt', self.base.dt)
        self.renderer.step_obstacles(dt)
        
        # Call base simulator step
        return self.base.step(*args, **kwargs)
    
    def reset(self):
        """Resets simulation environment."""
        self.base.reset()
        
    def randomize_dynamic_obstacles(self, **kwargs):
        """Randomizes dynamic obstacles."""
        self.renderer.randomize_obstacles(**kwargs)
        
    def __getattr__(self, name):
        """Proxies attribute lookups to base simulator."""
        if name == 'base':
            raise AttributeError(f"'{type(self).__name__}' object has no attribute 'base'")
        return getattr(self.base, name)
