import torch
import os
import sys
from pytorch3d.ops import knn_points, sample_points_from_meshes

try:
    from drone_dynamics import simulate_position_step, solve_attitude_from_thrust_and_goal_vec, update_dg
    from drone_renderer import (DroneRenderer, compute_drone_safety_radius,
                                load_drone_mesh, transform_pos_ros2pt3d, transform_rot_ros2pt3d,
                                build_cam_mount_R)
    from scene_generator import (SceneGenerator, sample_safe_points, sample_safe_targets,
                                  sample_cross_map_spawn_target, obj_to_ros, ros_to_obj)
except ImportError:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from drone_dynamics import simulate_position_step, solve_attitude_from_thrust_and_goal_vec, update_dg
    from drone_renderer import (DroneRenderer, compute_drone_safety_radius,
                                load_drone_mesh, transform_pos_ros2pt3d, transform_rot_ros2pt3d,
                                build_cam_mount_R)
    from scene_generator import (SceneGenerator, sample_safe_points, sample_safe_targets,
                                  sample_cross_map_spawn_target, obj_to_ros, ros_to_obj)

try:
    from drone_renderer_dynamic import DynamicObstacle, MOTION_MODES
except ImportError:
    DynamicObstacle = None
    MOTION_MODES = ('linear',)

_BASE_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'base_model')
_OBSTACLE_SHAPES = ('Cylinder2_2_2', 'Torus5_5_1', 'Cube', 'Cone2_2_2', 'Sphere1_1')

class DroneSimulator:
    def __init__(self, 
                 batch_size=4, 
                 dt=0.02, 
                 device=None,
                 mesh_path="data/sample/sample.obj",
                 image_size=(480, 640),
                 focal_length=500.0,
                 principal_point=None,
                 lights_location=[[0.0, 0.0, -3.0]],
                 num_samples=20000,
                 subdivide_times=0,
                 # Dynamics Parameters
                 enable_airmode=True,
                 enable_induced_drag=False,
                 noise_std=0.04,
                 grad_decay=0.8,
                 yaw_inertia=5.0,
                 yaw_ctl_delay=12.0,
                 pitch_ctl_delay=12.0,
                 drag_coef_lin=0.375,
                 drag_coef_quad=0.0,
                 z_drag_coef=1.0,
                 rotor_drag_coef=0.07,
                 airmode_coef=0.5,
                 gravity=9.80665,
                 # Initialization Bounds Parameters
                 init_p_range=2.0,
                 init_v_range=0.0,
                 init_dg_range=0.2,
                 init_margin_range=(0.3, 0.8),
                 # Execution Parameters
                 wind_std=0.1,
                 act_queue_len=2,
                 # Camera Parameters
                 cam_mode='auto',
                 cam_extrinsic=None,
                 cam_offset_body=None,
                 cam_mount_rpy=(0.0, 10.0, 0.0),
                 # Rendering Parameters
                 z_clip_value=0.3,
                 # Scene Randomization Parameters
                 enable_random_scene=False,
                 scene_generator=None,
                 safe_spawn_clearance=1.0,
                 min_spawn_inter_distance=0.0,
                 random_init_yaw=True,
                 # Drone Mesh Parameters
                 drone_mesh_path=None,
                 aero_margin=0.05,
                 max_drone_faces=500,
                 # Multi-drone Parameters
                 n_drones_per_group=1,
                 # Dynamic Obstacle Parameters
                 enable_dynamic_obstacles=False,
                 num_dynamic_obstacles_range=(2, 5),
                 dynamic_obstacle_speed_range=(-0.5, 0.5),
                 dynamic_obstacle_scale_range=(0.2, 0.8),
                 ):
        
        self.B = batch_size
        self.dt = dt
        self.device = device if device else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        # Dynamics Configuration
        self.enable_airmode = enable_airmode
        self.enable_induced_drag = enable_induced_drag
        self.noise_std = noise_std
        self.grad_decay = grad_decay
        self.yaw_inertia = yaw_inertia
        self.yaw_ctl_delay = yaw_ctl_delay
        self.pitch_ctl_delay = pitch_ctl_delay
        self.drag_coef_lin = drag_coef_lin
        self.drag_coef_quad = drag_coef_quad
        self.z_drag_coef = z_drag_coef
        self.rotor_drag_coef = rotor_drag_coef
        self.airmode_coef = airmode_coef
        self.gravity = gravity
        self.gravity_vec = torch.tensor([0, 0, -gravity], device=self.device).unsqueeze(0).repeat(self.B, 1)

        # Initialization & Execution Configuration
        self.init_p_range = init_p_range
        self.init_v_range = init_v_range
        self.init_dg_range = init_dg_range
        self.init_margin_range = init_margin_range
        self.wind_std = wind_std
        self.act_queue_len = act_queue_len
        self.cam_mode = cam_mode
        self.cam_offset_body = cam_offset_body
        self.cam_mount_rpy = cam_mount_rpy

        # Manual mode: parse 3x4 extrinsic matrix [R(3x3) | t(3x1)]
        self._cam_manual_R = None
        self._cam_manual_t = None
        if cam_extrinsic is not None:
            ext = torch.as_tensor(cam_extrinsic, device=self.device, dtype=torch.float32)
            if ext.numel() == 12:
                ext = ext.reshape(3, 4)
            self._cam_manual_R = ext[:, :3]
            self._cam_manual_t = ext[:, 3]
        self.num_samples = num_samples
        
        # Scene Randomization Configuration
        self.enable_random_scene = enable_random_scene
        self.scene_generator = scene_generator
        self.safe_spawn_clearance = safe_spawn_clearance
        self.min_spawn_inter_distance = min_spawn_inter_distance
        self.random_init_yaw = random_init_yaw
        
        # Multi-drone Interaction Configuration
        self.n_drones_per_group = n_drones_per_group
        self._inter_drone_eye_mask = None
        self._per_group_drone_meshes = None

        # Dynamic Obstacle Configuration
        self.enable_dynamic_obstacles = enable_dynamic_obstacles
        self.num_dynamic_obstacles_range = num_dynamic_obstacles_range
        self.dynamic_obstacle_speed_range = dynamic_obstacle_speed_range
        self.dynamic_obstacle_scale_range = dynamic_obstacle_scale_range
        self._dynamic_obstacles = []
        self._base_mesh_cache = {}
        
        # Drone Mesh Loading
        self.drone_mesh = None
        self.drone_bounding_radius = 0.15
        self.aero_margin = aero_margin
        if drone_mesh_path is not None:
            drone_mesh_path = self._resolve_path(drone_mesh_path)
            if os.path.exists(drone_mesh_path):
                self.drone_mesh, self._drone_centroid, self.drone_bounding_radius = \
                    load_drone_mesh(drone_mesh_path, device=self.device,
                                    max_faces=max_drone_faces)
                centered = self.drone_mesh.verts_packed() - self._drone_centroid
                self._drone_verts_centered = centered[:, [0, 2, 1]] * torch.tensor([1.0, -1.0, 1.0], device=self.device)

                x_front = self._drone_verts_centered[:, 0].max().item()
                z_bottom = self._drone_verts_centered[:, 2].min().item()
                self._mesh_cam_offset_base = torch.tensor(
                    [x_front * 1.15, 0.0, z_bottom * 0.3],
                    device=self.device,
                )
                print(f"[DroneSimulator] Drone mesh loaded: {drone_mesh_path}, "
                      f"faces={self.drone_mesh.faces_packed().shape[0]}, "
                      f"bounding radius={self.drone_bounding_radius:.3f}m, "
                      f"safety radius={self.drone_bounding_radius + aero_margin:.3f}m, "
                      f"base camera offset={self._mesh_cam_offset_base.tolist()}")
            else:
                print(f"[DroneSimulator] Warning: Drone mesh file missing: {drone_mesh_path}")

        # Renderer Initialization
        mesh_path = self._resolve_path(mesh_path)
        init_num_samples = 1 if enable_random_scene else num_samples
        if enable_random_scene:
            print(f"[Renderer] Loaded placeholder mesh: {mesh_path} (Random scene mode, skipping point cloud sampling)")
        else:
            print(f"Loading mesh from: {mesh_path}")
        self.renderer = DroneRenderer(
            mesh_path=mesh_path,
            device=self.device,
            image_size=image_size,
            focal_length=focal_length,
            principal_point=principal_point,
            lights_location=lights_location,
            num_samples=init_num_samples,
            subdivide_times=subdivide_times,
            z_clip_value=z_clip_value,
        )
        
        self.reset()

    @staticmethod
    def _resolve_path(path):
        """Resolves relative paths to absolute paths."""
        if not os.path.exists(path) and not path.startswith("/"):
            potential = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
            if os.path.exists(potential):
                return potential
        return path

    def reset(self):
        """Resets quadrotor state."""
        self.p = (torch.rand(self.B, 3, device=self.device) - 0.5) * 2 * self.init_p_range
        self.p[:, 2] = torch.rand(self.B, device=self.device) * self.init_p_range + 0.5

        self.v = torch.randn(self.B, 3, device=self.device) * self.init_v_range
        self.a = torch.zeros(self.B, 3, device=self.device)
        self.act_curr = torch.zeros(self.B, 3, device=self.device)
        self.R = torch.eye(3, device=self.device).unsqueeze(0).repeat(self.B, 1, 1)
        if self.random_init_yaw:
            yaw = (torch.rand(self.B, device=self.device) * 2.0 - 1.0) * torch.pi
            c = torch.cos(yaw)
            s = torch.sin(yaw)
            o = torch.zeros_like(yaw)
            l = torch.ones_like(yaw)
            self.R = torch.stack([
                c, -s, o,
                s, c, o,
                o, o, l,
            ], -1).reshape(self.B, 3, 3)
        
        self.dg = torch.randn((self.B, 3), device=self.device) * self.init_dg_range
        self.act_queue = [torch.zeros(self.B, 3, device=self.device) for _ in range(self.act_queue_len)]
        
        low, high = self.init_margin_range
        self.margin = torch.rand((self.B,), device=self.device) * (high - low) + low

        self._pitch_ctl_delay_sample = (
            self.pitch_ctl_delay
            + 1.2 * torch.randn((self.B, 1), device=self.device)
        )
        self._drag_coef_lin_sample = (
            torch.rand((self.B, 1), device=self.device) * 0.15 + 0.3
        )

        return self._get_state()

    def get_scaled_cam_offset(self):
        """Camera offset scaled by current margin (B, 3)."""
        if not hasattr(self, '_mesh_cam_offset_base'):
            return torch.zeros(self.B, 3, device=self.device)
        base_safety = self.drone_bounding_radius + self.aero_margin
        scales = (self.margin / base_safety).unsqueeze(1)
        return self._mesh_cam_offset_base.unsqueeze(0) * scales

    @torch.no_grad()
    def randomize_scene(self, num_obstacles=None):
        """Randomly generates a new scene and updates renderer mesh and point cloud."""
        if self.scene_generator is None:
            raise RuntimeError("randomize_scene() requires a SceneGenerator. "
                               "Pass scene_generator to DroneSimulator or set enable_random_scene=True.")
        
        scene_mesh, obstacle_info = self.scene_generator.generate(num_obstacles=num_obstacles)
        
        self.renderer.mesh = scene_mesh
        self.renderer.obstacle_pcd = sample_points_from_meshes(
            scene_mesh, num_samples=self.num_samples
        ).to(self.device)
        self.renderer._extended_mesh_cache = None
        self.renderer._extended_mesh_bs = 0
        
        return obstacle_info

    @torch.no_grad()
    def safe_reset(self, arena_range=None, z_range=(1.0, 6.0)):
        """Collision-safe environment reset using rejection sampling."""
        self.reset()
        
        if arena_range is None:
            arena_range = self.init_p_range
        
        safe_p_obj = sample_safe_points(
            obstacle_pcd=self.renderer.obstacle_pcd,
            num_points=self.B,
            arena_range=arena_range,
            z_range=z_range,
            min_clearance=self.safe_spawn_clearance,
            min_inter_distance=self.min_spawn_inter_distance,
            device=self.device,
        )
        
        self.p = obj_to_ros(safe_p_obj)
        
        return self._get_state()

    @torch.no_grad()
    def sample_safe_target(self, arena_range=None, z_range=(1.5, 6.0),
                           min_distance=3.0, max_distance=8.0):
        """Samples collision-safe target points for current spawn locations."""
        if arena_range is None:
            arena_range = self.init_p_range
        
        spawn_obj = ros_to_obj(self.p)
        
        targets_obj = sample_safe_targets(
            obstacle_pcd=self.renderer.obstacle_pcd,
            spawn_points=spawn_obj,
            arena_range=arena_range,
            z_range=z_range,
            min_clearance=self.safe_spawn_clearance,
            min_distance=min_distance,
            max_distance=max_distance,
            min_inter_distance=self.min_spawn_inter_distance,
            device=self.device,
        )
        
        return obj_to_ros(targets_obj)

    @torch.no_grad()
    def safe_reset_cross_map(self, arena_range=None, z_range=(1.0, 3.0)):
        """Cross-map collision-safe reset with spawn and target on opposite sides of arena."""
        self.reset()

        if arena_range is None:
            arena_range = self.init_p_range

        spawn_obj, target_obj = sample_cross_map_spawn_target(
            obstacle_pcd=self.renderer.obstacle_pcd,
            num_points=self.B,
            arena_range=arena_range,
            z_range=z_range,
            min_clearance=self.safe_spawn_clearance,
            min_inter_distance=self.min_spawn_inter_distance,
            device=self.device,
        )

        self.p = obj_to_ros(spawn_obj)

        return self._get_state(), obj_to_ros(target_obj)

    def step(self, act_cmd, target_pos_vector=None, v_wind=None, dt=None, override_grad_decay=None):
        """Executes single simulation step and updates quadrotor state."""
        current_dt = dt if dt is not None else self.dt
        p_old = self.p.clone()
        
        self.dg = update_dg(dg_curr=self.dg, dt=current_dt, noise_std=self.noise_std)

        self.act_queue.append(act_cmd)
        current_act_cmd = self.act_queue.pop(0)
        
        if v_wind is None:
            v_wind = torch.randn((self.B, 3), device=self.device) * self.wind_std
            
        self.p, self.v, self.a, self.act_curr = simulate_position_step(
            p=self.p,
            v=self.v,
            a=self.a,
            R=self.R,
            act_curr=self.act_curr,
            act_cmd=current_act_cmd,
            dt=current_dt,
            enable_airmode=self.enable_airmode,
            enable_induced_drag=self.enable_induced_drag,
            dg=self.dg,
            v_wind=v_wind,
            grad_decay=override_grad_decay if override_grad_decay is not None else self.grad_decay,
            pitch_ctl_delay=self._pitch_ctl_delay_sample,
            drag_coef_lin=self._drag_coef_lin_sample,
            drag_coef_quad=self.drag_coef_quad,
            z_drag_coef=self.z_drag_coef,
            rotor_drag_coef=self.rotor_drag_coef,
            airmode_coef=self.airmode_coef
        )
        
        thrust_net = self.act_curr - self.gravity_vec
        
        if target_pos_vector is None:
            velocity_vector = self.p - p_old
        else:
            velocity_vector = target_pos_vector
            
        self.R = solve_attitude_from_thrust_and_goal_vec(
            thrust_vector=thrust_net,
            velocity=velocity_vector,
            R_old=self.R,
            yaw_inertia=self.yaw_inertia,
            dt=current_dt,
            yaw_ctl_delay=self.yaw_ctl_delay
        )

        if self._dynamic_obstacles:
            self._step_dynamic_obstacles(current_dt)

        return self._get_state()

    def _update_render_scene(self):
        """Precomputes dynamic mesh data for current frame for per-group rendering."""
        self._frame_obs_meshes = []
        self._frame_obs_pcds = []
        for obs in self._dynamic_obstacles:
            self._frame_obs_meshes.append(obs.get_transformed_mesh())
            self._frame_obs_pcds.append(obs.get_transformed_pcd())

        self._frame_drone_verts_all = None
        if self.drone_mesh is not None and self.n_drones_per_group > 1:
            verts_all = self._compute_drone_verts()
            G = self.n_drones_per_group
            if self.B <= G:
                self._per_group_drone_meshes = None
                all_drone_meshes = self._verts_to_meshes(verts_all)
                self.renderer.set_dynamic_meshes(
                    all_drone_meshes + self._frame_obs_meshes,
                    self._frame_obs_pcds if self._frame_obs_pcds else None,
                )
                return

            n_groups = self.B // G
            self._frame_drone_verts_all = verts_all
            self._per_group_drone_meshes = [
                list(range(g * G, g * G + G)) for g in range(n_groups)
            ]
        else:
            self._per_group_drone_meshes = None

        if self._per_group_drone_meshes is None:
            if self._frame_obs_meshes:
                self.renderer.set_dynamic_meshes(
                    self._frame_obs_meshes,
                    self._frame_obs_pcds if self._frame_obs_pcds else None)
            elif self.renderer._dynamic_meshes:
                self.renderer.clear_dynamic_meshes()

    def _render_per_group(self, renderer, R_camera, T_camera, **render_kw):
        """Per-group rendering: Cameras in each group see only drones in the same group + dynamic obstacles."""
        from pytorch3d.structures import Meshes

        parent = renderer.parent if hasattr(renderer, 'parent') else renderer
        G = self.n_drones_per_group
        n_groups = len(self._per_group_drone_meshes)
        obs_meshes = self._frame_obs_meshes
        obs_pcds = self._frame_obs_pcds if self._frame_obs_pcds else None
        base_mesh = parent.mesh

        use_fast = (
            not hasattr(renderer, 'parent')
            and render_kw.get('return_tensor', False)
            and self._frame_drone_verts_all is not None
        )

        rgb_parts = []
        depth_parts = []

        if use_fast:
            rw_kw = {k: v for k, v in render_kw.items()
                     if k in ('return_rgb', 'return_depth')}

            base_verts = base_mesh.verts_packed()
            base_faces = base_mesh.faces_packed()
            V_b = base_verts.shape[0]

            if obs_meshes:
                obs_verts_list = [m.verts_packed() for m in obs_meshes]
                obs_faces_list = []
                offset = V_b
                for m in obs_meshes:
                    obs_faces_list.append(m.faces_packed() + offset)
                    offset += m.verts_packed().shape[0]
                shared_verts = torch.cat([base_verts] + obs_verts_list)
                shared_faces = torch.cat([base_faces] + obs_faces_list)
                V_shared = shared_verts.shape[0]
            else:
                shared_verts = base_verts
                shared_faces = base_faces
                V_shared = V_b

            drone_faces_tpl = self.drone_mesh.faces_packed()
            verts_all = self._frame_drone_verts_all
            V_d = verts_all.shape[1]

            drone_offsets = V_shared + torch.arange(
                G, device=self.device, dtype=torch.long).view(G, 1, 1) * V_d
            drone_faces_block = (drone_faces_tpl.unsqueeze(0).expand(G, -1, -1)
                                 + drone_offsets).reshape(-1, 3)

            for g in range(n_groups):
                group_indices = self._per_group_drone_meshes[g]
                drone_verts_cat = verts_all[group_indices].reshape(-1, 3)
                combined_verts = torch.cat([shared_verts, drone_verts_cat])
                combined_faces = torch.cat([shared_faces, drone_faces_block])

                scene_mesh = Meshes(verts=[combined_verts], faces=[combined_faces])
                mesh_ext = scene_mesh.extend(G)
                rgb_g, depth_g = parent.render_with_mesh(
                    mesh_ext, R_camera[g*G:(g+1)*G], T_camera[g*G:(g+1)*G], **rw_kw)
                if rgb_g is not None:
                    rgb_parts.append(rgb_g)
                if depth_g is not None:
                    depth_parts.append(depth_g)

            remainder = self.B - n_groups * G
            if remainder > 0:
                sl = slice(n_groups * G, self.B)
                scene_mesh = Meshes(verts=[shared_verts], faces=[shared_faces])
                mesh_ext = scene_mesh.extend(remainder)
                rgb_g, depth_g = parent.render_with_mesh(
                    mesh_ext, R_camera[sl], T_camera[sl], **rw_kw)
                if rgb_g is not None:
                    rgb_parts.append(rgb_g)
                if depth_g is not None:
                    depth_parts.append(depth_g)
        else:
            verts_all = self._frame_drone_verts_all
            drone_meshes_lazy = self._verts_to_meshes(verts_all) if verts_all is not None else []
            for g in range(n_groups):
                group_indices = self._per_group_drone_meshes[g]
                group_meshes = [drone_meshes_lazy[i] for i in group_indices] + obs_meshes
                parent.set_dynamic_meshes(group_meshes, obs_pcds)
                g_sl = slice(g * G, (g + 1) * G)
                rgb_g, depth_g = renderer.render(
                    R=R_camera[g_sl], T=T_camera[g_sl], **render_kw)
                if rgb_g is not None:
                    rgb_parts.append(rgb_g)
                if depth_g is not None:
                    depth_parts.append(depth_g)

            remainder = self.B - n_groups * G
            if remainder > 0:
                sl = slice(n_groups * G, self.B)
                parent.set_dynamic_meshes(obs_meshes or [], obs_pcds)
                rgb_g, depth_g = renderer.render(
                    R=R_camera[sl], T=T_camera[sl], **render_kw)
                if rgb_g is not None:
                    rgb_parts.append(rgb_g)
                if depth_g is not None:
                    depth_parts.append(depth_g)

        parent.set_dynamic_meshes(obs_meshes or [], obs_pcds)

        rgb = torch.cat(rgb_parts, dim=0) if rgb_parts else None
        depth = torch.cat(depth_parts, dim=0) if depth_parts else None
        return rgb, depth

    def render_with_renderer(self, renderer, R_camera, T_camera, **render_kw):
        """Renders per-group scene with specified renderer."""
        if self._per_group_drone_meshes is not None:
            return self._render_per_group(renderer, R_camera, T_camera, **render_kw)
        return renderer.render(R=R_camera, T=T_camera, **render_kw)

    @torch.no_grad()
    def _compute_drone_verts(self):
        """Batched computation of transformed drone vertices in PyTorch3D frame."""
        base_verts = self._drone_verts_centered
        p_pt3d = transform_pos_ros2pt3d(self.p)
        base_safety = self.drone_bounding_radius + self.aero_margin

        R_pt3d = transform_rot_ros2pt3d(self.R)
        scales = (self.margin / base_safety).view(self.B, 1, 1)
        verts_all = torch.bmm(
            base_verts.unsqueeze(0).expand(self.B, -1, -1) * scales,
            R_pt3d.transpose(1, 2)
        ) + p_pt3d.unsqueeze(1)
        return verts_all

    @torch.no_grad()
    def _verts_to_meshes(self, verts_all):
        from pytorch3d.structures import Meshes
        base_faces = self.drone_mesh.faces_packed()
        base_tex = self.drone_mesh.textures
        return [Meshes(verts=[verts_all[b]], faces=[base_faces], textures=base_tex)
                for b in range(self.B)]

    @torch.no_grad()
    def _compose_drone_meshes(self):
        return self._verts_to_meshes(self._compute_drone_verts())

    def _step_dynamic_obstacles(self, dt):
        for obs in self._dynamic_obstacles:
            obs.step(dt)

    @torch.no_grad()
    def _load_base_mesh(self, name):
        if name in self._base_mesh_cache:
            return self._base_mesh_cache[name]

        from pytorch3d.io import load_obj
        from pytorch3d.structures import Meshes
        from pytorch3d.renderer import TexturesVertex

        obj_path = os.path.join(_BASE_MODEL_DIR, f'{name}.obj')
        verts, faces_data, _ = load_obj(obj_path, load_textures=False)
        verts = verts.to(self.device)
        faces = faces_data.verts_idx.to(self.device)

        centroid = verts.mean(dim=0)
        verts = verts - centroid
        radius = verts.norm(dim=1).max().item()
        if radius > 1e-6:
            verts = verts / radius

        tex = TexturesVertex(verts_features=torch.ones(1, verts.shape[0], 3, device=self.device))
        mesh = Meshes(verts=[verts], faces=[faces], textures=tex)
        self._base_mesh_cache[name] = mesh
        return mesh

    @torch.no_grad()
    def randomize_dynamic_obstacles(self, arena_range=None):
        if DynamicObstacle is None:
            print("[DroneSimulator] Warning: Cannot import DynamicObstacle, skipping dynamic obstacles")
            return
        self.clear_dynamic_obstacles()

        if arena_range is None:
            arena_range = self.init_p_range

        from pytorch3d.renderer import TexturesVertex
        from pytorch3d.structures import Meshes

        lo, hi = self.num_dynamic_obstacles_range
        num = torch.randint(lo, hi + 1, (1,)).item()
        speed_lo, speed_hi = self.dynamic_obstacle_speed_range
        scale_lo, scale_hi = self.dynamic_obstacle_scale_range
        n_shapes = len(_OBSTACLE_SHAPES)
        n_modes = len(MOTION_MODES)

        for _ in range(num):
            shape_name = _OBSTACLE_SHAPES[torch.randint(n_shapes, (1,)).item()]
            base_mesh = self._load_base_mesh(shape_name)
            base_verts = base_mesh.verts_list()[0]

            color = torch.rand(3, device=self.device)
            mesh = Meshes(
                verts=[base_verts], faces=[base_mesh.faces_packed()],
                textures=TexturesVertex(verts_features=color.expand(base_verts.shape[0], 3)[None]),
            )

            pos = torch.rand(3, device=self.device)
            pos[0] = pos[0] * 2 * arena_range - arena_range
            pos[1] = pos[1] * arena_range * 0.8 + 0.3
            pos[2] = pos[2] * 2 * arena_range - arena_range

            vel = torch.rand(3, device=self.device) * (speed_hi - speed_lo) + speed_lo
            scale = (torch.rand(1, device=self.device) * (scale_hi - scale_lo) + scale_lo).item()
            angular_vel = torch.randn(3, device=self.device) * 0.5

            motion_mode = MOTION_MODES[torch.randint(n_modes, (1,)).item()]
            motion_params = self._random_motion_params(motion_mode, arena_range)

            obs = DynamicObstacle(
                mesh=mesh, position=pos, velocity=vel,
                angular_velocity=angular_vel, scale=scale,
                num_pcd_samples=500, device=self.device,
                motion_mode=motion_mode, motion_params=motion_params,
            )
            self._dynamic_obstacles.append(obs)

        if num > 0:
            modes = [o.motion_mode for o in self._dynamic_obstacles]
            print(f"[DynamicObs] Generated {num} dynamic obstacles, motion modes: {modes}")

    def _random_motion_params(self, mode, arena_range):
        params = {}
        if mode in ('sinusoidal', 'pendulum'):
            amp_hi = min(2.0, arena_range * 0.5)
            params['amplitude'] = float(torch.rand(1).item() * (amp_hi - 0.5) + 0.5)
            params['frequency'] = float(torch.rand(1).item() * 0.6 + 0.2)
            params['phase'] = float(torch.rand(1).item() * 6.283185307179586)
        elif mode in ('circular', 'figure8'):
            r_hi = min(2.0, arena_range * 0.4)
            r = float(torch.rand(1).item() * (r_hi - 0.5) + 0.5)
            params['frequency'] = float(torch.rand(1).item() * 0.4 + 0.1)
            u = torch.randn(3, device=self.device)
            u = u / u.norm()
            ref = torch.tensor([0.0, 1.0, 0.0], device=self.device)
            if torch.dot(u, ref).abs().item() > 0.9:
                ref = torch.tensor([1.0, 0.0, 0.0], device=self.device)
            v = ref - torch.dot(ref, u) * u
            v = v / v.norm()
            params['plane_u'] = u
            params['plane_v'] = v
            if mode == 'circular':
                params['radius'] = r
            else:
                params['amplitude_u'] = r
                params['amplitude_v'] = r * float(torch.rand(1).item() * 0.4 + 0.3)
        return params

    def clear_dynamic_obstacles(self):
        """Clears all dynamic obstacles."""
        self._dynamic_obstacles = []
        self.renderer.clear_dynamic_meshes()

    def render(self, camera_pitch=None, cam_mount_R=None, cam_offset_body=None,
               return_tensor=True, return_rgb=True, return_depth=True, dt=None):
        """Renders current frame."""
        self._update_render_scene()

        if cam_mount_R is None and cam_offset_body is None:
            if self.cam_mode == 'manual' and self._cam_manual_R is not None:
                cam_mount_R = self._cam_manual_R
                cam_offset_body = self._cam_manual_t
            else:
                if hasattr(self, '_mesh_cam_offset_base'):
                    cam_offset_body = self.get_scaled_cam_offset()
                elif self.cam_offset_body is not None:
                    cam_offset_body = self.cam_offset_body
        elif cam_offset_body is None:
            if self.cam_mode == 'manual' and self._cam_manual_t is not None:
                cam_offset_body = self._cam_manual_t
            elif hasattr(self, '_mesh_cam_offset_base'):
                cam_offset_body = self.get_scaled_cam_offset()
            elif self.cam_offset_body is not None:
                cam_offset_body = self.cam_offset_body

        if cam_mount_R is None and camera_pitch is None:
            camera_pitch = self.cam_mount_rpy[1]

        R_camera, T_camera = self.renderer.compute_view_matrix(
            p_ros=self.p, 
            R_ros=self.R, 
            camera_pitch_deg=camera_pitch,
            cam_offset_body=cam_offset_body,
            cam_mount_R=cam_mount_R,
        )

        if self._per_group_drone_meshes is not None:
            rgb, depth = self._render_per_group(
                self.renderer, R_camera, T_camera,
                return_tensor=return_tensor,
                return_rgb=return_rgb,
                return_depth=return_depth,
                dt=dt,
            )
        else:
            rgb, depth = self.renderer.render(
                R=R_camera, 
                T=T_camera, 
                return_tensor=return_tensor, 
                return_rgb=return_rgb, 
                return_depth=return_depth,
                dt=dt
            )
        return rgb, depth

    def _knn_query(self, p=None):
        pos_ros = p if p is not None else self.p
        pos_obj = ros_to_obj(pos_ros)
        p1 = pos_obj.unsqueeze(1)
        B_size = p1.shape[0]

        obstacle_pcd = self.renderer.full_obstacle_pcd
        if obstacle_pcd.shape[0] != B_size:
            obstacle_pcd_expanded = obstacle_pcd.expand(B_size, -1, -1)
        else:
            obstacle_pcd_expanded = obstacle_pcd

        result = knn_points(p1, obstacle_pcd_expanded, K=1, return_nn=True)
        sq_dists = result.dists.squeeze(-1).squeeze(-1)
        dists = torch.sqrt(sq_dists + 1e-6)

        nearest_points_obj = result.knn.squeeze(1).squeeze(1)
        vecs_obj = nearest_points_obj - pos_obj

        vecs_ros = obj_to_ros(vecs_obj)

        return dists, vecs_ros

    def calc_min_distance(self, p=None):
        dists, _ = self._knn_query(p)
        return dists

    def distance_to_obj(self, p=None):
        return self.calc_min_distance(p)

    def vec_to_obj(self, p=None):
        _, vecs = self._knn_query(p)
        return vecs

    def vec_to_obj_subdivided(self, n_subdiv=10, dt=None):
        current_dt = dt if dt is not None else self.dt
        sub_div = torch.linspace(0, current_dt, n_subdiv, device=self.device)

        p_all_ros = self.p.unsqueeze(0) + self.v.unsqueeze(0) * sub_div[:, None, None]
        S, B, _ = p_all_ros.shape

        p_flat_obj = ros_to_obj(p_all_ros.reshape(S * B, 3))

        p_query = p_flat_obj.unsqueeze(0)
        obstacle_pcd = self.renderer.full_obstacle_pcd

        result = knn_points(p_query, obstacle_pcd, K=1, return_nn=True)
        nearest_obj = result.knn.squeeze(0).squeeze(1)

        vecs_obj = nearest_obj - p_flat_obj
        vecs_ros = obj_to_ros(vecs_obj)

        return vecs_ros.reshape(S, B, 3)

    def update_mesh(self, mesh_path, num_samples=None):
        mesh_path = self._resolve_path(mesh_path)
        print(f"Updating mesh to: {mesh_path}")
        samples = num_samples if num_samples is not None else self.num_samples
        self.renderer.update_mesh(mesh_path, num_samples=samples)

    @staticmethod
    def clean_depth_map(depth, min_dist=0.2, max_dist=10.0):
        return DroneRenderer.clean_depth_map(depth, min_dist=min_dist, max_dist=max_dist)

    def inter_drone_distances(self, p=None):
        if self.n_drones_per_group <= 1:
            return (torch.full((self.B,), 1e6, device=self.device),
                    torch.zeros(self.B, 3, device=self.device))

        pos = p if p is not None else self.p
        B = pos.shape[0]
        G = self.n_drones_per_group

        n_groups = B // G
        p_grouped = pos[:n_groups * G].view(n_groups, G, 3)

        diff = p_grouped.unsqueeze(2) - p_grouped.unsqueeze(1)
        ellipsoid_dist_sq = diff[..., 0]**2 + diff[..., 1]**2 + 4 * diff[..., 2]**2
        ellipsoid_dist = torch.sqrt(ellipsoid_dist_sq + 1e-8)

        if self._inter_drone_eye_mask is None or self._inter_drone_eye_mask.shape[-1] != G:
            self._inter_drone_eye_mask = torch.eye(G, device=self.device, dtype=torch.bool).unsqueeze(0)
        ellipsoid_dist = ellipsoid_dist.masked_fill(self._inter_drone_eye_mask, 1e6)

        min_dist_grouped, min_idx = ellipsoid_dist.min(dim=2)

        margin_grouped = self.margin[:n_groups * G].view(n_groups, G)
        margin_other = margin_grouped.gather(1, min_idx)
        min_dist_grouped = min_dist_grouped - margin_grouped - margin_other

        min_idx_exp = min_idx.unsqueeze(-1).expand(-1, -1, 3)
        min_vec_grouped = diff.gather(2, min_idx_exp.unsqueeze(2)).squeeze(2)

        min_dist = min_dist_grouped.view(-1)
        min_vec = min_vec_grouped.view(-1, 3)

        if B > n_groups * G:
            pad_n = B - n_groups * G
            min_dist = torch.cat([min_dist,
                                  torch.full((pad_n,), 1e6, device=self.device)])
            min_vec = torch.cat([min_vec,
                                 torch.zeros(pad_n, 3, device=self.device)])

        return min_dist, min_vec

    def inter_drone_vec_subdivided(self, n_subdiv=10, dt=None):
        if self.n_drones_per_group <= 1:
            current_dt = dt if dt is not None else self.dt
            S = n_subdiv
            return torch.zeros(S, self.B, 3, device=self.device)

        current_dt = dt if dt is not None else self.dt
        sub_div = torch.linspace(0, current_dt, n_subdiv, device=self.device)
        p_all = self.p.unsqueeze(0) + self.v.unsqueeze(0) * sub_div[:, None, None]
        S, B, _ = p_all.shape
        G = self.n_drones_per_group
        n_groups = B // G

        p_grouped = p_all[:, :n_groups * G].view(S * n_groups, G, 3)
        diff = p_grouped.unsqueeze(2) - p_grouped.unsqueeze(1)

        ellipsoid_dist_sq = diff[..., 0]**2 + diff[..., 1]**2 + 4 * diff[..., 2]**2
        ellipsoid_dist = torch.sqrt(ellipsoid_dist_sq + 1e-8)

        if self._inter_drone_eye_mask is None or self._inter_drone_eye_mask.shape[-1] != G:
            self._inter_drone_eye_mask = torch.eye(G, device=self.device, dtype=torch.bool).unsqueeze(0)
        ellipsoid_dist = ellipsoid_dist.masked_fill(self._inter_drone_eye_mask, 1e6)

        min_ell_dist, min_idx = ellipsoid_dist.min(dim=2)
        min_idx_exp = min_idx.unsqueeze(-1).expand(-1, -1, 3)
        min_vec_grouped = diff.gather(2, min_idx_exp.unsqueeze(2)).squeeze(2)

        center_dist = min_vec_grouped.norm(dim=-1, keepdim=True)
        adjusted_dist = (min_ell_dist.unsqueeze(-1) - self.drone_bounding_radius).clamp(min=1e-3)
        scale = adjusted_dist / (center_dist + 1e-8)
        min_vec_grouped = min_vec_grouped * scale

        vecs = min_vec_grouped.view(S, n_groups * G, 3)

        if B > n_groups * G:
            pad_n = B - n_groups * G
            vecs = torch.cat([vecs, torch.zeros(S, pad_n, 3, device=self.device)], dim=1)

        return vecs

    def combined_vec_to_nearest(self, n_subdiv=10, dt=None):
        vecs_obs = self.vec_to_obj_subdivided(n_subdiv=n_subdiv, dt=dt)

        if self.n_drones_per_group <= 1:
            return vecs_obs

        vecs_drone = self.inter_drone_vec_subdivided(n_subdiv=n_subdiv, dt=dt)

        dist_sq_obs = (vecs_obs * vecs_obs).sum(dim=-1)
        dist_sq_drone = (vecs_drone * vecs_drone).sum(dim=-1)

        use_drone = dist_sq_drone < dist_sq_obs
        use_drone_exp = use_drone.unsqueeze(-1)

        return torch.where(use_drone_exp, vecs_drone, vecs_obs)

    def _get_state(self):
        """Returns flattened state tensor (B, 18)."""
        B = self.p.shape[0]
        R_flat = self.R.view(B, -1)
        state = torch.cat([self.p, self.v, R_flat, self.act_curr], dim=1)
        return state
