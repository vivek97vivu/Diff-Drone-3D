"""
Quadrotor Differentiable Simulation — Visualization & Evaluation Program.

Features:
  1. Loads trained model checkpoint (.pth)
  2. Runs inference in simulation environment (no gradients)
  3. Generates comprehensive visualization outputs:
     - 3D flight trajectory plots (top-down + side views)
     - FPV RGB / Depth videos (MP4 or frame sequences)
     - Time-series curves for speed, distance, acceleration, etc.
     - Collision detection statistics
  4. Supports random scene generation to evaluate generalization capability.

Usage Example:
  python visualize_eval.py \
      --checkpoint ./checkpoints/odom_run4_Bigger/checkpoint_final.pth \
      --num_episodes 4 --timesteps 200 \
      --random_scene --output_dir ./viz_results
"""

import os
import sys
from pathlib import Path

# Add src/ directory to python import search path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

import argparse
from datetime import datetime

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
from tqdm import tqdm

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False

from drone_env import DroneSimulator
from model import (
    Model, Model_bigger, Model_adaptive,
    Model_attention, Model_multiscale, Model_residual, Model_lightweight,
    Model_lidar, Model_fusion,
)
from navigation_utils import (
    compute_navigation_metrics_np,
    DronePolicy,
)
from scene_generator import SceneGenerator, obj_to_ros, sample_cross_map_spawn_target
from drone_renderer import hfov_to_focal, focal_to_hfov, focal_to_vfov, build_cam_mount_R
from lidar_sensor import LiDARSensor


# ================================================================
# Argument Parsing
# ================================================================

class _ArgParser(argparse.ArgumentParser):
    """Supports @file syntax to load arguments from text files."""
    def convert_arg_line_to_args(self, line):
        line = line.split('#')[0].strip()
        if not line:
            return []
        return line.split()


def parse_args():
    parser = _ArgParser(description='Quadrotor Flight Visualization & Evaluation', fromfile_prefix_chars='@')

    # Core Arguments
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Model checkpoint file path (.pth)')
    parser.add_argument('--output_dir', type=str, default='./viz_results',
                        help='Visualization output directory')

    # Simulation Arguments
    parser.add_argument('--num_episodes', type=int, default=4,
                        help='Number of evaluation episodes to run')
    parser.add_argument('--timesteps', type=int, default=200,
                        help='Simulation timesteps per episode')
    parser.add_argument('--ctl_dt', type=float, default=1/15,
                        help='Control time step size in seconds')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size per episode (number of parallel drones)')

    # Environment Arguments - Rendering
    parser.add_argument('--cam_angle', type=float, default=10,
                        help='Camera pitch angle in degrees')
    parser.add_argument('--min_spawn_inter_distance', type=float, default=0.0,
                        help='Minimum spawn distance between drones (m)')
    parser.add_argument('--cam_mount_roll', type=float, default=0.0, help='Camera mount roll (deg)')
    parser.add_argument('--cam_mount_yaw', type=float, default=0.0, help='Camera mount yaw (deg)')
    parser.add_argument('--cam_mode', type=str, default='auto', choices=['auto', 'manual'],
                        help='Camera mount mode: auto | manual')
    parser.add_argument('--cam_extrinsic', type=float, nargs=12, default=None,
                        help='Manual mode camera extrinsics [R|t] 3x4 row-major')
    parser.add_argument('--image_height', type=int, default=48,
                        help='Rendered image height')
    parser.add_argument('--image_width', type=int, default=64,
                        help='Rendered image width')
    parser.add_argument('--hfov', type=float, default=79.0,
                        help='Model camera HFOV in degrees (default 79)')
    parser.add_argument('--mesh_path', type=str, default='./data/sample/sample4.obj',
                        help='Obstacle mesh path for static scenes')
    parser.add_argument('--num_samples', type=int, default=50000,
                        help='Number of point cloud samples for obstacles')
    parser.add_argument('--subdivide_times', type=int, default=0,
                        help='Mesh subdivision iterations')
    parser.add_argument('--depth_min', type=float, default=0.3,
                        help='Depth map near clipping distance (m)')
    parser.add_argument('--depth_max', type=float, default=24.0,
                        help='Depth map far clipping distance (m)')

    # High-Resolution Visualization Options
    parser.add_argument('--viz_height', type=int, default=480,
                        help='Visualization output RGB/Depth height')
    parser.add_argument('--viz_width', type=int, default=640,
                        help='Visualization output RGB/Depth width')
    parser.add_argument('--viz_fov', type=float, default=90.0,
                        help='Visualization camera HFOV in degrees')
    parser.add_argument('--viz_z_clip', type=float, default=0.02,
                        help='Visualization near clipping plane distance (m)')

    # Scene Randomization
    parser.add_argument('--random_scene', action='store_true', default=False,
                        help='Enable procedural random scene generation')
    parser.add_argument('--num_obstacles_min', type=int, default=50,
                        help='Minimum obstacle count')
    parser.add_argument('--num_obstacles_max', type=int, default=80,
                        help='Maximum obstacle count')
    parser.add_argument('--obstacle_scale_min', type=float, default=0.3,
                        help='Minimum obstacle scale')
    parser.add_argument('--obstacle_scale_max', type=float, default=1.5,
                        help='Maximum obstacle scale')
    parser.add_argument('--arena_range', type=float, default=10.0,
                        help='Arena X/Y half-width in meters')
    parser.add_argument('--ground_ratio', type=float, default=0.6,
                        help='Grounded object ratio (0~1)')
    parser.add_argument('--cluster_ratio', type=float, default=0.3,
                        help='Clustered object ratio (0~1)')
    parser.add_argument('--cluster_spread', type=float, default=1.5,
                        help='Maximum horizontal cluster spread (m)')
    parser.add_argument('--safe_clearance', type=float, default=1.0,
                        help='Minimum clearance from obstacles for safe spawn')
    parser.add_argument('--force_cross_map', action='store_true', default=False,
                        help='Force spawn and target locations on opposite sides of arena')
    parser.add_argument('--spawn_z_max', type=float, default=3.0,
                        help='Maximum spawn/target altitude (m)')

    # Physics Parameters
    parser.add_argument('--init_p_range', type=float, default=8.0,
                        help='Initial position range')
    parser.add_argument('--margin_min', type=float, default=0.3,
                        help='Minimum safety margin')
    parser.add_argument('--margin_max', type=float, default=0.8,
                        help='Maximum safety margin')
    parser.add_argument('--noise_std', type=float, default=0.04,
                        help='Environmental disturbance noise standard deviation')
    parser.add_argument('--grad_decay', type=float, default=0.4,
                        help='Gradient decay factor')
    parser.add_argument('--yaw_inertia', type=float, default=5.0)
    parser.add_argument('--yaw_ctl_delay', type=float, default=12.0)
    parser.add_argument('--pitch_ctl_delay', type=float, default=12.0)
    parser.add_argument('--airmode_coef', type=float, default=0.5)

    # Drone Mesh & Multi-drone Interactions
    parser.add_argument('--drone_mesh_path', type=str, default='./data/base_model/drone.obj',
                        help='Drone OBJ mesh file path')
    parser.add_argument('--n_drones_per_group', type=int, default=None,
                        help='Multi-drone group size')
    parser.add_argument('--aero_margin', type=float, default=0.05,
                        help='Aerodynamic safety margin added to bounding sphere (m)')
    parser.add_argument('--max_drone_faces', type=int, default=500,
                        help='Maximum face count for drone mesh')

    # Dynamic Obstacles
    parser.add_argument('--enable_dynamic_obstacles', action='store_true', default=False,
                        help='Enable dynamic obstacles')
    parser.add_argument('--num_dynamic_obstacles_min', type=int, default=2,
                        help='Minimum number of dynamic obstacles')
    parser.add_argument('--num_dynamic_obstacles_max', type=int, default=5,
                        help='Maximum number of dynamic obstacles')
    parser.add_argument('--dynamic_obs_speed_min', type=float, default=-0.5,
                        help='Minimum dynamic obstacle velocity component')
    parser.add_argument('--dynamic_obs_speed_max', type=float, default=0.5,
                        help='Maximum dynamic obstacle velocity component')
    parser.add_argument('--dynamic_obs_scale_min', type=float, default=0.2,
                        help='Minimum dynamic obstacle scale')
    parser.add_argument('--dynamic_obs_scale_max', type=float, default=0.8,
                        help='Maximum dynamic obstacle scale')

    # Model Architecture Arguments
    parser.add_argument('--no_odom', action='store_true', default=False,
                        help='Exclude odometry velocity vector from observation input')
    parser.add_argument('--model_type', type=str, default='bigger',
                        choices=['base', 'bigger', 'adaptive', 'attention', 'multiscale',
                                 'residual', 'lightweight', 'lidar', 'fusion'],
                        help='Model architecture type')
    parser.add_argument('--sensor_mode', type=str, default='depth',
                        choices=['depth', 'lidar', 'fusion'],
                        help='Sensor mode')
    parser.add_argument('--lidar_beams', type=int, default=16)
    parser.add_argument('--lidar_points', type=int, default=64)

    # Goal Settings
    parser.add_argument('--max_speed', type=float, default=2.5,
                        help='Target cruising speed in m/s')

    # Output Controls
    parser.add_argument('--save_video', action='store_true', default=True,
                        help='Save RGB/Depth MP4 videos')
    parser.add_argument('--save_frames', action='store_true', default=False,
                        help='Save individual PNG frame sequences')
    parser.add_argument('--fps', type=int, default=15, help='Video frame rate')
    parser.add_argument('--no_video', action='store_true', default=False,
                        help='Disable video rendering')

    # Hardware & Seed
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducible evaluation')
    parser.add_argument('--reach_radius', type=float, default=0.5,
                        help='Target reach radius threshold in meters')
    parser.add_argument('--random_init_yaw', action=argparse.BooleanOptionalAction, default=True,
                        help='Randomize initial yaw angle at reset')

    args, unknown = parser.parse_known_args()
    if unknown:
        print(f'[visualize_eval] Ignored unknown arguments: {unknown}')
    return args


# ================================================================
# Evaluation Runner
# ================================================================

class EvalRunner:
    """Visualization Evaluation Runner."""

    def __init__(self, args):
        self.args = args
        self.device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
        print(f"[EvalRunner] Device: {self.device}")

        self.ctl_dt = args.ctl_dt
        self.g_std = torch.tensor([0.0, 0.0, -9.80665], device=self.device)

        # Scene Generator Setup
        self.scene_generator = None
        if args.random_scene:
            self.scene_generator = SceneGenerator(
                device=self.device,
                arena_range=args.arena_range,
                num_obstacles_range=(args.num_obstacles_min, args.num_obstacles_max),
                obstacle_scale_range=(args.obstacle_scale_min, args.obstacle_scale_max),
                ground_ratio=args.ground_ratio,
                cluster_ratio=args.cluster_ratio,
                cluster_spread=args.cluster_spread,
            )
            print(f"[SceneGenerator] Random scene: obstacles {args.num_obstacles_min}–{args.num_obstacles_max}, "
                  f"ground ratio: {args.ground_ratio:.0%}, cluster ratio: {args.cluster_ratio:.0%}")

        focal_length = hfov_to_focal(args.hfov, args.image_width)
        hfov_actual = focal_to_hfov(focal_length, args.image_width)
        vfov_actual = focal_to_vfov(focal_length, args.image_height)
        print(f"[Camera] Model camera HFOV={hfov_actual:.0f}° VFOV={vfov_actual:.0f}° "
              f"focal={focal_length:.1f} image={args.image_width}x{args.image_height}")

        margin_max = getattr(args, 'margin_max', 0.8)
        min_sid = getattr(args, 'min_spawn_inter_distance', 0.0)
        safe_min_sid = 2.0 * margin_max + 0.5
        arena_r = getattr(args, 'arena_range', 6.0)
        geo_max = (2.0 * arena_r ** 2 / args.batch_size) ** 0.5
        if safe_min_sid > geo_max:
            safe_min_sid = geo_max
        if min_sid <= 0 or min_sid < safe_min_sid:
            min_sid = safe_min_sid
        args.min_spawn_inter_distance = min_sid

        # Simulation Environment
        self.env = DroneSimulator(
            batch_size=args.batch_size,
            dt=self.ctl_dt,
            mesh_path=args.mesh_path,
            image_size=(args.image_height, args.image_width),
            focal_length=focal_length,
            device=self.device,
            enable_airmode=True,
            noise_std=args.noise_std,
            grad_decay=args.grad_decay,
            yaw_inertia=args.yaw_inertia,
            yaw_ctl_delay=args.yaw_ctl_delay,
            pitch_ctl_delay=args.pitch_ctl_delay,
            airmode_coef=args.airmode_coef,
            init_p_range=args.init_p_range,
            init_margin_range=(args.margin_min, args.margin_max),
            num_samples=args.num_samples,
            subdivide_times=args.subdivide_times,
            z_clip_value=args.depth_min,
            enable_random_scene=args.random_scene,
            scene_generator=self.scene_generator,
            safe_spawn_clearance=args.safe_clearance,
            random_init_yaw=args.random_init_yaw,
            drone_mesh_path=getattr(args, 'drone_mesh_path', None),
            aero_margin=getattr(args, 'aero_margin', 0.05),
            max_drone_faces=getattr(args, 'max_drone_faces', 500),
            n_drones_per_group=args.n_drones_per_group if args.n_drones_per_group is not None else args.batch_size,
            enable_dynamic_obstacles=getattr(args, 'enable_dynamic_obstacles', False),
            num_dynamic_obstacles_range=(
                getattr(args, 'num_dynamic_obstacles_min', 2),
                getattr(args, 'num_dynamic_obstacles_max', 5),
            ),
            dynamic_obstacle_speed_range=(
                getattr(args, 'dynamic_obs_speed_min', -0.5),
                getattr(args, 'dynamic_obs_speed_max', 0.5),
            ),
            dynamic_obstacle_scale_range=(
                getattr(args, 'dynamic_obs_scale_min', 0.2),
                getattr(args, 'dynamic_obs_scale_max', 0.8),
            ),
            min_spawn_inter_distance=args.min_spawn_inter_distance,
            cam_mode=getattr(args, 'cam_mode', 'auto'),
            cam_extrinsic=getattr(args, 'cam_extrinsic', None),
            cam_mount_rpy=(getattr(args, 'cam_mount_roll', 0.0),
                           args.cam_angle,
                           getattr(args, 'cam_mount_yaw', 0.0)),
        )

        if not args.no_video:
            self.hires_renderer = self.env.renderer.create_variant(
                hfov_deg=args.viz_fov,
                image_size=(args.viz_height, args.viz_width),
                z_clip_value=getattr(args, 'viz_z_clip', 0.02),
            )
        else:
            self.hires_renderer = None

        dim_obs = 7 if args.no_odom else 10
        _model_map = {
            'base': Model, 'bigger': Model_bigger, 'adaptive': Model_adaptive,
            'attention': Model_attention, 'multiscale': Model_multiscale,
            'residual': Model_residual, 'lightweight': Model_lightweight,
            'lidar': Model_lidar, 'fusion': Model_fusion,
        }
        ModelClass = _model_map[getattr(args, 'model_type', 'bigger')]
        self.model = ModelClass(dim_obs=dim_obs, dim_action=6).to(self.device)
        self._load_checkpoint(args.checkpoint)
        self.model.eval()

        sensor_mode = getattr(args, 'sensor_mode', 'depth')
        self.lidar_sensor = None
        if sensor_mode in ('lidar', 'fusion'):
            self.lidar_sensor = LiDARSensor(
                num_beams=getattr(args, 'lidar_beams', 16),
                points_per_beam=getattr(args, 'lidar_points', 64),
                max_range=args.depth_max, min_range=args.depth_min,
                device=self.device,
            ).setup(focal_length, args.image_height, args.image_width)

        self.policy = DronePolicy(
            model=self.model, g_std=self.g_std,
            depth_min=args.depth_min, depth_max=args.depth_max,
            no_odom=args.no_odom,
            sensor_mode=sensor_mode,
            lidar_sensor=self.lidar_sensor,
        )

        os.makedirs(args.output_dir, exist_ok=True)

    def _load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            state_dict = ckpt['model_state_dict']
            saved_iter = ckpt.get('iteration', '?')
            ver = ckpt.get('version', 1)
            git_hash = ckpt.get('git_hash', 'N/A')
            print(f"[Checkpoint] v{ver}, iteration={saved_iter}, git={git_hash}")
        else:
            state_dict = ckpt
            print(f"[Checkpoint] Legacy format (weights only)")
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[WARNING] Missing keys: {missing}")
        if unexpected:
            print(f"[WARNING] Unexpected keys: {unexpected}")
        print(f"[Model] Loaded checkpoint: {path}")

    @torch.no_grad()
    def run_episode(self, episode_idx):
        """Runs single inference episode and records trajectory data."""
        args = self.args
        B = args.batch_size

        self.env.reset()
        self.model.reset()

        if self.env.enable_random_scene and self.env.scene_generator is not None:
            self.env.randomize_scene()

        if self.env.enable_dynamic_obstacles:
            self.env.randomize_dynamic_obstacles(
                arena_range=args.arena_range if args.random_scene else args.init_p_range,
            )

        spawn_z_max = getattr(args, 'spawn_z_max', 3.0)
        use_cross_map = (getattr(args, 'force_cross_map', False) or self.env.enable_random_scene)
        spawn_arena = args.arena_range if self.env.enable_random_scene else args.init_p_range
        if use_cross_map and self.env.enable_random_scene:
            _, p_target = self.env.safe_reset_cross_map(
                arena_range=spawn_arena,
                z_range=(1.0, spawn_z_max),
            )
        else:
            self.env.safe_reset(
                arena_range=spawn_arena,
                z_range=(1.0, spawn_z_max),
            )
            p_target = self.env.sample_safe_target(
                arena_range=spawn_arena,
                z_range=(1.0, spawn_z_max),
                min_distance=3.0,
                max_distance=spawn_arena * 1.2,
            )
        target_v_raw = p_target - self.env.p

        max_speed = torch.full((B, 1), args.max_speed, device=self.device)
        thr_est_error = torch.ones((B, 1), device=self.device)
        if getattr(args, 'cam_mode', 'auto') == 'manual' and self.env._cam_manual_R is not None:
            cam_mount_R = self.env._cam_manual_R.unsqueeze(0).expand(B, -1, -1)
        else:
            cam_mount_R = build_cam_mount_R(
                roll_deg=getattr(args, 'cam_mount_roll', 0.0),
                pitch_deg=args.cam_angle,
                yaw_deg=getattr(args, 'cam_mount_yaw', 0.0),
                device=self.device,
                batch_size=B,
            )

        act_lag = 1
        act_buffer = [self.env.act_curr.clone() for _ in range(act_lag + 1)]
        h = None

        rec = {
            'p': [],
            'v': [],
            'a': [],
            'speed': [],
            'dist_to_obs': [],
            'dist_to_target': [],
            'target_v': [],
            'heading': [],
            'attitude_z': [],
            'depth_valid_pct': [],
            'rgb_frames': [],
            'depth_frames': [],
            'model_depth_frames': [],
            'collision': [],
            'margin': self.env.margin.cpu().numpy().copy(),
            'p_start': self.env.p.clone().cpu().numpy(),
            'p_target': p_target.clone().cpu().numpy(),
        }

        for t in tqdm(range(args.timesteps), desc=f'Episode {episode_idx}', leave=False):
            current_dt = self.ctl_dt

            _, depth_lo = self.env.render(
                cam_mount_R=cam_mount_R,
                return_tensor=True,
                return_rgb=False,
                return_depth=True,
                dt=current_dt,
            )

            if self.hires_renderer is not None:
                _hires_offset = (self.env._cam_manual_t
                                 if self.env.cam_mode == 'manual' and self.env._cam_manual_t is not None
                                 else self.env.get_scaled_cam_offset())
                R_cam, T_cam = self.env.renderer.compute_view_matrix(
                    p_ros=self.env.p,
                    R_ros=self.env.R,
                    cam_mount_R=cam_mount_R,
                    cam_offset_body=_hires_offset,
                )
                rgb_hi, depth_hi = self.env.render_with_renderer(
                    self.hires_renderer, R_cam, T_cam,
                    return_tensor=True, return_rgb=True, return_depth=True)

                rgb_np = (rgb_hi.clamp(0, 1) * 255).byte().cpu().numpy()
                depth_np = depth_hi.cpu().numpy()
                rec['rgb_frames'].append(rgb_np)
                rec['depth_frames'].append(depth_np)

            rec['p'].append(self.env.p.cpu().numpy().copy())
            rec['v'].append(self.env.v.cpu().numpy().copy())
            rec['a'].append(self.env.a.cpu().numpy().copy())
            rec['speed'].append(self.env.v.norm(2, -1).cpu().numpy().copy())
            rec['heading'].append(self.env.R[:, :, 0].cpu().numpy().copy())
            rec['attitude_z'].append(self.env.R[:, 2].cpu().numpy().copy())
            dist = self.env.calc_min_distance()
            rec['dist_to_obs'].append(dist.cpu().numpy().copy())
            obs_collision = dist < self.env.margin
            if self.env.n_drones_per_group > 1:
                drone_dist, _ = self.env.inter_drone_distances()
                obs_collision = obs_collision | (drone_dist < 0)
            rec['collision'].append(obs_collision.cpu().numpy().copy())
            depth_valid = ((depth_lo > 0) & (depth_lo <= args.depth_max)).float().mean(dim=(-1, -2)).cpu().numpy() * 100
            rec['depth_valid_pct'].append(depth_valid.copy())
            rec['model_depth_frames'].append(depth_lo.cpu().numpy().copy())

            target_v_raw = p_target - self.env.p
            rec['dist_to_target'].append(
                target_v_raw.norm(2, -1).cpu().numpy().copy()
            )

            self.env.step(act_cmd=act_buffer[t], target_pos_vector=target_v_raw, dt=current_dt)

            act_cmd, v_pred, target_v, h = self.policy.infer(
                depth_lo, self.env.R, self.env.v, target_v_raw,
                self.env.margin, max_speed, thr_est_error, h,
                depth_noise_std=0.0,
            )
            act_buffer.append(act_cmd)

            rec['target_v'].append(target_v.cpu().numpy().copy())

        for key in ['p', 'v', 'a', 'speed', 'dist_to_obs', 'dist_to_target',
                    'target_v', 'heading', 'attitude_z', 'depth_valid_pct', 'collision']:
            rec[key] = np.stack(rec[key], axis=0)

        for b in range(B):
            n_coll = int(rec['collision'][:, b].sum())
            avg_spd = float(rec['speed'][:, b].mean())
            min_d = float(rec['dist_to_obs'][:, b].min())
            nav = compute_navigation_metrics_np(
                rec['dist_to_target'][:, b],
                rec['collision'][:, b],
                reach_radius=args.reach_radius,
            )
            avg_depth = float(rec['depth_valid_pct'][:, b].mean())
            print(f"  [Ep{episode_idx} B{b}] Success={int(nav['success'])} | "
                  f"Reached={int(nav['reached_target'])} | CollisionFree={int(nav['collision_free'])} | "
                  f"Collisions={n_coll}/{args.timesteps} | Avg Speed={avg_spd:.2f} m/s | "
                  f"Min Obs Dist={min_d:.3f} m | Best/Final->Target={nav['best_dist']:.2f}/{nav['final_dist']:.2f} m | "
                  f"Avg Depth Valid={avg_depth:.1f}%")

        return rec

    def plot_trajectory(self, rec, episode_idx, sample_idx=0, save_dir=None):
        """Generates comprehensive trajectory and state plot."""
        if save_dir is None:
            save_dir = self.args.output_dir

        p = rec['p'][:, sample_idx]
        v = rec['v'][:, sample_idx]
        a = rec['a'][:, sample_idx]
        speed = rec['speed'][:, sample_idx]
        dist = rec['dist_to_obs'][:, sample_idx]
        d2t = rec['dist_to_target'][:, sample_idx]
        depth_pct = rec['depth_valid_pct'][:, sample_idx]
        collision = rec['collision'][:, sample_idx]
        p_start = rec['p_start'][sample_idx]
        p_target = rec['p_target'][sample_idx]
        T = p.shape[0]
        t_axis = np.arange(T) * self.ctl_dt
        nav = compute_navigation_metrics_np(
            d2t,
            collision,
            reach_radius=self.args.reach_radius,
        )

        fig = plt.figure(figsize=(24, 20))
        gs = GridSpec(4, 3, figure=fig, hspace=0.35, wspace=0.30)

        ax3d = fig.add_subplot(gs[0:2, 0:2], projection='3d')
        colors = plt.cm.viridis(np.linspace(0, 1, T))
        ax3d.scatter(p[:, 0], p[:, 1], p[:, 2], c=colors, s=3, alpha=0.8)
        ax3d.scatter(*p_start, color='lime', s=120, marker='^', label='Start', zorder=5, edgecolors='k')
        ax3d.scatter(*p_target, color='red', s=120, marker='*', label='Target', zorder=5, edgecolors='k')
        ax3d.plot([p_start[0], p_target[0]],
                  [p_start[1], p_target[1]],
                  [p_start[2], p_target[2]], 'r--', alpha=0.4, linewidth=1)
        ax3d.set_xlabel('X (m)')
        ax3d.set_ylabel('Y (m)')
        ax3d.set_zlabel('Z (m)')
        ax3d.set_title(f'Episode {episode_idx} - 3D Flight Trajectory', fontsize=14)
        ax3d.legend(fontsize=10)

        ax_xy = fig.add_subplot(gs[0, 2])
        ax_xy.plot(p[:, 0], p[:, 1], 'b-', linewidth=0.8, alpha=0.7)
        ax_xy.scatter(p[0, 0], p[0, 1], c='lime', s=80, marker='^', zorder=5, edgecolors='k')
        ax_xy.scatter(p_target[0], p_target[1], c='red', s=80, marker='*', zorder=5, edgecolors='k')
        coll_mask = collision.astype(bool)
        if coll_mask.any():
            ax_xy.scatter(p[coll_mask, 0], p[coll_mask, 1], c='red', s=20, marker='x',
                          label='Collision', zorder=6)
        ax_xy.set_xlabel('X (m)')
        ax_xy.set_ylabel('Y (m)')
        ax_xy.set_title('Top-down XY')
        ax_xy.set_aspect('equal')
        ax_xy.grid(True, alpha=0.3)

        ax_xz = fig.add_subplot(gs[1, 2])
        ax_xz.plot(p[:, 0], p[:, 2], 'b-', linewidth=0.8, alpha=0.7)
        ax_xz.scatter(p[0, 0], p[0, 2], c='lime', s=80, marker='^', zorder=5, edgecolors='k')
        ax_xz.scatter(p_target[0], p_target[2], c='red', s=80, marker='*', zorder=5, edgecolors='k')
        if coll_mask.any():
            ax_xz.scatter(p[coll_mask, 0], p[coll_mask, 2], c='red', s=20, marker='x', zorder=6)
        ax_xz.set_xlabel('X (m)')
        ax_xz.set_ylabel('Z (m)')
        ax_xz.set_title('Side XZ')
        ax_xz.grid(True, alpha=0.3)

        ax_spd = fig.add_subplot(gs[2, 0])
        ax_spd.plot(t_axis, speed, 'b-', linewidth=1, label='|v|')
        ax_spd.plot(t_axis, v[:, 0], '--', linewidth=0.6, alpha=0.6, label='vx')
        ax_spd.plot(t_axis, v[:, 1], '--', linewidth=0.6, alpha=0.6, label='vy')
        ax_spd.plot(t_axis, v[:, 2], '--', linewidth=0.6, alpha=0.6, label='vz')
        ax_spd.axhline(y=self.args.max_speed, color='r', linestyle=':', alpha=0.5, label=f'max={self.args.max_speed}')
        ax_spd.set_xlabel('Time (s)')
        ax_spd.set_ylabel('Speed (m/s)')
        ax_spd.set_title('Speed Profile')
        ax_spd.legend(fontsize=8, ncol=2)
        ax_spd.grid(True, alpha=0.3)

        ax_dist = fig.add_subplot(gs[2, 1])
        margin = self.env.margin[sample_idx].item() if sample_idx < self.env.margin.shape[0] else 0.3
        ax_dist.plot(t_axis, dist, 'g-', linewidth=1, label='Min Dist')
        ax_dist.axhline(y=margin, color='r', linestyle='--', alpha=0.7,
                         label=f'Threshold ({margin:.2f}m)')
        ax_dist.fill_between(t_axis, 0, margin, alpha=0.1, color='red')
        if coll_mask.any():
            ax_dist.scatter(t_axis[coll_mask], dist[coll_mask], c='red', s=15, marker='x', zorder=5)
        ax_dist.set_xlabel('Time (s)')
        ax_dist.set_ylabel('Distance (m)')
        ax_dist.set_title('Min Obstacle Distance')
        ax_dist.legend(fontsize=8)
        ax_dist.grid(True, alpha=0.3)

        ax_pos = fig.add_subplot(gs[2, 2])
        ax_pos.plot(t_axis, p[:, 0], linewidth=1, label='x')
        ax_pos.plot(t_axis, p[:, 1], linewidth=1, label='y')
        ax_pos.plot(t_axis, p[:, 2], linewidth=1, label='z')
        for i, c in enumerate(['r', 'g', 'b']):
            ax_pos.axhline(y=p_target[i], color=c, linestyle=':', alpha=0.4)
        ax_pos.set_xlabel('Time (s)')
        ax_pos.set_ylabel('Position (m)')
        ax_pos.set_title('Position Components')
        ax_pos.legend(fontsize=8)
        ax_pos.grid(True, alpha=0.3)

        ax_d2t = fig.add_subplot(gs[3, 0])
        ax_d2t.plot(t_axis, d2t, 'm-', linewidth=1.2, label='To Target')
        ax_d2t.axhline(y=0.5, color='g', linestyle=':', alpha=0.5, label='0.5 m')
        ax_d2t.fill_between(t_axis, 0, 0.5, alpha=0.05, color='green')
        ax_d2t.set_xlabel('Time (s)')
        ax_d2t.set_ylabel('Distance (m)')
        ax_d2t.set_title('Distance to Target')
        ax_d2t.legend(fontsize=8)
        ax_d2t.grid(True, alpha=0.3)

        ax_acc = fig.add_subplot(gs[3, 1])
        acc_mag = np.linalg.norm(a, axis=-1)
        ax_acc.plot(t_axis, acc_mag, 'r-', linewidth=1, label='|a|')
        ax_acc.plot(t_axis, a[:, 0], '--', linewidth=0.6, alpha=0.6, label='ax')
        ax_acc.plot(t_axis, a[:, 1], '--', linewidth=0.6, alpha=0.6, label='ay')
        ax_acc.plot(t_axis, a[:, 2], '--', linewidth=0.6, alpha=0.6, label='az')
        ax_acc.set_xlabel('Time (s)')
        ax_acc.set_ylabel('Accel (m/s²)')
        ax_acc.set_title('Acceleration Profile')
        ax_acc.legend(fontsize=8, ncol=2)
        ax_acc.grid(True, alpha=0.3)

        ax_dpct = fig.add_subplot(gs[3, 2])
        ax_dpct.plot(t_axis, depth_pct, 'c-', linewidth=1.2)
        ax_dpct.fill_between(t_axis, 0, depth_pct, alpha=0.2, color='cyan')
        ax_dpct.set_xlabel('Time (s)')
        ax_dpct.set_ylabel('%')
        ax_dpct.set_title('Depth Valid Pixel %')
        ax_dpct.set_ylim(bottom=0)
        ax_dpct.grid(True, alpha=0.3)

        n_collisions = int(coll_mask.sum())
        avg_speed_val = float(speed.mean())
        min_dist_val = float(dist.min())
        final_dist = nav['final_dist']
        best_dist = nav['best_dist']
        progress = nav['progress'] * 100
        fig.suptitle(
            f'Episode {episode_idx} | '
            f'Success: {int(nav["success"])} | '
            f'Coll: {n_collisions}/{T} | '
            f'Speed: {avg_speed_val:.2f} m/s | '
            f'Min Obs: {min_dist_val:.3f} m | '
            f'Target best/final: {best_dist:.1f}/{final_dist:.1f} m ({progress:.0f}%)',
            fontsize=13, y=0.99
        )

        drone_tag = f'_drone{sample_idx:02d}' if self.args.batch_size > 1 else ''
        path = os.path.join(save_dir, f'episode_{episode_idx:03d}{drone_tag}_trajectory.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Saved] Trajectory plot: {path}")
        return path

    def save_video(self, rec, episode_idx, sample_idx=0, save_dir=None):
        """Saves RGB and Depth frames as MP4 videos."""
        if save_dir is None:
            save_dir = self.args.output_dir

        T = len(rec['rgb_frames'])
        fps = self.args.fps

        if not HAS_IMAGEIO:
            print("  [SKIP] Video saving requires imageio.")
            return None, None

        drone_tag = f'_drone{sample_idx:02d}' if self.args.batch_size > 1 else ''
        rgb_path = os.path.join(save_dir, f'episode_{episode_idx:03d}{drone_tag}_rgb.mp4')
        writer = imageio.get_writer(rgb_path, fps=fps, codec='libx264', quality=8)
        for t in range(T):
            frame = rec['rgb_frames'][t][sample_idx]
            writer.append_data(frame)
        writer.close()
        print(f"  [Saved] RGB Video: {rgb_path}")

        depth_path = os.path.join(save_dir, f'episode_{episode_idx:03d}{drone_tag}_depth.mp4')
        writer = imageio.get_writer(depth_path, fps=fps, codec='libx264', quality=8)
        for t in range(T):
            d = rec['depth_frames'][t][sample_idx]
            valid = d > 0
            if valid.any():
                d_vis = d.copy()
                d_vis[~valid] = d_vis[valid].max()
                d_min, d_max = d_vis[valid].min(), d_vis[valid].max()
                if d_max > d_min:
                    d_norm = (d_vis - d_min) / (d_max - d_min)
                else:
                    d_norm = np.zeros_like(d_vis)
            else:
                d_norm = np.zeros_like(d)
            d_color = plt.cm.viridis(d_norm)[..., :3]
            d_color = (d_color * 255).astype(np.uint8)
            writer.append_data(d_color)
        writer.close()
        print(f"  [Saved] Depth Video: {depth_path}")

        return rgb_path, depth_path

    def save_frames(self, rec, episode_idx, sample_idx=0, save_dir=None):
        """Saves individual RGB/Depth frames as PNG files."""
        if save_dir is None:
            save_dir = self.args.output_dir

        drone_tag = f'_drone{sample_idx:02d}' if self.args.batch_size > 1 else ''
        frame_dir = os.path.join(save_dir, f'episode_{episode_idx:03d}{drone_tag}_frames')
        os.makedirs(frame_dir, exist_ok=True)

        T = len(rec['rgb_frames'])
        for t in range(T):
            rgb = rec['rgb_frames'][t][sample_idx]
            plt.imsave(os.path.join(frame_dir, f'rgb_{t:04d}.png'), rgb)
            d = rec['depth_frames'][t][sample_idx]
            fig_d, ax_d = plt.subplots(figsize=(6.4, 4.8))
            valid = d > 0
            d_vis = d.copy()
            if valid.any():
                d_vis[~valid] = np.nan
            im = ax_d.imshow(d_vis, cmap='viridis')
            plt.colorbar(im, ax=ax_d, label='Depth (m)')
            ax_d.set_title(f't={t}')
            ax_d.axis('off')
            fig_d.savefig(os.path.join(frame_dir, f'depth_{t:04d}.png'), dpi=100, bbox_inches='tight')
            plt.close(fig_d)

        print(f"  [Saved] Frame sequence: {frame_dir}/ ({T} frames)")

    def save_composite_video(self, rec, episode_idx, sample_idx=0, save_dir=None):
        """Generates 2x2 composite panel video (RGB, Depth, Trajectory, Flight Status)."""
        if save_dir is None:
            save_dir = self.args.output_dir
        if not HAS_IMAGEIO:
            print("  [SKIP] Composite video requires imageio")
            return None

        T = len(rec['rgb_frames'])
        fps = self.args.fps
        drone_tag = f'_drone{sample_idx:02d}' if self.args.batch_size > 1 else ''
        comp_path = os.path.join(save_dir, f'episode_{episode_idx:03d}{drone_tag}_composite.mp4')
        writer = imageio.get_writer(comp_path, fps=fps, codec='libx264', quality=8,
                                    macro_block_size=1)

        margin = rec['margin'][sample_idx]
        p_target = rec['p_target'][sample_idx]
        p_start = rec['p_start'][sample_idx]
        all_p = rec['p'][:, sample_idx]

        for t in range(T):
            fig = plt.figure(figsize=(16, 10))
            gs = GridSpec(2, 2, figure=fig, hspace=0.25, wspace=0.20)

            ax_rgb = fig.add_subplot(gs[0, 0])
            rgb = rec['rgb_frames'][t][sample_idx]
            ax_rgb.imshow(rgb)
            ax_rgb.set_title('RGB (Wide-Angle FPV)', fontsize=11)
            ax_rgb.axis('off')

            ax_dep = fig.add_subplot(gs[0, 1])
            d = rec['depth_frames'][t][sample_idx]
            d_vis = d.copy()
            valid = d > 0
            if valid.any():
                d_vis[~valid] = np.nan
                ax_dep.imshow(d_vis, cmap='viridis', vmin=0, vmax=20)
            else:
                ax_dep.imshow(np.zeros_like(d_vis), cmap='viridis', vmin=0, vmax=20)
            ax_dep.set_title('Depth (Wide-Angle)', fontsize=11)
            ax_dep.axis('off')

            ax_traj = fig.add_subplot(gs[1, 0])
            traj = all_p[:t+1]
            ax_traj.plot(traj[:, 0], traj[:, 1], 'b-', linewidth=1.2, alpha=0.8)
            ax_traj.scatter(p_start[0], p_start[1], c='lime', s=100, marker='^',
                           zorder=5, edgecolors='k', label='Start')
            ax_traj.scatter(p_target[0], p_target[1], c='red', s=100, marker='*',
                           zorder=5, edgecolors='k', label='Target')
            p_t = all_p[t]
            ax_traj.scatter(p_t[0], p_t[1], c='blue', s=60, marker='o',
                           zorder=6, edgecolors='k')
            hdg = rec['heading'][t, sample_idx]
            ax_traj.annotate('', xy=(p_t[0] + hdg[0]*0.8, p_t[1] + hdg[1]*0.8),
                            xytext=(p_t[0], p_t[1]),
                            arrowprops=dict(arrowstyle='->', color='orange', lw=2))
            coll_so_far = rec['collision'][:t+1, sample_idx].astype(bool)
            if coll_so_far.any():
                cp = all_p[:t+1][coll_so_far]
                ax_traj.scatter(cp[:, 0], cp[:, 1], c='red', s=25, marker='x', zorder=7)
            all_pts = np.vstack([all_p, p_start[None], p_target[None]])
            xmin, xmax = all_pts[:, 0].min() - 2, all_pts[:, 0].max() + 2
            ymin, ymax = all_pts[:, 1].min() - 2, all_pts[:, 1].max() + 2
            ax_traj.set_xlim(xmin, xmax)
            ax_traj.set_ylim(ymin, ymax)
            ax_traj.set_aspect('equal')
            ax_traj.set_xlabel('X (m)')
            ax_traj.set_ylabel('Y (m)')
            ax_traj.set_title('Top-Down Trajectory (XY)', fontsize=11)
            ax_traj.legend(fontsize=8, loc='upper left')
            ax_traj.grid(True, alpha=0.3)

            ax_info = fig.add_subplot(gs[1, 1])
            ax_info.axis('off')

            v_t = rec['v'][t, sample_idx]
            a_t = rec['a'][t, sample_idx]
            spd = rec['speed'][t, sample_idx]
            dst = rec['dist_to_obs'][t, sample_idx]
            coll = rec['collision'][t, sample_idx]
            d2t = rec['dist_to_target'][t, sample_idx]
            depth_pct = rec['depth_valid_pct'][t, sample_idx]
            att_z = rec['attitude_z'][t, sample_idx]
            init_d2t = float(np.linalg.norm(p_start - p_target))
            progress = max(0, (1.0 - d2t / max(init_d2t, 0.01))) * 100
            total_coll = int(rec['collision'][:t+1, sample_idx].sum())

            info_lines = [
                f"Step: {t}/{T}    Time: {t * self.ctl_dt:.2f} s",
                f"=========================",
                f"  POSITION (ROS)",
                f"    X: {p_t[0]:+8.3f} m",
                f"    Y: {p_t[1]:+8.3f} m",
                f"    Z: {p_t[2]:+8.3f} m  (height)",
                f"  VELOCITY",
                f"    Vx:{v_t[0]:+7.3f}  Vy:{v_t[1]:+7.3f}  Vz:{v_t[2]:+7.3f}",
                f"    Speed: {spd:.3f} m/s",
                f"  ACCELERATION",
                f"    Ax:{a_t[0]:+7.3f}  Ay:{a_t[1]:+7.3f}  Az:{a_t[2]:+7.3f}",
                f"=========================",
                f"  OBSTACLE",
                f"    Min Dist:  {dst:.3f} m",
                f"    Margin:    {margin:.3f} m",
                f"    Collision: {'!! YES !!' if coll else 'No'}  (total: {total_coll})",
                f"  NAVIGATION",
                f"    To Target: {d2t:.2f} m",
                f"    Progress:  {progress:.1f}%",
                f"    Target: ({p_target[0]:.1f}, {p_target[1]:.1f}, {p_target[2]:.1f})",
                f"  ATTITUDE",
                f"    Heading: ({hdg[0]:+.2f}, {hdg[1]:+.2f}, {hdg[2]:+.2f})",
                f"    Tilt Z:  ({att_z[0]:+.2f}, {att_z[1]:+.2f}, {att_z[2]:+.2f})",
                f"  SENSOR",
                f"    Depth Valid: {depth_pct:.1f}%",
            ]
            info_text = "\n".join(info_lines)

            facecolor = '#FFE0E0' if coll else 'lightyellow'
            textcolor = 'red' if coll else 'black'
            ax_info.text(0.02, 0.98, info_text, transform=ax_info.transAxes,
                        fontsize=9, verticalalignment='top', fontfamily='monospace',
                        color=textcolor,
                        bbox=dict(boxstyle='round,pad=0.4', facecolor=facecolor, alpha=0.9))
            ax_info.set_title('Flight Status', fontsize=11)

            fig.suptitle(
                f'Episode {episode_idx} | Step {t}/{T} | '
                f'Speed {spd:.2f} m/s | Obs {dst:.2f} m | Target {d2t:.1f} m',
                fontsize=12, y=0.99
            )
            fig.subplots_adjust(top=0.95, bottom=0.05, left=0.04, right=0.98)

            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            writer.append_data(buf)
            plt.close(fig)

        writer.close()
        print(f"  [Saved] Composite Video: {comp_path}")
        return comp_path

    def save_csv_log(self, rec, episode_idx, sample_idx=0, save_dir=None):
        """Outputs step-by-step CSV log for episode."""
        if save_dir is None:
            save_dir = self.args.output_dir

        T = rec['p'].shape[0]
        margin = rec['margin'][sample_idx]

        drone_tag = f'_drone{sample_idx:02d}' if self.args.batch_size > 1 else ''
        csv_path = os.path.join(save_dir, f'episode_{episode_idx:03d}{drone_tag}_log.csv')
        with open(csv_path, 'w') as f:
            f.write('step,time_s,'
                    'pos_x,pos_y,pos_z,'
                    'vel_x,vel_y,vel_z,speed,'
                    'acc_x,acc_y,acc_z,'
                    'heading_x,heading_y,heading_z,'
                    'dist_to_obs,margin,collision,'
                    'dist_to_target,reached_target,progress_pct,'
                    'depth_valid_pct\n')
            for t in range(T):
                p = rec['p'][t, sample_idx]
                v = rec['v'][t, sample_idx]
                a = rec['a'][t, sample_idx]
                h = rec['heading'][t, sample_idx]
                spd = rec['speed'][t, sample_idx]
                dst = rec['dist_to_obs'][t, sample_idx]
                coll = int(rec['collision'][t, sample_idx])
                d2t = rec['dist_to_target'][t, sample_idx]
                reached = int(d2t <= self.args.reach_radius)
                init_dist = rec['dist_to_target'][0, sample_idx]
                prog = max(0.0, min(100.0, (1.0 - d2t / max(init_dist, 1e-6)) * 100))
                dpct = rec['depth_valid_pct'][t, sample_idx]
                f.write(f'{t},{t * self.ctl_dt:.4f},'
                        f'{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},'
                        f'{v[0]:.4f},{v[1]:.4f},{v[2]:.4f},{spd:.4f},'
                        f'{a[0]:.4f},{a[1]:.4f},{a[2]:.4f},'
                        f'{h[0]:.4f},{h[1]:.4f},{h[2]:.4f},'
                        f'{dst:.4f},{margin:.4f},{coll},'
                        f'{d2t:.4f},{reached},{prog:.2f},'
                        f'{dpct:.2f}\n')
        print(f"  [Saved] CSV log: {csv_path}")
        return csv_path

    def print_summary(self, all_records):
        """Prints statistical evaluation summary across all episodes."""
        print("\n" + "=" * 70)
        print("               Visualization Evaluation Summary Statistics")
        print("=" * 70)

        total_steps = 0
        total_collisions = 0
        success_count = 0
        reach_count = 0
        collision_free_count = 0
        speeds = []
        min_dists = []
        final_dists = []
        best_dists = []
        depth_pcts = []
        max_speeds = []
        init_dists = []

        for i, rec in enumerate(all_records):
            T = rec['p'].shape[0]
            B = rec['p'].shape[1]
            for b in range(B):
                n_coll = int(rec['collision'][:, b].sum())
                avg_spd = float(rec['speed'][:, b].mean())
                max_spd = float(rec['speed'][:, b].max())
                min_d = float(rec['dist_to_obs'][:, b].min())
                nav = compute_navigation_metrics_np(
                    rec['dist_to_target'][:, b],
                    rec['collision'][:, b],
                    reach_radius=self.args.reach_radius,
                )
                avg_depth = float(rec['depth_valid_pct'][:, b].mean())

                total_steps += T
                total_collisions += n_coll
                success_count += int(nav['success'])
                reach_count += int(nav['reached_target'])
                collision_free_count += int(nav['collision_free'])
                speeds.append(avg_spd)
                max_speeds.append(max_spd)
                min_dists.append(min_d)
                final_dists.append(nav['final_dist'])
                best_dists.append(nav['best_dist'])
                init_dists.append(nav['initial_dist'])
                depth_pcts.append(avg_depth)

                progress = nav['progress'] * 100
                print(f"  Episode {i}, Drone {b}: "
                      f"Success={int(nav['success'])} | Reached={int(nav['reached_target'])} | CollisionFree={int(nav['collision_free'])} | "
                      f"Collisions={n_coll}/{T} | "
                      f"Avg/Peak Speed={avg_spd:.2f}/{max_spd:.2f} m/s | "
                      f"Min Dist={min_d:.3f} m | "
                      f"Best/Final Dist={nav['best_dist']:.2f}/{nav['final_dist']:.2f} m ({progress:.0f}% progress) | "
                      f"Depth Coverage={avg_depth:.1f}%")

        print("-" * 70)
        n_eps = len(speeds)
        print(f"  Total Episodes: {len(all_records)} ({n_eps} trajectories)")
        print(f"  Strict Success Rate SR: {success_count}/{max(n_eps, 1)} ({100 * success_count / max(n_eps, 1):.2f}%)")
        print(f"  Reach Rate: {reach_count}/{max(n_eps, 1)} ({100 * reach_count / max(n_eps, 1):.2f}%)")
        print(f"  Collision-Free Rate: {collision_free_count}/{max(n_eps, 1)} ({100 * collision_free_count / max(n_eps, 1):.2f}%)")
        print(f"  Collision Step Rate: {total_collisions}/{total_steps} "
              f"({100 * total_collisions / max(total_steps, 1):.2f}%)")
        print(f"  Avg Speed: {np.mean(speeds):.2f} ± {np.std(speeds):.2f} m/s"
              f" (Peak {np.max(max_speeds):.2f} m/s)")
        print(f"  Min Obstacle Distance: {np.min(min_dists):.3f} m"
              f" (Mean {np.mean(min_dists):.3f} m)")
        print(f"  Best Distance to Target: {np.mean(best_dists):.2f} ± {np.std(best_dists):.2f} m")
        print(f"  Final Distance to Target: {np.mean(final_dists):.2f} ± {np.std(final_dists):.2f} m"
              f" (Initial {np.mean(init_dists):.1f} m)")
        avg_prog = np.mean([max(0, 1 - bd / max(id_, 0.01))
                            for bd, id_ in zip(best_dists, init_dists)]) * 100
        print(f"  Average Completion Progress: {avg_prog:.1f}%")
        print(f"  Average Depth Coverage: {np.mean(depth_pcts):.1f}%")
        print("=" * 70)


def main():
    args = parse_args()

    if args.seed is not None:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        print(f"  Random Seed: {args.seed}")

    print("=" * 60)
    print("  Quadrotor Flight Visualization & Evaluation")
    print("=" * 60)
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Episodes:   {args.num_episodes}")
    print(f"  Timesteps:  {args.timesteps}")
    print(f"  Random Scene: {args.random_scene}")
    print(f"  Output Dir:   {args.output_dir}")
    print(f"  Model Res:    {args.image_height}x{args.image_width}")
    print(f"  Viz Res:      {args.viz_height}x{args.viz_width}")
    print(f"  Viz FOV:      {args.viz_fov:.0f}°")
    print("=" * 60)

    runner = EvalRunner(args)
    all_records = []

    for ep in range(args.num_episodes):
        print(f"\n{'─' * 40}")
        print(f"  Running Episode {ep}/{args.num_episodes}")
        print(f"{'─' * 40}")

        rec = runner.run_episode(ep)
        all_records.append(rec)

        for b in range(args.batch_size):
            runner.plot_trajectory(rec, ep, sample_idx=b)
            runner.save_csv_log(rec, ep, sample_idx=b)

            if not args.no_video and args.save_video:
                runner.save_video(rec, ep, sample_idx=b)
                runner.save_composite_video(rec, ep, sample_idx=b)

            if args.save_frames:
                runner.save_frames(rec, ep, sample_idx=b)

    runner.print_summary(all_records)
    print(f"\nAll evaluation artifacts saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
