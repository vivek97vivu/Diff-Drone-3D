"""
Quadrotor Differentiable Simulation Training Script.

End-to-end differentiable policy training in PyTorch and PyTorch3D.
"""

import os
import sys
from pathlib import Path

# Add src/ directory to python import search path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

import gc
import argparse
import subprocess
from collections import defaultdict
from datetime import datetime

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib.pyplot as plt

from drone_env import DroneSimulator
from model import (
    Model, Model_bigger, Model_adaptive,
    Model_attention, Model_multiscale, Model_residual, Model_lightweight,
    Model_lidar, Model_fusion,
    DecayController, LossGuide, MetaController, LossNetwork,
)
from loss import DroneLoss
from navigation_utils import (
    compute_navigation_metrics_torch,
    DronePolicy,
)
from scene_generator import SceneGenerator
from training_monitor import TrainingMonitor
from drone_renderer import hfov_to_focal, focal_to_hfov, focal_to_vfov
from lidar_sensor import LiDARSensor


class _ArgParser(argparse.ArgumentParser):
    """Supports @file syntax to load arguments from text files."""
    def convert_arg_line_to_args(self, line):
        line = line.split('#')[0].strip()
        if not line:
            return []
        return line.split()


def parse_args():
    """Parses command-line arguments."""
    parser = _ArgParser(description='Quadrotor Training Script', fromfile_prefix_chars='@')
    
    # Training Parameters
    parser.add_argument('--resume', default=None, help='Model checkpoint path to resume training')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--num_iters', type=int, default=50000, help='Total training iterations')
    parser.add_argument('--timesteps', type=int, default=150, help='Simulation timesteps per episode')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--grad_decay', type=float, default=0.4, help='Gradient decay factor')
    parser.add_argument('--grad_clip_norm', type=float, default=0.0,
                        help='Gradient clipping max norm (>0 to enable clip_grad_norm_)')
    parser.add_argument('--ctl_dt', type=float, default=1/15, help='Control time step size in seconds')
    parser.add_argument('--render_interval', type=int, default=1, help='Rendering frame interval')
    
    # Loss Coefficients
    parser.add_argument('--coef_v', type=float, default=1.0, help='Velocity tracking loss weight')
    parser.add_argument('--coef_speed', type=float, default=0.0, help='Speed loss weight (legacy)')
    parser.add_argument('--coef_v_pred', type=float, default=2.0, help='Velocity prediction loss weight')
    parser.add_argument('--coef_collide', type=float, default=2.0, help='Collision loss weight')
    parser.add_argument('--coef_obj_avoidance', type=float, default=1.5, help='Obstacle avoidance loss weight')
    parser.add_argument('--coef_d_acc', type=float, default=0.01, help='Acceleration regularization weight')
    parser.add_argument('--coef_d_jerk', type=float, default=0.001, help='Jerk regularization weight')
    parser.add_argument('--coef_d_snap', type=float, default=0.0, help='Snap regularization weight (legacy)')
    parser.add_argument('--coef_ground_affinity', type=float, default=0.0, help='Altitude ceiling penalty weight')
    parser.add_argument('--ga_z_ceiling', type=float, default=5.0, help='Altitude ceiling in meters (default 5.0)')
    parser.add_argument('--coef_bias', type=float, default=0.0, help='Directional alignment bias loss weight')
    parser.add_argument('--coef_lateral', type=float, default=0.0, help='Lateral velocity component penalty weight')
    parser.add_argument('--coef_drone_collide', type=float, default=0.0, help='Deprecated inter-drone collision weight')
    parser.add_argument('--window_size', type=int, default=30, help='Moving average window size')
    parser.add_argument('--loss_v_mode', type=str, default='mse', choices=['mse', 'decomposed', 'adaptive'],
                        help='Velocity tracking loss mode')
    parser.add_argument('--loss_curriculum', action='store_true', default=False,
                        help='Enable loss curriculum learning (mse -> adaptive)')
    parser.add_argument('--curriculum_transition', type=float, default=0.4,
                        help='Curriculum transition point fraction')
    parser.add_argument('--coef_goal_reaching', type=float, default=0.0,
                        help='Terminal goal reaching auxiliary loss weight')
    parser.add_argument('--ema_decay', type=float, default=0.0,
                        help='Policy EMA decay factor (0.0 to disable)')
    parser.add_argument('--adaptive_decay_rate', type=float, default=2.0,
                        help='Adaptive loss exponential decay rate')
    
    # Environment & Rendering Parameters
    parser.add_argument('--cam_angle', type=int, default=10, help='Camera pitch angle')
    parser.add_argument('--cam_mount_roll', type=float, default=0.0, help='Camera mount roll (deg)')
    parser.add_argument('--cam_mount_yaw', type=float, default=0.0, help='Camera mount yaw (deg)')
    parser.add_argument('--cam_mode', type=str, default='auto', choices=['auto', 'manual'],
                        help='Camera mount mode: auto | manual')
    parser.add_argument('--cam_extrinsic', type=float, nargs=12, default=None,
                        help='Manual camera extrinsics [R|t] 3x4 row-major')
    parser.add_argument('--cam_rand_xy', type=float, default=0.02, help='Camera XY position randomization radius (m)')
    parser.add_argument('--cam_rand_z_range', type=float, nargs=2, default=[-0.04, 0.04], help='Camera Z position randomization range')
    parser.add_argument('--cam_rand_rpy', type=float, default=2.0, help='Camera orientation RPY randomization radius (deg)')
    parser.add_argument('--image_height', type=int, default=48, help='Rendered image height')
    parser.add_argument('--image_width', type=int, default=64, help='Rendered image width')
    parser.add_argument('--hfov', type=float, default=79.0, help='Camera HFOV in degrees')
    parser.add_argument('--mesh_path', type=str, default='./data/sample/sample4.obj', help='Obstacle mesh file path')
    parser.add_argument('--num_samples', type=int, default=100000, help='Obstacle point cloud sample count')
    parser.add_argument('--subdivide_times', type=int, default=0, help='Mesh subdivision iterations')
    parser.add_argument('--depth_min', type=float, default=0.3, help='Depth map near clipping distance (m)')
    parser.add_argument('--depth_max', type=float, default=24.0, help='Depth map far clipping distance (m)')
    
    # Scene Randomization Parameters
    parser.add_argument('--random_scene', action='store_true', default=False, help='Enable procedural random scene generation')
    parser.add_argument('--num_obstacles_min', type=int, default=40, help='Minimum obstacles per scene')
    parser.add_argument('--num_obstacles_max', type=int, default=80, help='Maximum obstacles per scene')
    parser.add_argument('--obstacle_scale_min', type=float, default=0.3, help='Minimum obstacle scale')
    parser.add_argument('--obstacle_scale_max', type=float, default=1.5, help='Maximum obstacle scale')
    parser.add_argument('--arena_range', type=float, default=6.0, help='Arena horizontal half-width (m)')
    parser.add_argument('--ground_ratio', type=float, default=0.6, help='Grounded obstacle ratio')
    parser.add_argument('--cluster_ratio', type=float, default=0.3, help='Clustered obstacle ratio')
    parser.add_argument('--cluster_spread', type=float, default=1.5, help='Cluster spread radius (m)')
    parser.add_argument('--safe_spawn', action='store_true', default=False, help='Enable collision-safe spawn and target sampling')
    parser.add_argument('--safe_clearance', type=float, default=1.0, help='Minimum clearance for safe spawn (m)')
    parser.add_argument('--min_spawn_inter_distance', type=float, default=0.0, help='Minimum inter-drone spawn clearance (m)')
    parser.add_argument('--force_cross_map', action='store_true', default=False, help='Force cross-map spawn/target positions')
    parser.add_argument('--spawn_z_max', type=float, default=3.0, help='Maximum spawn/target altitude (m)')
    
    # Physics Parameters
    parser.add_argument('--margin_min', type=float, default=0.3, help='Minimum quadrotor safety margin (m)')
    parser.add_argument('--margin_max', type=float, default=0.8, help='Maximum quadrotor safety margin (m)')
    parser.add_argument('--init_p_range', type=float, default=8.0, help='Initial position range')
    parser.add_argument('--noise_std', type=float, default=0.04, help='Environmental noise standard deviation')
    parser.add_argument('--yaw_inertia', type=float, default=5.0, help='Yaw moment of inertia')
    parser.add_argument('--yaw_ctl_delay', type=float, default=12.0, help='Yaw control delay')
    parser.add_argument('--pitch_ctl_delay', type=float, default=12.0, help='Pitch control delay')
    parser.add_argument('--airmode_coef', type=float, default=0.5, help='Airmode coefficient')
    parser.add_argument('--enable_airmode', action='store_true', default=True, help='Enable Airmode')
    parser.add_argument('--disable_airmode', action='store_true', default=False, help='Disable Airmode')
    
    # Multi-Drone Mesh Parameters
    parser.add_argument('--drone_mesh_path', type=str, default="./data/base_model/drone.obj", help='Drone OBJ mesh file path')
    parser.add_argument('--n_drones_per_group', type=int, default=None, help='Multi-drone group size')
    parser.add_argument('--aero_margin', type=float, default=0.05, help='Aerodynamic margin (m)')
    parser.add_argument('--max_drone_faces', type=int, default=500, help='Maximum face count for drone mesh')

    # Dynamic Obstacle Parameters
    parser.add_argument('--enable_dynamic_obstacles', action='store_true', default=False, help='Enable dynamic obstacles')
    parser.add_argument('--num_dynamic_obstacles_min', type=int, default=2, help='Minimum dynamic obstacles')
    parser.add_argument('--num_dynamic_obstacles_max', type=int, default=10, help='Maximum dynamic obstacles')
    parser.add_argument('--dynamic_obs_speed_min', type=float, default=-0.5, help='Minimum velocity component')
    parser.add_argument('--dynamic_obs_speed_max', type=float, default=0.5, help='Maximum velocity component')
    parser.add_argument('--dynamic_obs_scale_min', type=float, default=0.2, help='Minimum scale')
    parser.add_argument('--dynamic_obs_scale_max', type=float, default=0.8, help='Maximum scale')
    
    # Model Architecture Parameters
    parser.add_argument('--no_odom', default=False, action='store_true', help='Exclude odometry from model input')
    parser.add_argument('--model_type', type=str, default='bigger',
                        choices=['base', 'bigger', 'adaptive', 'attention', 'multiscale',
                                 'residual', 'lightweight', 'lidar', 'fusion'],
                        help='Model architecture selection')
    parser.add_argument('--sensor_mode', type=str, default='depth', choices=['depth', 'lidar', 'fusion'],
                        help='Sensor mode selection')
    parser.add_argument('--lidar_beams', type=int, default=16, help='LiDAR vertical beam count')
    parser.add_argument('--lidar_points', type=int, default=64, help='LiDAR horizontal sample count per beam')
    parser.add_argument('--yaw_drift', default=False, action='store_true', help='Enable yaw drift')
    parser.add_argument('--debug', default=False, action='store_true', help='Enable anomaly detection debug mode')
    
    # CMA-ES Optimization Parameters
    parser.add_argument('--use_cmaes', action='store_true', default=False, help='Enable CMA-ES outer loop evolution')
    parser.add_argument('--cma_mode', type=str, default='guide', choices=['decay', 'guide', 'meta', 'loss_net'],
                        help='CMA-ES optimization mode')
    parser.add_argument('--cma_pop_size', type=int, default=20, help='CMA-ES population size')
    parser.add_argument('--cma_sigma0', type=float, default=0.5, help='CMA-ES initial step size')
    parser.add_argument('--cma_eval_interval', type=int, default=50, help='CMA-ES evaluation interval in iterations')
    parser.add_argument('--cma_warmup', type=int, default=0, help='CMA-ES warmup period in iterations')
    parser.add_argument('--decay_min', type=float, default=0.2, help='DecayController minimum factor')
    parser.add_argument('--decay_max', type=float, default=1.0, help='DecayController maximum factor')
    
    # Save Directories
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Checkpoint directory')
    parser.add_argument('--save_freq', type=int, default=100, help='Checkpoint save frequency')
    parser.add_argument('--log_dir', type=str, default='./logs', help='Log directory')
    
    # Hardware & Reset Options
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID')
    parser.add_argument('--reach_radius', type=float, default=0.5, help='Target reach radius threshold (m)')
    parser.add_argument('--random_init_yaw', action=argparse.BooleanOptionalAction, default=True, help='Randomize initial yaw at reset')
    parser.add_argument('--reset_lr', action='store_true', default=False, help='Reset learning rate scheduler when resuming')
    
    return parser.parse_args()


def is_save_iter(i):
    """Determines whether to save checkpoint/visuals at current iteration."""
    if i < 2000:
        return (i + 1) % 250 == 0
    return (i + 1) % 1000 == 0


class DroneTrainer:
    """Trainer class for quadrotor end-to-end differentiable learning."""
    
    def __init__(self, args):
        self.args = args
        if torch.cuda.is_available():
            self.device = torch.device(f'cuda:{args.gpu}')
        else:
            self.device = torch.device('cpu')
        print(f"Using device: {self.device}")
        
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        self.ctl_dt = getattr(args, 'ctl_dt', 1/15)
        
        enable_airmode = getattr(args, 'enable_airmode', True)
        if getattr(args, 'disable_airmode', False):
            enable_airmode = False
        
        self.scene_generator = None
        if getattr(args, 'random_scene', False):
            self.scene_generator = SceneGenerator(
                device=self.device,
                arena_range=getattr(args, 'arena_range', 6.0),
                num_obstacles_range=(
                    getattr(args, 'num_obstacles_min', 20),
                    getattr(args, 'num_obstacles_max', 40),
                ),
                obstacle_scale_range=(
                    getattr(args, 'obstacle_scale_min', 0.3),
                    getattr(args, 'obstacle_scale_max', 1.5),
                ),
                ground_ratio=getattr(args, 'ground_ratio', 0.6),
                cluster_ratio=getattr(args, 'cluster_ratio', 0.3),
                cluster_spread=getattr(args, 'cluster_spread', 1.5),
            )
            print(f"[SceneGenerator] Enabled random scene generation: "
                  f"obstacles: {args.num_obstacles_min}-{args.num_obstacles_max}, "
                  f"ground ratio: {args.ground_ratio:.0%}, "
                  f"cluster ratio: {args.cluster_ratio:.0%}")
        
        self.safe_spawn = getattr(args, 'safe_spawn', False) or getattr(args, 'random_scene', False)
        if self.safe_spawn:
            print(f"[SafeSpawn] Enabled safe spawn/target sampling, min clearance: {getattr(args, 'safe_clearance', 1.0)}m")
        
        focal_length = hfov_to_focal(args.hfov, args.image_width)
        hfov_actual = focal_to_hfov(focal_length, args.image_width)
        vfov_actual = focal_to_vfov(focal_length, args.image_height)
        print(f"[Camera] HFOV={hfov_actual:.0f}° VFOV={vfov_actual:.0f}° "
              f"focal={focal_length:.1f} image={args.image_width}x{args.image_height}")

        margin_max = getattr(args, 'margin_max', 0.8)
        min_sid = getattr(args, 'min_spawn_inter_distance', 0.0)
        safe_min_sid = 2.0 * margin_max + 0.5
        arena_r = getattr(args, 'arena_range', 6.0)
        geo_max = (2.0 * arena_r ** 2 / args.batch_size) ** 0.5
        if safe_min_sid > geo_max:
            print(f"[Info] min_spawn_inter_distance: safety clearance {safe_min_sid:.2f}m "
                  f"> geometric max {geo_max:.2f}m (N={args.batch_size}, R={arena_r}), "
                  f"clamping to {geo_max:.2f}m")
            safe_min_sid = geo_max
        if min_sid <= 0 or min_sid < safe_min_sid:
            min_sid = safe_min_sid
        args.min_spawn_inter_distance = min_sid

        self.env = DroneSimulator(
            batch_size=args.batch_size,
            dt=self.ctl_dt,
            mesh_path=args.mesh_path,
            image_size=(args.image_height, args.image_width),
            focal_length=focal_length,
            device=self.device,
            enable_airmode=enable_airmode,
            enable_induced_drag=False,
            noise_std=getattr(args, 'noise_std', 0.04),
            grad_decay=args.grad_decay,
            yaw_inertia=getattr(args, 'yaw_inertia', 5.0),
            yaw_ctl_delay=getattr(args, 'yaw_ctl_delay', 12.0),
            pitch_ctl_delay=getattr(args, 'pitch_ctl_delay', 12.0),
            airmode_coef=getattr(args, 'airmode_coef', 0.5),
            init_p_range=getattr(args, 'init_p_range', 2.0),
            init_margin_range=(getattr(args, 'margin_min', 0.3), getattr(args, 'margin_max', 0.8)),
            num_samples=args.num_samples,
            subdivide_times=args.subdivide_times,
            z_clip_value=getattr(args, 'depth_min', 0.3),
            enable_random_scene=getattr(args, 'random_scene', False),
            scene_generator=self.scene_generator,
            safe_spawn_clearance=getattr(args, 'safe_clearance', 1.0),
            min_spawn_inter_distance=args.min_spawn_inter_distance,
            random_init_yaw=getattr(args, 'random_init_yaw', True),
            cam_mode=getattr(args, 'cam_mode', 'auto'),
            cam_extrinsic=getattr(args, 'cam_extrinsic', None),
            cam_mount_rpy=(getattr(args, 'cam_mount_roll', 0.0),
                           getattr(args, 'cam_angle', 10),
                           getattr(args, 'cam_mount_yaw', 0.0)),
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
        )
        
        dim_obs = 7 if args.no_odom else 10
        model_map = {
            'base': Model,
            'bigger': Model_bigger,
            'adaptive': Model_adaptive,
            'attention': Model_attention,
            'multiscale': Model_multiscale,
            'residual': Model_residual,
            'lightweight': Model_lightweight,
            'lidar': Model_lidar,
            'fusion': Model_fusion,
        }
        model_type = getattr(args, 'model_type', 'bigger')
        ModelClass = model_map[model_type]
        self.model = ModelClass(dim_obs=dim_obs, dim_action=6).to(self.device)
        print(f"[Model] Using {ModelClass.__name__} (model_type={model_type}, dim_obs={dim_obs})")
        
        if args.resume:
            self._load_model(args.resume)
        
        self.g_std = torch.tensor([0.0, 0.0, -9.80665], device=self.device)

        sensor_mode = getattr(args, 'sensor_mode', 'depth')
        self.lidar_sensor = None
        if sensor_mode in ('lidar', 'fusion'):
            self.lidar_sensor = LiDARSensor(
                num_beams=getattr(args, 'lidar_beams', 16),
                points_per_beam=getattr(args, 'lidar_points', 64),
                max_range=args.depth_max,
                min_range=args.depth_min,
                device=self.device,
            ).setup(focal_length, args.image_height, args.image_width)
            print(f"[LiDAR] {self.lidar_sensor.num_beams}x{self.lidar_sensor.points_per_beam} "
                  f"range [{self.lidar_sensor.min_range}, {self.lidar_sensor.max_range}]m")

        self.policy = DronePolicy(
            model=self.model,
            g_std=self.g_std,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
            no_odom=args.no_odom,
            sensor_mode=sensor_mode,
            lidar_sensor=self.lidar_sensor,
        )
        
        self.optimizer = AdamW(self.model.parameters(), lr=args.lr)
        self.scheduler = CosineAnnealingLR(self.optimizer, args.num_iters, eta_min=args.lr * 0.01)

        self.ema_decay = getattr(args, 'ema_decay', 0.0)
        if self.ema_decay > 0:
            self.ema_shadow = {k: v.clone() for k, v in self.model.state_dict().items()}
            print(f"[EMA] decay={self.ema_decay}, shadow params initialized")
        else:
            self.ema_shadow = None
        
        if args.resume:
            self._restore_training_state()
        
        self.losser = DroneLoss(
            coef_v=args.coef_v,
            coef_speed=args.coef_speed,
            coef_v_pred=args.coef_v_pred,
            coef_collide=args.coef_collide,
            coef_obj_avoidance=args.coef_obj_avoidance,
            coef_d_acc=args.coef_d_acc,
            coef_d_jerk=args.coef_d_jerk,
            coef_d_snap=args.coef_d_snap,
            coef_ground_affinity=args.coef_ground_affinity,
            coef_bias=args.coef_bias,
            coef_lateral=getattr(args, 'coef_lateral', 0.0),
            coef_drone_collide=getattr(args, 'coef_drone_collide', 5.0),
            ctl_dt=self.ctl_dt,
            window_size=getattr(args, 'window_size', 30),
            loss_v_mode=getattr(args, 'loss_v_mode', 'mse'),
            adaptive_decay_rate=getattr(args, 'adaptive_decay_rate', 2.0),
            ga_z_ceiling=getattr(args, 'ga_z_ceiling', 5.0),
        )
        self._base_coefs = dict(self.losser.coefs)
        
        self.use_cmaes = getattr(args, 'use_cmaes', False)
        self.cma_mode = getattr(args, 'cma_mode', 'guide')
        self.decay_controller = None
        self.loss_guide = None
        self.meta_controller = None
        self.loss_network = None
        self._cma_target = None
        self.cma_es = None
        
        if self.use_cmaes:
            import cma as _cma
            self._cma = _cma
            
            if self.cma_mode == 'decay':
                if hasattr(self.model, 'gru'):
                    feat_dim = self.model.gru.input_size
                elif hasattr(self.model, 'lstm'):
                    feat_dim = self.model.lstm.input_size
                else:
                    feat_dim = 256
                self.decay_controller = DecayController(
                    feat_dim=feat_dim,
                    decay_min=getattr(args, 'decay_min', 0.2),
                    decay_range=getattr(args, 'decay_max', 1.0) - getattr(args, 'decay_min', 0.2),
                ).to(self.device)
                x0 = self.decay_controller.get_params_vector().cpu().numpy()
                n_params = self.decay_controller.num_params
                print(f"[CMA-ES] DecayController: {n_params} params, "
                      f"decay in [{args.decay_min}, {args.decay_max}]")
            elif self.cma_mode == 'guide':
                self.loss_guide = LossGuide().to(self.device)
                x0 = self.loss_guide.get_params_vector().cpu().numpy()
                print(f"[CMA-ES] LossGuide: {self.loss_guide.num_params} params")
            elif self.cma_mode == 'meta':
                self.meta_controller = MetaController(hidden=4, ema_alpha=0.1).to(self.device)
                x0 = self.meta_controller.get_params_vector().cpu().numpy()
                print(f"[CMA-ES] MetaController: {self.meta_controller.num_params} params")
            else:
                self.loss_network = LossNetwork(
                    hidden=16, default_coefs=dict(self.losser.coefs),
                ).to(self.device)
                x0 = self.loss_network.get_params_vector().cpu().numpy()
                print(f"[CMA-ES] LossNetwork: {self.loss_network.num_params} params")
            
            self._cma_target = (self.decay_controller or self.loss_guide
                                or self.meta_controller or self.loss_network)
            
            cma_options = {
                'popsize': getattr(args, 'cma_pop_size', 20),
                'seed': 42,
                'maxiter': int(1e6),
                'verbose': -1,
            }
            self.cma_es = _cma.CMAEvolutionStrategy(x0.tolist(), args.cma_sigma0, cma_options)
            print(f"[CMA-ES] pop_size={args.cma_pop_size}, sigma0={args.cma_sigma0}, "
                  f"eval_interval={args.cma_eval_interval}")

            resume_ckpt = getattr(self, '_resume_ckpt', None)
            if resume_ckpt is not None:
                if self.decay_controller is not None and 'decay_controller' in resume_ckpt:
                    self.decay_controller.load_state_dict(resume_ckpt['decay_controller'])
                if self.loss_guide is not None and 'loss_guide' in resume_ckpt:
                    self.loss_guide.load_state_dict(resume_ckpt['loss_guide'])
                if self.meta_controller is not None and 'meta_controller' in resume_ckpt:
                    self.meta_controller.load_state_dict(resume_ckpt['meta_controller'])
                    if 'meta_controller_ema' in resume_ckpt:
                        self.meta_controller._ema = resume_ckpt['meta_controller_ema']
                if self.loss_network is not None and 'loss_network' in resume_ckpt:
                    self.loss_network.load_state_dict(resume_ckpt['loss_network'])
                if 'cma_es_state' in resume_ckpt:
                    import pickle
                    self.cma_es = pickle.loads(resume_ckpt['cma_es_state'])
                else:
                    x0_restored = self._cma_target.get_params_vector().cpu().numpy()
                    self.cma_es = _cma.CMAEvolutionStrategy(x0_restored.tolist(), args.cma_sigma0, cma_options)
        
        if hasattr(self, '_resume_ckpt'):
            del self._resume_ckpt

        timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        log_path = os.path.join(args.log_dir, f'drone_train_{timestamp}')
        self.writer = SummaryWriter(log_path)
        print(f"TensorBoard logs: {log_path}")
        
        self.monitor = TrainingMonitor(
            log_dir=args.save_dir,
            smoothing_window=50,
            csv_flush_interval=25,
            curve_save_interval=500,
            console_summary_interval=100,
        )
        
        os.makedirs(args.save_dir, exist_ok=True)
        self.scaler_q = defaultdict(list)

        self.best_ar = -1.0
        self.best_ar_iter = -1
        self.ar_ema = 0.0
        self.ar_ema_alpha = 0.05
        self.best_task_score = -1.0
        self.best_task_iter = -1
        self.task_score_ema = 0.0
        
    @staticmethod
    def _get_git_hash():
        """Returns current git commit hash."""
        try:
            result = subprocess.run(
                ['git', 'rev-parse', 'HEAD'],
                capture_output=True, text=True, timeout=5,
            )
            return result.stdout.strip() if result.returncode == 0 else 'unknown'
        except Exception:
            return 'unknown'

    def _make_checkpoint(self, iteration, extra=None):
        """Constructs checkpoint dictionary."""
        ckpt = {
            'version': 2,
            'git_hash': self._get_git_hash(),
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'iteration': iteration,
            'args': vars(self.args),
        }
        if self.decay_controller is not None:
            ckpt['decay_controller'] = self.decay_controller.state_dict()
        if self.loss_guide is not None:
            ckpt['loss_guide'] = self.loss_guide.state_dict()
        if self.meta_controller is not None:
            ckpt['meta_controller'] = self.meta_controller.state_dict()
            ckpt['meta_controller_ema'] = dict(self.meta_controller._ema)
        if self.loss_network is not None:
            ckpt['loss_network'] = self.loss_network.state_dict()
        if self.cma_es is not None:
            import pickle
            ckpt['cma_es_state'] = pickle.dumps(self.cma_es)
        if self.ema_shadow is not None:
            ckpt['ema_state_dict'] = {k: v.cpu() for k, v in self.ema_shadow.items()}
        if extra:
            ckpt.update(extra)
        return ckpt

    def _load_model(self, path):
        """Loads model state_dict from checkpoint file."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            state_dict = ckpt['model_state_dict']
            saved_iter = ckpt.get('iteration', '?')
            ver = ckpt.get('version', 1)
            git_hash = ckpt.get('git_hash', 'N/A')
            print(f"[Checkpoint] v{ver}, iteration={saved_iter}, git={git_hash}")
            self._resume_ckpt = ckpt
        else:
            state_dict = ckpt
            print(f"[Checkpoint] Legacy format (weights only)")
            self._resume_ckpt = None
        missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys: {unexpected_keys}")
        print(f"Loaded model from {path}")

    def _restore_training_state(self):
        """Restores optimizer, scheduler, and best metric state."""
        ckpt = getattr(self, '_resume_ckpt', None)
        if ckpt is None:
            return
        reset_lr = getattr(self.args, 'reset_lr', False)
        if reset_lr:
            print(f"[Resume] --reset_lr: Skipping optimizer/scheduler restore")
        else:
            if 'optimizer_state_dict' in ckpt:
                self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            if 'scheduler_state_dict' in ckpt:
                self.scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        if 'best_ar' in ckpt:
            self.best_ar = ckpt['best_ar']
            self.best_ar_iter = ckpt.get('best_ar_iter', -1)
        if 'best_task_score' in ckpt:
            self.best_task_score = ckpt['best_task_score']
            self.best_task_iter = ckpt.get('best_task_iter', -1)
        if 'ema_state_dict' in ckpt and self.ema_shadow is not None:
            for k in self.ema_shadow:
                if k in ckpt['ema_state_dict']:
                    self.ema_shadow[k].copy_(ckpt['ema_state_dict'][k].to(self.device))
    
    def _smooth_dict(self, ori_dict):
        """Logs metrics into smoothing queue."""
        for k, v in ori_dict.items():
            self.scaler_q[k].append(float(v))
    
    def run_episode(self, iteration, skip_scene_gen=False):
        """Runs a single simulation episode and calculates loss."""
        args = self.args
        B = args.batch_size
        
        self.env.reset()
        self.model.reset()
        
        if not skip_scene_gen and self.env.enable_random_scene and self.env.scene_generator is not None:
            self.env.randomize_scene()

        if not skip_scene_gen and self.env.enable_dynamic_obstacles:
            self.env.randomize_dynamic_obstacles(
                arena_range=getattr(self.args, 'arena_range', 6.0),
            )
        
        use_cross_map = getattr(self.args, 'force_cross_map', False) or self.env.enable_random_scene
        spawn_arena = getattr(self.args, 'arena_range', 6.0) if self.env.enable_random_scene \
                      else getattr(self.args, 'init_p_range', 8.0)
        if self.safe_spawn:
            if use_cross_map and self.env.enable_random_scene:
                spawn_z_max = getattr(self.args, 'spawn_z_max', 3.0)
                _, p_target = self.env.safe_reset_cross_map(
                    arena_range=spawn_arena,
                    z_range=(1.0, spawn_z_max),
                )
                cross_map_mode = True
            else:
                self.env.safe_reset(
                    arena_range=spawn_arena,
                    z_range=(1.0, getattr(self.args, 'spawn_z_max', 3.0)),
                )
                cross_map_mode = False
        else:
            cross_map_mode = False
        
        p_history = []
        v_history = []
        target_v_history = []
        target_dist_history = []
        vec_to_pt_history = []
        v_preds = []
        vid = []
        
        h = None
        
        act_lag = 1
        initial_act = self.env.act_curr.clone()
        act_buffer = [initial_act.clone() for _ in range(act_lag + 1)]
        
        spawn_z_max = getattr(self.args, 'spawn_z_max', 3.0)
        if cross_map_mode:
            pass
        elif self.safe_spawn:
            p_target = self.env.sample_safe_target(
                arena_range=spawn_arena,
                z_range=(1.0, spawn_z_max),
                min_distance=3.0,
                max_distance=spawn_arena * 1.2,
            )
        else:
            angle = torch.rand(B, device=self.device) * 2 * torch.pi
            dist = torch.rand(B, device=self.device) * 5.0 + 3.0
            
            offset_x = torch.cos(angle) * dist
            offset_y = torch.sin(angle) * dist
            offset_z = torch.randn(B, device=self.device) * 2.0
            
            p_target = self.env.p.clone()
            p_target[:, 0] += offset_x
            p_target[:, 1] += offset_y
            p_target[:, 2] += offset_z
            
            p_target[:, 2] = p_target[:, 2].clamp(1.5, spawn_z_max)
        
        target_v_raw = p_target - self.env.p
        p_start = self.env.p.detach().clone()
        
        max_speed = 0.75 + 3 * torch.rand((B, 1), device=self.device)
        thr_est_error = 1.0 + 0.01 * torch.randn((B, 1), device=self.device)
        
        from drone_renderer import build_cam_mount_R
        if getattr(args, 'cam_mode', 'auto') == 'manual' and self.env._cam_manual_R is not None:
            cam_mount_R = self.env._cam_manual_R.unsqueeze(0).expand(B, -1, -1)
            cam_offset_body = self.env._cam_manual_t.unsqueeze(0).expand(B, -1)
        else:
            rpy_rand = getattr(args, 'cam_rand_rpy', 2.0)
            cam_pitch_per_sample = args.cam_angle + torch.randn(B, device=self.device)
            cam_roll_per_sample = getattr(args, 'cam_mount_roll', 0.0) + rpy_rand * torch.randn(B, device=self.device)
            cam_yaw_per_sample = getattr(args, 'cam_mount_yaw', 0.0) + rpy_rand * torch.randn(B, device=self.device)
            cam_mount_R = build_cam_mount_R(
                roll_deg=cam_roll_per_sample,
                pitch_deg=cam_pitch_per_sample,
                yaw_deg=cam_yaw_per_sample,
                device=self.device, batch_size=B,
            )

            cam_offset_base = self.env.get_scaled_cam_offset()
            xy_rand = getattr(args, 'cam_rand_xy', 0.02)
            z_lo, z_hi = getattr(args, 'cam_rand_z_range', [-0.04, 0.04])
            cam_offset_body = cam_offset_base + torch.stack([
                xy_rand * torch.randn(B, device=self.device),
                xy_rand * torch.randn(B, device=self.device),
                torch.rand(B, device=self.device) * (z_hi - z_lo) + z_lo,
            ], dim=-1)
        
        if args.yaw_drift:
            drift_av = torch.randn(B, device=self.device) * (5 * torch.pi / 180 / 15)
            zeros = torch.zeros_like(drift_av)
            ones = torch.ones_like(drift_av)
            R_drift = torch.stack([
                torch.cos(drift_av), -torch.sin(drift_av), zeros,
                torch.sin(drift_av), torch.cos(drift_av), zeros,
                zeros, zeros, ones,
            ], -1).reshape(B, 3, 3)
        
        prev_decay = None
        decay_history = []

        self._meta_grad_decay = None
        if self.meta_controller is not None:
            progress = iteration / max(self.args.num_iters, 1) if iteration >= 0 else 0.5
            with torch.no_grad():
                meta_out = self.meta_controller(progress)
            merged = dict(self._base_coefs)
            for k, v in meta_out.items():
                val = v.item() if isinstance(v, torch.Tensor) else v
                if k == 'grad_decay':
                    self._meta_grad_decay = val
                    prev_decay = val
                elif k in merged:
                    merged[k] = val
            self.losser.coefs = merged
        
        dt_all = torch.normal(
            mean=self.ctl_dt,
            std=self.ctl_dt * 0.1,
            size=(args.timesteps,),
            device=self.device,
        ).clamp(min=self.ctl_dt * 0.5)
        dt_all_cpu = dt_all.tolist()
        
        vid_depth_indices = []
        
        for t in range(args.timesteps):
            current_dt = dt_all_cpu[t]
            
            if t % args.render_interval == 0:
                with torch.no_grad():
                    _, depth = self.env.render(
                        cam_mount_R=cam_mount_R,
                        cam_offset_body=cam_offset_body,
                        return_tensor=True,
                        return_rgb=False,
                        return_depth=True,
                        dt=current_dt
                    )
            
            p_history.append(self.env.p)
            vec_to_pt_history.append(self.env.combined_vec_to_nearest(dt=current_dt))
            
            if is_save_iter(iteration) and B > 4:
                vid_depth_indices.append((t, depth[4].detach().clone()))
            
            if args.yaw_drift:
                target_v_raw = torch.squeeze(target_v_raw[:, None] @ R_drift, 1)
            else:
                target_v_raw = p_target - self.env.p.detach()
            target_dist_history.append(torch.norm(target_v_raw, p=2, dim=-1))
            
            self.env.step(act_cmd=act_buffer[t], 
                         target_pos_vector=target_v_raw, 
                         dt=current_dt,
                         override_grad_decay=prev_decay)
            
            act_cmd, v_pred, target_v, h = self.policy.infer(
                depth, self.env.R, self.env.v, target_v_raw,
                self.env.margin, max_speed, thr_est_error, h,
                depth_noise_std=0.02,
            )
            
            if self.decay_controller is not None:
                img_feat = getattr(self.policy, '_last_img_feat', None)
                if img_feat is not None:
                    with torch.no_grad():
                        prev_decay = self.decay_controller(img_feat.detach())
                    decay_history.append(prev_decay)

            v_preds.append(v_pred)
            act_buffer.append(act_cmd)
            
            v_history.append(self.env.v)
            target_v_history.append(target_v)

        p_history = torch.stack(p_history)
        v_history = torch.stack(v_history)
        target_v_history = torch.stack(target_v_history)
        target_dist_history = torch.stack(target_dist_history)
        vec_to_pt_history = torch.stack(vec_to_pt_history)
        v_preds = torch.stack(v_preds)
        act_buffer_stacked = torch.stack(act_buffer)
        
        for _, frame_gpu in vid_depth_indices:
            vid.append(frame_gpu.cpu())

        if self.loss_guide is not None:
            with torch.no_grad():
                evolved_coefs = self.loss_guide()
            merged = dict(self._base_coefs)
            merged.update({k: v.item() if isinstance(v, torch.Tensor) else v
                           for k, v in evolved_coefs.items()})
            self.losser.coefs = merged
        
        loss, metrics = self.losser.forward(
            p_history=p_history,
            v_history=v_history,
            target_vel_history=target_v_history,
            act_history=act_buffer_stacked,
            vec_to_obj_history=vec_to_pt_history,
            v_preds=v_preds,
            env_margin=self.env.margin,
            env_g_std=self.g_std,
            inter_drone_dist_history=None,
        )
        
        if self.loss_network is not None:
            progress = iteration / max(self.args.num_iters, 1) if iteration >= 0 else 0.5
            loss = self.loss_network(metrics, progress)
        
        coef_goal = getattr(self.args, 'coef_goal_reaching', 0.0)
        if coef_goal > 0:
            final_dist = (p_target - p_history[-1]).norm(dim=-1)
            loss_goal_reaching = final_dist.mean()
            loss = loss + coef_goal * loss_goal_reaching
            metrics['loss_goal_reaching'] = loss_goal_reaching
        
        with torch.no_grad():
            distance = torch.norm(vec_to_pt_history, 2, -1) - self.env.margin
            speed_history = v_history.norm(2, -1)
            collision_history = distance <= 0
            metrics.update(
                compute_navigation_metrics_torch(
                    target_dist_history=target_dist_history,
                    collision_history=collision_history,
                    speed_history=speed_history,
                    reach_radius=getattr(args, 'reach_radius', 0.5),
                )
            )
            if decay_history:
                decay_vals = torch.stack(decay_history)
                metrics['decay_mean'] = decay_vals.mean().item()
                metrics['decay_std'] = decay_vals.std().item()

            if self.meta_controller is not None:
                self.meta_controller.update_ema(metrics)
                progress = iteration / max(self.args.num_iters, 1) if iteration >= 0 else 0.5
                with torch.no_grad():
                    meta_out = self.meta_controller(progress)
                for k, v in meta_out.items():
                    val = v.item() if isinstance(v, torch.Tensor) else v
                    metrics[f'meta_{k}'] = val

            if self.loss_network is not None:
                metrics['loss_net_output'] = loss.item() if isinstance(loss, torch.Tensor) else loss
        
        debug_out = (
            p_history.detach(), v_history.detach(),
            act_buffer_stacked.detach(), vid
        )
        
        extra = {
            'p_history': p_history.detach(),
            'p_start': p_start,
            'p_target': p_target,
            'vec_to_obj_history': vec_to_pt_history.detach(),
            'margin': self.env.margin,
        }
        
        return loss, metrics, debug_out, extra
    
    def compute_fitness(self, extra):
        """CMA-ES fitness computation."""
        p_history = extra['p_history']
        p_start = extra['p_start']
        p_target = extra['p_target']
        vec_to_obj_history = extra['vec_to_obj_history']
        margin = extra['margin']
        
        total_dist = (p_target - p_start).norm(dim=-1)
        final_dist = (p_target - p_history[-1]).norm(dim=-1)
        progress = (1.0 - final_dist / (total_dist + 1e-6)).clamp(0, 1)
        
        distance = vec_to_obj_history.norm(dim=-1)
        if distance.dim() == 3:
            distance = distance.amin(dim=1)
        distance = distance - margin
        collision = (distance < 0).any(dim=0).float()
        
        if p_history.shape[0] > 1:
            avg_speed = (p_history[1:] - p_history[:-1]).norm(dim=-1).mean(0)
        else:
            avg_speed = torch.zeros(p_history.shape[1], device=p_history.device)
        
        per_sample = progress * (1.0 - collision) * (1.0 + 0.1 * avg_speed)
        return per_sample.mean().item()
    
    def evaluate_cma_individual(self, params_vector):
        vec = torch.tensor(params_vector, dtype=torch.float32, device=self.device)
        self._cma_target.set_params_vector(vec)
        
        with torch.no_grad():
            _, _, _, extra = self.run_episode(iteration=-1, skip_scene_gen=True)
        return self.compute_fitness(extra)

    def _evaluate_cma_solutions(self, solutions):
        ema_backup = None
        if self.meta_controller is not None:
            ema_backup = dict(self.meta_controller._ema)

        save_vec = self._cma_target.get_params_vector().clone()
        fitnesses = []
        for sol in solutions:
            try:
                fit = self.evaluate_cma_individual(sol)
                fitnesses.append(-fit)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                fitnesses.append(0.0)

        self._cma_target.set_params_vector(save_vec)
        if ema_backup is not None:
            self.meta_controller._ema = ema_backup
        return fitnesses
    
    def train(self):
        """Main training loop."""
        args = self.args
        
        pbar = tqdm(range(args.num_iters), ncols=160, bar_format='{l_bar}{bar:20}{r_bar}')
        cma_gen = 0
        
        for i in pbar:
            try:
                if getattr(args, 'loss_curriculum', False):
                    progress = i / max(args.num_iters, 1)
                    transition = getattr(args, 'curriculum_transition', 0.4)
                    self.losser.loss_v_mode = 'mse' if progress < transition else 'adaptive'

                loss, metrics, debug_data, extra = self.run_episode(i)
                
                if torch.isnan(loss):
                    print("Loss is NaN, exiting...")
                    break
                
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                _total_norm_sq = 0.0
                for _p in self.model.parameters():
                    if _p.grad is not None:
                        _total_norm_sq += _p.grad.data.norm(2).item() ** 2
                metrics['grad_norm'] = _total_norm_sq ** 0.5
                if getattr(args, 'grad_clip_norm', 0) > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), args.grad_clip_norm)
                self.optimizer.step()
                self.scheduler.step()
                if self.ema_shadow is not None:
                    with torch.no_grad():
                        for k, v in self.model.state_dict().items():
                            self.ema_shadow[k].mul_(self.ema_decay).add_(v, alpha=1 - self.ema_decay)
            except torch.cuda.OutOfMemoryError:
                self.optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                print(f"\n[OOM] iter {i}: episode OOM, skipping")
                continue
            
            cma_warmup = getattr(args, 'cma_warmup', 0)
            if self.use_cmaes and (i + 1) >= cma_warmup and (i + 1) % args.cma_eval_interval == 0 and not self.cma_es.stop():
                best_before = self._cma_target.get_params_vector().clone()
                
                solutions = self.cma_es.ask()
                fitnesses = self._evaluate_cma_solutions(solutions)
                
                self.cma_es.tell(solutions, fitnesses)
                cma_gen += 1
                
                best = self.cma_es.result.xbest
                if best is not None:
                    vec = torch.tensor(best, dtype=torch.float32, device=self.device)
                    self._cma_target.set_params_vector(vec)
                else:
                    self._cma_target.set_params_vector(best_before)
                
                best_fitness = -min(fitnesses)
                mean_fitness = -sum(fitnesses) / len(fitnesses)
                metrics['cma_best_fitness'] = best_fitness
                metrics['cma_mean_fitness'] = mean_fitness
                metrics['cma_gen'] = cma_gen
                
                if self.loss_guide is not None:
                    with torch.no_grad():
                        current_coefs = self.loss_guide()
                    for name, val in current_coefs.items():
                        v = val.item() if isinstance(val, torch.Tensor) else val
                        metrics[f'guide_{name}'] = v

                if self.meta_controller is not None:
                    progress = (i + 1) / max(self.args.num_iters, 1)
                    with torch.no_grad():
                        current_meta = self.meta_controller(progress)
                    for name, val in current_meta.items():
                        v = val.item() if isinstance(val, torch.Tensor) else val
                        metrics[f'meta_{name}'] = v
            
            metrics['lr'] = self.scheduler.get_last_lr()[0]
            
            self.monitor.step(i, loss, metrics, pbar=pbar)
            
            self._smooth_dict({
                'loss': loss,
                **{k: v for k, v in metrics.items() if isinstance(v, (int, float, torch.Tensor))}
            })
            
            if is_save_iter(i):
                self._log_figures(i, debug_data)
            
            if (i + 1) % args.save_freq == 0:
                save_path = os.path.join(args.save_dir, f'checkpoint_{i+1:06d}.pth')
                torch.save(self._make_checkpoint(i + 1), save_path)
                print(f"\nSaved checkpoint to {save_path}")
            
            current_ar = float(metrics.get('ar', 0.0))
            self.ar_ema = self.ar_ema_alpha * current_ar + (1 - self.ar_ema_alpha) * self.ar_ema
            if i >= 200 and self.ar_ema > self.best_ar:
                self.best_ar = self.ar_ema
                self.best_ar_iter = i + 1
                best_path = os.path.join(args.save_dir, 'best_ar.pth')
                torch.save(self._make_checkpoint(i + 1, {'best_ar': self.best_ar}), best_path)
                if self.ema_shadow is not None:
                    ema_ckpt = self._make_checkpoint(i + 1, {'best_ar': self.best_ar})
                    ema_ckpt['model_state_dict'] = {k: v.cpu() for k, v in self.ema_shadow.items()}
                    torch.save(ema_ckpt, os.path.join(args.save_dir, 'best_ar_ema.pth'))
                self.writer.add_scalar('best_ar', self.best_ar, i + 1)

            current_task_score = float(metrics.get('task_score', 0.0))
            self.task_score_ema = self.ar_ema_alpha * current_task_score + (1 - self.ar_ema_alpha) * self.task_score_ema
            if i >= 200 and self.task_score_ema > self.best_task_score:
                self.best_task_score = self.task_score_ema
                self.best_task_iter = i + 1
                best_task_path = os.path.join(args.save_dir, 'best_task_score.pth')
                torch.save(self._make_checkpoint(i + 1, {'best_task_score': self.best_task_score}), best_task_path)
                self.writer.add_scalar('best_task_score', self.best_task_score, i + 1)
            
            if (i + 1) % 25 == 0:
                for k, v in self.scaler_q.items():
                    self.writer.add_scalar(k, sum(v) / len(v), i + 1)
                self.scaler_q.clear()
        
        final_extra = {
            'best_ar': self.best_ar,
            'best_ar_iter': self.best_ar_iter,
            'best_task_score': self.best_task_score,
            'best_task_iter': self.best_task_iter,
        }
        final_path = os.path.join(args.save_dir, 'checkpoint_final.pth')
        torch.save(self._make_checkpoint(args.num_iters, final_extra), final_path)
        if self.ema_shadow is not None:
            ema_final = self._make_checkpoint(args.num_iters, final_extra)
            ema_final['model_state_dict'] = {k: v.cpu() for k, v in self.ema_shadow.items()}
            ema_final_path = os.path.join(args.save_dir, 'checkpoint_final_ema.pth')
            torch.save(ema_final, ema_final_path)
            print(f"EMA final checkpoint saved to {ema_final_path}")
        print(f"Training complete. Final checkpoint saved to {final_path}")
        if self.best_ar_iter > 0:
            print(f"Best AR model: best_ar.pth (AR={self.best_ar:.4f} @ iter {self.best_ar_iter})")
        if self.best_task_iter > 0:
            print(f"Best task-score model: best_task_score.pth (score={self.best_task_score:.4f} @ iter {self.best_task_iter})")
        
        self.monitor.close()
        self.writer.close()
    
    def _log_figures(self, iteration, debug_data):
        p_history, v_history, act_buffer, vid = debug_data
        
        if p_history.shape[1] <= 4:
            return
        
        fig_p, ax = plt.subplots()
        p_cpu = p_history[:, 4].detach().cpu()
        ax.plot(p_cpu[:, 0], label='x')
        ax.plot(p_cpu[:, 1], label='y')
        ax.plot(p_cpu[:, 2], label='z')
        ax.legend()
        ax.set_title('Position History')
        
        fig_v, ax = plt.subplots()
        v_cpu = v_history[:, 4].detach().cpu()
        ax.plot(v_cpu[:, 0], label='x')
        ax.plot(v_cpu[:, 1], label='y')
        ax.plot(v_cpu[:, 2], label='z')
        ax.legend()
        ax.set_title('Velocity History')
        
        fig_a, ax = plt.subplots()
        act_cpu = act_buffer[:, 4].detach().cpu()
        ax.plot(act_cpu[:, 0], label='x')
        ax.plot(act_cpu[:, 1], label='y')
        ax.plot(act_cpu[:, 2], label='z')
        ax.legend()
        ax.set_title('Action History')
        
        self.writer.add_figure('p_history', fig_p, iteration + 1)
        self.writer.add_figure('v_history', fig_v, iteration + 1)
        self.writer.add_figure('a_history', fig_a, iteration + 1)
        
        plt.close('all')


def main():
    args = parse_args()
    print("Training arguments:")
    print(args)
    
    if args.debug:
        torch.autograd.set_detect_anomaly(True)
        print("Anomaly detection enabled!")
    
    trainer = DroneTrainer(args)
    trainer.train()


if __name__ == '__main__':
    main()
