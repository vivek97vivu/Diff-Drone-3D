"""
Drone Training Loss Function Module.

Defines composite loss classes for training quadrotors, covering velocity tracking, obstacle avoidance, control smoothness, and multi-agent collisions.
"""

import torch
import torch.nn.functional as F


class DroneLoss:
    """
    Drone training composite loss class.

    Calculates task losses during quadrotor end-to-end differentiable training.
    Supports multi-agent and single-agent training setups.

    Attributes:
        coefs (dict): Loss term weighting coefficients.
        ctl_dt (float): Control time step in seconds for derivative calculations.
        window_size (int): Moving average window size for velocity tracking.
    """

    def __init__(self,
                 coef_v=1.0,
                 coef_speed=0.0,
                 coef_v_pred=2.0,
                 coef_collide=2.0,
                 coef_obj_avoidance=1.5,
                 coef_d_acc=0.01,
                 coef_d_jerk=0.001,
                 coef_d_snap=0.0,
                 coef_ground_affinity=0.0,
                 coef_bias=0.0,
                 coef_lateral=0.0,
                 coef_drone_collide=0.0,
                 ctl_dt=0.02,
                 window_size=30,
                 loss_v_mode='mse',
                 adaptive_decay_rate=2.0,
                 ga_z_ceiling=5.0):
        """
        Initializes drone training loss.

        Args:
            coef_v (float): Velocity tracking loss weight.
            coef_speed (float): Speed scalar loss weight.
            coef_v_pred (float): Auxiliary velocity prediction loss weight.
            coef_collide (float): Collision loss weight.
            coef_obj_avoidance (float): Obstacle avoidance barrier loss weight.
            coef_d_acc (float): Acceleration smoothness loss weight.
            coef_d_jerk (float): Jerk smoothness loss weight.
            coef_d_snap (float): Snap smoothness loss weight.
            coef_ground_affinity (float): Altitude ceiling loss weight. Penalizes flights exceeding ga_z_ceiling.
            coef_bias (float): Directional alignment bias loss weight.
            coef_lateral (float): Lateral velocity component penalty weight.
            coef_drone_collide (float): Inter-drone collision loss weight. Default 5.0 in multi-drone mode.
            ctl_dt (float): Control time step size in seconds.
            window_size (int): Moving average window size.
            loss_v_mode (str): Velocity tracking loss mode ('mse' | 'decomposed' | 'adaptive').
            adaptive_decay_rate (float): Exponential decay rate for adaptive braking loss. Default 2.0.
            ga_z_ceiling (float): Altitude ceiling in meters (ROS Z-axis). Default 5.0.
        """
        self.coefs = {
            'v': coef_v,
            'speed': coef_speed,
            'v_pred': coef_v_pred,
            'collide': coef_collide,
            'obj_avoidance': coef_obj_avoidance,
            'd_acc': coef_d_acc,
            'd_jerk': coef_d_jerk,
            'd_snap': coef_d_snap,
            'ground_affinity': coef_ground_affinity,
            'bias': coef_bias,
            'lateral': coef_lateral,
            'drone_collide': coef_drone_collide,
        }
        self.ctl_dt = ctl_dt
        self.window_size = window_size
        self.loss_v_mode = loss_v_mode
        self.adaptive_decay_rate = adaptive_decay_rate
        self.ga_z_ceiling = ga_z_ceiling

    def barrier(self, x: torch.Tensor, v_to_pt: torch.Tensor) -> torch.Tensor:
        """
        Barrier function for obstacle avoidance.

        Computes velocity-weighted distance barrier loss.

        Args:
            x (torch.Tensor): Normalized distance to obstacle.
            v_to_pt (torch.Tensor): Relative approach velocity toward obstacle.

        Returns:
            torch.Tensor: Barrier loss value.
        """
        return (v_to_pt * (1 - x).relu().pow(2)).mean()

    def forward(self,
                p_history,
                v_history,
                target_vel_history,
                act_history,
                vec_to_obj_history,
                v_preds,
                env_margin,
                env_g_std=None,
                inter_drone_dist_history=None):
        """
        Computes total loss and metrics.

        Args:
            p_history: (T, B, 3) Position trajectory history.
            v_history: (T, B, 3) Velocity trajectory history.
            target_vel_history: (T, B, 3) Target velocity trajectory history.
            act_history: (T_act, B, 3) Action thrust history.
            vec_to_obj_history: (T, B, 3) Nearest obstacle distance vector history.
            v_preds: (T, B, 3) Policy model predicted velocities.
            env_margin: Safety margin tensor or scalar.
            env_g_std: Gravity vector [0, 0, -9.80665].
            inter_drone_dist_history: Optional (T, B) inter-drone ellipsoid distance history.

        Returns:
            tuple: (total_loss, metrics_dict)
        """
        def to_tensor(x):
            if isinstance(x, list):
                return torch.stack(x)
            return x

        p_history = to_tensor(p_history)
        v_history = to_tensor(v_history)
        target_vel_history = to_tensor(target_vel_history)
        act_history = to_tensor(act_history)
        vec_to_obj_history = to_tensor(vec_to_obj_history)
        v_preds = to_tensor(v_preds)

        if env_g_std is None:
            env_g_std = p_history.new_tensor([0.0, 0.0, -9.80665])

        T, B, _ = v_history.shape
        metrics = {}

        # Altitude ceiling loss: penalizes altitude exceeding ga_z_ceiling
        loss_ground_affinity = (p_history[..., 2] - self.ga_z_ceiling).relu().pow(2).mean()
        metrics['loss_ground_affinity'] = loss_ground_affinity

        # ==================== Velocity Tracking Loss ====================
        if T > self.window_size:
            v_history_cum = v_history.cumsum(0)
            v_history_avg = (v_history_cum[self.window_size:] - v_history_cum[:-self.window_size]) / self.window_size

            target_slice = target_vel_history[1 : 1 + (T - self.window_size)]

            if v_history_avg.shape[0] != target_slice.shape[0]:
                min_len = min(v_history_avg.shape[0], target_slice.shape[0])
                v_history_avg = v_history_avg[:min_len]
                target_slice = target_slice[:min_len]

            if self.loss_v_mode == 'mse':
                delta_v = (v_history_avg - target_slice).norm(p=2, dim=-1)
                loss_v = F.smooth_l1_loss(delta_v, torch.zeros_like(delta_v))
                target_speed = target_slice.norm(p=2, dim=-1)
                target_unit = target_slice / (target_speed.unsqueeze(-1) + 1e-6)
                v_fwd = (v_history_avg * target_unit).sum(dim=-1)
                v_perp = v_history_avg - v_fwd.unsqueeze(-1) * target_unit
                loss_lateral = F.smooth_l1_loss(
                    v_perp.norm(p=2, dim=-1),
                    torch.zeros(v_perp.shape[:-1], device=v_perp.device))

            elif self.loss_v_mode == 'decomposed':
                target_speed = target_slice.norm(p=2, dim=-1)
                target_unit = target_slice / (target_speed.unsqueeze(-1) + 1e-6)
                v_fwd = (v_history_avg * target_unit).sum(dim=-1)

                loss_v = F.smooth_l1_loss(v_fwd, target_speed)

                v_perp = v_history_avg - v_fwd.unsqueeze(-1) * target_unit
                loss_lateral = F.smooth_l1_loss(
                    v_perp.norm(p=2, dim=-1),
                    torch.zeros(v_perp.shape[:-1], device=v_perp.device))

            else:  # adaptive
                target_speed = target_slice.norm(p=2, dim=-1)          # (T', B)
                target_unit = target_slice / (target_speed.unsqueeze(-1) + 1e-6)
                v_fwd = (v_history_avg * target_unit).sum(dim=-1)      # (T', B)

                loss_v_fwd = F.smooth_l1_loss(v_fwd, target_speed)

                alpha = torch.exp(-self.adaptive_decay_rate * target_speed)  # (T', B)
                v_total = v_history_avg.norm(p=2, dim=-1)                   # (T', B)
                brake_elem = F.smooth_l1_loss(
                    v_total, torch.zeros_like(v_total), reduction='none')    # (T', B)
                loss_v_brake = (alpha * brake_elem).mean()

                loss_v = loss_v_fwd + loss_v_brake

                v_perp = v_history_avg - v_fwd.unsqueeze(-1) * target_unit
                loss_lateral = F.smooth_l1_loss(
                    v_perp.norm(p=2, dim=-1),
                    torch.zeros(v_perp.shape[:-1], device=v_perp.device))

                metrics['loss_v_fwd'] = loss_v_fwd
                metrics['loss_v_brake'] = loss_v_brake
        else:
            loss_v = p_history.new_tensor(0.0)
            loss_lateral = p_history.new_tensor(0.0)
        metrics['loss_v'] = loss_v
        metrics['loss_lateral'] = loss_lateral

        # Prediction velocity loss
        loss_v_pred = F.mse_loss(v_preds, v_history.detach())
        metrics['loss_v_pred'] = loss_v_pred

        # Directional bias loss
        target_v_norm = torch.norm(target_vel_history, 2, -1)
        target_v_normalized = target_vel_history / (target_v_norm[..., None] + 1e-6)
        fwd_v = torch.sum(v_history * target_v_normalized, -1)
        loss_bias = F.mse_loss(v_history, fwd_v[..., None] * target_v_normalized) * 3
        metrics['loss_bias'] = loss_bias

        # Control smoothness regularization
        loss_d_acc = act_history.pow(2).sum(-1).mean()

        jerk_history = act_history.diff(1, 0).mul(1.0 / self.ctl_dt)
        loss_d_jerk = jerk_history.pow(2).sum(-1).mean()

        thrust_vec = act_history - env_g_std
        thrust_dir = F.normalize(thrust_vec, dim=-1, eps=1e-6)
        snap_history = thrust_dir.diff(1, 0).diff(1, 0).mul((1.0 / self.ctl_dt) ** 2)
        loss_d_snap = snap_history.pow(2).sum(-1).mean()

        metrics['loss_d_acc'] = loss_d_acc
        metrics['loss_d_jerk'] = loss_d_jerk
        metrics['loss_d_snap'] = loss_d_snap

        # Obstacle avoidance calculation
        distance = torch.norm(vec_to_obj_history, 2, -1)
        distance = distance - env_margin

        has_subdiv = (distance.dim() == 3)

        with torch.no_grad():
            if has_subdiv:
                S = distance.shape[1]
                v_to_pt = (-torch.diff(distance, 1, 1) * ((S - 1) / self.ctl_dt)).clamp_min(1)
            else:
                v_to_pt = (-torch.diff(distance, 1, 0) * (1.0 / self.ctl_dt) * 9.0).clamp_min(1)

        if has_subdiv:
            dist_slice = distance[:, 1:]
        else:
            dist_slice = distance[1:]

        loss_obj_avoidance = self.barrier(dist_slice, v_to_pt)
        metrics['loss_obj_avoidance'] = loss_obj_avoidance

        loss_collide = F.softplus(dist_slice.mul(-32)).mul(v_to_pt).mean()
        metrics['loss_collide'] = loss_collide

        # Inter-drone collision loss (multi-agent scenario)
        if inter_drone_dist_history is not None:
            drone_dist = to_tensor(inter_drone_dist_history)
            with torch.no_grad():
                v_to_drone = (-torch.diff(drone_dist, 1, 0) * (1.0 / self.ctl_dt)).clamp_min(1)
            loss_drone_collide = F.softplus(drone_dist[1:].mul(-32)).mul(v_to_drone).mean()
        else:
            loss_drone_collide = p_history.new_tensor(0.0)
        metrics['loss_drone_collide'] = loss_drone_collide

        loss_speed = F.smooth_l1_loss(fwd_v, target_v_norm)
        metrics['loss_speed'] = loss_speed

        total_loss = (
            self.coefs['v'] * loss_v +
            self.coefs['lateral'] * loss_lateral +
            self.coefs['speed'] * loss_speed +
            self.coefs['v_pred'] * loss_v_pred +
            self.coefs['collide'] * loss_collide +
            self.coefs['obj_avoidance'] * loss_obj_avoidance +
            self.coefs['d_acc'] * loss_d_acc +
            self.coefs['d_jerk'] * loss_d_jerk +
            self.coefs['d_snap'] * loss_d_snap +
            self.coefs['ground_affinity'] * loss_ground_affinity +
            self.coefs['bias'] * loss_bias +
            self.coefs['drone_collide'] * loss_drone_collide
        )

        with torch.no_grad():
            speed_history = v_history.norm(2, -1)
            if distance.dim() == 3:
                no_collision = (distance.flatten(0, 1) > 0).all(dim=0)
            else:
                no_collision = (distance > 0).all(dim=0)
            metrics['success_rate'] = no_collision.float().mean().item()
            metrics['avg_speed'] = speed_history.mean().item()
            metrics['max_speed'] = speed_history.max().item()

        return total_loss, metrics
