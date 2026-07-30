"""
Drone Dynamics Simulation Module

This module implements a PyTorch-based quadrotor dynamics model, including attitude solving and position/velocity updates.
Based on the DiffPhysDrone project, it provides a differentiable quadrotor simulation environment supporting batch processing and gradient computation.

Main Features:
- Attitude Control: Solves rotation matrices based on thrust vectors and target directions.
- Dynamics Simulation: Simulates position, velocity, and acceleration updates including drag and external disturbances.
- Gradient Decay: Prevents gradient explosion during long-horizon sequence training.

Version: 2.0
"""

import torch

class GDecay(torch.autograd.Function):
    """
    Custom autograd function for gradient decay.

    Damps gradients during backpropagation to prevent gradient explosion in long sequence training.
    """
    @staticmethod
    def forward(ctx, x, param):
        """
        Forward pass: Saves decay parameter and returns input intact.

        Args:
            ctx: Context object for backprop information storage.
            x (torch.Tensor): Input tensor.
            param (float or Tensor): Decay parameter.

        Returns:
            torch.Tensor: Input x.
        """
        ctx.param = param
        return x

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass: Applies decay multiplier to output gradient.

        Args:
            ctx: Context object containing saved forward information.
            grad_output (torch.Tensor): Output gradient.

        Returns:
            tuple: (decayed_gradient, None)
        """
        param = ctx.param
        # Per-sample (B,) tensor needs unsqueeze to broadcast with (B, 3) grad_output
        if isinstance(param, torch.Tensor) and param.dim() == 1 and grad_output.dim() == 2:
            param = param.unsqueeze(-1)
        return grad_output * param, None

def g_decay(x, param):
    """
    Applies gradient decay to input tensor.

    Args:
        x (torch.Tensor): Input tensor.
        param (float or Tensor): Decay parameter.

    Returns:
        torch.Tensor: Tensor with gradient decay applied.
    """
    return GDecay.apply(x, param)

def solve_attitude_from_thrust_and_goal_vec(
    thrust_vector: torch.Tensor, 
    velocity: torch.Tensor, 
    R_old: torch.Tensor, 
    yaw_inertia: float = 5.0,
    dt: float = 0.02,
    yaw_ctl_delay: float = 12.0
) -> torch.Tensor:
    """
    Solves body attitude (rotation matrix) from desired thrust vector and target vector.

    Supports single or batched inputs. Determines body Z axis from thrust vector,
    and heading direction from velocity vector and inertia mixing.

    Note:
        The `thrust_vector` parameter expects pure thrust vector (including gravity compensation).
        If using raw controller output `act_cmd` (Net Acc), pass `act_cmd + g` (e.g. `act_cmd + [0, 0, 9.81]`).

    Args:
        thrust_vector (torch.Tensor): Desired thrust vector in world frame, corresponding to body Z axis.
                                      Shape: (3,) or (B, 3)
        velocity (torch.Tensor): Vector toward target in world frame, used for heading direction. Shape: (3,) or (B, 3)
        R_old (torch.Tensor): Rotation matrix from previous step (Body to World). Shape: (3, 3) or (B, 3, 3)
        yaw_inertia (float, optional): Yaw inertia coefficient (mixing weight). Default 5.0.
        dt (float, optional): Time step size in seconds. Default 0.02.
        yaw_ctl_delay (float, optional): Yaw response rate coefficient. Alpha = exp(-delay * dt).
                                         Larger value -> faster response. Default 12.0.

    Returns:
        torch.Tensor: Updated rotation matrix (Body to World). Shape: (3, 3) or (B, 3, 3)
    """
    # Dimension handling (convert to Batch mode)
    is_batch = True
    if thrust_vector.dim() == 1:
        is_batch = False
        thrust_vector = thrust_vector.unsqueeze(0) # [1, 3]
        velocity = velocity.unsqueeze(0)           # [1, 3]
        R_old = R_old.unsqueeze(0)                 # [1, 3, 3]
        
    # Determine Body Z axis (Body Up)
    thrust_norm = torch.norm(thrust_vector, dim=1, keepdim=True).clamp(min=1e-6)
    z_new = thrust_vector / thrust_norm
    
    # Determine Body X axis (Body Forward)
    # Blend previous forward direction with current velocity vector
    x_old = R_old[:, :, 0]
    
    # First-stage mixing (based on yaw_inertia)
    f_mixed_raw = x_old * yaw_inertia + velocity
    
    # Calculate target heading
    f_mixed_norm = torch.norm(f_mixed_raw, dim=1, keepdim=True).clamp(min=1e-6)
    target_heading = f_mixed_raw / f_mixed_norm
    
    # Second-stage Exponential Smoothing
    if isinstance(yaw_ctl_delay, torch.Tensor):
        alpha = torch.exp(-yaw_ctl_delay * dt)
    else:
        alpha = R_old.new_tensor(-yaw_ctl_delay * dt).exp_()
    f_temp = target_heading * (1 - alpha) + x_old * alpha
    
    # Orthogonalization
    ux, uy, uz = z_new[:, 0], z_new[:, 1], z_new[:, 2]
    fx, fy = f_temp[:, 0], f_temp[:, 1]
    
    fz_new = torch.zeros_like(fx)
    uz_safe = torch.where(torch.abs(uz) < 1e-6, torch.sign(uz + 1e-8) * 1e-6, uz)
    
    fz_new = -(fx * ux + fy * uy) / uz_safe
        
    x_new_unnormalized = torch.stack([fx, fy, fz_new], dim=1)
    
    # Fallback if Z axis is nearly horizontal
    mask_unstable = torch.abs(uz) < 1e-4
    if mask_unstable.any():
        y_old = R_old[:, :, 1]
        x_fallback = torch.linalg.cross(y_old, z_new)
        blend_weight = (1e-4 - torch.abs(uz)).clamp(0, 1e-4) / 1e-4
        x_new_unnormalized = x_new_unnormalized * (1 - blend_weight.unsqueeze(1)) + x_fallback * blend_weight.unsqueeze(1)
        
    # Normalize to get X axis
    x_new_norm = torch.norm(x_new_unnormalized, dim=1, keepdim=True).clamp(min=1e-6)
    x_new = x_new_unnormalized / x_new_norm
    
    # Determine Body Y axis (Body Left) via cross product
    y_new = torch.linalg.cross(z_new, x_new)
    
    # Combine rotation matrix
    R_new = torch.stack([x_new, y_new, z_new], dim=2)
    
    if not is_batch:
        return R_new.squeeze(0)
        
    return R_new

def simulate_position_step(
    p: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    act_curr: torch.Tensor,
    act_cmd: torch.Tensor,
    R: torch.Tensor,
    dt: float,
    # --- Environment & Model Parameters ---
    dg: torch.Tensor = None,
    v_wind: torch.Tensor = None,
    drag_coef_lin: float = 0.375,
    drag_coef_quad: float = 0.0,
    z_drag_coef: float = 1.0,
    pitch_ctl_delay: float = 12.0,
    rotor_drag_coef: float = 0.07,
    airmode_coef: float = 0.5,
    enable_airmode: bool = True,
    enable_induced_drag: bool = False,
    grad_decay: float = 1.0
):
    """
    Simulates single-step position and velocity updates (DiffPhysDrone dynamics model).

    Includes: actuator latency, aerodynamic drag (linear + quadratic), rotor induced drag (H-force), and Airmode effects.
    Uses Verlet integration scheme to update position and velocity.

    Coordinate Frames:
    - Position, velocity, acceleration are in ROS World Frame (ENU).
    - R is Body -> World rotation matrix.

    Args:
        p (torch.Tensor): Current position [B, 3] in meters.
        v (torch.Tensor): Current velocity [B, 3] in m/s.
        a (torch.Tensor): Previous physical acceleration [B, 3] in m/s^2.
        act_curr (torch.Tensor): Previous step actual net thrust acceleration [B, 3] in m/s^2.
        act_cmd (torch.Tensor): Current step desired target net thrust acceleration [B, 3] in m/s^2.
        R (torch.Tensor): Current body rotation matrix (Body -> World) [B, 3, 3].
        dt (float): Simulation time step in seconds.
        dg (torch.Tensor, optional): External disturbance acceleration [B, 3]. Default: None.
        v_wind (torch.Tensor, optional): Ambient wind velocity in world frame [B, 3]. Default: None.
        drag_coef_lin (float, optional): Linear drag coefficient. Default 0.375.
        drag_coef_quad (float, optional): Quadratic drag coefficient. Default 0.0.
        z_drag_coef (float, optional): Z-axis drag anisotropy factor. Default 1.0.
        pitch_ctl_delay (float, optional): Response rate coefficient. Alpha = exp(-delay * dt). Default 12.0.
        rotor_drag_coef (float, optional): Rotor induced drag coefficient (H-force). Default 0.07.
        airmode_coef (float, optional): Airmode angular velocity induced acceleration coefficient. Default 0.5.
        enable_airmode (bool, optional): Enable Airmode simulation. Default True.
        enable_induced_drag (bool, optional): Enable induced drag simulation. Default False.
        grad_decay (float, optional): Gradient decay factor per second. Default 1.0.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            - p_next: Next position [B, 3]
            - v_next: Next velocity [B, 3]
            - a_next: Computed net physical acceleration [B, 3]
            - act_next: Updated actuator thrust acceleration [B, 3]
    """
    # 1. Actuator dynamics (low-pass filter simulating latency)
    if isinstance(pitch_ctl_delay, torch.Tensor):
        alpha = torch.exp(-pitch_ctl_delay * dt)
    else:
        alpha = act_curr.new_tensor(-pitch_ctl_delay * dt).exp_()
        
    act_next = act_cmd * (1 - alpha) + act_curr * alpha
    
    # 2. Drag calculation
    if v_wind is None:
        v_rel = v
    else:
        v_rel = v - v_wind
        
    # Project relative velocity to body frame
    v_body = torch.bmm(v_rel.unsqueeze(1), R).squeeze(1)
    
    v_fwd = v_body[:, 0]
    v_left = v_body[:, 1]
    v_up = v_body[:, 2]
    
    v_fwd_2 = v_fwd * torch.abs(v_fwd)
    v_left_2 = v_left * torch.abs(v_left)
    v_up_2 = v_up * torch.abs(v_up)
    
    a_drag_lin_body = torch.stack([
        v_fwd, 
        v_left, 
        v_up * z_drag_coef
    ], dim=1)
    
    a_drag_quad_body = torch.stack([
        v_fwd_2, 
        v_left_2, 
        v_up_2 * z_drag_coef
    ], dim=1)
        
    # Transform back to world frame
    a_drag_lin_world = torch.bmm(R, a_drag_lin_body.unsqueeze(2)).squeeze(2)
    a_drag_quad_world = torch.bmm(R, a_drag_quad_body.unsqueeze(2)).squeeze(2)
    
    a_drag = a_drag_lin_world * drag_coef_lin + a_drag_quad_world * drag_coef_quad
    
    # 3. Rotor Induced Drag (H-force)
    a_drag_induced = torch.zeros_like(act_next)
    
    if enable_induced_drag:
        g_vec = act_next.new_tensor([0.0, 0.0, -9.80665])
        thrust_acc_vec = act_next - g_vec
        thrust_mag = torch.norm(thrust_acc_vec, dim=1)
        
        motor_vel = torch.sqrt(torch.clamp(thrust_mag, min=1e-6))
        
        a_drag_induced_body = torch.stack([
            v_fwd * motor_vel * z_drag_coef,
            v_left * motor_vel * z_drag_coef,
            torch.zeros_like(v_up)
        ], dim=1)
        
        a_drag_induced_world = torch.bmm(R, a_drag_induced_body.unsqueeze(2)).squeeze(2)
        a_drag_induced = a_drag_induced_world * rotor_drag_coef
    
    # 4. Airmode (Angular Velocity Induced Acceleration)
    a_airmode = torch.zeros_like(act_next)
    
    if enable_airmode:
        g_correction = act_curr.new_tensor([0.0, 0.0, 9.80665])
        thrust_vec_curr = act_curr + g_correction
        thrust_vec_next = act_next + g_correction

        n1 = torch.norm(thrust_vec_curr, dim=1, keepdim=True).clamp(min=1e-6)
        n2 = torch.norm(thrust_vec_next, dim=1, keepdim=True).clamp(min=1e-6)
        
        dot = torch.sum(thrust_vec_curr * thrust_vec_next, dim=1, keepdim=True)
        cos_theta = torch.clamp(dot / (n1 * n2), min=-1.0 + 1e-6, max=1.0 - 1e-6)
        angle = torch.acos(cos_theta)
        
        av = angle / dt 
        thrust_vec = act_curr + g_correction
        thrust_norm = torch.norm(thrust_vec, dim=1, keepdim=True).clamp(min=1e-6)
        dir_vec = thrust_vec / thrust_norm
        
        a_airmode = dir_vec * av * airmode_coef

    # 5. Combined acceleration calculation
    if dg is None:
        dg = torch.zeros_like(act_next)
        
    a_next = act_next + dg - a_drag - a_drag_induced + a_airmode
    
    decay_factor = grad_decay ** dt

    p_decayed = g_decay(p, decay_factor)
    v_decayed = g_decay(v, decay_factor)

    p_next = p_decayed + v * dt + 0.5 * a * dt**2
    v_next = v_decayed + 0.5 * (a + a_next) * dt
    
    return p_next, v_next, a_next, act_next

def update_dg(dg_curr: torch.Tensor, dt: float, noise_std: float = 0.2) -> torch.Tensor:
    """
    Updates disturbance gravity / external disturbance acceleration using an Ornstein-Uhlenbeck process.

    Args:
        dg_curr (torch.Tensor): Current disturbance vector [B, 3].
        dt (float): Time step in seconds.
        noise_std (float, optional): Noise standard deviation controlling disturbance amplitude. Default 0.2.

    Returns:
        torch.Tensor: Updated disturbance vector [B, 3].
    """
    decay_factor = (1 - dt / 4.0) ** 0.5
    noise_factor = noise_std * (dt / 4.0) ** 0.5
    
    noise = torch.randn_like(dg_curr)
    dg_new = dg_curr * decay_factor + noise * noise_factor
    return dg_new

if __name__ == "__main__":
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    B = 10
    steps = 100
    dt = 0.02

    p = torch.zeros((B, 3), device=device)
    v = torch.zeros((B, 3), device=device)
    a = torch.zeros((B, 3), device=device)
    R = torch.eye(3, device=device).unsqueeze(0).repeat(B, 1, 1)
    act = torch.zeros((B, 3), device=device)
    dg = torch.randn((B, 3), device=device) * 0.2

    act_cmd = torch.zeros((B, 3), device=device)

    traj_p = []
    traj_dg = []

    for i in range(steps):
        p, v, a, act = simulate_position_step(
            p, v, a, act_curr=act, act_cmd=act_cmd, R=R, dt=dt, 
            dg=dg,
            enable_airmode=True,
            enable_induced_drag=False,
            grad_decay=0.99
        )
        dg = update_dg(dg, dt)
        traj_p.append(p.clone())
        traj_dg.append(dg.clone())

    traj_p = torch.stack(traj_p).squeeze(1).cpu()
    traj_dg = torch.stack(traj_dg).squeeze(1).cpu()

    print(f"Simulation completed. Final position: {p}")
    print(f"Position drift (due to dg): {p.norm()}")