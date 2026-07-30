import torch
from torch import nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, dim_obs=9, dim_action=4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 2, 2, bias=False),  # 1, 12, 16 -> 32, 6, 8
            nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, 3, bias=False),  # 32, 6, 8 -> 64, 4, 6
            nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, 3, bias=False),  # 64, 4, 6 -> 128, 2, 4
            nn.LeakyReLU(0.05),
            nn.Flatten(),
            nn.Linear(128 * 2 * 4, 192, bias=False),
        )
        self.v_proj = nn.Linear(dim_obs, 192)
        self.v_proj.weight.data.mul_(0.5)

        self.gru = nn.GRUCell(192, 192)
        self.fc = nn.Linear(192, dim_action, bias=False)
        self.fc.weight.data.mul_(0.01)
        self.act = nn.LeakyReLU(0.05)

    def reset(self):
        pass

    def forward(self, x: torch.Tensor, v, hx=None):
        img_feat = self.stem(x)
        x = self.act(img_feat + self.v_proj(v))
        hx = self.gru(x, hx)
        act = self.fc(self.act(hx))
        return act, img_feat, hx

class Model_bigger(nn.Module):
    def __init__(self, dim_obs=9, dim_action=4) -> None:
        super().__init__()
        # Input is expected to be 48x64 (original resolution)
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1, bias=False),  # 1, 48, 64 -> 32, 24, 32
            nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False), # 32, 24, 32 -> 64, 12, 16 
            nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False), # 64, 12, 16 -> 128, 6, 8
            nn.LeakyReLU(0.05),
            nn.Conv2d(128, 256, 3, 2, 1, bias=False), # 128, 6, 8 -> 256, 3, 4
            nn.LeakyReLU(0.05),
            nn.Flatten(),
            nn.Linear(256 * 3 * 4, 256, bias=False),
        )
        self.v_proj = nn.Linear(dim_obs, 256)
        self.v_proj.weight.data.mul_(0.5)

        self.gru = nn.GRUCell(256, 256)
        self.fc = nn.Linear(256, dim_action, bias=False)
        self.fc.weight.data.mul_(0.01)
        self.act = nn.LeakyReLU(0.05)

    def reset(self):
        pass

    def forward(self, x: torch.Tensor, v, hx=None):
        img_feat = self.stem(x)
        x = self.act(img_feat + self.v_proj(v))
        hx = self.gru(x, hx)
        act = self.fc(self.act(hx))
        return act, img_feat, hx


class Model_adaptive(nn.Module):
    """
    Adaptive Resolution Model - Accepts arbitrary depth map input sizes.

    Uses AdaptiveAvgPool2d to pool feature maps to a fixed size, supporting any input resolution.
    """
    def __init__(self, dim_obs=10, dim_action=6, hidden_dim=256, adaptive_size=(4, 6)) -> None:
        """
        Args:
            dim_obs: Odometry observation dimension (position, velocity, attitude, etc.)
            dim_action: Action output dimension
            hidden_dim: GRU hidden layer dimension
            adaptive_size: Target adaptive pooling size (H, W)
        """
        super().__init__()
        self.adaptive_size = adaptive_size
        self.hidden_dim = hidden_dim

        # CNN Feature Extractor
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
        )

        self.adaptive_pool = nn.AdaptiveAvgPool2d(adaptive_size)
        pool_feat_dim = 256 * adaptive_size[0] * adaptive_size[1]
        self.stem_fc = nn.Linear(pool_feat_dim, hidden_dim, bias=False)

        self.v_proj = nn.Linear(dim_obs, hidden_dim)
        self.v_proj.weight.data.mul_(0.5)

        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

        self.fc = nn.Linear(hidden_dim, dim_action, bias=False)
        self.fc.weight.data.mul_(0.01)

        self.act = nn.LeakyReLU(0.05)

    def reset(self):
        """Resets hidden state (called at start of new episode)."""
        pass

    def forward(self, x: torch.Tensor, v: torch.Tensor, hx=None):
        """
        Args:
            x: Depth map (B, 1, H, W) - arbitrary resolution
            v: Odometry observation (B, dim_obs)
            hx: GRU hidden state (B, hidden_dim) or None

        Returns:
            act: Action output (B, dim_action)
            img_feat: Extracted image feature (B, hidden_dim)
            hx: Updated hidden state (B, hidden_dim)
        """
        feat = self.conv_layers(x)
        feat = self.adaptive_pool(feat)
        feat = feat.flatten(1)
        img_feat = self.stem_fc(feat)

        fused = self.act(img_feat + self.v_proj(v))
        hx = self.gru(fused, hx)
        act = self.fc(self.act(hx))

        return act, img_feat, hx


class Model_640x480(nn.Module):
    """
    Fixed resolution model designed for 640x480 depth input.
    """
    def __init__(self, dim_obs=10, dim_action=6, hidden_dim=256) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Flatten(),
            nn.Linear(256 * 20 * 15, hidden_dim, bias=False),
        )

        self.v_proj = nn.Linear(dim_obs, hidden_dim)
        self.v_proj.weight.data.mul_(0.5)

        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, dim_action, bias=False)
        self.fc.weight.data.mul_(0.01)
        self.act = nn.LeakyReLU(0.05)

    def reset(self):
        pass

    def forward(self, x: torch.Tensor, v, hx=None):
        img_feat = self.stem(x)
        x = self.act(img_feat + self.v_proj(v))
        hx = self.gru(x, hx)
        act = self.fc(self.act(hx))
        return act, img_feat, hx


# ================================================================
# Attention Model — CBAM-style Channel + Spatial Attention
# ================================================================

class _ChannelAttention(nn.Module):
    """Channel Attention: Squeeze-and-Excitation variant."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = x.mean(dim=(2, 3))
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)
        return x * w


class _SpatialAttention(nn.Module):
    """Spatial Attention: 1x1 convolution after max/avg pooling."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.amax(dim=1, keepdim=True)
        w = self.conv(torch.cat([avg_out, max_out], dim=1))
        return x * w


class Model_attention(nn.Module):
    """
    Attention Augmented Model — Applies Channel + Spatial Attention (CBAM) to CNN features.
    """
    def __init__(self, dim_obs=10, dim_action=6, hidden_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1,  32, 3, 2, 1, bias=False), nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False), nn.LeakyReLU(0.05),
            nn.Conv2d(128, 256, 3, 2, 1, bias=False), nn.LeakyReLU(0.05),
        )
        self.ca = _ChannelAttention(256)
        self.sa = _SpatialAttention()
        self.pool = nn.AdaptiveAvgPool2d((3, 4))
        self.stem_fc = nn.Linear(256 * 3 * 4, hidden_dim, bias=False)

        self.v_proj = nn.Linear(dim_obs, hidden_dim)
        self.v_proj.weight.data.mul_(0.5)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, dim_action, bias=False)
        self.fc.weight.data.mul_(0.01)
        self.act = nn.LeakyReLU(0.05)

    def reset(self):
        pass

    def forward(self, x, v, hx=None):
        feat = self.conv(x)
        feat = self.ca(feat)
        feat = self.sa(feat)
        feat = self.pool(feat).flatten(1)
        img_feat = self.stem_fc(feat)
        fused = self.act(img_feat + self.v_proj(v))
        hx = self.gru(fused, hx)
        return self.fc(self.act(hx)), img_feat, hx


# ================================================================
# Multi-Scale Feature Pyramid Model
# ================================================================

class Model_multiscale(nn.Module):
    """
    Multi-Scale Feature Pyramid Model — Concatenates pooled multi-level CNN features.
    """
    def __init__(self, dim_obs=10, dim_action=6, hidden_dim=256):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(1,  32, 3, 2, 1, bias=False), nn.LeakyReLU(0.05))
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.LeakyReLU(0.05))
        self.conv3 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1, bias=False), nn.LeakyReLU(0.05))
        self.conv4 = nn.Sequential(nn.Conv2d(128, 256, 3, 2, 1, bias=False), nn.LeakyReLU(0.05))

        self.pool2 = nn.AdaptiveAvgPool2d((2, 2))
        self.pool3 = nn.AdaptiveAvgPool2d((2, 2))
        self.pool4 = nn.AdaptiveAvgPool2d((2, 2))

        cat_dim = (64 + 128 + 256) * 2 * 2
        self.stem_fc = nn.Linear(cat_dim, hidden_dim, bias=False)

        self.v_proj = nn.Linear(dim_obs, hidden_dim)
        self.v_proj.weight.data.mul_(0.5)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, dim_action, bias=False)
        self.fc.weight.data.mul_(0.01)
        self.act = nn.LeakyReLU(0.05)

    def reset(self):
        pass

    def forward(self, x, v, hx=None):
        f1 = self.conv1(x)
        f2 = self.conv2(f1)
        f3 = self.conv3(f2)
        f4 = self.conv4(f3)
        multi = torch.cat([
            self.pool2(f2).flatten(1),
            self.pool3(f3).flatten(1),
            self.pool4(f4).flatten(1),
        ], dim=1)
        img_feat = self.stem_fc(multi)
        fused = self.act(img_feat + self.v_proj(v))
        hx = self.gru(fused, hx)
        return self.fc(self.act(hx)), img_feat, hx


# ================================================================
# Residual Model — ResBlock + LSTM
# ================================================================

class _ResBlock(nn.Module):
    """Residual block with downsampling (uses 1x1 conv on shortcut if stride!=1)."""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
        )
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, 1, stride, bias=False)
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.LeakyReLU(0.05)

    def forward(self, x):
        return self.act(self.conv(x) + self.shortcut(x))


class Model_residual(nn.Module):
    """
    Residual Network Model — Stacked ResBlocks + LSTM temporal memory.
    """
    def __init__(self, dim_obs=10, dim_action=6, hidden_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            _ResBlock(1,   32, stride=2),
            _ResBlock(32,  64, stride=2),
            _ResBlock(64,  128, stride=2),
            _ResBlock(128, 256, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((3, 4))
        self.stem_fc = nn.Linear(256 * 3 * 4, hidden_dim, bias=False)

        self.v_proj = nn.Linear(dim_obs, hidden_dim)
        self.v_proj.weight.data.mul_(0.5)
        self.lstm = nn.LSTMCell(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, dim_action, bias=False)
        self.fc.weight.data.mul_(0.01)
        self.act = nn.LeakyReLU(0.05)

    def reset(self):
        pass

    def forward(self, x, v, hx=None):
        feat = self.conv(x)
        feat = self.pool(feat).flatten(1)
        img_feat = self.stem_fc(feat)
        fused = self.act(img_feat + self.v_proj(v))
        if hx is not None and not isinstance(hx, tuple):
            hx = (hx, torch.zeros_like(hx))
        if hx is None:
            h, c = self.lstm(fused)
        else:
            h, c = self.lstm(fused, hx)
        act = self.fc(self.act(h))
        return act, img_feat, (h, c)


# ================================================================
# Lightweight Model — Depthwise Separable Convolutions
# ================================================================

class _DepthwiseSeparable(nn.Module):
    """Depthwise Separable Convolution: depthwise + pointwise."""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.act = nn.LeakyReLU(0.05)

    def forward(self, x):
        return self.act(self.pw(self.dw(x)))


class Model_lightweight(nn.Module):
    """
    Lightweight Model — Depthwise Separable Convolutions + compact hidden dimension.
    """
    def __init__(self, dim_obs=10, dim_action=6, hidden_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1, bias=False),
            nn.LeakyReLU(0.05),
            _DepthwiseSeparable(16, 32, stride=2),
            _DepthwiseSeparable(32, 64, stride=2),
            _DepthwiseSeparable(64, 128, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((3, 4))
        self.stem_fc = nn.Linear(128 * 3 * 4, hidden_dim, bias=False)

        self.v_proj = nn.Linear(dim_obs, hidden_dim)
        self.v_proj.weight.data.mul_(0.5)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, dim_action, bias=False)
        self.fc.weight.data.mul_(0.01)
        self.act = nn.LeakyReLU(0.05)

    def reset(self):
        pass

    def forward(self, x, v, hx=None):
        feat = self.conv(x)
        feat = self.pool(feat).flatten(1)
        img_feat = self.stem_fc(feat)
        fused = self.act(img_feat + self.v_proj(v))
        hx = self.gru(fused, hx)
        return self.fc(self.act(hx)), img_feat, hx


# ================================================================
# LiDAR Model — Processes (B, 1, num_beams, points_per_beam) Input
# ================================================================

class Model_lidar(nn.Module):
    """
    LiDAR Range Image Model — Accepts range image (B, 1, V, H_l) as input.
    """
    def __init__(self, dim_obs=10, dim_action=6, hidden_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1,  32, 3, stride=(1, 2), padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.05),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 4))
        self.stem_fc = nn.Linear(256 * 2 * 4, hidden_dim, bias=False)

        self.v_proj = nn.Linear(dim_obs, hidden_dim)
        self.v_proj.weight.data.mul_(0.5)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, dim_action, bias=False)
        self.fc.weight.data.mul_(0.01)
        self.act = nn.LeakyReLU(0.05)

    def reset(self):
        pass

    def forward(self, x, v, hx=None):
        feat = self.conv(x)
        feat = self.pool(feat).flatten(1)
        img_feat = self.stem_fc(feat)
        fused = self.act(img_feat + self.v_proj(v))
        hx = self.gru(fused, hx)
        return self.fc(self.act(hx)), img_feat, hx


class Model_fusion(nn.Module):
    """
    Depth-LiDAR Dual-Branch Fusion Model.
    """
    def __init__(self, dim_obs=10, dim_action=6, hidden_dim=256):
        super().__init__()
        half = hidden_dim // 2

        self.depth_conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1, bias=False), nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False), nn.LeakyReLU(0.05),
            nn.Conv2d(128, 128, 3, 2, 1, bias=False), nn.LeakyReLU(0.05),
        )
        self.depth_pool = nn.AdaptiveAvgPool2d((3, 4))
        self.depth_fc = nn.Linear(128 * 3 * 4, half, bias=False)

        self.lidar_conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, (1, 2), 1, bias=False), nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False), nn.LeakyReLU(0.05),
        )
        self.lidar_pool = nn.AdaptiveAvgPool2d((2, 4))
        self.lidar_fc = nn.Linear(128 * 2 * 4, half, bias=False)

        self.v_proj = nn.Linear(dim_obs, hidden_dim)
        self.v_proj.weight.data.mul_(0.5)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, dim_action, bias=False)
        self.fc.weight.data.mul_(0.01)
        self.act = nn.LeakyReLU(0.05)

    def reset(self):
        pass

    def forward(self, x_depth, x_lidar, v, hx=None):
        d_feat = self.depth_conv(x_depth)
        d_feat = self.depth_pool(d_feat).flatten(1)
        d_feat = self.depth_fc(d_feat)

        l_feat = self.lidar_conv(x_lidar)
        l_feat = self.lidar_pool(l_feat).flatten(1)
        l_feat = self.lidar_fc(l_feat)

        img_feat = torch.cat([d_feat, l_feat], dim=1)
        fused = self.act(img_feat + self.v_proj(v))
        hx = self.gru(fused, hx)
        return self.fc(self.act(hx)), img_feat, hx


# ================================================================
# CMA-ES Controllers
# ================================================================

class DecayController(nn.Module):
    """
    CMA-ES Optimized Gradient Decay Controller.

    Receives detached CNN image features from main policy, outputting per-sample gradient decay factors.
    Parameters evolved via CMA-ES without gradient backprop.
    """
    def __init__(self, feat_dim=256, decay_min=0.2, decay_range=0.8):
        super().__init__()
        self.decay_min = decay_min
        self.decay_range = decay_range
        self.linear = nn.Linear(feat_dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, img_feat):
        raw = self.linear(img_feat)
        decay = self.decay_min + self.decay_range * torch.sigmoid(raw)
        return decay.squeeze(-1)

    def get_params_vector(self):
        return torch.cat([p.data.flatten() for p in self.parameters()])

    def set_params_vector(self, vector):
        offset = 0
        for p in self.parameters():
            numel = p.numel()
            p.data.copy_(vector[offset:offset + numel].reshape(p.shape))
            offset += numel

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class LossGuide(nn.Module):
    """
    CMA-ES Evolved Loss Coefficient Guide.

    Parameters evolved via CMA-ES without gradient backprop.
    """
    COEFF_NAMES = ['v', 'speed', 'v_pred', 'collide', 'obj_avoidance',
                   'd_acc', 'd_jerk', 'd_snap', 'ground_affinity', 'bias',
                   'lateral', 'drone_collide']

    DEFAULT_BOUNDS = {
        'v':              (0.1, 5.0),
        'speed':          (0.0, 2.0),
        'v_pred':         (0.1, 5.0),
        'collide':        (0.5, 10.0),
        'obj_avoidance':  (0.3, 8.0),
        'd_acc':          (0.001, 0.1),
        'd_jerk':         (0.0001, 0.05),
        'd_snap':         (0.0, 0.01),
        'ground_affinity':(0.0, 1.0),
        'bias':           (0.0, 1.0),
        'lateral':        (0.0, 1.0),
        'drone_collide':  (1.0, 10.0),
    }

    def __init__(self, bounds=None):
        super().__init__()
        b = bounds if bounds is not None else self.DEFAULT_BOUNDS

        mins = torch.tensor([b[n][0] for n in self.COEFF_NAMES])
        maxs = torch.tensor([b[n][1] for n in self.COEFF_NAMES])

        self.register_buffer('mins', mins)
        self.register_buffer('ranges', maxs - mins)

        self.raw = nn.Parameter(torch.zeros(len(self.COEFF_NAMES)))

        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self):
        bounded = self.mins + self.ranges * torch.sigmoid(self.raw)
        return {name: bounded[i] for i, name in enumerate(self.COEFF_NAMES)}

    def get_params_vector(self):
        return self.raw.data.clone()

    def set_params_vector(self, vector):
        self.raw.data.copy_(vector)

    @property
    def num_params(self):
        return self.raw.numel()


# ================================================================
# MetaController — Meta Network Implementation
# ================================================================

class MetaController(nn.Module):
    """
    Meta Controller (A-Network).

    Observes policy network training state and dynamically modulates learning signals.
    Parameters evolved via CMA-ES without gradient backprop.
    """

    OUTPUT_KEYS = ['v', 'collide', 'obj_avoidance', 'd_acc', 'lateral', 'grad_decay']
    OUTPUT_BOUNDS = {
        'v':              (0.1, 5.0),
        'collide':        (0.5, 15.0),
        'obj_avoidance':  (0.3, 8.0),
        'd_acc':          (0.001, 0.1),
        'lateral':        (0.0, 2.0),
        'grad_decay':     (0.2, 0.8),
    }

    INPUT_KEYS = [
        'progress',
        'loss_v',
        'loss_collide',
        'loss_obj',
        'success_rate',
        'collision_rate',
        'avg_speed',
        'goal_progress',
    ]
    N_INPUT = len(INPUT_KEYS)
    N_OUTPUT = len(OUTPUT_KEYS)

    def __init__(self, hidden: int = 4, ema_alpha: float = 0.1):
        super().__init__()
        bounds = self.OUTPUT_BOUNDS

        mins = torch.tensor([bounds[k][0] for k in self.OUTPUT_KEYS])
        maxs = torch.tensor([bounds[k][1] for k in self.OUTPUT_KEYS])
        self.register_buffer('mins', mins)
        self.register_buffer('ranges', maxs - mins)

        self.fc1 = nn.Linear(self.N_INPUT, hidden)
        self.fc2 = nn.Linear(hidden, self.N_OUTPUT)
        nn.init.zeros_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

        for p in self.parameters():
            p.requires_grad_(False)

        self.ema_alpha = ema_alpha
        self._ema: dict[str, float] = {}

    def reset_ema(self):
        self._ema.clear()

    def update_ema(self, metrics: dict):
        alpha = self.ema_alpha
        for key in ('loss_v', 'loss_collide', 'loss_obj_avoidance',
                     'success_rate', 'collision_free_rate', 'avg_speed', 'goal_progress'):
            val = metrics.get(key)
            if val is None:
                continue
            v = val.item() if isinstance(val, torch.Tensor) else float(val)
            if key in self._ema:
                self._ema[key] = (1 - alpha) * self._ema[key] + alpha * v
            else:
                self._ema[key] = v

    def _build_input(self, progress: float) -> torch.Tensor:
        device = self.mins.device
        raw = torch.tensor([
            progress,
            self._ema.get('loss_v', 1.0),
            self._ema.get('loss_collide', 1.0),
            self._ema.get('loss_obj_avoidance', 0.5),
            self._ema.get('success_rate', 0.0),
            1.0 - self._ema.get('collision_free_rate', 0.5),
            min(self._ema.get('avg_speed', 0.5) / 3.0, 1.0),
            self._ema.get('goal_progress', 0.0),
        ], dtype=torch.float32, device=device)
        raw[1:4] = torch.log1p(raw[1:4])
        return raw

    def forward(self, progress: float) -> dict:
        x = self._build_input(progress)
        h = torch.tanh(self.fc1(x))
        raw = self.fc2(h)
        bounded = self.mins + self.ranges * torch.sigmoid(raw)
        return {k: bounded[i] for i, k in enumerate(self.OUTPUT_KEYS)}

    def get_params_vector(self):
        return torch.cat([p.data.flatten() for p in self.parameters()])

    def set_params_vector(self, vector):
        offset = 0
        for p in self.parameters():
            n = p.numel()
            p.data.copy_(vector[offset:offset + n].reshape(p.shape))
            offset += n

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


# ================================================================
# LossNetwork — Evolved Loss Function
# ================================================================

class LossNetwork(nn.Module):
    """
    Loss Network (A-Network): Evolved scalar loss function.

    Takes 12 loss terms and training progress, mapping them to a scalar loss tensor.
    Parameters evolved via CMA-ES without gradient backprop.
    """

    LOSS_KEYS = [
        'v', 'lateral', 'speed', 'v_pred', 'collide',
        'obj_avoidance', 'd_acc', 'd_jerk', 'd_snap',
        'ground_affinity', 'bias', 'drone_collide',
    ]
    N_LOSS = len(LOSS_KEYS)

    def __init__(self, hidden: int = 16, default_coefs: dict = None):
        super().__init__()
        dim_in = self.N_LOSS + 1
        self.fc1 = nn.Linear(dim_in, hidden)
        self.fc2 = nn.Linear(hidden, 1, bias=False)

        nn.init.zeros_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)

        if default_coefs is None:
            default_coefs = {}
        for i, key in enumerate(self.LOSS_KEYS):
            if i < hidden:
                self.fc1.weight.data[i, i] = 1.0
                self.fc2.weight.data[0, i] = default_coefs.get(key, 0.0)

        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, loss_dict: dict, progress: float) -> torch.Tensor:
        parts = []
        for key in self.LOSS_KEYS:
            val = loss_dict.get(f'loss_{key}')
            if val is not None and isinstance(val, torch.Tensor):
                parts.append(val)
            else:
                parts.append(self.fc1.weight.new_zeros(()))
        parts.append(self.fc1.weight.new_tensor(progress))
        x = torch.stack(parts)

        h = F.leaky_relu(self.fc1(x), negative_slope=0.1)
        raw = self.fc2(h).squeeze(-1)
        return F.softplus(raw)

    def get_params_vector(self) -> torch.Tensor:
        return torch.cat([p.data.flatten() for p in self.parameters()])

    def set_params_vector(self, vector: torch.Tensor):
        offset = 0
        for p in self.parameters():
            n = p.numel()
            p.data.copy_(vector[offset:offset + n].reshape(p.shape))
            offset += n

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


if __name__ == '__main__':
    print("Testing models...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def count_params(m):
        return sum(p.numel() for p in m.parameters())

    m = Model().to(device)
    o, _, _ = m(torch.randn(2, 1, 12, 16, device=device), torch.randn(2, 9, device=device))
    print(f"Model (12x16): output={o.shape}, params={count_params(m):,}")

    m = Model_bigger().to(device)
    o, _, _ = m(torch.randn(2, 1, 48, 64, device=device), torch.randn(2, 9, device=device))
    print(f"Model_bigger (48x64): output={o.shape}, params={count_params(m):,}")

    m = Model_adaptive(dim_obs=10, dim_action=6).to(device)
    for h, w in [(48, 64), (240, 320), (480, 640)]:
        o, _, _ = m(torch.randn(2, 1, h, w, device=device), torch.randn(2, 10, device=device))
        print(f"Model_adaptive ({h}x{w}): output={o.shape}, params={count_params(m):,}")

    m = Model_640x480(dim_obs=10, dim_action=6).to(device)
    o, _, _ = m(torch.randn(2, 1, 480, 640, device=device), torch.randn(2, 10, device=device))
    print(f"Model_640x480: output={o.shape}, params={count_params(m):,}")

    m = Model_attention(dim_obs=10, dim_action=6).to(device)
    o, _, _ = m(torch.randn(2, 1, 48, 64, device=device), torch.randn(2, 10, device=device))
    print(f"Model_attention (48x64): output={o.shape}, params={count_params(m):,}")

    m = Model_multiscale(dim_obs=10, dim_action=6).to(device)
    o, _, _ = m(torch.randn(2, 1, 48, 64, device=device), torch.randn(2, 10, device=device))
    print(f"Model_multiscale (48x64): output={o.shape}, params={count_params(m):,}")

    m = Model_residual(dim_obs=10, dim_action=6).to(device)
    o, _, hx = m(torch.randn(2, 1, 48, 64, device=device), torch.randn(2, 10, device=device))
    o2, _, _ = m(torch.randn(2, 1, 48, 64, device=device), torch.randn(2, 10, device=device), hx)
    print(f"Model_residual (48x64): output={o.shape}, params={count_params(m):,}")

    m = Model_lightweight(dim_obs=10, dim_action=6).to(device)
    o, _, _ = m(torch.randn(2, 1, 48, 64, device=device), torch.randn(2, 10, device=device))
    print(f"Model_lightweight (48x64): output={o.shape}, params={count_params(m):,}")
