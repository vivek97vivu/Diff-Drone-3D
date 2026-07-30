"""
Differentiable 3D LiDAR Sensor Simulation

Based on PyTorch3D rendered depth buffer, resamples perspective depth maps in the angle domain
to convert them into spherical distance measurements, simulating spatial data acquisition of multi-beam LiDARs.

Key Design:
  - Zero Extra Rendering Overhead: Reuses existing depth map, requiring only a single grid_sample call.
  - Full GPU Execution: Precomputes sampling grid; all operations run on GPU.
  - Differentiable: Bilinear interpolation maintains gradient flow.

Technical Details:
  - Input: Perspective depth map (B, H, W), zbuf values = distance along optical axis.
  - Output: Range image (B, num_beams, points_per_beam), values = true distance along beam.
  - Conversion: range = depth / cos(theta), theta = angle of beam relative to optical axis.
"""

import torch
import torch.nn.functional as F


class LiDARSensor:
    """Multi-beam LiDAR sensor simulator based on depth rendering.

    Simulates a multi-beam laser scanner similar to Velodyne VLP-16:
    - Vertically distributes num_beams scanning lines
    - Horizontally samples points_per_beam distance values uniformly along each line
    - FOV is constrained by the front-facing depth camera field of view

    Usage::

        lidar = LiDARSensor(num_beams=16, points_per_beam=64)
        lidar.setup(focal_length=38.5, image_height=48, image_width=64)

        # Inside training loop:
        range_img = lidar.depth_to_range_image(depth)   # (B, 16, 64)
        model_input = lidar.preprocess(range_img)        # (B, 1, 16, 64)
    """

    def __init__(self,
                 num_beams: int = 16,
                 points_per_beam: int = 64,
                 max_range: float = 24.0,
                 min_range: float = 0.3,
                 device: str = 'cuda'):
        self.num_beams = num_beams
        self.points_per_beam = points_per_beam
        self.max_range = max_range
        self.min_range = min_range
        self.device = device

        # Lazy initialization: requires camera intrinsics
        self._grid: torch.Tensor | None = None
        self._cos_correction: torch.Tensor | None = None
        self._focal_length: float = 0.0

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def setup(self, focal_length: float,
              image_height: int, image_width: int) -> 'LiDARSensor':
        """Precomputes LiDAR sampling grid based on camera intrinsics.

        LiDAR beams are uniformly distributed in angular space; depth maps in pixel space.
        This method precomputes sub-pixel coordinates for each beam, reused across subsequent frames.

        Args:
            focal_length: Pixel focal length (fx approx fy)
            image_height: Depth map height (H)
            image_width:  Depth map width (W)

        Returns:
            self (supports chain calls)
        """
        self._focal_length = focal_length
        fx = fy = focal_length
        cx = image_width / 2.0
        cy = image_height / 2.0

        # Calculate max symmetric beam angle ensuring grid in [-1, 1] for grid_sample(align_corners=True).
        # pixel = fx * tan(az) + cx, grid_x = 2*pixel/(W-1) - 1
        # Requires pixel in [0, W-1]:
        #   tan(az) in [-cx/fx, (W-1-cx)/fx]
        # Symmetrize by taking the smaller absolute value of both sides
        az_half = min(
            torch.atan(torch.tensor(cx / fx)).item(),
            torch.atan(torch.tensor((image_width - 1 - cx) / fx)).item(),
        )
        el_half = min(
            torch.atan(torch.tensor(cy / fy)).item(),
            torch.atan(torch.tensor((image_height - 1 - cy) / fy)).item(),
        )

        # LiDAR beam angles: uniformly sampled within safe FOV
        az = torch.linspace(-az_half, az_half,
                            self.points_per_beam)
        el = torch.linspace(el_half, -el_half,
                            self.num_beams)          # top -> bottom

        el_grid, az_grid = torch.meshgrid(el, az, indexing='ij')  # (V, H_l)

        # Angles -> Pixel coordinates
        u = fx * az_grid.tan() + cx
        v = fy * el_grid.tan() + cy

        # Normalize to [-1, 1] (required by grid_sample, align_corners=True)
        u_norm = 2.0 * u / (image_width - 1) - 1.0
        v_norm = 2.0 * v / (image_height - 1) - 1.0

        # Sampling grid (1, V, H_l, 2)
        self._grid = (torch.stack([u_norm, v_norm], dim=-1)
                      .unsqueeze(0).to(self.device))

        # Depth -> Range correction factor: range = depth / cos(theta)
        # cos(theta) = 1 / sqrt(1 + tan^2(az) + tan^2(el))
        cos_theta = 1.0 / torch.sqrt(
            1.0 + az_grid.tan() ** 2 + el_grid.tan() ** 2)
        self._cos_correction = cos_theta.unsqueeze(0).to(self.device)

        self._image_height = image_height
        self._image_width = image_width
        return self

    # ------------------------------------------------------------------
    # Core Conversion
    # ------------------------------------------------------------------

    def depth_to_range_image(self, depth: torch.Tensor) -> torch.Tensor:
        """Converts perspective depth map into LiDAR range image.

        Args:
            depth: (B, H, W) Rendered depth map, zbuf values, background = -1

        Returns:
            range_img: (B, num_beams, points_per_beam)
                       Valid values in [min_range, max_range], background/out-of-range = -1
        """
        assert self._grid is not None, "setup() must be called first"

        B = depth.shape[0]

        # grid_sample requires (B, C, H, W) input
        depth_4d = depth.unsqueeze(1)                         # (B, 1, H, W)
        grid = self._grid.expand(B, -1, -1, -1)              # (B, V, H_l, 2)

        # Bilinear interpolation sampling
        sampled = F.grid_sample(
            depth_4d, grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True,
        ).squeeze(1)                                          # (B, V, H_l)

        # Mask invalid areas
        invalid = sampled <= 0

        # Depth -> Range correction
        range_img = sampled / self._cos_correction            # (B, V, H_l)

        # Range clamping + out-of-bounds masking
        out_of_range = (range_img < self.min_range) | (range_img > self.max_range)
        range_img = range_img.clamp(self.min_range, self.max_range)
        range_img = range_img.masked_fill(invalid | out_of_range, -1.0)

        return range_img

    def depth_to_point_cloud(self, depth: torch.Tensor) -> torch.Tensor:
        """Converts depth map into 3D point cloud of LiDAR beam intersections (camera frame).

        Used for visualization and debugging, not for training input.

        Args:
            depth: (B, H, W) Depth map

        Returns:
            points: (B, num_beams * points_per_beam, 3)
                    Invalid point coordinates = (0, 0, 0)
        """
        range_img = self.depth_to_range_image(depth)          # (B, V, H_l)
        B = range_img.shape[0]

        # Beam direction vectors (Spherical -> Cartesian)
        hfov_half = torch.atan(torch.tensor(
            self._image_width / 2.0 / self._focal_length))
        vfov_half = torch.atan(torch.tensor(
            self._image_height / 2.0 / self._focal_length))
        az = torch.linspace(-hfov_half.item(), hfov_half.item(),
                            self.points_per_beam, device=self.device)
        el = torch.linspace(vfov_half.item(), -vfov_half.item(),
                            self.num_beams, device=self.device)
        el_grid, az_grid = torch.meshgrid(el, az, indexing='ij')

        # PyTorch3D Camera Frame: +X Right, +Y Down, +Z Forward
        dx = az_grid.sin() * el_grid.cos()
        dy = -el_grid.sin()
        dz = az_grid.cos() * el_grid.cos()
        dirs = torch.stack([dx, dy, dz], dim=-1)              # (V, H_l, 3)
        dirs = dirs.reshape(1, -1, 3)                          # (1, N, 3)

        valid = range_img > 0                                  # (B, V, H_l)
        range_flat = range_img.reshape(B, -1, 1)              # (B, N, 1)
        points = range_flat * dirs                             # (B, N, 3)
        points = points.masked_fill(
            ~valid.reshape(B, -1, 1).expand_as(points), 0.0)

        return points

    # ------------------------------------------------------------------
    # Preprocessing (aligned with preprocess_depth_for_model)
    # ------------------------------------------------------------------

    def preprocess(self, range_img: torch.Tensor,
                   noise_std: float = 0.0) -> torch.Tensor:
        """Normalizes range image into model input format.

        Transformation matches depth map preprocessing: inverse distance + zero background.

        Args:
            range_img: (B, num_beams, points_per_beam), background = -1
            noise_std: Measurement noise standard deviation

        Returns:
            (B, 1, num_beams, points_per_beam) Normalized range image input
        """
        bg_mask = range_img < 0
        x = range_img.clamp(self.min_range, self.max_range)
        x = 3.0 / x - 0.6              # inverse distance, same as depth preprocessing
        x = x.masked_fill(bg_mask, 0.0)
        if noise_std > 0:
            x = x + torch.randn_like(x) * noise_std
        return x.unsqueeze(1)           # (B, 1, V, H_l)
