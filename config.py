from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Literal

# Avoid zero division
EPS: float = 1e-6

# ROI is (y0, y1, x0, x1) and y1/x1 can be None to mean "to the end"
Roi = Tuple[int, Optional[int], int, Optional[int]]

# Normalization options (median, 90th percentile, mode)
NormMethod = Literal["median", "p90", "mode"]


@dataclass(frozen=True)
class DataConfig:
    # LCLS experiment number and detector
    exp: str = "mecl1026322"
    det_name: str = "Zyla_xray_east"

    # Sample ROI
    roi: Roi = (499, 1651, 0, 2560)

    # Cold runs used to build X/Y and template
    # cold_runs_train: training set
    # cold_runs_val: validation set
    cold_runs_train: Tuple[int, ...] = (1083, 1086)
    cold_runs_val: Tuple[int, ...] = (1095,)

    # Registration params
    upsample: int = 20
    shift_order: int = 1  # 0=nearest, 1=linear

    # Normalization used before log()
    norm: NormMethod = "p90"


@dataclass(frozen=True)
class PatchConfig:
    # Donor runs that contain filaments
    donor_runs: Tuple[int, ...] = (1084, 1087)

    # Where pasting is allowed (ROI coords)
    filament_region: Roi = (600, None, 500, 2000)

    # filament region to crop from
    subsub_roi: Roi = (700, None, 700, 1300)

    # Use only top region (no filament) for registration. This number is needed for clean filament crop
    shift_y1: int = 600

    # Patch bank
    n_patches: int = 256


@dataclass(frozen=True)
class TrainConfig:
    # Training
    epochs: int = 20
    batch_size: int = 1
    lr: float = 1e-4

    # Augmentation (train)
    paste_prob_train: float = 0.9 # probability of pasting the cropped filaments
    paste_prob_val: float = 0.0     
    strength: float = 0.75

    # Weighted loss
    alpha: float = 10.0

    # U-Net size
    base_channels: int = 32

    # Performance toggles
    cudnn_benchmark: bool = True
    amp: bool = True
    num_workers: int = 0

    # Reproducibility
    seed: int = 0

    # Output
    out_weights: Path = Path("outputs/unet_weights.pth")
    save_best: bool = True
