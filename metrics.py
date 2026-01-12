from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any

import numpy as np
from skimage.metrics import structural_similarity as ssim
import frc
import matplotlib.pyplot as plt


# Type alias for a 2D ROI selector like np.s_[152:, 500:1500]
RoiSlice = Tuple[slice, slice]


@dataclass(frozen=True)


def _as_float32_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape={x.shape}")
    return x.astype(np.float32, copy=False)


def compute_ssim(
    a: np.ndarray,
    b: np.ndarray,
    roi: Optional[RoiSlice] = (slice(152, None), slice(500, 1500)),
    data_range: Optional[float] = None,
) -> float:
    """
    Compute SSIM of two images on ROI. 
    """
    A = _as_float32_2d(a[roi])
    B = _as_float32_2d(b[roi])

    if A.shape != B.shape:
        raise ValueError(f"SSIM arrays must match shape: {A.shape} vs {B.shape}")

    if data_range is None:
        v = np.concatenate([A.ravel(), B.ravel()])
        dr = np.percentile(v, 99) - np.percentile(v, 1)
        data_range = float(max(dr, 1e-6))

    return float(ssim(A, B, data_range=data_range))


def compute_frc_curve(
    a: np.ndarray,
    b: np.ndarray,
    roi: Optional[RoiSlice] = (slice(152, None), slice(500, 1500)),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute FRC curve and corresponding frequency axis (cycles/pixel).
    Requires the `frc` package available in your environment.
    """

    A = _as_float32_2d(a[roi])
    B = _as_float32_2d(b[roi])

    if A.shape != B.shape:
        raise ValueError(f"FRC arrays must match shape: {A.shape} vs {B.shape}")

    frc_curve = frc.two_frc(A, B)  # expects (H,W)
    frc_curve = np.asarray(frc_curve, dtype=np.float32)

    # Your convention: f = np.arange(len(curve)) / A.shape[0]
    # (cycles/pixel, approximately 0..0.5)
    f = (np.arange(len(frc_curve), dtype=np.float32) / float(A.shape[0])).astype(np.float32)
    return f, frc_curve


def plot_frc(
    f: np.ndarray,
    frc_curve: np.ndarray,
    ax=None,
    ylim: Tuple[float, float] = (-0.1, 1.0),
):
    """
    Minimal plot helper (keeps plotting out of core logic).
    """

    if ax is None:
        _, ax = plt.subplots()

    ax.plot(f, frc_curve)
    ax.set_xlabel("frequency/pixel")
    ax.set_ylabel("FRC")
    ax.set_ylim(*ylim)
    return ax
