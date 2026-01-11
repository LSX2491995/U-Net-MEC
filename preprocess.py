from __future__ import annotations

from typing import Optional
import numpy as np

from skimage.registration import phase_cross_correlation
from scipy.ndimage import shift as ndi_shift

from .config import EPS, Roi, NormMethod


def crop_roi(img: np.ndarray, roi: Roi) -> np.ndarray:
    """Crop ROI from a 2D image. roi = (y0,y1,x0,x1) where y1/x1 can be None."""
    y0, y1, x0, x1 = roi
    return img[y0:y1, x0:x1]


def _safe_positive_mean(img: np.ndarray, fallback: float = 1.0) -> float:
    pos = img[np.isfinite(img) & (img > 0)]
    return float(pos.mean()) if pos.size else fallback


def median_normalize(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32, copy=False)
    m = np.median(img[np.isfinite(img)])
    if (not np.isfinite(m)) or (m <= 0):
        m = _safe_positive_mean(img, fallback=1.0)
    return img / (m + EPS)


def percentile_normalize(img: np.ndarray, p: float = 90.0) -> np.ndarray:
    img = img.astype(np.float32, copy=False)
    finite = img[np.isfinite(img)]
    val = float(np.percentile(finite, p)) if finite.size else 1.0
    if (not np.isfinite(val)) or (val <= 0):
        val = _safe_positive_mean(img, fallback=1.0)
    return img / (val + EPS)


def mode_normalize(img: np.ndarray, clean_output: bool = True) -> np.ndarray:
    """
    Normalizes by the histogram mode (most frequent intensity). This normalization works for training, but it doesn't provide the accurate X-ray transmission.
    """
    img = img.astype(np.float32, copy=False)
    valid = img[np.isfinite(img)].ravel()
    if valid.size == 0:
        return img

    counts, edges = np.histogram(valid, bins="auto")
    k = int(np.argmax(counts))

    # Left-edge mode (matches your current script)
    mode_val = float(edges[k])
    if mode_val <= 0 or (not np.isfinite(mode_val)):
        mode_val = _safe_positive_mean(img, fallback=1.0)

    out = img / (mode_val + EPS)
    if clean_output:
        out = np.where(np.isfinite(out) & (out > 0), out, 1.0)
    return out


def normalize(img: np.ndarray, method: NormMethod) -> np.ndarray:
    if method == "median":
        return median_normalize(img)
    if method == "p90":
        return percentile_normalize(img, p=90.0)
    if method == "mode":
        return mode_normalize(img, clean_output=True)
    raise ValueError(f"Unknown normalization method: {method}")


def to_xlog(img: np.ndarray, norm: NormMethod) -> np.ndarray:
    """Normalize (chosen method), then convert the image to log scale for training."""
    img_n = normalize(img, method=norm)
    return np.log(np.clip(img_n, EPS, None)).astype(np.float32)


def estimate_shift(ref: np.ndarray, mov: np.ndarray, upsample: int) -> np.ndarray:
    """ Use this function to find the spatial shift between two images. This function is needed for clean filament crop."""
    shift_rc, _, _ = phase_cross_correlation(ref, mov, upsample_factor=upsample)
    return shift_rc.astype(np.float32)


def apply_shift(img: np.ndarray, shift_rc: np.ndarray, order: int) -> np.ndarray:
    """ Shift an image spatially relative to a another image. This function is needed for clean filament crop."""
    return ndi_shift(img, shift=shift_rc, order=int(order), mode="reflect", prefilter=False)
