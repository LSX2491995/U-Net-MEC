from __future__ import annotations

import logging
import numpy as np

from skimage.registration import phase_cross_correlation
from scipy.ndimage import gaussian_filter

from .config import DataConfig, PatchConfig
from .preprocess import crop_roi, to_xlog, apply_shift


def extract_fixed_subsub_patch_from_laser_roi(
    laser_roi: np.ndarray,
    template_log: np.ndarray,
    dcfg: DataConfig,
    pcfg: PatchConfig,
) -> np.ndarray:
    """
    Use this function to extract clean filaments
    laser_roi: (H,W) intensity (already ROI-cropped) of a cropped image
    template_log: (H,W) cold shot template in log-domain (aligned coordinates)

    Returns:
        patch float16 in [-1,1] from residual.
    """
    xL = to_xlog(laser_roi, norm=dcfg.norm)  # (H,W) log domain

    # shift estimate using top region to avoid filament bias
    sh_rc, _, _ = phase_cross_correlation(
        template_log[:pcfg.shift_y1, :],
        xL[:pcfg.shift_y1, :],
        upsample_factor=dcfg.upsample,
    )

    # shift template into laser coords
    art_log = apply_shift(template_log, -sh_rc, order=dcfg.shift_order)

    resid = xL - art_log

    resid_hp = resid

    patch = crop_roi(resid_hp, pcfg.subsub_roi).astype(np.float32, copy=False)

    # robust normalization -> keep strengths meaningful
    s = np.percentile(np.abs(patch), 99.5)
    if s > 0:
        patch = patch / (s + 1e-6)

    return np.clip(patch, -1.0, 1.0).astype(np.float16)


def build_fixed_subsub_patch_bank(
    dcfg: DataConfig,
    pcfg: PatchConfig,
    template_log: np.ndarray,
    MPIDataSource,
    Detector,
) -> np.ndarray:
    patches = []
    for r in pcfg.donor_runs:
        logging.info("donor run %d", r)
        ds = MPIDataSource(f"exp={dcfg.exp}:run={int(r)}:smd")
        det = Detector(dcfg.det_name)

        for evt in ds.events():
            img = det.image(evt)
            if img is None:
                continue

            laser_roi = crop_roi(np.asarray(img), dcfg.roi).astype(np.float32, copy=False)

            try:
                p = extract_fixed_subsub_patch_from_laser_roi(laser_roi, template_log, dcfg, pcfg)
            except Exception:
                continue

            patches.append(p)
            if len(patches) >= pcfg.n_patches:
                break

        if len(patches) >= pcfg.n_patches:
            break

    if len(patches) == 0:
        raise RuntimeError("No donor patches extracted. Check donor runs / ROI / subsub_roi.")

    patches = np.stack(patches, axis=0)  # (N,ph,pw)
    logging.info("patch bank: %s %s", patches.shape, patches.dtype)

    if pcfg.add_zero_patch:
        ph, pw = patches.shape[1], patches.shape[2]
        patches = np.concatenate([patches, np.zeros((1, ph, pw), np.float16)], axis=0)
        logging.info("patch bank (+zero): %s", patches.shape)

    return patches
