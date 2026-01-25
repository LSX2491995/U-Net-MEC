from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Tuple

# Allow running without installing the package:
# adds repo_root/src to sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lcls_unet.config import DataConfig, PatchConfig, TrainConfig
from lcls_unet.train import run_training, set_seed


Roi = Tuple[int, Optional[int], int, Optional[int]]


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def parse_int_tuple(s: str) -> Tuple[int, ...]:
    s = s.strip()
    if not s:
        return tuple()
    return tuple(int(x) for x in s.split(","))


def parse_roi(s: str) -> Roi:
    # format: "y0,y1,x0,x1" ; use -1 for end/None
    vals = [int(x) for x in s.split(",")]
    if len(vals) != 4:
        raise ValueError("ROI must be 4 ints: y0,y1,x0,x1 (use -1 for end)")
    y0, y1, x0, x1 = vals
    return (y0, None if y1 < 0 else y1, x0, None if x1 < 0 else x1)


def main():
    setup_logging()

    p = argparse.ArgumentParser(description="Train U-Net on LCLS psana data (cold template regression + filament patch aug).")

    # Data config
    p.add_argument("--exp", default="mecl1026322")
    p.add_argument("--det", default="Zyla_xray_east")
    p.add_argument("--roi", default="499,1651,0,2560", help="y0,y1,x0,x1 (use -1 for end)")
    p.add_argument("--cold-train", default="1083,1086", help="comma-separated cold train runs")
    p.add_argument("--cold-val", default="1095", help="comma-separated cold val runs")
    p.add_argument("--norm", default="p90", choices=["median", "p90", "mode"])
    p.add_argument("--upsample", type=int, default=20)
    p.add_argument("--shift-order", type=int, default=1)

    # Patch config (most people keep defaults; expose key knobs)
    p.add_argument("--donor-runs", default="1084,1087", help="comma-separated donor runs")
    p.add_argument("--hp-sigma", type=float, default=0.0, help="25.0 enables high-pass; 0 disables")
    p.add_argument("--dark-only", action="store_true", help="keep only negative residuals")
    p.add_argument("--n-patches", type=int, default=256)
    p.add_argument("--no-zero-patch", action="store_true", help="do NOT add a guaranteed zero patch")

    # Train config
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--paste-prob", type=float, default=0.9)
    p.add_argument("--strength", type=float, default=0.75)
    p.add_argument("--alpha", type=float, default=10.0)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/unet_weights.pth")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--num-workers", type=int, default=0)

    args = p.parse_args()

    dcfg = DataConfig(
        exp=args.exp,
        det_name=args.det,
        roi=parse_roi(args.roi),
        cold_runs_train=parse_int_tuple(args.cold_train),
        cold_runs_val=parse_int_tuple(args.cold_val),
        upsample=args.upsample,
        shift_order=args.shift_order,
        norm=args.norm,
    )

    pcfg = PatchConfig(
        donor_runs=parse_int_tuple(args.donor_runs),
        hp_sigma=args.hp_sigma,
        dark_only=args.dark_only,
        n_patches=args.n_patches,
        add_zero_patch=(not args.no_zero_patch),
    )

    tcfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        paste_prob_train=args.paste_prob,
        paste_prob_val=0.0,  # keep stable by default
        strength=args.strength,
        alpha=args.alpha,
        base_channels=args.base,
        seed=args.seed,
        out_weights=Path(args.out),
        amp=(not args.no_amp),
        num_workers=args.num_workers,
    )

    set_seed(tcfg.seed)
    history = run_training(dcfg, pcfg, tcfg)
    logging.info("done. last row: %s", history[-1] if history else None)


if __name__ == "__main__":
    main()
