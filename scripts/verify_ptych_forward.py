#!/usr/bin/env python
"""Forward-model gate: verify ptychography_quantem(V_gt) ≈ CBED_stored.

Loads the ground-truth electrostatic potential from an abTEM HDF5 file,
runs the forward model for all scan positions, and compares the prediction
against the stored CBED measurements.  Generates diagnostic plots and
reports pass/fail.

Usage::

    # With training norm_stats (recommended):
    python scripts/verify_ptych_forward.py \\
        --h5 <sample.h5> \\
        --norm-stats <norm_stats.json>

    # Without pre-computed stats (computes from GT file; GT validation only):
    python scripts/verify_ptych_forward.py \\
        --h5 <sample.h5>

    # CPU only, single stage:
    python scripts/verify_ptych_forward.py --h5 ... --device cpu

    # Save plots to a directory:
    python scripts/verify_ptych_forward.py --h5 ... --out-dir results/forward_check
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Path setup: run from repo root or from DAPS/
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_DAPS_ROOT = _SCRIPT_DIR.parent
if str(_DAPS_ROOT) not in sys.path:
    sys.path.insert(0, str(_DAPS_ROOT))

from data import PtychVStackDataset, normalize_v, denormalize_v  # noqa: E402
from forward_operator import get_operator  # noqa: E402


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def log_amplitude_rmse(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    """Root-mean-squared error in log-amplitude space."""
    lp = torch.log(pred.clamp(min=0) + eps)
    lt = torch.log(target.clamp(min=0) + eps)
    return float(((lp - lt) ** 2).mean().sqrt())


def relative_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    """||pred - target|| / ||target|| (Frobenius norms)."""
    return float((pred - target).norm() / target.norm())


def per_scan_rel_error(pred: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """Per-scan-position relative error, shape (N_scan,)."""
    diff = (pred - target).flatten(1).norm(dim=1)
    norm = target.flatten(1).norm(dim=1).clamp(min=1e-12)
    return (diff / norm).cpu().numpy()


# ---------------------------------------------------------------------------
# Plotting (optional — fails gracefully if matplotlib missing)
# ---------------------------------------------------------------------------

def _save_plots(
    pred: torch.Tensor,
    target: torch.Tensor,
    N_scan_fast: int,
    N_scan_slow: int,
    per_scan_err: np.ndarray,
    out_dir: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [plots] matplotlib not available — skipping plots")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    N_scan = N_scan_fast * N_scan_slow

    # Choose representative scan indices: corner (0,0), near-boundary, center
    center_x, center_y = N_scan_fast // 2, N_scan_slow // 2
    show_positions = {
        "corner_00":  (0, 0),
        "edge_x0":    (N_scan_fast - 1, 0),
        "edge_0y":    (0, N_scan_slow - 1),
        "center":     (center_x, center_y),
        "near_right": (N_scan_fast - 1, center_y),
        "near_bottom": (center_x, N_scan_slow - 1),
    }

    # Panel: pred vs target for 6 positions
    fig, axes = plt.subplots(6, 3, figsize=(12, 18))
    for row, (label, (ix, jy)) in enumerate(show_positions.items()):
        k = ix * N_scan_slow + jy
        p = pred[k].cpu().float().numpy()
        t = target[k].cpu().float().numpy()
        eps = 1e-6
        lp = np.log10(p + eps)
        lt = np.log10(t + eps)

        vmin = min(lt.min(), lp.min())
        vmax = max(lt.max(), lp.max())

        axes[row, 0].imshow(lt, vmin=vmin, vmax=vmax, cmap="inferno")
        axes[row, 0].set_title(f"GT  ({label}  i_x={ix},j_y={jy})")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(lp, vmin=vmin, vmax=vmax, cmap="inferno")
        axes[row, 1].set_title("Pred")
        axes[row, 1].axis("off")

        res = lp - lt
        lim = max(abs(res.min()), abs(res.max()), 0.1)
        axes[row, 2].imshow(res, vmin=-lim, vmax=lim, cmap="bwr")
        axes[row, 2].set_title(f"Residual (log10)  RE={per_scan_err[k]:.3f}")
        axes[row, 2].axis("off")

    fig.suptitle("ptychography_quantem: GT vs Predicted CBED (log10 scale)")
    fig.tight_layout()
    path = out_dir / "cbed_comparison.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  [plots] saved {path}")

    # Per-scan error heatmap
    err_grid = per_scan_err.reshape(N_scan_fast, N_scan_slow)
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    im = ax2.imshow(err_grid.T, origin="lower", cmap="hot_r")
    plt.colorbar(im, ax=ax2, label="Relative error")
    ax2.set_xlabel("i_x (fast, x)")
    ax2.set_ylabel("j_y (slow, y)")
    ax2.set_title("Per-scan relative error")
    fig2.tight_layout()
    path2 = out_dir / "per_scan_error.png"
    fig2.savefig(path2, dpi=120)
    plt.close(fig2)
    print(f"  [plots] saved {path2}")

    # Error histogram
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    ax3.hist(per_scan_err, bins=30, edgecolor="black")
    ax3.axvline(0.05, color="r", linestyle="--", label="5% threshold")
    ax3.set_xlabel("Relative error per scan position")
    ax3.set_ylabel("Count")
    ax3.set_title("Per-scan relative error distribution")
    ax3.legend()
    fig3.tight_layout()
    path3 = out_dir / "error_histogram.png"
    fig3.savefig(path3, dpi=120)
    plt.close(fig3)
    print(f"  [plots] saved {path3}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Forward gate: verify ptychography forward model.")
    p.add_argument(
        "--h5", required=True,
        help="abTEM-exported HDF5 file (sample_*.h5)",
    )
    p.add_argument(
        "--norm-stats", default=None,
        help="JSON file with v_min/v_max from training (recommended). "
             "If absent, stats are computed from the GT file.",
    )
    p.add_argument(
        "--device", default="cpu",
        help="Torch device (cpu / cuda / mps). Default: cpu.",
    )
    p.add_argument(
        "--operator", default="ptychography_quantem",
        choices=["ptychography_quantem"],
        help="Registered operator to verify.",
    )
    p.add_argument(
        "--scan-chunk", type=int, default=32,
        help="Scan positions per forward chunk (memory vs. speed).",
    )
    p.add_argument(
        "--out-dir", default="results/m3_verify",
        help="Directory for output plots and metrics JSON.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    h5_path = Path(args.h5).resolve()
    out_dir = Path(args.out_dir).resolve()
    device = torch.device(args.device)

    print("=" * 70)
    print(f"Forward gate: {args.operator} forward-model verification")
    print(f"  HDF5:   {h5_path}")
    print(f"  device: {device}")
    print("=" * 70)

    # ---- 1. Dataset --------------------------------------------------------
    print("\n[1/5] Loading dataset...")
    ds = PtychVStackDataset(
        root=h5_path,
        norm_stats_path=args.norm_stats,
        verbose=True,
    )

    # ---- 2. Operator -------------------------------------------------------
    print("\n[2/5] Building operator...")
    operator = get_operator(
        args.operator,
        h5_path=str(h5_path),
        device=args.device,
        sigma=0.05,
        scan_chunk=args.scan_chunk,
    )
    operator.norm_stats = ds.norm_stats

    # ---- 3. Prepare GT volume ----------------------------------------------
    print("\n[3/5] Preparing ground-truth volume...")
    with h5py.File(h5_path, 'r') as f:
        v_gt_np = np.asarray(f['object/V_stack'][:], dtype=np.float32)

    v_gt = torch.from_numpy(v_gt_np)
    v_gt_norm = normalize_v(v_gt, ds.norm_stats)  # (Nz, Ny, Nx)

    # Round-trip check
    v_gt_phys_rt = denormalize_v(v_gt_norm, ds.norm_stats)
    rt_err = float((v_gt_phys_rt - v_gt).abs().max())
    print(f"  normalization round-trip max error: {rt_err:.4e} V·Å  (should be ~0)")

    # Shape: (1, 1, Nz, Ny, Nx) for the operator
    x_gt = v_gt_norm.unsqueeze(0).unsqueeze(0).to(device)
    print(f"  x_gt shape: {list(x_gt.shape)}, range [{float(x_gt.min()):.3f}, {float(x_gt.max()):.3f}]")

    # ---- 4. Forward pass ---------------------------------------------------
    print("\n[4/5] Running forward model (all scan positions)...")
    t0 = time.time()
    with torch.no_grad():
        pred = operator(x_gt)  # (1, N_scan, Nqx, Nqy)
    elapsed = time.time() - t0

    pred_flat = pred[0]  # (N_scan, Nqx, Nqy)
    print(f"  predicted CBED shape: {list(pred_flat.shape)}")
    print(f"  forward pass time: {elapsed:.1f}s")
    print(f"  pred range: [{float(pred_flat.min()):.4e}, {float(pred_flat.max()):.4e}]")

    # ---- 5. Load stored CBED -----------------------------------------------
    print("\n[5/5] Comparing against stored CBED...")
    with h5py.File(h5_path, 'r') as f:
        cbed_stored_np = np.asarray(f['measurement/CBED'][:], dtype=np.float32)
        N_fast = int(np.asarray(f['measurement/N_scan_fast']))
        N_slow = int(np.asarray(f['measurement/N_scan_slow']))

    # (N_fast_x, N_slow_y, Nqx, Nqy) → (N_scan, Nqx, Nqy)  C-order: k = i_x*N_slow + j_y
    cbed_stored = torch.from_numpy(cbed_stored_np).reshape(-1, ds.Nqx, ds.Nqy).to(device)
    print(f"  stored CBED shape:    {list(cbed_stored.shape)}")
    print(f"  stored range:  [{float(cbed_stored.min()):.4e}, {float(cbed_stored.max()):.4e}]")

    # ---- Metrics -----------------------------------------------------------
    global_re = relative_error(pred_flat, cbed_stored)
    log_rmse = log_amplitude_rmse(pred_flat, cbed_stored)
    per_scan_err = per_scan_rel_error(pred_flat, cbed_stored)
    frac_fail = float((per_scan_err > 0.05).mean())

    # Intensity conservation (sum over detector should be ~1 for ortho-norm fft)
    pred_sum = float(pred_flat.sum(dim=(-2, -1)).mean())
    stored_sum = float(cbed_stored.sum(dim=(-2, -1)).mean())

    print("\n" + "=" * 70)
    print("METRICS")
    print("=" * 70)
    print(f"  Global relative error    : {global_re:.4f}  ({global_re*100:.2f}%)")
    print(f"  Log-amplitude RMSE       : {log_rmse:.4f}")
    print(f"  Per-scan rel err  median : {np.median(per_scan_err):.4f}")
    print(f"  Per-scan rel err  max    : {per_scan_err.max():.4f}")
    print(f"  Fraction scans > 5% err  : {frac_fail:.3f}  ({frac_fail*100:.1f}%)")
    print(f"  Mean intensity (pred)    : {pred_sum:.4e}")
    print(f"  Mean intensity (stored)  : {stored_sum:.4e}")
    print(f"  Intensity ratio          : {pred_sum / (stored_sum + 1e-30):.4f}")

    # pass / fail
    tier_a_pass = global_re < 0.05 and log_rmse < 0.3
    tier_b_pass = frac_fail < 0.05  # < 5% of scans above 5% error
    m3_pass = tier_a_pass and tier_b_pass

    print()
    print(f"  Tier-A (global RE < 5%, log RMSE < 0.3) : {'PASS' if tier_a_pass else 'FAIL'}")
    print(f"  Tier-B (< 5% scans with > 5% RE)        : {'PASS' if tier_b_pass else 'FAIL'}")
    print(f"  FORWARD GATE                            : {'PASS ✓' if m3_pass else 'FAIL ✗'}")
    print("=" * 70)

    if not m3_pass:
        print("\nDEBUG HINTS (if the gate fails):")
        print("  1. Wrong scan origin:  try --no-scan-offset flag (if added)")
        print("  2. Wrong shift sign:   try (+y_px, +x_px) in _scan_shifts")
        print("  3. Probe centering:    probe may need fftshift before use")
        print("  4. norm_stats mismatch: try passing training norm_stats.json")
        print("  5. Check intensity ratio — if far from 1.0, FFT normalization mismatch")

    # ---- Save outputs ------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "global_relative_error": global_re,
        "log_amplitude_rmse": log_rmse,
        "per_scan_median_re": float(np.median(per_scan_err)),
        "per_scan_max_re": float(per_scan_err.max()),
        "fraction_scans_above_5pct": frac_fail,
        "mean_pred_intensity": pred_sum,
        "mean_stored_intensity": stored_sum,
        "intensity_ratio": pred_sum / (stored_sum + 1e-30),
        "forward_time_s": elapsed,
        "tier_a_pass": tier_a_pass,
        "tier_b_pass": tier_b_pass,
        "m3_pass": m3_pass,
        "h5_path": str(h5_path),
        "device": str(device),
        "N_scan": ds.N_scan,
        "norm_stats": ds.norm_stats,
    }
    metrics_path = out_dir / "m3_metrics.json"
    with open(metrics_path, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"\n  metrics saved → {metrics_path}")

    print("\n  generating plots...")
    _save_plots(pred_flat, cbed_stored, N_fast, N_slow, per_scan_err, out_dir)

    # Save predicted CBED for inspection
    pred_npy = pred_flat.cpu().numpy()
    pred_path = out_dir / "pred_cbed.npy"
    np.save(pred_path, pred_npy)
    print(f"  predicted CBED saved → {pred_path}  (shape {pred_npy.shape})")

    return 0 if m3_pass else 1


if __name__ == "__main__":
    sys.exit(main())
