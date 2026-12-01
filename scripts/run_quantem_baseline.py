#!/usr/bin/env python
"""quantem iterative ptychography baseline.

Reconstructs the 3D potential directly from CBED with quantem's
``Ptychography.reconstruct`` (Adam on a pixelated ``potential`` object, the
stored abTEM probe held fixed), then compares to the GT V_stack (corr, v_nrmse,
CBED residual).

Geometry is pinned to the abTEM cell so the result lands on the GT grid with
no cropping or subpixel re-alignment, and the object is periodic like the
``ptychography_quantem`` DAPS operator:
    - padding is chosen so quantem's full object == (Ny, Nx)
      (quantem: full = crop(scan FOV) + 2 * padding);
    - scan positions are overwritten with the abTEM ones
      (start + i * step, centered GridScan), so quantem's ``% obj_shape`` patch
      gather wraps around the cell.
quantem's solver has no abTEM antialias aperture, so its forward model differs
from the data by ~1% at GT (reported as ``solver_forward_rel_err_at_gt``);
the DAPS operator adds the aperture and matches to ~1e-4.

Usage::

    python scripts/run_quantem_baseline.py \
        --h5 ../abTEM-dev/my_run/exports/mp_12A_64/sample_mp-1002115_LaPd.h5

    # warm-start DAPS from it:
    python scripts/run_daps_warm_start.py \
        --warm-start-npy results/quantem_baseline/v_stack_quantem.npy ...

Output (in --out-dir):
    v_stack_quantem.npy  — (Nz, Ny, Nx) float32 physical V·Å on the GT grid
    metrics.json         — corr / v_nrmse vs GT, CBED residual, loss history
    slices_quantem.png   — z-slice comparison grid (GT vs. quantem)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

_DAPS_ROOT = Path(__file__).resolve().parent.parent
if str(_DAPS_ROOT) not in sys.path:
    sys.path.insert(0, str(_DAPS_ROOT))

from quantem.core.datastructures import Dataset4dstem  # noqa: E402
from quantem.core.ml.optimizer_mixin import OptimizerParams  # noqa: E402
from quantem.diffractive_imaging.dataset_models import PtychographyDatasetRaster  # noqa: E402
from quantem.diffractive_imaging.detector_models import DetectorPixelated  # noqa: E402
from quantem.diffractive_imaging.object_models import ObjectPixelated  # noqa: E402
from quantem.diffractive_imaging.probe_models import ProbePixelated  # noqa: E402
from quantem.diffractive_imaging.ptychography import Ptychography  # noqa: E402

from forward_operator import get_operator  # noqa: E402


def _read_h5(h5_path: str) -> dict:
    with h5py.File(h5_path, "r") as f:
        return {
            "energy_eV": float(np.asarray(f["microscope/beam_energy_kV"])) * 1e3,
            "dx": float(np.asarray(f["object/pixel_size_real"])),
            "dz": float(np.asarray(f["object/slice_thickness"])),
            "sigma_interaction": float(np.asarray(f["microscope/sigma_interaction"])),
            "scan_step": float(np.asarray(f["measurement/scan_step"])),
            "N_fast": int(np.asarray(f["measurement/N_scan_fast"])),
            "N_slow": int(np.asarray(f["measurement/N_scan_slow"])),
            "cbed": np.asarray(f["measurement/CBED"], dtype=np.float32),
            "probe": np.asarray(f["probe/probe_complex"]),
            "v_gt": np.asarray(f["object/V_stack"][:], dtype=np.float32),
        }


def _abtem_positions_px(p: dict, Ny: int, Nx: int) -> np.ndarray:
    """(N_scan, 2) (row=y, col=x) positions, quantem order k = j_y * N_fast + i_x."""
    step = p["scan_step"] / p["dx"]
    start_y = (Ny * p["dx"] - p["N_slow"] * p["scan_step"]) / 2.0 / p["dx"]
    start_x = (Nx * p["dx"] - p["N_fast"] * p["scan_step"]) / 2.0 / p["dx"]
    jy, ix = np.meshgrid(np.arange(p["N_slow"]), np.arange(p["N_fast"]), indexing="ij")
    return np.stack(
        [start_y + jy.ravel() * step, start_x + ix.ravel() * step], axis=-1
    ).astype(np.float32)


def build_ptycho(p: dict, device: str, seed: int, obj_seed: int | None = None) -> Ptychography:
    Nz, Ny, Nx = p["v_gt"].shape

    # abTEM CBED (N_fast_x, N_slow_y, Nqx, Nqy) -> quantem (row=y, col=x, qy, qx)
    cbed = p["cbed"].transpose(1, 0, 3, 2).copy()
    dk = 1.0 / (Nx * p["dx"])
    dset = Dataset4dstem.from_array(
        array=cbed,
        sampling=(p["scan_step"], p["scan_step"], dk, dk),
        units=("A", "A", "A^-1", "A^-1"),
    )
    pdset = PtychographyDatasetRaster.from_dataset4dstem(
        dset, learn_descan=False, learn_scan_positions=False, verbose=0
    )
    pdset.preprocess(
        com_fit_function="no_shift",
        force_com_rotation=0,
        force_com_transpose=False,
        plot_rotation=False,
        plot_com=False,
        probe_energy=p["energy_eV"],
    )

    # Stored probe, unit intensity, center peak -> quantem corner convention
    probe = torch.from_numpy(p["probe"].copy())
    probe = probe / (probe.abs() ** 2).sum().sqrt()
    probe = torch.fft.ifftshift(probe, dim=(-2, -1))
    probe_model = ProbePixelated.from_array(
        probe, probe_params={"energy": p["energy_eV"]}, device=device
    )
    if obj_seed is None:
        obj_model = ObjectPixelated.from_uniform(
            num_slices=Nz, slice_thicknesses=p["dz"], obj_type="potential", device=device
        )
    else:  # random start; quantem's random init is ~1e-6 Gaussian noise on the potential
        obj_model = ObjectPixelated.from_random(
            num_slices=Nz, slice_thicknesses=p["dz"], obj_type="potential", device=device,
            rng=obj_seed,
        )
    ptycho = Ptychography.from_models(
        dset=pdset,
        obj_model=obj_model,
        probe_model=probe_model,
        detector_model=DetectorPixelated(),
        device=device,
        verbose=False,
        rng=seed,
    )

    # Padding that makes quantem's full object exactly the abTEM cell
    crop = pdset._obj_shape_crop_2d
    pad = (np.array([Ny, Nx]) - crop) // 2
    if np.any(pad < 0) or np.any(crop + 2 * pad != np.array([Ny, Nx])):
        raise ValueError(f"Cannot pad quantem crop {crop} to cell {(Ny, Nx)}")
    ptycho.preprocess(obj_padding_px=tuple(int(v) for v in pad),
                      plot_rotation=False, plot_com=False)

    # Overwrite quantem's corner-anchored raster with the abTEM positions
    pos = torch.from_numpy(_abtem_positions_px(p, Ny, Nx)).to(ptycho.dset.device)
    ptycho.dset.initial_scan_positions_px = pos.clone()
    ptycho.dset.scan_positions_px = pos.clone()
    ptycho.dset._set_patch_indices(ptycho.obj_padding_px)
    ptycho._set_obj_fov_mask()
    if tuple(ptycho.obj_shape_full[-2:]) != (Ny, Nx):
        raise RuntimeError(f"quantem object {ptycho.obj_shape_full} != cell {(Ny, Nx)}")
    return ptycho


@torch.no_grad()
def solver_forward_rel_err(ptycho: Ptychography, obj: torch.Tensor) -> float:
    """quantem solver's own forward model at `obj` vs its (intensity) targets.

    Geometry sanity check: ~1% means the pinned geometry is right (residual is
    the missing antialias); a wrong offset/transpose gives tens of percent.
    """
    ptycho.compute_propagator_arrays()
    ptycho.dset._set_targets("intensity")
    idx = torch.arange(ptycho.dset.num_positions, device=ptycho.dset.device)
    patch_idx, _, frac, descan = ptycho.dset.forward(idx, ptycho.obj_padding_px)
    probes = ptycho.probe_model.forward(frac)
    obj_patches = ptycho.obj_model._get_obj_patches(obj, patch_idx)
    _, overlap = ptycho.forward_operator(obj_patches, probes, descan)
    # estimate_intensities is corner-centered; quantem's targets are detector-centered
    # (its amplitude path, estimate_amplitudes, applies the same fftshift internally)
    pred = torch.fft.fftshift(ptycho.estimate_intensities(overlap), dim=(-2, -1))
    tgt = ptycho.dset.targets.to(pred.device)
    return float((pred - tgt).norm() / tgt.norm())


def _save_slice_comparison(v_gt: np.ndarray, v_rec: np.ndarray, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Nz = v_gt.shape[0]
    fig, axes = plt.subplots(2, Nz, figsize=(2.0 * Nz, 4.0), squeeze=False)
    v_mn, v_mx = float(v_gt.min()), float(v_gt.max())
    for z in range(Nz):
        axes[0, z].imshow(v_gt[z], cmap="gray", vmin=v_mn, vmax=v_mx)
        axes[0, z].set_title(f"z={z}", fontsize=7)
        axes[1, z].imshow(v_rec[z], cmap="gray", vmin=v_mn, vmax=v_mx)
        axes[0, z].axis("off")
        axes[1, z].axis("off")
    fig.suptitle("quantem baseline: V·Å per z-slice (top GT, bottom quantem)", fontsize=10)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=100)
    plt.close(fig)
    print(f"  slice comparison saved → {out_path}")


def reg_constraints(args) -> dict:
    c = {"positivity": not args.no_positivity}
    if args.tv_z > 0:
        c["tv_weight_z"] = args.tv_z
    if args.tv_xy > 0:
        c["tv_weight_xy"] = args.tv_xy
    if args.gaussian_sigma:
        c["gaussian_sigma"] = args.gaussian_sigma
    if args.q_lowpass:
        c["q_lowpass"] = args.q_lowpass
    return c


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Q5: quantem baseline reconstruction.")
    ap.add_argument("--h5", required=True, help="abTEM HDF5 file (sample_*.h5)")
    ap.add_argument("--niter", type=int, default=100, help="Reconstruction iterations")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="Scan positions per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-3, help="Adam lr on the potential (σV)")
    ap.add_argument("--loss", default="l2_amplitude",
                    help="quantem criterion: l2_amplitude, l1_amplitude, poisson, ...")
    ap.add_argument("--no-positivity", action="store_true",
                    help="Disable the V >= 0 clamp (on by default)")
    ap.add_argument("--device", default="cpu", help="cpu / mps / cuda")
    # Optional regularization (quantem built-ins); all off by default = unregularized baseline.
    ap.add_argument("--tv-z", type=float, default=0.0, help="depth (z) total-variation weight")
    ap.add_argument("--tv-xy", type=float, default=0.0, help="in-plane total-variation weight")
    ap.add_argument("--gaussian-sigma", type=float, default=None, help="per-slice Gaussian blur (px)")
    ap.add_argument("--q-lowpass", type=float, default=None, help="Butterworth low-pass cutoff (1/Å)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--obj-seed", type=int, default=None,
                    help="random object start (ObjectPixelated.from_random, rng=obj-seed); "
                         "default: uniform start")
    ap.add_argument("--out-dir", default="results/quantem_baseline")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    h5_path = str(Path(args.h5).resolve())
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Q5: quantem baseline reconstruction")
    print(f"  HDF5: {h5_path}\n  device: {args.device}  niter: {args.niter}  "
          f"lr: {args.lr}  loss: {args.loss}")
    print("=" * 70)

    p = _read_h5(h5_path)
    v_gt = p["v_gt"]
    sigma = p["sigma_interaction"]
    print(f"  V_stack {v_gt.shape}  CBED {p['cbed'].shape}  E={p['energy_eV'] / 1e3:.0f} kV")

    ptycho = build_ptycho(p, args.device, args.seed, args.obj_seed)
    print(f"  quantem object {tuple(ptycho.obj_shape_full)}  padding {ptycho.obj_padding_px}")

    dev = ptycho.dset.device
    gt_obj = torch.from_numpy(sigma * v_gt).to(dev)
    fwd_err_gt = solver_forward_rel_err(ptycho, gt_obj)
    print(f"  solver forward rel. error at GT: {fwd_err_gt:.4f}  (geometry check, expect ~1e-2)")

    t0 = time.time()
    ptycho.reconstruct(
        num_iters=args.niter,
        reset=True,
        optimizer_params={"object": OptimizerParams.Adam(lr=args.lr)},
        constraints={"object": reg_constraints(args)},
        batch_size=args.batch_size,
        loss_type=args.loss,
        device=args.device,
    )
    elapsed = time.time() - t0
    print(f"  quantem finished in {elapsed:.1f}s ({args.niter} iters)")

    v_rec = (np.asarray(ptycho.obj, dtype=np.float32) / sigma).astype(np.float32)
    np.save(out_dir / "v_stack_quantem.npy", v_rec)

    # ---- metrics ------------------------------------------------------------
    v_gt_t, v_rec_t = torch.from_numpy(v_gt), torch.from_numpy(v_rec)
    v_nrmse = float((v_rec_t - v_gt_t).norm() / v_gt_t.norm().clamp(min=1e-12))
    corr = torch.corrcoef(
        torch.stack([v_rec_t.flatten().double(), v_gt_t.flatten().double()])
    )[0, 1].item()
    per_slice_rmse = [float(((v_rec_t[z] - v_gt_t[z]) ** 2).mean().sqrt())
                      for z in range(v_gt.shape[0])]

    # CBED residual under the DAPS operator (antialiased, matches data to ~1e-4)
    op = get_operator("ptychography_quantem", h5_path=h5_path, device="cpu")
    lo, hi = float(min(v_gt.min(), v_rec.min())), float(max(v_gt.max(), v_rec.max()))
    op.norm_stats = {"v_min": lo, "v_max": hi}
    y = torch.from_numpy(p["cbed"]).reshape(1, -1, *p["cbed"].shape[-2:])
    with torch.no_grad():
        x_rec = (2.0 * (v_rec_t - lo) / (hi - lo) - 1.0)[None, None]
        cbed_res = float((op(x_rec) - y).norm() / y.norm())

    iter_losses = [float(v) for v in np.asarray(ptycho.iter_losses).ravel()]
    metrics = {
        "corr": corr,
        "v_nrmse": v_nrmse,
        "cbed_residual_daps_operator": cbed_res,
        "solver_forward_rel_err_at_gt": fwd_err_gt,
        "per_slice_rmse_median": float(np.median(per_slice_rmse)),
        "per_slice_rmse_max": float(np.max(per_slice_rmse)),
        "per_slice_rmse": per_slice_rmse,
        "iter_loss_first": iter_losses[0] if iter_losses else None,
        "iter_loss_last": iter_losses[-1] if iter_losses else None,
        "iter_losses": iter_losses,
        "niter": args.niter,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "loss": args.loss,
        "positivity": not args.no_positivity,
        "constraints": reg_constraints(args),
        "device": args.device,
        "obj_seed": args.obj_seed,
        "elapsed_s": elapsed,
        "h5_path": h5_path,
        "v_quantem_range": [float(v_rec.min()), float(v_rec.max())],
        "v_gt_range": [float(v_gt.min()), float(v_gt.max())],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\n" + "=" * 70)
    print(f"  corr(quantem, GT)      : {corr:.4f}")
    print(f"  v_nrmse (physical V·Å) : {v_nrmse:.4f}")
    print(f"  CBED residual (DAPS op): {cbed_res:.4f}")
    print(f"  loss first → last      : {metrics['iter_loss_first']} → {metrics['iter_loss_last']}")
    print(f"  V range                : [{v_rec.min():.2f}, {v_rec.max():.2f}] V·Å "
          f"(GT [{v_gt.min():.2f}, {v_gt.max():.2f}])")
    print("=" * 70)
    _save_slice_comparison(v_gt, v_rec, out_dir / "slices_quantem.png")
    print(f"  saved → {out_dir}")


if __name__ == "__main__":
    main()
