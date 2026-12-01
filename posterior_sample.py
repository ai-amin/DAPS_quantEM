import json
import math
import yaml
import torch
from torchvision.utils import save_image
from forward_operator import get_operator
from forward_operator.fastmri_utils import fft2c_new, ifft2c_new
from data import get_dataset, DiffractionDataset
from sampler import get_sampler, Trajectory
from model import get_model
from eval import get_eval_fn, get_eval_fn_cmp, Evaluator
from torch.nn.functional import interpolate
from pathlib import Path
from omegaconf import OmegaConf
from evaluate_fid import calculate_fid
from torch.utils.data import DataLoader
import hydra
import wandb
import setproctitle
from PIL import Image
import numpy as np
import imageio
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Optional Lightning-based distributed inference
try:
    import pytorch_lightning as pl
    from pytorch_lightning.loggers import WandbLogger
except Exception:  # pragma: no cover - lightning is optional for sampling
    pl = None  # type: ignore
    WandbLogger = None  # type: ignore

import os


def resize(y, x, task_name):
    """
        Visualization Only: resize measurement y according to original signal image x
    """
    if y.shape != x.shape:
        # FIX: Add a dummy channel dimension if it is missing
        if y.dim() == 3:
            y = y.unsqueeze(1)

        ry = interpolate(y, size=x.shape[-2:], mode='bilinear', align_corners=False)
    else:
        ry = y

    #if task_name == 'phase_retrieval':
        #def norm_01(t):
            #tmp = (t - t.mean()) / (t.std() + 1e-8)
            #tmp = tmp.clip(-0.5, 0.5) * 3
            #return tmp

        #ry = norm_01(ry) * 2 - 1

    return ry

def safe_dir(dir):
    """
        get (or create) a directory
    """
    if not Path(dir).exists():
        Path(dir).mkdir(parents=True, exist_ok=True)
    return Path(dir)


def norm(x):
    """
        normalize data to [0, 1] range
    """
    return (x * 0.5 + 0.5).clip(0, 1)


def _is_complex_tensor(x):
    """True if x is [B, 2, H, W] (real, imag) complex representation."""
    return x.dim() == 4 and x.shape[1] == 2


def _tensor_to_magnitude(x):
    """[B, 2, H, W] (real, imag) -> magnitude, min-max normalized per image to [0, 1]."""
    real, imag = x[:, 0], x[:, 1]
    mag = torch.sqrt(real ** 2 + imag ** 2)
    # Min-max per image
    mag_flat = mag.view(mag.shape[0], -1)
    mn = mag_flat.min(dim=1, keepdim=True)[0].view(-1, 1, 1)
    mx = mag_flat.max(dim=1, keepdim=True)[0].view(-1, 1, 1)
    mag = (mag - mn) / (mx - mn + 1e-8)
    return mag


def _tensor_to_phase(x):
    """[B, 2, H, W] (real, imag) -> phase in [0, 1] via (phase + pi) / (2*pi)."""
    real, imag = x[:, 0], x[:, 1]
    phase = torch.atan2(imag, real)  # [-pi, pi]
    phase_norm = (phase + math.pi) / (2 * math.pi)  # [0, 1]
    return phase_norm


def _tensor_to_realspace_mag_phase(x):
    """
    [B, 2, H, W] V(q) (reciprocal Re/Im) -> real-space magnitude and phase via IFFT.
    Applies IFFT to convert V(q) -> real-space exit wave, then returns per-image
    min-max normalized magnitude and phase mapped from [-pi, pi] to [0, 1].
    """
    x_complex = torch.complex(x[:, 0], x[:, 1])               # [B, H, W]
    x_real = torch.view_as_real(x_complex)                     # [B, H, W, 2]
    ifft2_m = torch.view_as_complex(ifft2c_new(x_real))        # [B, H, W]
    mag = ifft2_m.abs()
    # MPS-safe phase computation (torch.angle is not implemented on some MPS builds)
    phase = torch.atan2(ifft2_m.imag, ifft2_m.real)

    mag_flat = mag.view(mag.shape[0], -1)
    mn = mag_flat.min(dim=1, keepdim=True)[0].view(-1, 1, 1)
    mx = mag_flat.max(dim=1, keepdim=True)[0].view(-1, 1, 1)
    mag_norm = (mag - mn) / (mx - mn + 1e-8)
    phase_norm = (phase + math.pi) / (2 * math.pi)
    return mag_norm, phase_norm


def save_measurement_figure(x0y_selected, y_actual, operator, step_indices, save_path):
    """Save a 3-row × N-column measurement comparison figure.

    Row 1 — Observed Measurement y       : the fixed |V(q)| pattern used by MCMC
    Row 2 — Predicted Measurement ŷ      : |x₀y| = sqrt(Re²+Im²) at each trajectory step
    Row 3 — Real-space Exit Wave         : |IFFT(x₀y)| — inverse FFT of reciprocal estimate

    Rows 1 & 2 share the same log-amplitude colour scale so discrepancies are immediately
    visible.  Row 3 uses per-panel normalisation (different physical quantity).

    Args:
        x0y_selected : [N, 2, H, W] tensor — N selected trajectory steps (normalised)
        y_actual     : [H_m, W_m] tensor   — physical measurement amplitude (single sample)
        operator     : forward operator with norm_stats already set
        step_indices : list[int]            — trajectory step numbers for column titles
        save_path    : str                  — full path to output PNG
    """
    N = len(step_indices)
    eps = 1e-6

    # ------------------------------------------------------------------ #
    # 1.  Compute predicted measurements and exit-wave magnitudes          #
    # ------------------------------------------------------------------ #
    y_pred_list = []
    x0y_realspace_list = []
    _ns = getattr(operator, 'norm_stats', None)
    with torch.no_grad():
        for i in range(N):
            x_i = x0y_selected[i:i + 1]                        # [1, 2, H, W]
            y_pred_i = operator(x_i).squeeze(0).cpu().float()  # [H_m, W_m] = |V(q)|
            y_pred_list.append(y_pred_i.numpy())
            # Denormalize to physical V(q) before IFFT so row 3 is a true real-space exit wave
            x_i_phys = DiffractionDataset.denormalize(x_i.cpu(), _ns) if _ns is not None else x_i.cpu()
            x_complex = torch.complex(x_i_phys[0, 0], x_i_phys[0, 1])  # [H, W]
            x_real_view = torch.view_as_real(x_complex)                  # [H, W, 2]
            ifft_m = torch.view_as_complex(ifft2c_new(x_real_view))      # [H, W]
            x0y_realspace_list.append(ifft_m.abs().float().numpy())

    y_actual_np = y_actual.cpu().float().numpy() if isinstance(y_actual, torch.Tensor) else np.array(y_actual, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # 2.  Log-amplitude normalisation — rows 1 & 2 share colour scale     #
    # ------------------------------------------------------------------ #
    y_log = np.log(np.maximum(y_actual_np, 0.0) + eps)
    y_pred_logs = [np.log(p + eps) for p in y_pred_list]

    all_log_vals = np.concatenate([y_log.ravel()] + [p.ravel() for p in y_pred_logs])
    vmin, vmax = float(all_log_vals.min()), float(all_log_vals.max())

    # ------------------------------------------------------------------ #
    # 3.  Build figure                                                     #
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(3, N, figsize=(max(2.2 * N, 8), 7.5))
    if N == 1:
        axes = axes.reshape(3, 1)

    row_labels = [
        "Observed Measurement  y\n(log |V(q)|  reciprocal amplitude)\nfixed — same at every step",
        "Predicted Measurement  ŷ = |x₀y|\n(log scale, identical range to row 1)\nshould converge toward row 1",
        "Real-space Exit Wave  |IFFT(x₀y)|\n(via inverse FFT of reciprocal estimate)\nU-Net + MCMC output",
    ]

    for col in range(N):
        axes[0, col].imshow(y_log,            cmap='inferno', vmin=vmin, vmax=vmax, origin='lower', aspect='equal')
        axes[1, col].imshow(y_pred_logs[col], cmap='inferno', vmin=vmin, vmax=vmax, origin='lower', aspect='equal')

        rs = x0y_realspace_list[col]
        mn_m, mx_m = rs.min(), rs.max()
        rs_norm = (rs - mn_m) / (mx_m - mn_m + eps)
        axes[2, col].imshow(rs_norm, cmap='gray', vmin=0, vmax=1, origin='lower', aspect='equal')

        axes[0, col].set_title(f"Step {step_indices[col]}", fontsize=8, pad=3)
        for row in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values():
                spine.set_visible(False)

    # Row labels: placed in figure coordinates to the left of the grid
    plt.tight_layout(rect=[0.20, 0.0, 1.0, 0.94])
    fig.suptitle("MCMC Measurement Comparison", fontsize=12, fontweight='bold', y=0.98)

    for row, label in enumerate(row_labels):
        pos = axes[row, 0].get_position()
        y_center = (pos.y0 + pos.y1) / 2
        fig.text(
            0.01, y_center, label,
            ha='left', va='center', fontsize=8,
            rotation=90, rotation_mode='anchor',
            multialignment='center',
        )

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _arr_to_pil_grayscale(arr_01):
    """[H, W] in [0, 1] -> PIL L mode."""
    np_x = (np.clip(arr_01, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(np_x, mode='L')


def _build_eval_fn_list(eval_fn_names, norm_stats=None, operator=None):
    """Build eval function instances, injecting physics context where needed.

    amplitude_rmse and phase_rmse accept norm_stats to de-normalize before
    computing metrics (required when arcsinh normalization was used).
    measurement_residual accepts operator to compute |V̂(q)| vs y in the loop.
    """
    _NEEDS_NORM = {'amplitude_rmse', 'phase_rmse', 'v_nrmse'}
    _NEEDS_OP   = {'measurement_residual', 'fourier_residual'}
    fn_list = []
    for name in eval_fn_names:
        kwargs = {}
        if name in _NEEDS_NORM and norm_stats is not None:
            kwargs['norm_stats'] = norm_stats
        if name in _NEEDS_OP and operator is not None:
            kwargs['operator'] = operator
        fn_list.append(get_eval_fn(name, **kwargs))
    return fn_list


def _arr_to_pil_colormap(arr_01, cmap_name='viridis'):
    """[H, W] in [0, 1] -> PIL RGB via matplotlib colormap."""
    try:
        cmap = plt.colormaps[cmap_name]
    except AttributeError:
        cmap = plt.cm.get_cmap(cmap_name)
    rgba = cmap(np.clip(arr_01, 0, 1))
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb, mode='RGB')


def _gray01_to_rgb_cmap(arr_01_hw: np.ndarray, cmap_name: str = 'viridis') -> np.ndarray:
    """[H, W] in [0, 1] -> [H, W, 3] float RGB in [0, 1] for imshow."""
    try:
        cmap = plt.colormaps[cmap_name]
    except AttributeError:
        cmap = plt.cm.get_cmap(cmap_name)
    rgba = cmap(np.clip(arr_01_hw, 0, 1))
    return rgba[:, :, :3].astype(np.float32)


def _tensor_bhw_per_image_01(t: torch.Tensor) -> np.ndarray:
    """[B, H, W] -> numpy [B, H, W] min–max normalized to [0, 1] per image."""
    t = t.detach().float().cpu()
    out = []
    for i in range(t.shape[0]):
        x = t[i].numpy()
        mn, mx = float(x.min()), float(x.max())
        if mx > mn:
            out.append((x - mn) / (mx - mn))
        else:
            out.append(np.zeros_like(x, dtype=np.float32))
    return np.stack(out, axis=0)


def _save_complex_grids_labeled(images, resized_y, full_samples, root, nrow, norm_stats=None):
    """
    Save magnitude / phase grids with explicit row labels (reciprocal space vs real space).

    Block 1 = GT |V(q)| in reciprocal space, block 2 = real-space exit wave |IFFT(V(q))|,
    block 3 = observed measurement, block 4+ = posterior reciprocal-space reconstructions.

    norm_stats must be passed so that arcsinh-normalized tensors are converted back to
    physical V(q) before computing phase and IFFT — without it, phase angles are distorted.
    """
    B = images.shape[0]
    num_runs = full_samples.shape[0]
    device = images.device

    # Denormalize to physical V(q) so phase and IFFT are computed on the true complex values.
    if norm_stats is not None:
        images_phys = DiffractionDataset.denormalize(images.cpu(), norm_stats)
        samples_phys = DiffractionDataset.denormalize(full_samples.flatten(0, 1).cpu(), norm_stats)
    else:
        images_phys = images.cpu()
        samples_phys = full_samples.flatten(0, 1).cpu()

    mag_gt = _tensor_to_magnitude(images_phys).cpu().numpy()   # [B, H, W] in [0, 1]
    phase_gt = _tensor_to_phase(images_phys).cpu().numpy()
    mag_fft_gt, phase_fft_gt = _tensor_to_realspace_mag_phase(images_phys)
    mag_fft_gt = mag_fft_gt.cpu().numpy()
    phase_fft_gt = phase_fft_gt.cpu().numpy()
    mag_samp = _tensor_to_magnitude(samples_phys).cpu().numpy()
    phase_samp = _tensor_to_phase(samples_phys).cpu().numpy()

    ry = resized_y
    if ry.dim() == 3:
        ry = ry.unsqueeze(1)
    meas_hw = ry[:, 0].detach().float().cpu()  # [B, H, W]
    meas_01 = _tensor_bhw_per_image_01(meas_hw)

    nrows = 3 + num_runs
    fig_w = max(10.0, 2.2 * B)
    fig_h = max(6.0, 2.0 * nrows)
    fig_mag, axes_mag = plt.subplots(nrows, B, figsize=(fig_w, fig_h), squeeze=False)
    fig_ph, axes_ph = plt.subplots(nrows, B, figsize=(fig_w, fig_h), squeeze=False)

    def _fill_row(ax_row, j, rgb_img):
        ax_row[j].imshow(rgb_img, origin='upper', interpolation='nearest')
        ax_row[j].set_xticks([])
        ax_row[j].set_yticks([])

    for j in range(B):
        _fill_row(axes_mag[0], j, _gray01_to_rgb_cmap(mag_gt[j], 'viridis'))
        _fill_row(axes_ph[0], j, _gray01_to_rgb_cmap(phase_gt[j], 'twilight'))

    axes_mag[0, 0].set_ylabel(
        'GT |V(q)|\n(reciprocal space)', fontsize=10, rotation=90, va='center', labelpad=14
    )
    axes_ph[0, 0].set_ylabel(
        'GT phase arg(V(q))\n(reciprocal space)', fontsize=10, rotation=90, va='center', labelpad=14
    )

    for j in range(B):
        _fill_row(axes_mag[1], j, _gray01_to_rgb_cmap(mag_fft_gt[j], 'inferno'))
        _fill_row(axes_ph[1], j, _gray01_to_rgb_cmap(phase_fft_gt[j], 'twilight'))

    axes_mag[1, 0].set_ylabel(
        'GT |IFFT(V(q))|\n(real-space exit wave)', fontsize=10, rotation=90, va='center', labelpad=14
    )
    axes_ph[1, 0].set_ylabel(
        'GT arg(IFFT(V(q)))\n(real-space exit wave phase)', fontsize=10, rotation=90, va='center', labelpad=14
    )

    for j in range(B):
        _fill_row(axes_mag[2], j, _gray01_to_rgb_cmap(meas_01[j], 'inferno'))
        gray = np.full((*phase_gt.shape[1:], 3), 0.5, dtype=np.float32)
        _fill_row(axes_ph[2], j, gray)

    axes_mag[2, 0].set_ylabel(
        'Observed |V(q)|\n(with noise)', fontsize=10, rotation=90, va='center', labelpad=14
    )
    axes_ph[2, 0].set_ylabel(
        '—\n(no phase in data)', fontsize=10, rotation=90, va='center', labelpad=14
    )

    for r in range(num_runs):
        ri = 3 + r
        label_mag = f'Posterior |V̂(q)|\n(run {r}, reciprocal space)'
        label_ph = f'Posterior phase arg(V̂(q))\n(run {r}, reciprocal space)'
        for j in range(B):
            idx = r * B + j
            _fill_row(axes_mag[ri], j, _gray01_to_rgb_cmap(mag_samp[idx], 'viridis'))
            _fill_row(axes_ph[ri], j, _gray01_to_rgb_cmap(phase_samp[idx], 'twilight'))
        axes_mag[ri, 0].set_ylabel(label_mag, fontsize=10, rotation=90, va='center', labelpad=14)
        axes_ph[ri, 0].set_ylabel(label_ph, fontsize=10, rotation=90, va='center', labelpad=14)

    title_mag = (
        'Magnitude: row 1 GT |V(q)| (reciprocal), row 2 GT |IFFT(V(q))| (real-space exit wave), row 3 observed |V(q)|, rows 4+ posterior |V̂(q)|'
    )
    title_ph = (
        'Phase: row 1 GT arg(V(q)) (reciprocal), row 2 GT arg(IFFT(V(q))) (real-space exit wave phase), row 3 N/A for measured data, rows 4+ posterior arg(V̂(q))'
    )
    fig_mag.suptitle(title_mag, fontsize=11, y=1.02)
    fig_ph.suptitle(title_ph, fontsize=11, y=1.02)
    fig_mag.tight_layout(rect=[0.03, 0, 1, 0.98])
    fig_mag.savefig(str(root / 'magnitude_grid_results.png'), dpi=150, bbox_inches='tight')
    plt.close(fig_mag)

    fig_ph.tight_layout(rect=[0.03, 0, 1, 0.98])
    fig_ph.savefig(str(root / 'phase_grid_results.png'), dpi=150, bbox_inches='tight')
    plt.close(fig_ph)

    # Optional: torchvision grid for quick ML-style preview (same order, unlabeled)
    mag_gt_t = torch.from_numpy(mag_gt).unsqueeze(1).to(device)
    meas_t = torch.from_numpy(meas_01).unsqueeze(1).to(device)
    mag_samp_t = torch.from_numpy(mag_samp).unsqueeze(1).to(device)
    mag_stack = torch.cat([mag_gt_t, meas_t, mag_samp_t], dim=0)
    save_image(
        mag_stack,
        fp=str(root / 'magnitude_grid_compact.png'),
        nrow=nrow,
        normalize=False,
    )


def _save_vstack_slices(
    images: torch.Tensor,
    full_samples: torch.Tensor,
    root: Path,
    norm_stats: dict | None = None,
) -> None:
    """Save z-slice grids for 3D V-stack reconstructions.

    Args:
        images:       (B, 1, Nz, Ny, Nx) ground-truth normalized volumes.
        full_samples: (R, B, 1, Nz, Ny, Nx) posterior samples (R runs).
        root:         Output directory.
        norm_stats:   If provided (with 'v_min'/'v_max'), volumes are
                      denormalized to physical V·Å before display.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[vstack_slices] matplotlib unavailable — skipping slice plots")
        return

    images_cpu = images.detach().float().cpu()
    samples_cpu = full_samples.detach().float().cpu()   # (R, B, 1, Nz, Ny, Nx)

    def _denorm(t):
        if norm_stats is not None and 'v_min' in norm_stats and 'v_max' in norm_stats:
            v_min = float(norm_stats['v_min'])
            v_max = float(norm_stats['v_max'])
            return (t + 1.0) / 2.0 * (v_max - v_min) + v_min
        return t

    B = images_cpu.shape[0]
    Nz = images_cpu.shape[2]
    R = samples_cpu.shape[0]
    out_dir = safe_dir(root / 'vstack_slices')

    for b in range(B):
        gt_vol = _denorm(images_cpu[b, 0])   # (Nz, Ny, Nx)
        recon_vols = [_denorm(samples_cpu[r, b, 0]) for r in range(R)]  # list of (Nz,Ny,Nx)

        n_rows = 1 + R
        fig, axes = plt.subplots(n_rows, Nz, figsize=(2.0 * Nz, 2.0 * n_rows), squeeze=False)

        # Shared colour range: GT volume
        v_mn = float(gt_vol.min())
        v_mx = float(gt_vol.max())

        for z in range(Nz):
            axes[0, z].imshow(gt_vol[z].numpy(), cmap='gray', vmin=v_mn, vmax=v_mx)
            axes[0, z].set_title(f'z={z}', fontsize=7)
            axes[0, z].axis('off')
        axes[0, 0].set_ylabel('GT', fontsize=8, rotation=0, labelpad=28)

        for r, rv in enumerate(recon_vols):
            for z in range(Nz):
                axes[r + 1, z].imshow(rv[z].numpy(), cmap='gray', vmin=v_mn, vmax=v_mx)
                axes[r + 1, z].axis('off')
            axes[r + 1, 0].set_ylabel(f'Run {r}', fontsize=8, rotation=0, labelpad=28)

        label = 'V (V·Å)' if (norm_stats is not None and 'v_min' in norm_stats) else 'norm.'
        fig.suptitle(f'Sample {b}: z-slices ({label})', fontsize=10)
        fig.tight_layout()
        out_path = out_dir / f'sample_{b:03d}_slices.png'
        fig.savefig(str(out_path), dpi=100)
        plt.close(fig)
        print(f"  [vstack_slices] saved {out_path}")

    # Save raw tensors for the first run
    pt_path = root / 'vstack_samples.pt'
    torch.save(full_samples.cpu(), str(pt_path))
    print(f"  [vstack_slices] raw samples saved → {pt_path}  {list(full_samples.shape)}")


def _save_grid_results(images, resized_y, full_samples, root, nrow, is_complex=None, norm_stats=None):
    """
    Save grid visualization. For 2-channel complex: magnitude_grid_results.png and phase_grid_results.png
    with labeled rows (real space vs diffraction). Also magnitude_grid_compact.png (unlabeled).
    Otherwise: grid_results.png. Layout legacy: Row1=GT, Row2=Measurement, Rows3+=Reconstructions.
    """
    if is_complex is None:
        is_complex = _is_complex_tensor(images)
    if is_complex:
        _save_complex_grids_labeled(images, resized_y, full_samples, root, nrow, norm_stats=norm_stats)
    else:
        stack = torch.cat([images, resized_y, full_samples.flatten(0, 1)])
        save_image(stack * 0.5 + 0.5, fp=str(root / 'grid_results.png'), nrow=nrow)


def tensor_to_pils(x):
    """
    [B, C, H, W] tensor -> list of PIL images, or dict with magnitude/phase for 2-channel complex.
    For 2-channel (real, imag): returns {"magnitude": [...], "phase": [...]} with distinct visualizations.
    """
    if _is_complex_tensor(x):
        mag = _tensor_to_magnitude(x)
        phase = _tensor_to_phase(x)
        mag_pils = []
        phase_pils = []
        for i in range(x.shape[0]):
            mag_pils.append(_arr_to_pil_colormap(mag[i].cpu().numpy(), 'viridis'))
            phase_pils.append(_arr_to_pil_colormap(phase[i].cpu().numpy(), 'twilight'))
        return {"magnitude": mag_pils, "phase": phase_pils}
    # Standard path
    pils = []
    for x_ in x:
        img = norm(x_).cpu()
        if img.shape[0] == 1:
            np_x = (img.squeeze(0).numpy() * 255).astype(np.uint8)
            pil_x = Image.fromarray(np_x)
        else:
            np_x = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            pil_x = Image.fromarray(np_x)
        pils.append(pil_x)
    return pils


def tensor_to_numpy(x):
    """
    [B, C, H, W] tensor -> [B, H, W, 3] numpy (RGB for canvas/video).
    For 2-channel complex: magnitude via viridis colormap.
    """
    if _is_complex_tensor(x):
        mag = _tensor_to_magnitude(x)
        out = []
        for i in range(x.shape[0]):
            arr = mag[i].cpu().numpy()
            rgba = plt.cm.viridis(np.clip(arr, 0, 1))
            out.append((rgba[:, :, :3] * 255).astype(np.uint8))
        return np.array(out)
    np_images = norm(x).permute(0, 2, 3, 1).cpu().numpy() * 255
    if np_images.shape[-1] == 1:
        np_images = np.repeat(np_images, 3, axis=-1)
    return np_images.astype(np.uint8)


def save_mp4_video(gt, y, x0hat_traj, x0y_traj, xt_traj, output_path, fps=24, sec=5, space=4):
    """
        stack and save trajectory as mp4 video
    """
    writer = imageio.get_writer(output_path, fps=fps, codec='libx264', quality=8)
    ix, iy = x0hat_traj.shape[-2:]
    reindex = np.linspace(0, len(xt_traj) - 1, sec * fps).astype(int)
    np_x0hat_traj = tensor_to_numpy(x0hat_traj[reindex])
    np_x0y_traj = tensor_to_numpy(x0y_traj[reindex])
    np_xt_traj = tensor_to_numpy(xt_traj[reindex])
    np_y = tensor_to_numpy(y[None])[0]
    np_gt = tensor_to_numpy(gt[None])[0]
    for x0hat, x0y, xt in zip(np_x0hat_traj, np_x0y_traj, np_xt_traj):
        canvas = np.ones((ix, 5 * iy + 4 * space, 3), dtype=np.uint8) * 255
        cx = cy = 0
        canvas[cx:cx + ix, cy:cy + iy] = np_y

        cy += iy + space
        canvas[cx:cx + ix, cy:cy + iy] = np_gt

        cy += iy + space
        canvas[cx:cx + ix, cy:cy + iy] = x0y

        cy += iy + space
        canvas[cx:cx + ix, cy:cy + iy] = x0hat

        cy += iy + space
        canvas[cx:cx + ix, cy:cy + iy] = xt
        writer.append_data(canvas)
    writer.close()


def save_paired_images(gt_list, sample_list, out_dir, prefix, run_id):
    """
    Save side-by-side reference (gt) and sample images.
    gt_list and sample_list are lists of PIL images, or dicts {"magnitude": [...], "phase": [...]}
    for 2-channel complex tensors. Saves magnitude_paired_*.png and phase_paired_*.png when complex.
    """
    out_dir = safe_dir(out_dir)

    def _save_pair(gt_im, samp_im, fname):
        w1, h1 = gt_im.size
        w2, h2 = samp_im.size
        H = max(h1, h2)
        canvas = Image.new('RGB', (w1 + w2, H), (255, 255, 255))
        canvas.paste(gt_im.convert('RGB'), (0, (H - h1) // 2))
        canvas.paste(samp_im.convert('RGB'), (w1, (H - h2) // 2))
        canvas.save(str(out_dir / fname))

    if isinstance(gt_list, dict) and isinstance(sample_list, dict):
        for i, (gt_m, samp_m) in enumerate(zip(gt_list["magnitude"], sample_list["magnitude"])):
            _save_pair(gt_m, samp_m, f"magnitude_{prefix}_{i:05d}_run{run_id:04d}.png")
        for i, (gt_p, samp_p) in enumerate(zip(gt_list["phase"], sample_list["phase"])):
            _save_pair(gt_p, samp_p, f"phase_{prefix}_{i:05d}_run{run_id:04d}.png")
    else:
        for i, (gt_im, samp_im) in enumerate(zip(gt_list, sample_list)):
            _save_pair(gt_im, samp_im, f"{prefix}_{i:05d}_run{run_id:04d}.png")


def sample_in_batch(sampler, model, x_start, operator, y, evaluator, verbose, record, batch_size, gt, args, root, run_id):
    """
        posterior sampling in batch
    """
    samples = []
    trajs = []
    for s in range(0, len(x_start), batch_size):
        # update evaluator to correct batch index
        cur_x_start = x_start[s:s + batch_size]
        cur_y = y[s:s + batch_size]
        cur_gt = gt[s: s + batch_size]
        cur_samples = sampler.sample(model, cur_x_start, operator, cur_y, evaluator, verbose=verbose, record=record, gt=cur_gt)

        samples.append(cur_samples)
        if record:
            cur_trajs = sampler.trajectory.compile()
            trajs.append(cur_trajs)

        _is_3d = cur_samples.dim() == 5  # (B, 1, Nz, Ny, Nx) V-stack

        # log individual sample instances
        if args.save_samples:
            image_dir = safe_dir(root / 'samples')
            if _is_3d:
                # PIL conversion not meaningful for 5D; save raw tensors instead
                for idx in range(cur_samples.shape[0]):
                    torch.save(cur_samples[idx].cpu(),
                               str(image_dir / f'{idx + s:05d}_run{run_id:04d}.pt'))
            else:
                pil_image_list = tensor_to_pils(cur_samples)
                gt_image_list = tensor_to_pils(cur_gt)
                if isinstance(pil_image_list, dict):
                    for idx in range(len(pil_image_list["magnitude"])):
                        pil_image_list["magnitude"][idx].save(str(image_dir / 'magnitude_{:05d}_run{:04d}.png'.format(idx+s, run_id)))
                        pil_image_list["phase"][idx].save(str(image_dir / 'phase_{:05d}_run{:04d}.png'.format(idx+s, run_id)))
                else:
                    for idx in range(len(pil_image_list)):
                        image_path = image_dir / '{:05d}_run{:04d}.png'.format(idx+s, run_id)
                        pil_image_list[idx].save(str(image_path))
                # Save paired GT+Sample images
                save_paired_images(gt_image_list, pil_image_list, root / 'paired', prefix='paired', run_id=run_id)

        # log sampling trajectory and mp4 video
        if args.save_traj:
            traj_dir = safe_dir(root / 'trajectory')
            x0hat_traj = cur_trajs.tensor_data['x0hat']
            x0y_traj = cur_trajs.tensor_data['x0y']
            xt_traj = cur_trajs.tensor_data['xt']

            if not _is_3d:
                # 2D visualization path: video + grid images + measurement figures
                cur_resized_y = resize(cur_y, cur_samples, args.task[args.task_group].operator.name)
                slices = np.linspace(0, len(x0hat_traj)-1, 10).astype(int)
                slices = np.unique(slices)
                for idx in range(cur_samples.shape[0]):
                    if args.save_traj_video:
                        video_path = str(traj_dir / '{:05d}_run{:04d}.mp4'.format(idx+s, run_id))
                        save_mp4_video(cur_samples[idx], cur_resized_y[idx], x0hat_traj[:, idx], x0y_traj[:, idx], xt_traj[:, idx], video_path)
                    # save long grid images
                    selected_traj_grid = torch.cat([x0y_traj[slices, idx], x0hat_traj[slices, idx], xt_traj[slices, idx]], dim=0)
                    traj_grid_path = str(traj_dir / '{:05d}_run{:04d}.png'.format(idx+s, run_id))
                    if _is_complex_tensor(selected_traj_grid):
                        traj_vis = _tensor_to_magnitude(selected_traj_grid).unsqueeze(1)
                        save_image(traj_vis, fp=traj_grid_path, nrow=len(slices))
                    else:
                        save_image(selected_traj_grid * 0.5 + 0.5, fp=traj_grid_path, nrow=len(slices))

                # --- measurement comparison figures (separate folder) ---
                meas_dir = safe_dir(root / 'measurement')
                for idx in range(cur_samples.shape[0]):
                    meas_path = str(meas_dir / '{:05d}_run{:04d}.png'.format(idx + s, run_id))
                    save_measurement_figure(
                        x0y_selected=x0y_traj[slices, idx],
                        y_actual=cur_y[idx],
                        operator=operator,
                        step_indices=slices.tolist(),
                        save_path=meas_path,
                    )

    if record:
        trajs = Trajectory.merge(trajs)
    return torch.cat(samples, dim=0), trajs


def _choose_accelerator_devices_for_inference() -> Tuple[str, Any, int, str]:
    """
    Decide accelerator/devices/num_nodes/strategy for Lightning-based inference.
    Returns (accelerator, devices, num_nodes, strategy)
    """
    # Number of nodes
    num_nodes_env = os.environ.get('SLURM_JOB_NUM_NODES') or os.environ.get('SLURM_NNODES')
    num_nodes = int(num_nodes_env) if num_nodes_env else 1

    # Accelerator
    if torch.cuda.is_available():
        accelerator = 'gpu'
    elif getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        accelerator = 'mps'
    else:
        accelerator = 'cpu'

    # Devices
    if accelerator == 'gpu':
        gpus_env = os.environ.get('SLURM_GPUS_ON_NODE') or os.environ.get('SLURM_GPUS_PER_NODE')
        if gpus_env and gpus_env.isdigit():
            devices = int(gpus_env)
        else:
            cvd = os.environ.get('CUDA_VISIBLE_DEVICES')
            devices = len([d for d in cvd.split(',') if d.strip()]) if cvd else 'auto'
    else:
        devices = 'auto'

    # Strategy
    world_size = int(os.environ.get('SLURM_NTASKS', os.environ.get('WORLD_SIZE', 1)))
    is_multi = (num_nodes > 1) or (world_size > 1) or (isinstance(devices, int) and devices > 1)
    strategy = 'ddp' if is_multi else 'auto'
    return accelerator, devices, num_nodes, strategy


def _env_num_workers(default: int = 4) -> int:
    """Infer DataLoader workers from environment (SLURM-friendly)."""
    env_workers = (
        os.environ.get('NUM_WORKERS')
        or os.environ.get('SLURM_CPUS_PER_TASK')
        or os.environ.get('OMP_NUM_THREADS')
    )
    try:
        return max(0, int(env_workers)) if env_workers else default
    except Exception:
        return default


class LightningPosteriorSampler(pl.LightningModule if pl else torch.nn.Module):  # type: ignore[misc]
    """
    PyTorch Lightning module to run posterior sampling across devices/nodes.
    """

    def __init__(self, args: Any, save_root: Path, norm_stats=None):
        super().__init__()
        self.args = args
        self.save_root = save_root
        self.run_id: int = 0
        self.norm_stats = norm_stats

        # Initialized at predict start to ensure correct device placement
        self.model = None
        self.operator = None
        self.sampler = None
        self.evaluator = None

    def set_run_id(self, run_id: int) -> None:
        self.run_id = run_id

    def on_predict_start(self) -> None:  # type: ignore[override]
        device_str = 'cuda' if torch.cuda.is_available() else (
            'mps' if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else 'cpu'
        )

        # Initialize components on each rank
        task_group = self.args.task[self.args.task_group]
        self.operator = get_operator(**task_group.operator, device=device_str)
        if self.norm_stats is not None and hasattr(self.operator, 'norm_stats'):
            self.operator.norm_stats = self.norm_stats
        self.sampler = get_sampler(
            **self.args.sampler, mcmc_sampler_config=task_group.mcmc_sampler_config
        )
        self.model = get_model(device=device_str, **self.args.model)

        eval_fn_list = _build_eval_fn_list(
            self.args.eval_fn_list,
            norm_stats=self.norm_stats,
            operator=self.operator,
        )
        self.evaluator = Evaluator(eval_fn_list)

    def predict_step(self, batch: torch.Tensor, batch_idx: int) -> Dict[str, torch.Tensor]:  # type: ignore[override]
        assert self.model is not None and self.operator is not None and self.sampler is not None and self.evaluator is not None

        images = batch.to(self.device)
        # Lightning path receives only tensor batches, not sample indices, so
        # dataPots cannot be loaded here. operator.measure adds noise per config.
        y = self.operator.measure(images)

        x_start = self.sampler.get_start(images.shape[0], self.model)
        samples = self.sampler.sample(
            self.model,
            x_start,
            self.operator,
            y,
            self.evaluator,
            verbose=False,
            record=self.args.save_traj,
            gt=images,
        )

        # sampler.sample may return either samples or (samples, traj) depending on implementation
        if isinstance(samples, tuple) and len(samples) == 2:
            cur_samples, cur_trajs = samples
        else:
            cur_samples = samples
            cur_trajs = None

        # Optional saving per-rank to avoid conflicts
        if self.args.save_samples:
            pil_image_list = tensor_to_pils(cur_samples)
            gt_pil_list = tensor_to_pils(images.cpu())
            image_dir = safe_dir(self.save_root / 'samples')
            base_idx = (self.global_rank if hasattr(self, 'global_rank') else 0) * 1_000_000
            if isinstance(pil_image_list, dict):
                for idx in range(len(pil_image_list["magnitude"])):
                    pil_image_list["magnitude"][idx].save(str(image_dir / 'magnitude_{:07d}_run{:04d}.png'.format(base_idx + idx + batch_idx * len(pil_image_list["magnitude"]), self.run_id)))
                    pil_image_list["phase"][idx].save(str(image_dir / 'phase_{:07d}_run{:04d}.png'.format(base_idx + idx + batch_idx * len(pil_image_list["phase"]), self.run_id)))
            else:
                for idx in range(len(pil_image_list)):
                    image_path = image_dir / '{:07d}_run{:04d}.png'.format(base_idx + idx + batch_idx * len(pil_image_list), self.run_id)
                    pil_image_list[idx].save(str(image_path))
            # Save paired images per-rank
            save_paired_images(gt_pil_list, pil_image_list, self.save_root / 'paired', prefix=f'paired_rank{base_idx+batch_idx}', run_id=self.run_id)

        if self.args.save_traj and cur_trajs is not None:
            traj_dir = safe_dir(self.save_root / 'trajectory')
            x0hat_traj = cur_trajs.tensor_data['x0hat']
            x0y_traj = cur_trajs.tensor_data['x0y']
            xt_traj = cur_trajs.tensor_data['xt']
            cur_resized_y = resize(y, cur_samples, self.args.task[self.args.task_group].operator.name)
            slices = np.linspace(0, len(x0hat_traj) - 1, 10).astype(int)
            slices = np.unique(slices)
            for idx in range(cur_samples.shape[0]):
                if self.args.save_traj_video:
                    video_path = str(traj_dir / '{:07d}_run{:04d}.mp4'.format(idx + batch_idx * cur_samples.shape[0], self.run_id))
                    save_mp4_video(cur_samples[idx], cur_resized_y[idx], x0hat_traj[:, idx], x0y_traj[:, idx], xt_traj[:, idx], video_path)
                selected_traj_grid = torch.cat([x0y_traj[slices, idx], x0hat_traj[slices, idx], xt_traj[slices, idx]], dim=0)
                traj_grid_path = str(traj_dir / '{:07d}_run{:04d}.png'.format(idx + batch_idx * cur_samples.shape[0], self.run_id))
                if _is_complex_tensor(selected_traj_grid):
                    traj_vis = _tensor_to_magnitude(selected_traj_grid).unsqueeze(1)
                    save_image(traj_vis, fp=traj_grid_path, nrow=len(slices))
                else:
                    save_image(selected_traj_grid * 0.5 + 0.5, fp=traj_grid_path, nrow=len(slices))

        # Return tensors for optional aggregation on rank 0
        return {
            'samples': cur_samples.detach().cpu(),
            'images': images.detach().cpu(),
            'y': y.detach().cpu(),
        }


def compute_measurement_diffs(
    full_samples, measurements, gt=None, noise_sigma=None, operator=None
):
    """
    full_samples: [num_runs, B, C, H, W]
    measurements: [B, C, H, W] (or [B, H, W] for operators like phase_retrieval)
    gt:           [B, C, H, W] or None
    operator:     optional; when provided, transforms gt/samples to measurement
                  space before comparison (for operators where measurement shape
                  differs from image shape, e.g. phase_retrieval)

    Note: ``operator(x)`` invokes the forward model only (``__call__``), not
    ``measure()`` — no extra Gaussian noise is applied when forming ``pred_meas``.
    Noise appears in ``measurements`` only if those were built with
    ``operator.measure(gt)`` (simulated sensor). Residuals vs that noisy ``y`` can
    look worse than residuals vs the noise-free forward ``operator(gt)``; see
    ``residual_*_vs_clean_forward`` when ``gt`` and ``operator`` are set.
    """
    B = measurements.shape[0]
    num_runs = full_samples.shape[0]
    # Reduce over all non-batch dims (works for 3D [B,H,W] and 4D [B,C,H,W])
    reduce_dims = list(range(1, measurements.dim()))
    stats = {
        'residual_mse': [],
        'residual_l2_rel': [],
        'residual_std': [],
    }
    if noise_sigma is not None:
        stats['chi2'] = []
    gt_meas_clean = None
    if gt is not None:
        # baseline measurement vs gt (in measurement space)
        with torch.no_grad():
            if operator is not None:
                gt_meas_clean = operator(gt)
                meas_mse = torch.mean((measurements - gt_meas_clean) ** 2, dim=reduce_dims)
            else:
                meas_mse = torch.mean((measurements - gt) ** 2, dim=reduce_dims)
        stats['measurement_mse_vs_gt'] = meas_mse.mean().item()

    if gt_meas_clean is not None:
        stats['residual_mse_vs_clean_forward'] = []
        stats['residual_l2_rel_vs_clean_forward'] = []
        stats['residual_std_vs_clean_forward'] = []
        rd_clean = list(range(1, gt_meas_clean.dim()))

    for r in range(num_runs):
        x_hat = full_samples[r]
        if operator is not None:
            pred_meas = operator(x_hat)
            resid = measurements - pred_meas
        else:
            resid = measurements - x_hat
        mse = (resid**2).mean(dim=reduce_dims)
        l2_rel = (resid.flatten(1).norm(dim=1) / (measurements.flatten(1).norm(dim=1) + 1e-8))
        rstd = resid.flatten(1).std(dim=1)

        stats['residual_mse'].append(mse.mean().item())
        stats['residual_l2_rel'].append(l2_rel.mean().item())
        stats['residual_std'].append(rstd.mean().item())
        if noise_sigma is not None:
            chi2 = ((resid / (noise_sigma + 1e-8))**2).mean(dim=reduce_dims)
            stats['chi2'].append(chi2.mean().item())

        if gt_meas_clean is not None and operator is not None:
            resid_cf = gt_meas_clean - pred_meas
            mse_cf = (resid_cf**2).mean(dim=rd_clean)
            l2_rel_cf = resid_cf.flatten(1).norm(dim=1) / (
                gt_meas_clean.flatten(1).norm(dim=1) + 1e-8
            )
            rstd_cf = resid_cf.flatten(1).std(dim=1)
            stats['residual_mse_vs_clean_forward'].append(mse_cf.mean().item())
            stats['residual_l2_rel_vs_clean_forward'].append(l2_rel_cf.mean().item())
            stats['residual_std_vs_clean_forward'].append(rstd_cf.mean().item())

    return stats


def _norm_grid_to_01(t: torch.Tensor) -> torch.Tensor:
    """Per-image min-max normalize a [N, C, H, W] or [N, H, W] tensor to [0, 1].

    Fourier amplitudes and residuals can span arbitrary positive ranges,
    so a fixed * 0.5 + 0.5 shift produces washed-out or clipped images.
    This normalizes each image independently so every image uses the full
    [0, 1] display range.
    """
    if t.dim() == 3:
        t = t.unsqueeze(1)  # [N, H, W] -> [N, 1, H, W]
    flat = t.flatten(1)
    mn = flat.min(1)[0].view(-1, 1, 1, 1)
    mx = flat.max(1)[0].view(-1, 1, 1, 1)
    return ((t - mn) / (mx - mn + 1e-8)).clamp(0, 1)


def save_residual_grid(full_samples, measurements, out_path, operator=None):
    """Save grid: measurements | predicted measurements | residual.

    Each image is independently normalized to [0, 1] so that Fourier
    amplitudes (non-negative, large dynamic range) display correctly instead
    of being crushed by the fixed * 0.5 + 0.5 shift used for [-1, 1] data.
    """
    x_hat = full_samples[0]
    if operator is not None:
        with torch.no_grad():
            pred_meas = operator(x_hat)
        resid = (measurements - pred_meas).abs()   # absolute residual in |V(q)| amplitude space
        grid = torch.cat([measurements, pred_meas, resid], dim=0)
    else:
        resid = (measurements - x_hat).abs()
        grid = torch.cat([measurements, x_hat, resid], dim=0)

    save_image(_norm_grid_to_01(grid), fp=str(out_path), nrow=measurements.shape[0])


@hydra.main(version_base='1.3', config_path='configs', config_name='default.yaml')
def main(args):
    # fix random seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # MPS is opt-in (`+device=mps`), not auto-selected: older PyTorch builds lacked
    # avg_pool3d on MPS (used by the 3D U-Net); torch 2.13 supports it.
    if args.get('device'):
        device = str(args.device)
    if device == 'cuda' and args.gpu >= 0:
        torch.cuda.set_device(args.gpu)
    print(f'Using device: {device}')

    setproctitle.setproctitle(args.name)
    print(yaml.dump(OmegaConf.to_container(args, resolve=True), indent=4))

    # Resolve output directory and log config once
    os.makedirs(args.save_dir, exist_ok=True)
    save_dir = safe_dir(Path(args.save_dir))
    root = safe_dir(save_dir / args.name)
    with open(str(root / 'config.yaml'), 'w') as file:
        yaml.safe_dump(OmegaConf.to_container(args, resolve=True), file, default_flow_style=False, allow_unicode=True)

    # If Lightning-based distributed sampling is requested and available
    use_lightning = getattr(args, 'use_lightning_sampling', False)
    if use_lightning and pl is not None:
        # Peek at checkpoint for training norm_stats before building dataset
        _peek_model = get_model(device='cpu', **args.model)
        _train_norm_stats = getattr(_peek_model, 'norm_stats', None)
        del _peek_model

        # Build dataset and dataloader — pass checkpoint norm_stats upfront so
        # the dataset skips its own sample scan (_compute_channel_stats) entirely.
        dataset = get_dataset(**args.data, norm_stats=_train_norm_stats)
        total_number = len(dataset)
        num_workers = _env_num_workers(default=4)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(num_workers > 0),
        )

        # Trainer setup
        accelerator, devices, num_nodes, strategy = _choose_accelerator_devices_for_inference()
        wandb_logger = None
        if args.wandb and WandbLogger is not None:
            wandb_logger = WandbLogger(project=args.project_name, name=args.name, log_model=False)

        trainer = pl.Trainer(
            accelerator=accelerator,
            devices=devices,
            num_nodes=num_nodes,
            strategy=strategy,
            logger=wandb_logger,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

        active_norm_stats = getattr(dataset, 'norm_stats', None)
        module = LightningPosteriorSampler(args=args, save_root=root, norm_stats=active_norm_stats)

        # Run multiple sampling passes
        all_runs_samples: List[torch.Tensor] = []
        for r in range(args.num_runs):
            module.set_run_id(r)
            predictions = trainer.predict(module, dataloaders=loader)
            # predictions is a list of dicts per batch; on DDP, aggregated on rank 0
            if predictions is None:
                continue
            batch_samples: List[torch.Tensor] = []
            for out in predictions:
                if isinstance(out, dict) and 'samples' in out:
                    batch_samples.append(out['samples'])
            if batch_samples:
                run_samples = torch.cat(batch_samples, dim=0)
                all_runs_samples.append(run_samples)

        if all_runs_samples:
            full_samples = torch.stack(all_runs_samples, dim=0)
        else:
            full_samples = torch.empty(0)

        # Only perform evaluation on rank 0 (best-effort)
        is_rank0 = int(os.environ.get('LOCAL_RANK', '0')) == 0 or int(os.environ.get('RANK', '0')) == 0
        if full_samples.numel() > 0 and is_rank0:
            # Build ground truth and measurements on rank 0 for evaluation.
            # Load checkpoint norm_stats so measurements are computed in the same
            # physical scale as during training — without this, operator(x) uses
            # normalized data and produces measurements at the wrong amplitude scale.
            _eval_model = get_model(device='cpu', **args.model)
            _eval_norm_stats = getattr(_eval_model, 'norm_stats', None)
            del _eval_model
            if _eval_norm_stats is not None:
                print("[INFO] Lightning eval: using checkpoint norm_stats for dataset/operator")

            dataset_cpu = get_dataset(**args.data, norm_stats=_eval_norm_stats)
            images = dataset_cpu.get_data(len(dataset_cpu), 0).to('cpu')
            task_group = args.task[args.task_group]
            operator = get_operator(**task_group.operator, device='cpu')
            if _eval_norm_stats is not None and hasattr(operator, 'norm_stats'):
                operator.norm_stats = _eval_norm_stats
            y = operator.measure(images)

            eval_fn_list = _build_eval_fn_list(
                args.eval_fn_list,
                norm_stats=_eval_norm_stats,
                operator=operator,
            )
            evaluator = Evaluator(eval_fn_list)

            results = evaluator.report(images, y, full_samples)
            if args.wandb and wandb is not None:
                evaluator.log_wandb(results, args.batch_size)
            markdown_text = evaluator.display(results)
            with open(str(root / 'eval.md'), 'w') as file:
                file.write(markdown_text)
            json.dump(results, open(str(root / 'metrics.json'), 'w'), indent=4)
            print(markdown_text)

            # Log grid results
            # "Row 1: Ground truth (clean/original images)"
            # "Row 2: Measurement (degraded/noisy images)"
            # "Rows 3+: Reconstructions (model outputs, one per run)"
            resized_y = resize(y, images, args.task[args.task_group].operator.name)
            _save_grid_results(images, resized_y, full_samples, root, nrow=len(dataset_cpu), norm_stats=active_norm_stats)

            # Measurement comparison & residual stats (in measurement space)
            measurement_stats = compute_measurement_diffs(
                full_samples, y, gt=images,
                noise_sigma=task_group.operator.get('noise_level', None)
                if isinstance(task_group.operator, dict) else None,
                operator=operator,
            )
            with open(str(root / 'measurement_stats.json'), 'w') as f:
                json.dump(measurement_stats, f, indent=4)

            # Save residual visualization for first run (skip for 5D V-stack)
            if images.dim() != 5:
                save_residual_grid(full_samples, y, root / 'residual_grid.png', operator=operator)

        print(f'finish {args.name}!')
        return

    # =====================
    # Original single-process sampling path
    # =====================
    # Load model first so training norm_stats (if saved in checkpoint) can
    # override the dataset's per-channel stats — keeps U-Net and data in the
    # same normalization space even when test data has a different range.
    model = get_model(device=device, **args.model)
    train_norm_stats = getattr(model, 'norm_stats', None)
    if train_norm_stats is not None:
        print("[INFO] Using training checkpoint norm_stats for dataset normalization")

    # Pass norm_stats upfront so the dataset skips its own sample scan.
    dataset = get_dataset(**args.data, norm_stats=train_norm_stats)

    total_number = len(dataset)
    images = dataset.get_data(total_number, 0).to(device)

    task_group = args.task[args.task_group]
    operator = get_operator(**task_group.operator, device=device)
    active_norm_stats = getattr(dataset, 'norm_stats', None)
    if active_norm_stats is not None and hasattr(operator, 'norm_stats'):
        operator.norm_stats = active_norm_stats
    # Use dataPotsPhaseMagnitude from HDF5 as the true physical measurement y = |V(q)|.
    # dataPotsPhaseMagnitude = |Σ_qz V(q)| = sqrt(Re²+Im²) of the coherent sum,
    # which matches operator(x). dataPots = Σ|V| (incoherent) is NOT the same thing.
    _sigma_meas = getattr(operator, 'sigma', 0.0)
    if hasattr(dataset, 'get_measurements'):
        y = dataset.get_measurements(total_number, sigma=_sigma_meas).to(device)
        _y_source = "dataPots (HDF5)"
    else:
        y = operator.measure(images)
        _y_source = "operator.measure(images)"

    # ── SANITY: compare stored dataPots vs synthetic operator(images) ─────────
    with torch.no_grad():
        _y_synthetic = operator(images)
    _rel = (y - _y_synthetic).norm() / (_y_synthetic.norm() + 1e-8)
    _ns_keys = list(operator.norm_stats.keys()) if operator.norm_stats else 'None'
    print(f"[SANITY] y source : {_y_source}")
    print(f"[SANITY] ||dataPots - operator(images)||_rel = {_rel:.6f}  "
          f"(expected ~0.0 if dataPots == sqrt(Re²+Im²))")
    print(f"[SANITY] operator.norm_stats keys : {_ns_keys}")
    print(f"[SANITY] y_stored    min={y.min():.4g}  max={y.max():.4g}  mean={y.mean():.4g}")
    print(f"[SANITY] y_synthetic min={_y_synthetic.min():.4g}  max={_y_synthetic.max():.4g}  mean={_y_synthetic.mean():.4g}")
    print(f"[SANITY] images      min={images.min():.4f}  max={images.max():.4f}  mean={images.mean():.4f}")
    if operator.norm_stats:
        _ns_display = {k: operator.norm_stats[k] for k in list(operator.norm_stats)[:4]}
        print(f"[SANITY] norm_stats (first 4 keys): {_ns_display}")

    # ── SCALE CORRECTION ─────────────────────────────────────────────────────
    # dataPots (y) and operator(images) (y_synthetic) must be on the same
    # absolute scale or every pixel carries a fixed log-offset that the MCMC
    # can never remove.  dataPots comes from an unnormalized FFT pipeline
    # (scale ∝ 1/(4·Nx·Ny) × FFT × windows × Σ_qz), while operator(images)
    # is the denormalized model output.  If they differ by a constant factor,
    # correct y here so loss(GT) ≈ 0 before any sampling.
    # Operators that set no_scale_correction=True (e.g. ptychography_quantem)
    # provide physically-scaled measurements and must skip this block.
    _skip_scale = getattr(operator, 'no_scale_correction', False)
    if not _skip_scale and _y_source == "dataPots (HDF5)" and _y_synthetic.mean() > 1e-8 and y.mean() > 1e-8:
        _scale_ratio = float((_y_synthetic.mean() / y.mean()).item())
        print(f"[SCALE] y_synthetic.mean / y_stored.mean = {_scale_ratio:.6g}")
        if abs(_scale_ratio - 1.0) > 0.05:
            y = y * _scale_ratio
            print(f"[SCALE] Applied {_scale_ratio:.4f}× correction to dataPots "
                  f"→ y.mean now {y.mean():.4g}  (matches operator output scale)")
        else:
            print(f"[SCALE] Scales already consistent (ratio={_scale_ratio:.4f}), no correction applied")
    elif _skip_scale:
        print("[SCALE] Scale correction skipped (operator.no_scale_correction=True)")
    # ─────────────────────────────────────────────────────────────────────────

    sampler = get_sampler(**task_group.sampler if 'sampler' in task_group else args.sampler,  # robust access
                          mcmc_sampler_config=task_group.mcmc_sampler_config)

    eval_fn_list = _build_eval_fn_list(
        args.eval_fn_list,
        norm_stats=active_norm_stats,
        operator=operator,
    )
    evaluator = Evaluator(eval_fn_list)

    if args.wandb:
        wandb.init(
            project=args.project_name,
            name=args.name,
            config=OmegaConf.to_container(args, resolve=True)
        )

    full_samples = []
    full_trajs = []
    for r in range(args.num_runs):
        print(f'Run: {r}')
        x_start = sampler.get_start(images.shape[0], model)
        samples, trajs = sample_in_batch(
            sampler,
            model,
            x_start,
            operator,
            y,
            evaluator,
            verbose=False,
            record=args.save_traj,
            batch_size=args.batch_size,
            gt=images,
            args=args,
            root=root,
            run_id=r,
        )
        full_samples.append(samples)
        full_trajs.append(trajs)
    full_samples = torch.stack(full_samples, dim=0)

    results = evaluator.report(images, y, full_samples)
    # Measurement comparison & residual stats (in measurement space)
    measurement_stats = compute_measurement_diffs(
        full_samples, y, gt=images,
        noise_sigma=task_group.operator.get('noise_level', None)
        if isinstance(task_group.operator, dict) else None,
        operator=operator,
    )
    with open(str(root / 'measurement_stats.json'), 'w') as f:
        json.dump(measurement_stats, f, indent=4)

    # Save residual visualization for first run (skip for 5D V-stack)
    if images.dim() != 5:
        save_residual_grid(full_samples, y, root / 'residual_grid.png', operator=operator)

    if args.wandb:
        evaluator.log_wandb(results, args.batch_size)
    markdown_text = evaluator.display(results)
    with open(str(root / 'eval.md'), 'w') as file:
        file.write(markdown_text)
    json.dump(results, open(str(root / 'metrics.json'), 'w'), indent=4)
    print(markdown_text)

    if images.dim() == 5:  # 3D V-stack — save z-slice grids per volume
        _save_vstack_slices(images, full_samples, root, norm_stats=active_norm_stats)
    else:
        resized_y = resize(y, images, args.task[args.task_group].operator.name)
        _save_grid_results(images, resized_y, full_samples, root, nrow=total_number, norm_stats=active_norm_stats)

    if args.save_traj_raw_data:
        traj_dir = safe_dir(root / 'trajectory')
        for run, sde_traj in enumerate(full_trajs):
            print(f'saving trajectory run {run}...')
            traj_raw_data = safe_dir(traj_dir / 'raw')
            torch.save(sde_traj, str(traj_raw_data / 'trajectory_run{:04d}.pth'.format(run)))

    if args.eval_fid:
        print('Calculating FID...')
        fid_dir = safe_dir(root / 'fid')
        eval_fn_cmp = get_eval_fn_cmp(evaluator.main_eval_fn_name)
        eval_values = np.array(results[evaluator.main_eval_fn_name]['sample'])
        if eval_fn_cmp == 'min':
            best_idx = np.argmin(eval_values, axis=1)
        elif eval_fn_cmp == 'max':
            best_idx = np.argmax(eval_values, axis=1)
        best_samples = full_samples[best_idx, np.arange(full_samples.shape[1])]
        best_sample_dir = safe_dir(fid_dir / 'best_sample')
        pil_image_list = tensor_to_pils(best_samples)
        if isinstance(pil_image_list, dict):
            for idx in range(len(pil_image_list["magnitude"])):
                pil_image_list["magnitude"][idx].save(str(best_sample_dir / '{:05d}.png'.format(idx)))
        else:
            for idx in range(len(pil_image_list)):
                pil_image_list[idx].save(str(best_sample_dir / '{:05d}.png'.format(idx)))

        fake_dataset = get_dataset(args.data.name, resolution=args.data.resolution, root=str(best_sample_dir))
        real_loader = DataLoader(dataset, batch_size=100, shuffle=False)
        fake_loader = DataLoader(fake_dataset, batch_size=100, shuffle=False)

        fid_score = calculate_fid(real_loader, fake_loader)
        print(f'FID Score: {fid_score.item():.4f}')
        with open(str(fid_dir / 'fid.txt'), 'w') as file:
            file.write(f'FID Score: {fid_score.item():.4f}')
        if args.wandb:
            wandb.log({'FID': fid_score.item()})

    print(f'finish {args.name}!')


if __name__ == '__main__':
    main()
