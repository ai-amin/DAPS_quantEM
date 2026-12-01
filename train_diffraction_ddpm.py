#!/usr/bin/env python3
"""
PyTorch Lightning training for diffraction DDPM.

Supports:
  - VP (legacy): discrete timesteps, epsilon prediction, VP noising.
  - EDM (Karras et al.): log-uniform σ, x_noisy = x0 + σ ε, weighted MSE on denoised x0
    with EDM preconditioning (native match to EDM PF-ODE sampling in DAPS).
"""
import math
import os
from pathlib import Path
from typing import Any, Dict, cast

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.optim as optim
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import (EarlyStopping, LearningRateMonitor,
                                         ModelCheckpoint)
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader

from cores.scheduler import get_diffusion_scheduler
from data import get_dataset
from model.ddpm.unet import create_model
from model.precond import EDMPrecondWrapper


def _cfg_dict(cfg: Any) -> Dict[str, Any]:
    return cast(Dict[str, Any], OmegaConf.to_container(cfg, resolve=True))


def _strip_unet_state_dict(pl_state: Dict[str, Any], precond: str) -> Dict[str, torch.Tensor]:
    """Map Lightning module state_dict -> raw UNet keys for create_model / checkpoints."""
    if precond == 'edm':
        prefix = 'model.model.'
    else:
        prefix = 'model.'
    out: Dict[str, torch.Tensor] = {}
    for k, v in pl_state.items():
        if k.startswith(prefix):
            out[k[len(prefix) :]] = v
    return out


class _EMAWeights(nn.Module):
    """Exponential-moving-average shadow copy of a source module's raw UNet weights.

    Bug fix: the trainer previously had no EMA at all, so `val_loss` and the final
    checkpoint both reflected the raw, per-step-noisy weights. Diffusion/EDM training
    is expected to be evaluated and deployed from EMA weights (Karras et al.) -- without
    it, the loss curve stays visibly noisy even once the model has converged, and short
    fine-tunes (e.g. the 50-step hn_boost run) are especially exposed to a handful of
    aggressive final steps swinging the deployed weights away from a stable average
    (this is the leading explanation for the measured unconditional-generation
    overshoot, ratio=1.568 with unphysical values below the -1.0 normalized floor).

    Buffers (not parameters) so they: (a) never enter the optimizer, (b) move with
    `.to(device)` automatically, (c) are included for free in Lightning's own
    `state_dict()`/`.ckpt` resume mechanism -- no separate resume plumbing needed.
    Built directly from the raw UNet submodule (same object `_load_warm_start` and
    `save_final_checkpoint` already target), so no prefix-stripping is needed to use
    these weights for validation swaps or the final checkpoint.
    """

    def __init__(self, source: nn.Module, decay: float, warmup_steps: int = 0):
        super().__init__()
        self.decay = decay
        # Burn-in (ported from Distributed_3DDM-main/train.py's EMA.step_start_ema):
        # for the first `warmup_steps` REAL optimizer steps, the shadow is reset to
        # exactly match the live weights instead of being blended -- only after that
        # does real exponential averaging start. Without this, the least-converged
        # early steps get baked into the average permanently; irrelevant for a
        # 500-epoch run but material for a short (e.g. 50-step) fine-tune, where
        # early post-warm-start steps are the least trustworthy ones to average in.
        self.warmup_steps = warmup_steps
        self.register_buffer('_step_count', torch.zeros((), dtype=torch.long))
        self._name_map: Dict[str, str] = {}
        for name, tensor in source.state_dict().items():
            safe_name = name.replace('.', '__')
            self.register_buffer(safe_name, tensor.detach().clone())
            self._name_map[name] = safe_name

    @torch.no_grad()
    def update(self, source: nn.Module) -> None:
        sd = source.state_dict()
        in_warmup = bool(self._step_count.item() < self.warmup_steps)
        for name, safe_name in self._name_map.items():
            buf = getattr(self, safe_name)
            cur = sd[name]
            if not buf.is_floating_point():
                buf.copy_(cur)
            elif in_warmup:
                buf.copy_(cur)
            else:
                buf.mul_(self.decay).add_(cur.detach(), alpha=1 - self.decay)
        self._step_count += 1

    def as_state_dict(self) -> Dict[str, torch.Tensor]:
        return {name: getattr(self, safe_name) for name, safe_name in self._name_map.items()}


class _AdaptiveSigmaResampler:
    """Loss-adaptive importance sampler over log(sigma), replacing hn_boost's fixed,
    hand-guessed hn_sigma_center with an automatically-discovered weak region.

    Ported from improved_diffusion.resample.LossSecondMomentResampler -- the actual
    upstream codebase model/ddpm/unet.py was adapted from (Distributed_3DDM-main and
    improved-diffusion, both in ../.. , were reviewed for this). log(sigma) is
    discretized into `n_bins` equal-width bins; a rolling per-bin history of recent
    RAW (unweighted) per-sample MSE tracks where the model is currently worst, and
    bins are sampled proportional to sqrt(mean(recent_loss^2)) instead of a fixed
    guessed center, with a uniform_prob floor and a warm-up (every bin needs
    `history_per_term` observations) before deviating from plain uniform.

    IMPORTANT mathematical distinction from hn_boost: resampling frequency ALONE,
    once importance-corrected (see sample_log_sigma's `importance_correction`), can
    NEVER change the expected objective -- only its estimation variance (this is
    what the upstream resampler is actually for: stable, efficient training of the
    SAME objective, not a deliberate bias). Our diagnosed problem is that the EDM
    weight itself genuinely under-trains high sigma for this data class -- fixing
    that needs a deliberate, uncorrected bias, same as hn_boost_scale, just now
    targeted at whichever bin the loss history says is currently worst (see
    relative_badness) instead of a fixed center.

    Single-process only (no torch.distributed synchronization, unlike the upstream
    class) -- fine for this CPU-only, single-node project. State is plain
    numpy/Python, not a registered buffer, so it does NOT survive a Lightning
    resume -- acceptable for the short, single-shot fine-tune runs this targets;
    would need explicit (de)serialization to support mid-run resume.
    """

    def __init__(self, log_min: float, log_max: float, n_bins: int = 10,
                 history_per_term: int = 10, uniform_prob: float = 0.001):
        self.log_min = log_min
        self.log_max = log_max
        self.n_bins = n_bins
        self.bin_width = (log_max - log_min) / n_bins
        self.history_per_term = history_per_term
        self.uniform_prob = uniform_prob
        self._loss_history = np.zeros((n_bins, history_per_term), dtype=np.float64)
        self._loss_counts = np.zeros(n_bins, dtype=np.int64)

    def _warmed_up(self) -> bool:
        return bool((self._loss_counts == self.history_per_term).all())

    def weights(self) -> np.ndarray:
        if not self._warmed_up():
            return np.ones(self.n_bins, dtype=np.float64) / self.n_bins
        w = np.sqrt(np.mean(self._loss_history ** 2, axis=-1))
        w = w / w.sum()
        w = w * (1 - self.uniform_prob) + self.uniform_prob / self.n_bins
        return w

    def sample_log_sigma(self, batch_size: int, device):
        p = self.weights()
        bin_idx = np.random.choice(self.n_bins, size=(batch_size,), p=p)
        offsets = np.random.rand(batch_size)
        log_sigma_np = self.log_min + (bin_idx + offsets) * self.bin_width
        # Unbiased importance-sampling correction back to the plain-uniform target,
        # same formula as improved_diffusion.resample.ScheduleSampler.sample().
        importance_correction_np = 1.0 / (self.n_bins * p[bin_idx])
        log_sigma = torch.from_numpy(log_sigma_np).float().to(device)
        importance_correction = torch.from_numpy(importance_correction_np).float().to(device)
        return log_sigma, importance_correction, bin_idx

    def relative_badness(self, bin_idx: np.ndarray) -> np.ndarray:
        """>1 for bins currently worse than the cross-bin average, ~1 before warm-up
        (no deliberate boost applied until the history has enough signal to trust)."""
        if not self._warmed_up():
            return np.ones_like(bin_idx, dtype=np.float64)
        scores = np.sqrt(np.mean(self._loss_history ** 2, axis=-1))
        return scores[bin_idx] / (scores.mean() + 1e-12)

    def update_with_losses(self, bin_idx: np.ndarray, losses: np.ndarray) -> None:
        for b, l in zip(bin_idx, losses):
            if self._loss_counts[b] == self.history_per_term:
                self._loss_history[b, :-1] = self._loss_history[b, 1:]
                self._loss_history[b, -1] = l
            else:
                self._loss_history[b, self._loss_counts[b]] = l
                self._loss_counts[b] += 1


class DiffractionDDPM(pl.LightningModule):
    """Lightning module: VP or EDM training for diffraction phase (2ch) data."""

    def __init__(
        self,
        config_path='configs/model/diffraction_ddpm_phase.yaml',
        data_config_path='configs/data/demo-diffraction.yaml',
    ):
        super().__init__()

        base_dir = Path(__file__).resolve().parent
        cfg_path = Path(config_path)
        data_cfg_path = Path(data_config_path)
        if not cfg_path.is_absolute():
            cfg_path = base_dir / cfg_path
        if not data_cfg_path.is_absolute():
            data_cfg_path = base_dir / data_cfg_path

        self.config = OmegaConf.load(str(cfg_path))
        self.data_config = OmegaConf.load(str(data_cfg_path))

        full_cfg = _cfg_dict(self.config)
        model_config = cast(Dict[str, Any], full_cfg['model_config'])

        self.precond_type = str(full_cfg.get('precond', 'vp')).lower()
        sigma_data_cfg = float(full_cfg.get('sigma_data', 0.5))
        train_extra = cast(Dict[str, Any], full_cfg.get('training', {}))
        self.edm_sigma_min = float(train_extra.get('edm_sigma_min', 0.02))
        self.edm_sigma_max = float(train_extra.get('edm_sigma_max', 80.0))
        self.learning_rate = float(train_extra.get('learning_rate', 1e-4))
        self.train_val_split = float(train_extra.get('train_val_split', 0.8))
        self.batch_size = int(train_extra.get('batch_size', 8))
        # High-noise-aware loss weighting (Belardi et al. 2025, "Improving Multislice
        # Electron Ptychography with a Generative Prior"): periodic/crystalline volumetric
        # structure is learned by the model at HIGH noise levels, but the vanilla EDM
        # weight w(sigma)=(sigma^2+sigma_d^2)/(sigma*sigma_d)^2 is flat-to-decreasing at
        # high sigma (it actually diverges at LOW sigma instead). For this data class that
        # under-trains the high-sigma regime needed for unconditional generation to produce
        # plausible lattice structure, even though low-sigma (near-clean) denoising is fine.
        # This adds a multiplicative Gaussian bump in log(sigma) space on top of the
        # existing weight -- a targeted boost, not a replacement, so already-good low-sigma
        # behavior is preserved. Set hn_boost_scale: 0 to fully disable (bit-identical to
        # the original weighting).
        #
        # hn_sample_frac (importance sampling, added after a first smoke test): with plain
        # log-uniform sigma sampling and small batches, most optimizer steps draw ZERO sigma
        # values anywhere near hn_sigma_center, so the reweighting has nothing to act on most
        # of the time -- the observed effect was a step-10 variance spike that decayed back
        # toward collapse by step 30 as luck ran out. Sampling a fraction of each batch's
        # sigma directly from a proposal centered at hn_sigma_center (instead of relying on
        # uniform sampling to land there by chance), with an importance-sampling correction
        # to keep the same target-weighted objective, guarantees every step actually sees the
        # high-noise region instead of hoping for it.
        self.hn_boost_scale = float(train_extra.get('hn_boost_scale', 0.0))
        self.hn_sigma_center = float(train_extra.get('hn_sigma_center', 20.0))
        self.hn_log_sigma_std = float(train_extra.get('hn_log_sigma_std', 1.0))
        self.hn_sample_frac = float(train_extra.get('hn_sample_frac', 0.0))
        # Adaptive alternative to the fixed hn_sigma_center guess above (see
        # _AdaptiveSigmaResampler docstring). Opt-in; mutually exclusive with the
        # fixed-center hn_sample_frac path -- if both are set, adaptive wins.
        # hn_boost_scale (above) is reused as the deliberate-bias magnitude, now
        # applied to whichever bin the loss history says is currently worst.
        self.hn_adaptive = bool(train_extra.get('hn_adaptive', False))
        self.hn_adaptive_bins = int(train_extra.get('hn_adaptive_bins', 10))
        self.hn_history_per_term = int(train_extra.get('hn_history_per_term', 10))
        self.hn_uniform_prob = float(train_extra.get('hn_uniform_prob', 0.001))
        self.warm_start_ckpt = str(train_extra.get('warm_start_ckpt', '') or '')
        # EMA decay for the shadow weight copy (see _EMAWeights). Set ema_decay: 0 to
        # disable and fall back to the pre-fix behavior (raw weights for val + checkpoint).
        self.ema_decay = float(train_extra.get('ema_decay', 0.999))
        self.ema_warmup_steps = int(train_extra.get('ema_warmup_steps', 0))
        # dims=3 selects the volumetric (B, C, Z, Y, X) path; dims=2 keeps the
        # original image behavior bit-identical.
        self.dims = int(model_config.get('dims', 2))

        self._sigma_resampler = None
        if self.precond_type == 'edm' and self.hn_adaptive:
            self._sigma_resampler = _AdaptiveSigmaResampler(
                log_min=math.log(self.edm_sigma_min),
                log_max=math.log(self.edm_sigma_max),
                n_bins=self.hn_adaptive_bins,
                history_per_term=self.hn_history_per_term,
                uniform_prob=self.hn_uniform_prob,
            )

        self.criterion = nn.MSELoss()

        env_workers = (
            os.environ.get('NUM_WORKERS')
            or os.environ.get('SLURM_CPUS_PER_TASK')
        )
        try:
            self.num_workers = max(0, int(env_workers)) if env_workers else 4
        except Exception:
            self.num_workers = 4

        # Load datasets first so we can measure empirical sigma_data before building the model
        self._setup_datasets()
        self.sigma_data = self._compute_sigma_data(n_samples=500, fallback=sigma_data_cfg)
        self._log_sigma_summary()

        # Fresh training: avoid loading old VP weights into run (optional resume uses Lightning ckpt).
        # Strip keys that belong to the training harness (resume_ckpt, checkpoint_dir, etc.) but
        # are not accepted by create_model() / the UNet constructor.
        _UNET_KEYS = {
            'image_size', 'num_channels', 'num_res_blocks', 'channel_mult',
            'learn_sigma', 'class_cond', 'use_checkpoint', 'attention_resolutions',
            'num_heads', 'num_head_channels', 'num_heads_upsample', 'use_scale_shift_norm',
            'dropout', 'resblock_updown', 'use_fp16', 'use_new_attention_order',
            'grayscale', 'in_channels', 'model_path', 'dims',
        }
        model_config_train = {k: v for k, v in model_config.items() if k in _UNET_KEYS}
        model_config_train['model_path'] = ''  # always start fresh; Lightning handles resume

        if self.precond_type == 'edm':
            self.model = EDMPrecondWrapper(
                create_model(**model_config_train),
                sigma_data=self.sigma_data,
                learn_sigma=model_config['learn_sigma'],
                conditional=model_config['class_cond'],
            )
            self.vp_scheduler = None
        else:
            self.model = create_model(**model_config_train)
            self.vp_scheduler = get_diffusion_scheduler('vp', num_steps=1000)

        if self.warm_start_ckpt:
            self._load_warm_start(self.warm_start_ckpt)

        # Raw UNet submodule -- same object _load_warm_start and save_final_checkpoint
        # target -- is what the EMA shadow tracks and what validation is swapped onto.
        self._ema_target = self.model.model if self.precond_type == 'edm' else self.model
        self.ema = (
            _EMAWeights(self._ema_target, self.ema_decay, warmup_steps=self.ema_warmup_steps)
            if self.ema_decay > 0 else None
        )
        self._val_raw_backup: Dict[str, torch.Tensor] = None
        print(f"[ema] {'enabled, decay=' + str(self.ema_decay) + ', warmup_steps=' + str(self.ema_warmup_steps) if self.ema is not None else 'disabled (ema_decay<=0)'}")
        print(f"[sigma-resampler] {'adaptive, bins=' + str(self.hn_adaptive_bins) if self._sigma_resampler is not None else 'disabled (plain log-uniform / fixed hn_sigma_center)'}")

        try:
            self.save_hyperparameters(ignore=['config', 'data_config'])
        except TypeError:
            self.save_hyperparameters()

    def _load_warm_start(self, path: str) -> None:
        """Warm-start the raw U-Net weights from an inference-format checkpoint.

        Distinct from `resume_ckpt` (a Lightning .ckpt with optimizer/scheduler state,
        for continuing an interrupted run of the SAME objective). This loads only the
        model weights from a `ddpm_final.pt`-style checkpoint, so fine-tuning under a
        MODIFIED loss (e.g. hn_boost_scale > 0) starts from fresh optimizer state.
        """
        ckpt_path = Path(path)
        if not ckpt_path.is_absolute():
            ckpt_path = Path(__file__).resolve().parent / ckpt_path
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"warm_start_ckpt not found: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
        raw_state = ckpt['model_state_dict']
        target = self.model.model if self.precond_type == 'edm' else self.model
        target.load_state_dict(raw_state, strict=True)
        print(f'[warm_start] Loaded U-Net weights from {ckpt_path}')

    def _setup_datasets(self):
        data_cfg = _cfg_dict(self.data_config)
        root_val = data_cfg.get('root')
        if isinstance(root_val, str) and root_val:
            root_path = Path(root_val)
            if not root_path.is_absolute():
                data_cfg['root'] = str((Path(__file__).resolve().parent / root_path).resolve())
        full_dataset = get_dataset(**data_cfg)
        self.full_dataset = full_dataset

        n_total = len(full_dataset)
        if n_total == 0:
            raise ValueError(f"Dataset '{data_cfg.get('name')}' is empty.")

        # Full-volume contract: volumes are never padded or cropped to a common
        # depth, so non-uniform Nz cannot be collated into one tensor.
        if getattr(full_dataset, 'nz_uniform', True) is False and self.batch_size > 1:
            raise ValueError(
                f"batch_size={self.batch_size} is invalid: the dataset contains volumes "
                f"with different z-depths {getattr(full_dataset, 'nz_values', '?')}. "
                f"Every training iteration must use one COMPLETE volume at full depth, "
                f"and z-padding/cropping is not permitted. Set batch_size: 1 and raise "
                f"accumulate_grad_batches instead."
            )

        if hasattr(full_dataset, 'shapes'):
            print(f"[data] {n_total} volume(s), full z-depth always used:")
            for path, shape in zip(full_dataset.files, full_dataset.shapes):
                print(f"[data]   {Path(path).name}  (Nz, Ny, Nx) = {shape}")

        # random_split with int(0.8 * 1) == 0 would yield an empty training set.
        train_size = int(self.train_val_split * n_total)
        train_size = max(1, min(train_size, n_total - 1)) if n_total > 1 else n_total
        val_size = n_total - train_size
        if val_size == 0:
            # Single sample: reuse it for validation so Lightning still reports val_loss.
            print("[data] Only one sample available; using it for both train and val.")
            self.train_dataset = full_dataset
            self.val_dataset = full_dataset
        else:
            self.train_dataset, self.val_dataset = torch.utils.data.random_split(
                full_dataset, [train_size, val_size],
                generator=torch.Generator().manual_seed(42),
            )
        print(f"[data] train={len(self.train_dataset)}  val={len(self.val_dataset)}")

    def _log_sigma_summary(self):
        """Report data scale against the training noise range.

        Reporting only: edm_sigma_min/max are deliberately NOT rescaled from
        sigma_data, so the 3D run keeps the existing 2D training-noise behavior.
        """
        s_d = self.sigma_data
        print('=' * 62)
        print('EDM sigma summary (training noise range is NOT auto-rescaled)')
        print('=' * 62)
        print(f"  sigma_data                  = {s_d:.6g}")
        print(f"  edm_sigma_min               = {self.edm_sigma_min:.6g}")
        print(f"  edm_sigma_max               = {self.edm_sigma_max:.6g}")
        if s_d > 0:
            print(f"  edm_sigma_min / sigma_data  = {self.edm_sigma_min / s_d:.6g}")
            print(f"  edm_sigma_max / sigma_data  = {self.edm_sigma_max / s_d:.6g}")
        print('=' * 62)

    def _compute_sigma_data(self, n_samples: int = 500, fallback: float = 0.5) -> float:
        """Empirically estimate sigma_data as the global std of the training set.

        Accumulates count/sum/sum-of-squares per sample instead of stacking, so
        volumes with different Nz can be measured together. For a fixed-shape
        dataset this returns the same value as the previous torch.stack version.
        """
        n = min(n_samples, len(self.train_dataset))
        indices = torch.randperm(len(self.train_dataset), generator=torch.Generator().manual_seed(0))[:n]
        count = 0
        total = 0.0
        total_sq = 0.0
        for i in indices:
            s = self.train_dataset[int(i)].double()
            count += s.numel()
            total += s.sum().item()
            total_sq += (s ** 2).sum().item()
        if count == 0:
            print(f"[sigma_data] Empty training set, using fallback={fallback:.4f}")
            return fallback
        mean = total / count
        std = math.sqrt(max(total_sq / count - mean ** 2, 0.0))
        if not math.isfinite(std) or std <= 0:
            print(f"[sigma_data] Could not compute valid std (got {std}), using fallback={fallback:.4f}")
            return fallback
        print(f"[sigma_data] Empirical std over {n} training samples = {std:.4f}  (config fallback was {fallback:.4f})")
        return std

    def forward(self, x, t_or_sigma):
        """VP: t integer timesteps [B]; EDM: sigma tensor [B]."""
        return self.model(x, t_or_sigma)

    @staticmethod
    def _broadcast(v: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Reshape a per-sample scalar so it broadcasts against ref of any rank.

        (B, 1, 1, 1) for 4D images, (B, 1, 1, 1, 1) for 5D volumes.
        """
        return v.reshape(-1, *([1] * (ref.ndim - 1)))

    def _training_step_vp(self, images: torch.Tensor) -> torch.Tensor:
        t = torch.randint(
            0, self.vp_scheduler.num_steps, (images.shape[0],), device=self.device
        ).long()
        t_norm = t.float() / self.vp_scheduler.num_steps
        scaling = self._broadcast(self.vp_scheduler.get_scaling(t_norm), images)
        sigma = self._broadcast(self.vp_scheduler.get_sigma(t_norm), images)
        noise = torch.randn_like(images)
        noisy = scaling * images + sigma * noise
        pred_noise = self(noisy, t)
        return self.criterion(pred_noise, noise)

    def _training_step_edm(self, images: torch.Tensor) -> torch.Tensor:
        B = images.shape[0]
        log_min = math.log(self.edm_sigma_min)
        log_max = math.log(self.edm_sigma_max)
        # Resampler bookkeeping only during real training -- validation reuses this
        # method (see validation_step) and must stay a clean, unbiased uniform-sigma
        # loss estimate, not steer or be steered by the adaptive sampler's state.
        use_adaptive = self._sigma_resampler is not None and self.training
        bin_idx = None

        if use_adaptive:
            log_sigma, importance_correction, bin_idx = self._sigma_resampler.sample_log_sigma(B, self.device)
        elif self.hn_boost_scale > 0 and self.hn_sample_frac > 0:
            # Mixture proposal: a fraction of the batch is drawn directly from a proposal
            # centered at hn_sigma_center instead of hoping uniform sampling lands there by
            # chance (see __init__ docstring -- this replaces reweight-only, which starved
            # under small batches). Importance-sampling correction below keeps the target
            # objective identical to "sample uniformly, then apply the boosted EDM weight".
            hn_center_log = math.log(self.hn_sigma_center)
            from_hn = torch.rand(B, device=self.device) < self.hn_sample_frac
            log_sigma_uniform = torch.rand(B, device=self.device) * (log_max - log_min) + log_min
            log_sigma_hn = (torch.randn(B, device=self.device) * self.hn_log_sigma_std + hn_center_log).clamp(log_min, log_max)
            log_sigma = torch.where(from_hn, log_sigma_hn, log_sigma_uniform)

            uniform_density = 1.0 / (log_max - log_min)
            normal_density = torch.exp(-0.5 * ((log_sigma - hn_center_log) / self.hn_log_sigma_std) ** 2) \
                / (self.hn_log_sigma_std * math.sqrt(2 * math.pi))
            q_density = (1 - self.hn_sample_frac) * uniform_density + self.hn_sample_frac * normal_density
            importance_correction = uniform_density / q_density.clamp(min=1e-12)
        else:
            log_sigma = torch.rand(B, device=self.device) * (log_max - log_min) + log_min
            importance_correction = None

        sigma = self._broadcast(torch.exp(log_sigma), images)
        noise = torch.randn_like(images)
        x_noisy = images + sigma * noise

        D = self.model(x_noisy, sigma.flatten())
        # EDM loss weight λ(σ) = (σ² + σ_data²) / (σ σ_data)²
        s_d = self.sigma_data
        w = (sigma ** 2 + s_d ** 2) / ((sigma * s_d) ** 2 + 1e-8)
        per_sample_sq_err = ((D - images) ** 2).detach().flatten(1).mean(dim=1)
        if use_adaptive:
            if self.hn_boost_scale > 0:
                # Deliberate bias toward whichever bin the loss history says is
                # currently worst -- see _AdaptiveSigmaResampler docstring for why
                # this can't just be the (unbiased) resampling frequency alone.
                badness = self._sigma_resampler.relative_badness(bin_idx)
                boost = 1.0 + self.hn_boost_scale * torch.from_numpy(badness).float().to(self.device)
                w = w * self._broadcast(boost, images)
            w = w * self._broadcast(importance_correction, images)
            # Bookkeeping uses RAW (unweighted) per-sample MSE, decoupled from the EDM
            # weight above -- otherwise low sigma would always look "worst" purely from
            # w(sigma) diverging there, regardless of true relative difficulty.
            self._sigma_resampler.update_with_losses(bin_idx, per_sample_sq_err.cpu().numpy())
        elif self.hn_boost_scale > 0:
            # Multiplicative Gaussian bump in log(sigma) space -- see __init__ docstring.
            bump = torch.exp(-0.5 * ((log_sigma - math.log(self.hn_sigma_center)) / self.hn_log_sigma_std) ** 2)
            boost = 1.0 + self.hn_boost_scale * self._broadcast(bump, images)
            w = w * boost
            if importance_correction is not None:
                w = w * self._broadcast(importance_correction, images)
        loss = (w * (D - images) ** 2).mean()
        return loss

    def training_step(self, batch, batch_idx):
        images = batch
        if self.precond_type == 'edm':
            loss = self._training_step_edm(images)
        else:
            loss = self._training_step_vp(images)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images = batch
        if self.precond_type == 'edm':
            loss = self._training_step_edm(images)
        else:
            loss = self._training_step_vp(images)
        self.log('val_loss', loss, on_epoch=True, prog_bar=False, sync_dist=True)
        return loss

    def on_before_zero_grad(self, optimizer) -> None:
        """Update the EMA shadow once per REAL optimizer step (Lightning calls this
        after optimizer.step()/before zero_grad(), i.e. after accumulate_grad_batches
        micro-batches have been folded in -- not once per micro-batch)."""
        if self.ema is not None:
            self.ema.update(self._ema_target)

    def on_validation_epoch_start(self) -> None:
        """Evaluate val_loss on EMA weights, not the raw noisy in-training weights --
        this is what was missing before and is the main reason val_loss stayed a flat,
        uninformative noise band instead of tracking real convergence."""
        if self.ema is not None:
            self._val_raw_backup = {k: v.detach().clone() for k, v in self._ema_target.state_dict().items()}
            self._ema_target.load_state_dict(self.ema.as_state_dict(), strict=True)

    def on_validation_epoch_end(self) -> None:
        if self._val_raw_backup is not None:
            self._ema_target.load_state_dict(self._val_raw_backup, strict=True)
            self._val_raw_backup = None

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.learning_rate, betas=(0.9, 0.999), weight_decay=0.0
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.trainer.max_epochs, eta_min=self.learning_rate * 0.1
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch', 'frequency': 1},
        }

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=(self.num_workers > 0),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=(self.num_workers > 0),
        )


def train_with_lightning(config_path=None, data_config_path=None):
    # Require PyTorch Lightning >= 2.0; legacy 1.x API is no longer supported.
    _pl_major = int(pl.__version__.split('.')[0])
    if _pl_major < 2:
        raise RuntimeError(
            f"PyTorch Lightning >= 2.0 is required (found {pl.__version__}). "
            "Please upgrade with `pip install -U 'pytorch-lightning>=2.0'`."
        )

    num_nodes = int(
        os.environ.get('SLURM_JOB_NUM_NODES', os.environ.get('SLURM_NNODES', 1))
    )

    if torch.cuda.is_available():
        accelerator = 'gpu'
        gpus_env = os.environ.get('SLURM_GPUS_ON_NODE') or os.environ.get('SLURM_GPUS_PER_NODE')
        if gpus_env and gpus_env.isdigit():
            devices = int(gpus_env)
        else:
            cvd = os.environ.get('CUDA_VISIBLE_DEVICES')
            devices = len([d for d in cvd.split(',') if d.strip()]) if cvd else 'auto'
    else:
        # MPS is intentionally not used: this U-Net's avg_pool3d downsampling is not
        # implemented on MPS (hard NotImplementedError, confirmed against this PyTorch
        # build) -- same issue found and disabled in posterior_sample.py's device pick.
        accelerator = 'cpu'
        devices = 'auto'

    is_multi = num_nodes > 1 or (isinstance(devices, int) and devices > 1)
    strategy = 'ddp' if is_multi else 'auto'

    kwargs = {}
    if config_path:
        kwargs['config_path'] = config_path
    if data_config_path:
        kwargs['data_config_path'] = data_config_path
    model = DiffractionDDPM(**kwargs)

    top_cfg = cast(Dict[str, Any], OmegaConf.to_container(model.config, resolve=True))
    output_dir = Path(top_cfg.get('checkpoint_dir', 'checkpoints/diffraction_ddpm'))
    output_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = cast(Dict[str, Any], top_cfg['model_config'])
    train_extra_cfg = cast(Dict[str, Any], top_cfg.get('training', {}))
    max_epochs = int(train_extra_cfg.get('max_epochs', 500))
    max_steps_cfg = train_extra_cfg.get('max_steps', None)
    max_steps = int(max_steps_cfg) if max_steps_cfg else -1
    gen_check_every_n_steps = int(train_extra_cfg.get('gen_check_every_n_steps', 0))
    gradient_clip_val = float(train_extra_cfg.get('gradient_clip_val', 1.0))
    # With full-volume training batch_size is often 1, so the effective batch
    # size comes from gradient accumulation rather than from stacking volumes.
    accumulate_grad_batches = int(train_extra_cfg.get('accumulate_grad_batches', 1))
    precision = str(train_extra_cfg.get('precision', 'bf16-mixed'))
    explicit_resume = (model_cfg.get('resume_ckpt') or '').strip()
    if explicit_resume:
        candidate = output_dir / explicit_resume
        resume_path = str(candidate) if candidate.is_file() else None
        if resume_path:
            print(f'[resume] Resuming from {resume_path}')
        else:
            print(f'[resume] Checkpoint not found: {candidate} — starting from scratch')
    else:
        candidate = output_dir / 'last.ckpt'
        resume_path = str(candidate) if candidate.is_file() else None
        if resume_path:
            print(f'[resume] Auto-resuming from {resume_path}')
        else:
            print('[resume] No last.ckpt found — starting from scratch')

    wandb_cfg = cast(Dict[str, Any], top_cfg.get('wandb', {}) or {})
    wandb_mode = os.environ.get('WANDB_MODE', wandb_cfg.get('mode', 'online'))
    wandb_logger = WandbLogger(
        project=wandb_cfg.get('project', 'diffraction-ddpm'),
        name=wandb_cfg.get('name', 'diffraction_ddpm_training'),
        entity=wandb_cfg.get('entity', 'amin-poozesh-university-of-oklahoma'),
        log_model=False,
        mode=wandb_mode,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(output_dir),
        filename='ddpm-{epoch:03d}-{val_loss:.4f}',
        monitor='val_loss',
        mode='min',
        save_top_k=2,
        save_last=True,
    )

    callbacks = [
        checkpoint_callback,
        LearningRateMonitor(logging_interval='step'),
        #EarlyStopping(monitor='val_loss', patience=50, mode='min'),
    ]
    if gen_check_every_n_steps > 0:
        callbacks.append(PeriodicGenCheckCallback(every_n_steps=gen_check_every_n_steps))

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        max_steps=max_steps,
        accelerator=accelerator,
        devices=devices,
        num_nodes=num_nodes,
        strategy=strategy,
        precision=precision,
        gradient_clip_val=gradient_clip_val,
        accumulate_grad_batches=accumulate_grad_batches,
        callbacks=callbacks,
        logger=wandb_logger,
        log_every_n_steps=10,
        enable_progress_bar=True,
        enable_model_summary=True,
        enable_checkpointing=True,
    )
    trainer.fit(model, ckpt_path=resume_path)

    final_path = output_dir / 'ddpm_final.pt'
    save_final_checkpoint(model, final_path)


class PeriodicGenCheckCallback(pl.Callback):
    """Every `every_n_steps` optimizer steps, run a CHEAP unconditional generation
    (pure noise -> reverse-diffusion + renoise, no measurement guidance) directly from
    the in-training EDM wrapper, and report the sample's std against sigma_data (the
    empirical training-data std). No checkpoint I/O -- this queries the live weights.

    Purpose: watch whether hn_boost_scale is closing the gap between conditional
    denoising (already good) and unconditional generation (collapses toward a near-
    constant field, per the debugging session that motivated this fine-tune) without
    waiting for training to finish.
    """

    def __init__(self, every_n_steps: int, annealing_steps: int = 8, diffusion_steps: int = 5):
        super().__init__()
        self.every_n_steps = every_n_steps
        self.annealing_steps = annealing_steps
        self.diffusion_steps = diffusion_steps
        self._last_checked_step = -1

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == 0 or step % self.every_n_steps != 0 or step == self._last_checked_step:
            return
        self._last_checked_step = step
        was_training = pl_module.training
        pl_module.eval()
        try:
            self._run_check(pl_module, step)
        finally:
            if was_training:
                pl_module.train()

    def _run_check(self, pl_module: 'DiffractionDDPM', step: int) -> None:
        from cores.scheduler import DiffusionPFODE, get_diffusion_scheduler

        class _ScoreAdapter(nn.Module):
            """Minimal adapter exposing .score() (DiffusionPFODE's only requirement)
            on top of the raw EDMPrecondWrapper used during training."""

            def __init__(self, edm_wrapper: nn.Module):
                super().__init__()
                self.edm_wrapper = edm_wrapper

            def score(self, x: torch.Tensor, sigma) -> torch.Tensor:
                with torch.no_grad():
                    D = self.edm_wrapper(x, sigma)
                s = sigma if torch.is_tensor(sigma) else torch.tensor(sigma, device=x.device)
                s = s.to(device=x.device, dtype=x.dtype)
                while s.dim() < x.dim():
                    s = s.unsqueeze(-1)
                return (D - x) / (s ** 2)

        adapter = _ScoreAdapter(pl_module.model)
        annealing_scheduler = get_diffusion_scheduler(
            name='edm', num_steps=self.annealing_steps, sigma_max=80, sigma_min=0.1, timestep='poly-7'
        )
        ds = pl_module.full_dataset
        shape = (1, 1, ds.Nz, ds.Ny, ds.Nx)
        gen = torch.Generator(device=pl_module.device).manual_seed(0)
        xt = torch.randn(shape, device=pl_module.device, generator=gen) * annealing_scheduler.get_prior_sigma()

        num_steps = annealing_scheduler.num_steps
        for i in range(num_steps - 1):
            sigma = annealing_scheduler.sigma_steps[i]
            with torch.no_grad():
                dsched = get_diffusion_scheduler(
                    name='edm', num_steps=self.diffusion_steps, sigma_min=0.02, timestep='poly-7', sigma_max=sigma
                )
                pfode = DiffusionPFODE(adapter, dsched, solver='euler')
                x0hat = pfode.sample(xt)
            if i != num_steps - 2:
                xt = x0hat + torch.randn(x0hat.shape, device=x0hat.device, generator=gen) * annealing_scheduler.sigma_steps[i + 1]
            else:
                xt = x0hat

        std = xt.std().item()
        target_std = pl_module.sigma_data
        print(
            f"[gen-check] step={step:5d}  sample_std={std:.4f}  "
            f"target_std(sigma_data)~{target_std:.4f}  ratio={std / max(target_std, 1e-8):.3f}  "
            f"mean={xt.mean().item():.4f}  min={xt.min().item():.4f}  max={xt.max().item():.4f}"
        )


def save_final_checkpoint(model: 'DiffractionDDPM', final_path) -> Dict[str, Any]:
    """Write the inference-ready checkpoint.

    Every key the existing DAPS loader reads (`model_state_dict`, `precond`,
    `sigma_data`, `norm_stats`, `config`, `data_config`) is preserved so 2D
    checkpoints stay backward-compatible. The 3D keys are additive.
    """
    final_path = Path(final_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    inner_raw = _strip_unet_state_dict(model.state_dict(), model.precond_type)
    ema = getattr(model, 'ema', None)
    if ema is not None:
        # Deploy EMA weights (standard diffusion-model practice; damps the kind of
        # short-fine-tune overshoot measured via scripts/check_unconditional_generation.py
        # -- hn_v2's raw final weights gave ratio=1.568 with values below the physical
        # V>=0 floor). Raw weights kept under a separate key for debugging/comparison,
        # not for inference.
        inner = {k: v.clone() for k, v in ema.as_state_dict().items()}
    else:
        inner = inner_raw

    # Unwrap random_split Subset when present to reach the real dataset.
    full_dataset = getattr(model, 'full_dataset', None)
    if full_dataset is None:
        full_dataset = getattr(model.train_dataset, 'dataset', model.train_dataset)
    norm_stats = getattr(full_dataset, 'norm_stats', None)

    model_cfg = cast(Dict[str, Any], _cfg_dict(model.config).get('model_config', {}))
    dims = int(model_cfg.get('dims', 2))

    nz = getattr(full_dataset, 'Nz', None)
    ny = getattr(full_dataset, 'Ny', None)
    nx = getattr(full_dataset, 'Nx', None)
    if dims == 2 and ny is None:
        ny = nx = model_cfg.get('image_size')
    channels = getattr(full_dataset, 'channels', model_cfg.get('in_channels', 1))

    spatial_metadata = getattr(full_dataset, 'spatial_metadata', None)

    payload: Dict[str, Any] = {
        # --- existing keys, unchanged for backward compatibility ---
        # NOTE: as of the EMA fix, 'model_state_dict' holds EMA-averaged weights when
        # EMA is enabled (ema_decay>0), not raw weights -- this is what DAPS/inference
        # loads. Raw weights (pre-EMA) are additionally kept under
        # 'model_state_dict_raw' for debugging/comparison only.
        'model_state_dict': inner,
        'precond': model.precond_type,
        'sigma_data': model.sigma_data,
        'norm_stats': norm_stats,
        'config': model.config,
        'data_config': model.data_config,
        # --- additive keys for reconstructing the 3D model ---
        'model_type': '3d_prior' if dims == 3 else '2d_prior',
        'dims': dims,
        'channels': channels,
        'Nz': nz,
        'Ny': ny,
        'Nx': nx,
        'nz_values': getattr(full_dataset, 'nz_values', None),
        'spatial_metadata': spatial_metadata,
        'model_config': model_cfg,
        'diffusion_config': {
            'precond': model.precond_type,
            'sigma_data': model.sigma_data,
            'edm_sigma_min': model.edm_sigma_min,
            'edm_sigma_max': model.edm_sigma_max,
        },
        'model_state_dict_raw': inner_raw if ema is not None else None,
        'ema_decay': model.ema_decay,
    }
    torch.save(payload, final_path)
    print(f'Saved final model: {final_path} '
          f'(model_type={payload["model_type"]}, dims={dims}, '
          f'precond={model.precond_type}, sigma_data={model.sigma_data:.6g}, '
          f'shape=({channels},{nz},{ny},{nx}), '
          f'weights={"EMA (decay=" + str(model.ema_decay) + ")" if ema is not None else "raw (EMA disabled)"})')
    print(f'  norm_stats={norm_stats}')
    print(f'  spatial_metadata={spatial_metadata}')
    return payload


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train the DAPS diffusion prior (2D images or 3D volumes).')
    parser.add_argument('--config', default=None,
                        help='Model config yaml. Default: configs/model/diffraction_ddpm_phase.yaml. '
                             'For the 3D V prior use configs/model/vstack3d_edm.yaml.')
    parser.add_argument('--data-config', default=None,
                        help='Data config yaml. Default: configs/data/demo-diffraction.yaml. '
                             'For the 3D V prior use configs/data/abtem-vstack.yaml.')
    args = parser.parse_args()
    train_with_lightning(config_path=args.config, data_config_path=args.data_config)
