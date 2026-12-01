"""Multislice ptychography forward operator built on quantem.

Registered as ``ptychography_quantem``.

Physics:
    T_z = bandlimit(exp(i * sigma_interaction * V_z))   (2/3 abTEM antialias)
    psi_exit = T_Nz · H · ... · T_1 · probe              (paraxial Fresnel, x antialias)
    CBED = fftshift(|FFT_ortho(psi_exit)|²)

quantem conventions (forward model checked by scripts/verify_ptych_forward.py):
    - Periodic object: ``_set_patch_indices`` with zero padding and roi == object
      shape wraps with ``% obj_shape``, i.e. an integer periodic roll.
    - Patches are corner-centered at round(pos); the fractional remainder shifts
      the probe (``ProbePixelated.forward``), so the abTEM center-peaked probe is
      ifftshifted to the corner.
    - quantem has no antialias aperture; it is applied to the propagators and
      to the complex transmission here.  The complex T (not the potential) is
      passed to ``_get_obj_patches`` so band-limiting happens after exp().
    - ``estimate_intensities`` is corner-centered and (row=y, col=x); output is
      fftshifted and transposed to the stored (Nqx, Nqy) convention.

Input to operator:  normalized V in [-1, 1], shape (B, 1, Nz, Ny, Nx)
Output of operator: predicted CBED intensities, shape (B, N_scan, Nqx, Nqy)

Naming disambiguation:
    self.sigma_interaction  — physics parameter, 8.638e-4 1/(V·Å)
    self.sigma              — DAPS noise level (Operator base), ~0.05
"""
from __future__ import annotations

from types import SimpleNamespace

import h5py
import numpy as np
import torch
from quantem.diffractive_imaging.dataset_models import PtychographyDatasetBase
from quantem.diffractive_imaging.object_models import ObjectBase
from quantem.diffractive_imaging.probe_models import ProbePixelated
from quantem.diffractive_imaging.ptychography_base import PtychographyBase

from . import Operator, register_operator
from data import denormalize_v

# Relativistic inversion of lambda(E), used only for files without beam_energy_kV
_HC_EV_ANG = 12398.419843
_MC2_EV = 510998.95


@register_operator("ptychography_quantem")
class PtychographyQuantem(Operator):
    """Multislice ptychography forward operator (quantem backend), periodic object.

    Usage::

        operator = get_operator("ptychography_quantem",
                                h5_path="path/to/sample.h5",
                                device="cpu")
        operator.norm_stats = dataset.norm_stats   # required before __call__
        pred = operator(x)                         # (B, N_scan, Nqx, Nqy)
        loss = operator.loss(x, y)                 # (B,)
        grad = operator.gradient(x, y)             # same shape as x
    """

    # CBED measurements are physical intensities on the same scale as operator output,
    # so the arcsinh scale-correction in posterior_sample.py must be skipped.
    no_scale_correction: bool = True

    def __init__(
        self,
        h5_path: str,
        device: str = "cpu",
        sigma: float = 0.05,
        scan_chunk: int = 32,
        loss_type: str = "ce",
        intensity_floor: float = 1e-10,
    ) -> None:
        """
        Args:
            h5_path:    Path to the abTEM-exported HDF5 file.
            device:     Torch device for physics tensors ('cpu', 'cuda', 'mps').
            sigma:      DAPS measurement noise level (not the physics sigma).
            scan_chunk: Scan positions processed per forward chunk.
            loss_type:  'ce' (per-frame cross-entropy), 'l1' (amplitude L1), or
                        'l2' (log-amplitude MSE).
            intensity_floor: Constant added to every predicted pixel. It is negligible
                        for 'ce' and 'l1' but sets the dark-pixel floor of the 'l2' log
                        loss (~66% of pixels), so the tuned tau values assume 1e-10.
        """
        super().__init__(sigma)
        self.h5_path = str(h5_path)
        self.device = device
        self.scan_chunk = int(scan_chunk)
        self.loss_type = str(loss_type).lower()
        self.intensity_floor = float(intensity_floor)
        if self.loss_type not in ("ce", "l1", "l2", "l2_int"):
            raise ValueError(f"loss_type must be 'ce', 'l1', 'l2', or 'l2_int', got {loss_type!r}")
        self.norm_stats: dict | None = None  # set externally

        # Physics tensors — created on first call, stored on the compute device
        self._probe_model: ProbePixelated | None = None
        self._propagators: torch.Tensor | None = None   # (Nz-1, Ny, Nx) complex64
        self._antialias: torch.Tensor | None = None     # (Ny, Nx) float32
        self._patch_indices: torch.Tensor | None = None  # (N_scan, Ny, Nx) int32
        self._frac_positions: torch.Tensor | None = None  # (N_scan, 2) float32
        self._device_key: str = ""

        self._load_metadata(h5_path)

    # ------------------------------------------------------------------
    # Initialization helpers
    # ------------------------------------------------------------------

    def _load_metadata(self, h5_path: str) -> None:
        """Read scalar physics parameters from HDF5. No tensor creation."""
        with h5py.File(h5_path, "r") as f:
            self.Nz, self.Ny, self.Nx = (int(s) for s in f["object/V_stack"].shape)
            self.pixel_size = float(np.asarray(f["object/pixel_size_real"]))       # Å
            self.slice_thickness = float(np.asarray(f["object/slice_thickness"]))  # Å
            self.sigma_interaction = float(np.asarray(f["microscope/sigma_interaction"]))
            self.wavelength = float(np.asarray(f["microscope/wavelength"]))       # Å
            if "microscope/beam_energy_kV" in f:
                self.energy_eV = float(np.asarray(f["microscope/beam_energy_kV"])) * 1e3
            else:
                pc = _HC_EV_ANG / self.wavelength
                self.energy_eV = float(np.sqrt(_MC2_EV**2 + pc**2) - _MC2_EV)
            self.N_scan_fast = int(np.asarray(f["measurement/N_scan_fast"]))  # fast = x
            self.N_scan_slow = int(np.asarray(f["measurement/N_scan_slow"]))  # slow = y
            self.scan_step = float(np.asarray(f["measurement/scan_step"]))    # Å
            cbed_s = tuple(int(s) for s in f["measurement/CBED"].shape)
            self.Nqx, self.Nqy = cbed_s[2], cbed_s[3]
            self._probe_np = np.asarray(f["probe/probe_complex"])  # (pmode, Ny, Nx)

        if (self.Nqx, self.Nqy) != (self.Nx, self.Ny):
            raise ValueError(
                f"Detector {self.Nqx}x{self.Nqy} must match object {self.Nx}x{self.Ny}; "
                "the periodic quantem operator uses roi == object shape."
            )
        self.N_scan = self.N_scan_fast * self.N_scan_slow

        # Centered GridScan convention: start = (cell_size - fov) / 2
        fov_x_ang = self.N_scan_fast * self.scan_step
        fov_y_ang = self.N_scan_slow * self.scan_step
        self._start_x_px = (self.Nx * self.pixel_size - fov_x_ang) / 2.0 / self.pixel_size
        self._start_y_px = (self.Ny * self.pixel_size - fov_y_ang) / 2.0 / self.pixel_size
        self._step_px = self.scan_step / self.pixel_size

        print(
            f"[PtychographyQuantem] V=({self.Nz},{self.Ny},{self.Nx})  "
            f"sigma_phys={self.sigma_interaction:.4e}  "
            f"E={self.energy_eV / 1e3:.1f} kV  dx={self.pixel_size:.4f} Å"
        )
        print(
            f"[PtychographyQuantem] scan={self.N_scan_fast}x{self.N_scan_slow}"
            f"={self.N_scan}  step={self.scan_step:.3f} Å ({self._step_px:.4f} px)  "
            f"start=({self._start_x_px:.2f},{self._start_y_px:.2f}) px"
        )

    def _ensure_initialized(self, device: torch.device) -> None:
        """Build all physics tensors on *device*. Called once per device."""
        dev_key = str(device)
        if self._device_key == dev_key:
            return
        # quantem's validator accepts "mps" but not "mps:0"
        quantem_device = "mps" if device.type == "mps" else dev_key

        # Probe: unit total intensity (abTEM PixelatedDetector convention, sum(CBED) ≈ 1),
        # moved from abTEM's center peak to quantem's corner convention.
        probe_t = torch.from_numpy(self._probe_np.copy())
        probe_sq_sum = (probe_t.abs() ** 2).sum()
        if probe_sq_sum < 1e-30:
            raise ValueError("Probe has zero or near-zero total intensity.")
        probe_t = torch.fft.ifftshift(probe_t / probe_sq_sum.sqrt(), dim=(-2, -1))
        self._probe_model = ProbePixelated.from_array(
            probe_t, probe_params={"energy": self.energy_eV}, device=quantem_device
        )
        self._probe_model._probe.requires_grad_(False)

        # abTEM antialias aperture: 2/3 cutoff with a narrow cosine taper
        ky, kx = torch.meshgrid(
            torch.fft.fftfreq(self.Ny, d=self.pixel_size, device=device),
            torch.fft.fftfreq(self.Nx, d=self.pixel_size, device=device),
            indexing="ij",
        )
        radius = torch.sqrt(kx.square() + ky.square())
        cutoff = 0.6666666 / self.pixel_size / 2.0
        taper = 0.01 / self.pixel_size
        aperture = torch.ones_like(radius)
        transition = radius > (cutoff - taper)
        aperture[transition] = 0.5 * (
            1.0 + torch.cos(torch.pi * (radius[transition] - cutoff + taper) / taper)
        )
        aperture[radius > cutoff] = 0.0
        self._antialias = aperture

        # quantem paraxial propagators (one per slice gap), band-limited
        if self.Nz > 1:
            props = self._probe_model._compute_propagator_arrays(
                (self.pixel_size, self.pixel_size),
                self.Nz,
                np.full(self.Nz - 1, self.slice_thickness),
            )
            self._propagators = (props * aperture).to(torch.complex64)
        else:
            self._propagators = None

        # Scan positions (row=y, col=x) in object pixels; k = i_x * N_slow + j_y
        k = torch.arange(self.N_scan, device=device)
        i_x = k // self.N_scan_slow
        j_y = k % self.N_scan_slow
        positions = torch.stack(
            [
                self._start_y_px + j_y.float() * self._step_px,
                self._start_x_px + i_x.float() * self._step_px,
            ],
            dim=1,
        )

        # quantem's periodic patch gather. With zero padding the "full" object is
        # exactly (Ny, Nx), so `% obj_shape` wraps the patch around the cell.
        shim = SimpleNamespace(
            scan_positions_px=positions,
            roi_shape=np.array([self.Ny, self.Nx]),
            device=device,
            _obj_shape_full_2d=lambda pad: np.array([self.Ny, self.Nx]),
        )
        PtychographyDatasetBase._set_patch_indices(shim, (0, 0))
        self._patch_indices = shim._patch_indices
        self._frac_positions = positions - torch.round(positions)

        self._device_key = dev_key
        print(
            f"[PtychographyQuantem] tensors on '{dev_key}'  "
            f"probe={list(self._probe_model.probe.shape)}  "
            f"props={list(self._propagators.shape) if self._propagators is not None else None}"
        )

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Normalized V → predicted CBED.

        Args:
            x: (B, 1, Nz, Ny, Nx) float32, normalized V in [-1, 1].
        Returns:
            (B, N_scan, Nqx, Nqy) float32 predicted CBED intensities.
        """
        if self.norm_stats is None:
            raise RuntimeError(
                "norm_stats not set. Call:  operator.norm_stats = dataset.norm_stats"
            )
        self._ensure_initialized(x.device)
        V_phys = denormalize_v(x[:, 0], self.norm_stats)  # (B, Nz, Ny, Nx)
        return torch.stack([self._forward_single(V_phys[b]) for b in range(x.shape[0])])

    def _forward_single(self, V_phys: torch.Tensor) -> torch.Tensor:
        """Multislice forward for one volume, chunked over scan positions.

        Args:
            V_phys: (Nz, Ny, Nx) float32, physical potential in V·Å.
        Returns:
            (N_scan, Nqx, Nqy) float32 diffraction intensities.
        """
        # Band-limited complex transmission, built once per volume
        transmission = torch.polar(torch.ones_like(V_phys), self.sigma_interaction * V_phys)
        transmission = torch.fft.ifft2(torch.fft.fft2(transmission) * self._antialias)

        dp_list = []
        for start in range(0, self.N_scan, self.scan_chunk):
            sl = slice(start, start + self.scan_chunk)
            obj_patches = ObjectBase._get_obj_patches(
                None, transmission, self._patch_indices[sl]
            )  # (Nz, n, Ny, Nx)
            psi = self._probe_model.forward(self._frac_positions[sl])  # (pmode, n, Ny, Nx)

            # Per-slice (1, n, Ny, Nx) views: with pmode == 1 they match psi's shape
            # exactly, so the multiply's backward needs no broadcast reduction (a
            # complex sum over the size-1 probe axis is ~10x the whole chunk on MPS).
            # unbind (not obj_patches[s]) avoids a full-size zero grad per slice.
            slices = torch.unbind(obj_patches.unsqueeze(1), dim=0)

            # Same recursion as PtychographyBase.overlap_projection, without
            # storing every propagated probe (not needed under autograd).
            psi = slices[0] * psi
            for s in range(1, len(slices)):  # input depth may be < file Nz
                psi = torch.fft.ifft2(torch.fft.fft2(psi) * self._propagators[s - 1])
                psi = slices[s] * psi

            dp = PtychographyBase.estimate_intensities(None, psi)  # (n, Ny, Nx) corner
            dp = torch.fft.fftshift(dp, dim=(-2, -1)) + self.intensity_floor
            dp_list.append(dp.transpose(-2, -1))  # (row=y, col=x) → stored (Nqx, Nqy)

        return torch.cat(dp_list, dim=0)

    # ------------------------------------------------------------------
    # Loss and gradient
    # ------------------------------------------------------------------

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Dispatches to the loss selected by self.loss_type ('ce', 'l1', or 'l2').

        Args:
            x: (B, 1, Nz, Ny, Nx) normalized V.
            y: (B, N_scan, Nqx, Nqy) measured CBED intensities.
        Returns:
            (B,) per-sample losses.
        """
        pred = self(x).clamp(min=0.0)
        meas = y.clamp(min=0.0)
        eps = 1e-12
        if self.loss_type == "l1":
            # Amplitude L1 (Cam et al. 2025)
            amp_pred = torch.sqrt(pred + eps)
            amp_meas = torch.sqrt(meas + eps)
            return (amp_pred - amp_meas).abs().flatten(1).mean(-1)
        if self.loss_type == "l2":
            # Log-amplitude MSE (PhaseRetrieval pattern)
            log_amp_pred = torch.log(torch.sqrt(pred + eps) + eps)
            log_amp_meas = torch.log(torch.sqrt(meas + eps) + eps)
            return (log_amp_pred - log_amp_meas).pow(2).flatten(1).mean(-1)
        if self.loss_type == "l2_int":
            # Plain squared error on intensities (the DPS data term)
            return (pred - meas).pow(2).flatten(1).mean(-1)
        # Per-frame cross-entropy on intensities normalized to distributions
        p = pred / (pred.sum(dim=(-2, -1), keepdim=True) + eps)
        q = meas / (meas.sum(dim=(-2, -1), keepdim=True) + eps)
        return (-(q * torch.log(p + eps)).sum(dim=(-2, -1))).mean(dim=1)

    def gradient(self, x: torch.Tensor, y: torch.Tensor, return_loss: bool = False):
        """+∇_x loss as required by MCMCSampler.score_fn() (which negates it).

        Args:
            x: (B, 1, Nz, Ny, Nx) normalized V.
            y: (B, N_scan, Nqx, Nqy) measured CBED intensities.
            return_loss: If True, also return the scalar total loss.
        Returns:
            Gradient tensor (same shape as x), and optionally the scalar loss.
        """
        x_tmp = x.clone().detach().requires_grad_(True)
        loss = self.loss(x_tmp, y).sum()
        x_grad = torch.autograd.grad(loss, x_tmp)[0]
        x_grad = torch.nan_to_num(x_grad, nan=0.0, posinf=0.0, neginf=0.0)
        if return_loss:
            return x_grad, loss
        return x_grad
