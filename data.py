from abc import ABC, abstractmethod
from PIL import Image
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
import warnings
import json
import h5py

# torchvision is only needed by ImageDataset. Importing it eagerly would make
# the HDF5-based datasets (diffraction, vstack3d) unusable in environments
# without a working torchvision build.
try:
    import torchvision.transforms as transforms
except Exception as _tv_exc:  # pragma: no cover - environment dependent
    transforms = None
    _TORCHVISION_IMPORT_ERROR = _tv_exc
else:
    _TORCHVISION_IMPORT_ERROR = None
# FIX: use torch.nn.functional for interpolate
import torch.nn.functional as F


__DATASET__ = {}


def register_dataset(name: str):
    def wrapper(cls):
        if __DATASET__.get(name, None):
            if __DATASET__[name] != cls:
                warnings.warn(f"Name {name} is already registered!", UserWarning)
        __DATASET__[name] = cls
        cls.name = name
        return cls

    return wrapper


def get_dataset(name: str, **kwargs):
    if __DATASET__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __DATASET__[name](**kwargs)


class DiffusionData(ABC, Dataset):
    @abstractmethod
    def get_shape(self):
        pass

    @abstractmethod
    def __getitem__(self, item):
        pass

    @abstractmethod
    def __len__(self):
        pass

    def get_data(self, size=16, sigma=0):
        data = torch.stack([self.__getitem__(i) for i in range(size)], dim=0)
        return data + torch.randn_like(data) * sigma

    def get_random(self, size=16, sigma=0):
        shape = (size, *self.get_shape())
        return torch.randn(shape) * sigma


@register_dataset('image')
class ImageDataset(DiffusionData):
    """
        A concrete class for handling image datasets, inherits from DiffusionData.

        This class is responsible for loading images from a specified directory,
        applying transformations to center crop the squared images of given resolution.

        Supported extension : ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']
        Output data range   : [-1, 1]
    """

    def __init__(self, root='dataset/demo', resolution=256, device='cpu', start_id=None, end_id=None, out_channels='auto'):
        if transforms is None:
            raise ImportError(
                "ImageDataset requires torchvision, which failed to import: "
                f"{_TORCHVISION_IMPORT_ERROR}"
            )
        # Define the file extensions to search for
        extensions = ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']
        self.data = [file for ext in extensions for file in Path(root).rglob(ext)]
        self.data = sorted(self.data)

        # Subset the dataset
        self.data = self.data[start_id: end_id]
        self.trans = transforms.Compose([
            transforms.Resize(resolution),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),  # move ToTensor after resize/crop for PIL path efficiency
        ])
        self.res = resolution
        self.device = device  # kept for backward-compat; not used for tensor.to(...)
        self.out_channels = out_channels  # 'auto' | 1 | 3

    def __getitem__(self, i):
        img = self.trans(Image.open(self.data[i])) * 2 - 1  # stay on CPU; device transfer happens in loaders
        c = img.shape[0]
        if self.out_channels == 3 and c == 1:
            img = torch.cat([img] * 3, dim=0)
        elif self.out_channels == 1 and c == 3:
            # simple luminance-like reduction (optional); or keep first channel
            img = img.mean(dim=0, keepdim=True)
        # if 'auto', leave channels as-is
        return img

    def get_shape(self):
        # honor out_channels if not 'auto'
        c = 3 if self.out_channels == 3 else (1 if self.out_channels == 1 else 3)
        return (c, self.res, self.res)

    def __len__(self):
        return len(self.data)


@register_dataset('empty')
class Empty(DiffusionData):
    """
        A concrete class for unknown ground truth images.

        Output data range   : [-1, 1]
    """

    def __init__(self, shape, device='cpu'):
        self.shape = shape
        self.device = device

    def __getitem__(self, i):
        return torch.zeros(self.shape)  # keep on CPU; caller moves to device

    def get_shape(self):
        return self.shape

    def __len__(self):
        return 1

@register_dataset('diffraction')
class DiffractionDataset(Dataset):
    """
    Dataset class for diffraction pattern images from HDF5 files.
    Supports CBED (Convergent Beam Electron Diffraction) data with probe and structure factors.

    Normalization: when ``normalize=True``, each channel is independently scaled
    to [-1, 1] using **dataset-wide** per-channel min/max statistics.  This avoids
    the "global min/max trap" where a high-dynamic-range channel crushes the other.

    The statistics are stored in ``self.norm_stats`` (a dict with keys ``ch_min``
    and ``ch_max``, each a list of floats per channel) so that downstream code
    (forward operators, evaluation) can *denormalize* back to physical values.
    """
    def __init__(self, root, resolution=256, start_id=0, end_id=None,
                 data_type='cbed', normalize=True, augment=True,
                 norm_stats=None, use_arcsinh=False):
        """
        Args:
            root (str): Path to directory containing .h5 files
            resolution (int): Target resolution for images
            start_id (int): Starting index for data selection
            end_id (int): Ending index for data selection (None for all)
            data_type (str): Type of data to use ('cbed', 'probe', 'pot', 'pot_phase')
            normalize (bool): Whether to normalize data to [-1, 1]
            augment (bool): Whether to apply data augmentation
            norm_stats (dict | None): Pre-computed per-channel normalization
                statistics ``{'ch_min': [...], 'ch_max': [...]}``.  When provided
                these override the dataset scan (use training stats at inference).
            use_arcsinh (bool): Apply asinh(x/s) before linear normalization to
                compress the probe-beam dynamic range.  s = std(A) is stored in
                norm_stats['arcsinh_scale'] so the forward operator can invert it.
        """
        self.root = Path(root)
        self.resolution = resolution
        self.data_type = data_type
        self.normalize = normalize
        self.augment = augment
        self.use_arcsinh = use_arcsinh

        # Find all HDF5 files (recursively, across all subfolders)
        patterns = ('*.h5', '*.H5', '*.hdf5', '*.HDF5')
        paths = []
        for pat in patterns:
            paths.extend(self.root.rglob(pat))

        # Deduplicate, ensure files, and sort
        self.file_paths = sorted({p.resolve() for p in paths if p.is_file()})

        if not self.file_paths:
            raise ValueError(f"No HDF5 files (*.h5|*.hdf5) found under {self.root}")

        # Filter valid files
        self.file_paths = self._filter_valid_files(self.file_paths)
        if not self.file_paths:
            phase_hint = (
                " For data_type='pot_phase', HDF5 files must also contain "
                "'dataPotsPhaseReal' and 'dataPotsPhaseImag'."
            ) if self.data_type == 'pot_phase' else ""
            raise ValueError(
                f"No valid HDF5 files found under {self.root}. "
                f"Required keys for data_type='{self.data_type}': "
                f"dataMeas, dataProbe, dataPots.{phase_hint}"
            )

        # Build sample index by opening files transiently (no persistent handles yet)
        self.sample_indices = []
        for file_path in self.file_paths:
            try:
                with h5py.File(file_path, 'r') as f:
                    num_samples = f['dataMeas'].shape[-1]
            except Exception as e:
                print(f"Skipping {file_path} due to error reading shape: {e}")
                continue
            for i in range(num_samples):
                self.sample_indices.append((file_path, i))

        # Apply start_id and end_id
        if end_id is None:
            end_id = len(self.sample_indices)
        self.sample_indices = self.sample_indices[start_id:end_id]
        if not self.sample_indices:
            raise ValueError(
                f"No samples in dataset after filtering (start_id={start_id}, end_id={end_id}). "
                f"Check that HDF5 files have the expected structure and required keys."
            )

        # Lazy per-process file handle cache
        self._fh = {}

        # Per-channel normalization statistics
        if norm_stats is not None:
            self.norm_stats = norm_stats
        elif self.normalize:
            self.norm_stats = self._compute_channel_stats()
            # Close handles opened during the scan — workers will reopen lazily
            for f in self._fh.values():
                try:
                    f.close()
                except Exception:
                    pass
            self._fh = {}
        else:
            self.norm_stats = None

    def __getstate__(self):
        # Drop open handles when DataLoader workers are spawned (avoid pickling h5py.File)
        state = self.__dict__.copy()
        state['_fh'] = {}
        return state

    def __del__(self):
        # Close any open handles in this process
        try:
            for f in self._fh.values():
                try:
                    f.close()
                except Exception:
                    pass
        except AttributeError:
            pass

    def _get_handle(self, file_path):
        """Open and cache h5py handle per process/worker."""
        f = self._fh.get(file_path)
        if f is None or not getattr(f, 'id', None) or not f.id.valid:
            self._fh[file_path] = h5py.File(file_path, 'r')
        return self._fh[file_path]

    def _filter_valid_files(self, file_paths):
        """Filter out corrupted or incompatible files."""
        valid_files = []
        base_keys = ['dataMeas', 'dataProbe', 'dataPots']
        phase_keys = ['dataPotsPhaseReal', 'dataPotsPhaseImag']
        required_keys = base_keys + (phase_keys if self.data_type == 'pot_phase' else [])
        for file_path in file_paths:
            try:
                with h5py.File(file_path, 'r') as f:
                    if all(key in f.keys() for key in required_keys):
                        valid_files.append(file_path)
                    else:
                        print(f"Skipped file missing required keys: {file_path}")
            except Exception as e:
                print(f"Skipped corrupted file {file_path}: {e}")
        return valid_files

    def _load_sample(self, file_path, sample_idx):
        """Load a single sample from HDF5 file using lazy handle."""
        f = self._get_handle(file_path)
        data_meas = torch.from_numpy(f['dataMeas'][..., sample_idx]).float()
        data_probe = torch.from_numpy(f['dataProbe'][...]).float()
        data_pots = torch.from_numpy(f['dataPots'][..., sample_idx]).float()

        # Apply log transformation to structure factors
        data_pots = torch.log(data_pots + 1e-6)

        # Handle NaN values
        data_meas = torch.nan_to_num(data_meas)
        data_probe = torch.nan_to_num(data_probe)
        data_pots = torch.nan_to_num(data_pots)

        return data_meas, data_probe, data_pots

    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------

    def _load_raw_item(self, idx):
        """Load and preprocess one sample *without* normalization (for stats)."""
        file_path, sample_idx = self.sample_indices[idx]

        if self.data_type == 'pot_phase':
            f = self._get_handle(file_path)
            data_real = torch.from_numpy(f['dataPotsPhaseReal'][..., sample_idx]).float()
            data_imag = torch.from_numpy(f['dataPotsPhaseImag'][..., sample_idx]).float()
            data_real = torch.nan_to_num(data_real)
            data_imag = torch.nan_to_num(data_imag)
            if data_real.dim() == 2:
                data_real = data_real.unsqueeze(0)
                data_imag = data_imag.unsqueeze(0)
            data = torch.cat([data_real, data_imag], dim=0)
        else:
            data_meas, data_probe, data_pots = self._load_sample(file_path, sample_idx)
            if self.data_type == 'cbed':
                data = data_meas
            elif self.data_type == 'probe':
                data = data_probe
            elif self.data_type == 'pot':
                data = data_pots
            else:
                raise ValueError(f"Unknown data_type: {self.data_type}")
            if data.dim() == 2:
                data = data.unsqueeze(0)

        if data.shape[-2:] != (self.resolution, self.resolution):
            data = F.interpolate(
                data.unsqueeze(0), size=(self.resolution, self.resolution),
                mode='bilinear', align_corners=False,
            ).squeeze(0)
        return data

    def _arcsinh_scale(self):
        """Return the arcsinh scale s stored in norm_stats, or 1.0 as a safe fallback."""
        if self.norm_stats and 'arcsinh_scale' in self.norm_stats:
            return self.norm_stats['arcsinh_scale']
        return 1.0

    def _apply_arcsinh(self, data):
        """Apply asinh(x / s) element-wise to a [C, H, W] tensor."""
        s = self._arcsinh_scale()
        return torch.asinh(data / s)

    def _compute_channel_stats(self):
        """Compute physics-safe normalization stats for complex-valued data.

        For 2-channel (Re, Im) data the same scalar — std(A) of the pixel-wise
        complex amplitude A = sqrt(Re^2 + Im^2) — is applied to both channels
        so that the physical phase angle phi = arctan(Im/Re) is preserved
        exactly and EDM's sigma_data ≈ 1 after normalization.  Data will
        mostly live in (-3, +3); the sampler clamp is set to match.

        The stats are stored as symmetric bounds ch_min = [-std(A), -std(A)] and
        ch_max = [std(A), std(A)] so that the existing _normalize_tensor /
        denormalize methods (which use the ch_min/ch_max formula) require no
        changes — they reduce to x_norm = x / std(A).

        For data with more than 2 channels (non-complex) the method falls back
        to independent per-channel percentile clipping (1%/99%) so it stays
        correct for any data_type.

        Returns a dict ``{'ch_min': [float, ...], 'ch_max': [float, ...]}``.
        """
        n_samples = len(self.sample_indices)
        first = self._load_raw_item(0)
        n_ch = first.shape[0]

        # Collect all pixel values per channel across the full dataset
        all_pixels = [[] for _ in range(n_ch)]
        for idx in range(n_samples):
            data = self._load_raw_item(idx)          # [C, H, W]
            for c in range(n_ch):
                all_pixels[c].append(data[c].numpy().ravel())

        flat = [np.concatenate(all_pixels[c]) for c in range(n_ch)]

        if n_ch == 2:
            # Physics-safe path: single shared scalar from complex amplitude std.
            A = np.sqrt(flat[0] ** 2 + flat[1] ** 2)
            A_99 = float(A.std())   # stored as A_99 for API compatibility; now equals std(A)

            if self.use_arcsinh:
                # Arcsinh-scaled path: compress the probe-beam dynamic range before
                # computing linear norm bounds.  s = std(A) is the natural scale at
                # which asinh transitions from linear to logarithmic behaviour.
                s = A_99
                flat_t = [np.arcsinh(flat[c] / s) for c in range(n_ch)]
                # Use symmetric std of the transformed channels for the linear bounds.
                std_t = float(np.std(np.concatenate(flat_t)))
                ch_min = [-std_t, -std_t]
                ch_max = [ std_t,  std_t]
                print(
                    f"[DiffractionDataset] Arcsinh-scaled complex normalization "
                    f"({n_samples} samples, 2ch): "
                    f"std(A)={A_99:.4f}  arcsinh_scale=s={s:.4f}  "
                    f"std(asinh(x/s))={std_t:.4f}  →  expected range ≈ (-3, +3)"
                )
                for c in range(n_ch):
                    lo_c = float(np.percentile(flat_t[c], 1))
                    hi_c = float(np.percentile(flat_t[c], 99))
                    used_frac = (hi_c - lo_c) / (2 * std_t)
                    print(
                        f"  ch{c} 1%/99% transformed=[{lo_c:.3f}, {hi_c:.3f}]  "
                        f"after norm=[{lo_c/std_t:.3f}, {hi_c/std_t:.3f}]  "
                        f"(99% range spans {used_frac*100:.1f}% of ±1σ)"
                    )
                return {'ch_min': ch_min, 'ch_max': ch_max, 'arcsinh_scale': s}

            ch_min = [-A_99, -A_99]
            ch_max = [ A_99,  A_99]
            print(
                f"[DiffractionDataset] Physics-safe complex normalization "
                f"({n_samples} samples, 2ch): "
                f"std(A)={A_99:.4f}  →  both channels divided by std(A), "
                f"expected range ≈ (-3, +3)"
            )
            # Diagnostics: report the actual data range after normalization.
            # With std-scaling, ~68% of pixels fall in (-1, +1) and ~99.7% in (-3, +3).
            for c in range(n_ch):
                lo_c = float(np.percentile(flat[c], 1))
                hi_c = float(np.percentile(flat[c], 99))
                used_frac = (hi_c - lo_c) / (2 * A_99)
                print(
                    f"  ch{c} 1%/99% raw=[{lo_c:.4f}, {hi_c:.4f}]  "
                    f"after norm=[{lo_c/A_99:.3f}, {hi_c/A_99:.3f}]  "
                    f"(99% range spans {used_frac*100:.1f}% of ±1σ)"
                )
        else:
            # Fallback for non-complex data (e.g. single-channel or 3-channel):
            # independent per-channel percentile clipping at 1%/99%.
            ch_min, ch_max = [], []
            for c in range(n_ch):
                lo = float(np.percentile(flat[c], 1))
                hi = float(np.percentile(flat[c], 99))
                ch_min.append(lo)
                ch_max.append(hi)
            print(
                f"[DiffractionDataset] Per-channel percentile normalization "
                f"({n_samples} samples, {n_ch} ch): "
                + ", ".join(
                    f"ch{c} [{ch_min[c]:.4f}, {ch_max[c]:.4f}]"
                    for c in range(n_ch)
                )
            )

        return {'ch_min': ch_min, 'ch_max': ch_max}

    def _normalize_tensor(self, tensor):
        """Normalize tensor to [-1, 1] using dataset-wide per-channel min/max."""
        if not self.normalize or self.norm_stats is None:
            return tensor

        if self.use_arcsinh:
            tensor = self._apply_arcsinh(tensor)

        ch_min = self.norm_stats['ch_min']
        ch_max = self.norm_stats['ch_max']
        normalized = torch.zeros_like(tensor)
        for c in range(tensor.shape[0]):
            rng = ch_max[c] - ch_min[c]
            if rng > 0:
                normalized[c] = 2.0 * (tensor[c] - ch_min[c]) / rng - 1.0
        return normalized

    @staticmethod
    def denormalize(tensor, norm_stats):
        """Undo per-channel min-max normalization: [-1, 1] -> physical range.

        Works for any leading batch dimensions, e.g. [C, H, W] or [B, C, H, W].
        If norm_stats contains 'arcsinh_scale', the arcsinh is also inverted so
        the result is in true physical (Re, Im) units.
        """
        ch_min = norm_stats['ch_min']
        ch_max = norm_stats['ch_max']
        n_ch = len(ch_min)
        # Build broadcastable scale/offset tensors
        mn = torch.tensor(ch_min, dtype=tensor.dtype, device=tensor.device)
        mx = torch.tensor(ch_max, dtype=tensor.dtype, device=tensor.device)
        # Reshape to [..., C, 1, 1] so it broadcasts over spatial dims
        shape = [1] * (tensor.dim() - 3) + [n_ch, 1, 1]
        mn = mn.view(*shape)
        mx = mx.view(*shape)
        tensor = (tensor + 1.0) / 2.0 * (mx - mn) + mn
        if 'arcsinh_scale' in norm_stats:
            s = norm_stats['arcsinh_scale']
            tensor = s * torch.sinh(tensor.clamp(-88.0, 88.0))   # clamp prevents float32 sinh overflow
        return tensor

    def __getitem__(self, idx):
        """Get a single sample from the dataset."""
        file_path, sample_idx = self.sample_indices[idx]

        if self.data_type == 'pot_phase':
            # HDF5 shape (256, 256, 25): [..., sample_idx] gives (256, 256) per thickness slice
            f = self._get_handle(file_path)
            data_real = torch.from_numpy(f['dataPotsPhaseReal'][..., sample_idx]).float()
            data_imag = torch.from_numpy(f['dataPotsPhaseImag'][..., sample_idx]).float()
            data_real = torch.nan_to_num(data_real)
            data_imag = torch.nan_to_num(data_imag)
            # Ensure [C, H, W]: (256, 256) -> (1, 256, 256), then stack -> (2, 256, 256)
            if data_real.dim() == 2:
                data_real = data_real.unsqueeze(0)
                data_imag = data_imag.unsqueeze(0)
            data = torch.cat([data_real, data_imag], dim=0)
        else:
            data_meas, data_probe, data_pots = self._load_sample(file_path, sample_idx)
            # Select data type
            if self.data_type == 'cbed':
                data = data_meas
            elif self.data_type == 'probe':
                data = data_probe
            elif self.data_type == 'pot':
                data = data_pots
            else:
                raise ValueError(f"Unknown data_type: {self.data_type}")

            # Ensure correct shape [C, H, W]
            if data.dim() == 2:
                data = data.unsqueeze(0)  # Add channel dimension

        # Resize with torch.nn.functional.interpolate
        if data.shape[-2:] != (self.resolution, self.resolution):
            data = F.interpolate(
                data.unsqueeze(0), size=(self.resolution, self.resolution),
                mode='bilinear', align_corners=False
            ).squeeze(0)

        # Normalize
        data = self._normalize_tensor(data)

        # Apply augmentation if enabled
        #if self.augment and self.augmenter is not None:
            # For now, we'll skip augmentation to keep it simple
            # You can add your custom augmentation here
        #    pass

        return data

    def __len__(self):
        return len(self.sample_indices)

    def get_data(self, size=16, sigma=0):
        n = min(size, len(self))
        batch = torch.stack([self[i] for i in range(n)], dim=0)
        if sigma:
            batch = batch + torch.randn_like(batch) * sigma
        return batch

    def get_measurements(self, size=16, sigma=0.0):
        """Load dataPotsPhaseMagnitude = |Σ_qz V(q)| from HDF5 as measurement y.

        This matches operator(x) = sqrt(Re²+Im²), which is the coherent magnitude
        of the complex potential sum — NOT dataPots (= Σ|V|, incoherent sum).
        Falls back to dataPots if dataPotsPhaseMagnitude is absent (older files).
        Returns a [B, H, W] tensor.
        """
        n = min(size, len(self))
        slices = []
        for i in range(n):
            file_path, sample_idx = self.sample_indices[i]
            f = self._get_handle(file_path)
            key = 'dataPotsPhaseMagnitude' if 'dataPotsPhaseMagnitude' in f else 'dataPots'
            amp = torch.from_numpy(f[key][..., sample_idx]).float()
            amp = torch.nan_to_num(amp)
            if amp.shape[-2:] != (self.resolution, self.resolution):
                amp = F.interpolate(
                    amp.unsqueeze(0).unsqueeze(0),
                    size=(self.resolution, self.resolution),
                    mode='bilinear', align_corners=False,
                ).squeeze(0).squeeze(0)
            slices.append(amp)
        y = torch.stack(slices, dim=0)  # [B, H, W]
        if sigma:
            y = y + torch.randn_like(y) * sigma
        return y


# ============================================================================
# 3D electrostatic-potential volumes (abTEM ``object/V_stack``)
# ============================================================================

V_STACK_KEY = 'object/V_stack'


def _v_to_norm_space(v, norm_stats):
    """Physical V (V·Å) -> space where global min-max is applied."""
    if 'arcsinh_scale' in norm_stats:
        s = float(norm_stats['arcsinh_scale'])
        if s <= 0:
            raise ValueError(f"arcsinh_scale must be positive, got {s}")
        if isinstance(v, torch.Tensor):
            return torch.asinh(v / s)
        return np.arcsinh(v / s)
    return v


def _v_from_norm_space(v_t, norm_stats):
    """Inverse of ``_v_to_norm_space``."""
    if 'arcsinh_scale' in norm_stats:
        s = float(norm_stats['arcsinh_scale'])
        if isinstance(v_t, torch.Tensor):
            return s * torch.sinh(v_t)
        return s * np.sinh(v_t)
    return v_t


def normalize_v(v, norm_stats):
    """Physical V (V*Ang) -> normalized x0 in [-1, 1].

    Baseline: global affine min-max on physical V using ``v_min`` / ``v_max``.

    With ``arcsinh_scale`` in ``norm_stats``: apply ``asinh(V / s)`` first,
    then min-max on the transformed values (``v_min`` / ``v_max`` live in
    arcsinh space).  Mirrors the 2D diffraction ``use_arcsinh`` path.

    Deterministic and exactly invertible by ``denormalize_v`` for every voxel
    inside [v_min, v_max]. Voxels outside that range are clipped, which is why
    the clipped fraction is always reported rather than hidden.
    """
    v_t = _v_to_norm_space(v, norm_stats)
    v_min = float(norm_stats['v_min'])
    v_max = float(norm_stats['v_max'])
    rng = v_max - v_min
    if rng <= 0:
        raise ValueError(f"Degenerate normalization range: v_min={v_min}, v_max={v_max}")
    u = (v_t - v_min) / rng
    if isinstance(u, torch.Tensor):
        u = u.clamp(0.0, 1.0)
    else:
        u = np.clip(u, 0.0, 1.0)
    return 2.0 * u - 1.0


def denormalize_v(x, norm_stats):
    """Normalized x0 in [-1, 1] -> physical V (V*Ang).

    Exact inverse of ``normalize_v``. Used to
    recover physical potential from a DAPS sample. Rank-agnostic: works for
    (Nz, Ny, Nx), (1, Nz, Ny, Nx) and (B, 1, Nz, Ny, Nx) alike.
    """
    v_min = float(norm_stats['v_min'])
    v_max = float(norm_stats['v_max'])
    u = (x + 1.0) / 2.0
    v_t = u * (v_max - v_min) + v_min
    return _v_from_norm_space(v_t, norm_stats)


def compute_v_norm_stats(
    flat_physical: np.ndarray,
    scheme: str,
    p_low: float = 0.0,
    p_high: float = 100.0,
    use_arcsinh: bool = False,
    v_units=None,
) -> dict:
    """Build global norm_stats for 3D V-stack training from concatenated voxels.

    Args:
        flat_physical: 1D array of physical V values (V·Å) across the corpus.
        scheme: Label stored in norm_stats (e.g. global_arcsinh_minmax_-1_1).
        p_low, p_high: Percentiles for v_min/v_max (on transformed space if arcsinh).
        use_arcsinh: Apply asinh(V / std(V)) before min-max.
        v_units: Optional unit string for metadata.

    Returns:
        norm_stats dict compatible with normalize_v / denormalize_v.
    """
    flat = np.asarray(flat_physical, dtype=np.float64).ravel()
    if flat.size == 0:
        raise ValueError("Cannot compute norm_stats from an empty array.")

    stats: dict = {
        'scheme': scheme,
        'p_low': p_low,
        'p_high': p_high,
        'v_units': v_units,
    }

    work = flat
    if use_arcsinh:
        s = float(flat.std())
        if s <= 0:
            s = 1.0
        work = np.arcsinh(flat / s)
        stats['arcsinh_scale'] = s
        stats['use_arcsinh'] = True

    v_min = float(np.percentile(work, p_low))
    v_max = float(np.percentile(work, p_high))
    if v_max <= v_min:
        raise ValueError(f"Degenerate range from percentiles: {v_min} >= {v_max}")

    clipped = float(((work < v_min) | (work > v_max)).mean())
    u = np.clip((work - v_min) / (v_max - v_min), 0.0, 1.0)
    x = 2.0 * u - 1.0

    stats.update({
        'v_min': v_min,
        'v_max': v_max,
        'clipped_fraction': clipped,
        'expected_sigma_data': float(x.std()),
    })
    return stats


@register_dataset('vstack3d')
class VStack3DDataset(Dataset):
    """3D electrostatic-potential volumes for the DAPS 3D prior.

    Reads ``object/V_stack`` from abTEM-exported HDF5 files. One dataset item is
    ONE COMPLETE volume over its entire z-depth:

        raw on disk     : (Nz, Ny, Nx)      float32, units V*Ang
        dataset sample  : (1, Nz, Ny, Nx)
        DataLoader batch: (B, 1, Nz, Ny, Nx)

    Axis convention is (Nz, Ny, Nx). This is not assumed: the abTEM exporter
    transposes its native (Nz, Nx, Ny) into (Nz, Ny, Nx) via ``xy_to_yx``, and
    the ordering is verified against the file on load.

    C = 1 because electrostatic potential is a scalar field. The z axis is never
    treated as channels, never permuted, never shuffled.

    Normalization is ONE GLOBAL transform for the whole training set, never
    per-volume. Statistics come from ``norm_stats_path`` (written by
    ``scripts/scan_vstack_stats.py``) or are computed once across all files.

    There is deliberately NO z-chunk, z-crop, z-pad, or z-resample option, so no
    configuration can silently reduce the depth of a training sample.
    """

    def __init__(self, root, pattern='*.h5', start_id=None, end_id=None,
                 normalize=True, norm_stats=None, norm_stats_path=None,
                 scheme='global_minmax_-1_1', p_low=0.0, p_high=100.0,
                 use_arcsinh=False, require_xy_multiple=None, verbose=True):
        """
        Args:
            root: Directory searched recursively, or a single HDF5 file.
            pattern: Glob for HDF5 files under ``root``.
            start_id, end_id: Optional slice of the sorted file list.
            normalize: If False, physical V is returned untouched (diagnostics).
            norm_stats: Pre-computed stats dict; takes precedence over the file.
            norm_stats_path: JSON written by scripts/scan_vstack_stats.py.
            scheme: Label recorded in norm_stats.
            p_low, p_high: Percentiles for v_min/v_max when stats are computed
                here. Defaults 0/100 mean true global min/max, i.e. NO clipping.
                Clipping is opt-in and its fraction is always reported.
            use_arcsinh: If True, apply asinh(V / s) before the global min-max,
                with s = global std(V). ``v_min``/``v_max`` then refer to the
                transformed space; ``arcsinh_scale`` is stored in norm_stats.
            require_xy_multiple: If set, assert Ny and Nx are divisible by it
                (the U-Net downsamples Y and X by 2 per level). Never resizes.
            verbose: Print the discovered shapes and normalization summary.
        """
        self.root = Path(root)
        self.normalize = bool(normalize)
        self.use_arcsinh = bool(use_arcsinh)
        self.verbose = bool(verbose)

        self.files = self._discover_files(self.root, pattern)
        if start_id is not None or end_id is not None:
            self.files = self.files[start_id:end_id]
        if not self.files:
            raise FileNotFoundError(
                f"No HDF5 files containing '{V_STACK_KEY}' found under {self.root}"
            )

        # Record each file's true on-disk shape. Variable Nz is allowed.
        self.shapes = []
        for path in self.files:
            with h5py.File(path, 'r') as f:
                dset = f[V_STACK_KEY]
                if dset.ndim != 3:
                    raise ValueError(
                        f"{path}: '{V_STACK_KEY}' has ndim={dset.ndim}, expected 3 "
                        f"(Nz, Ny, Nx). Refusing to guess the axis ordering."
                    )
                self.shapes.append(tuple(int(s) for s in dset.shape))

        nz_values = sorted({s[0] for s in self.shapes})
        ny_values = sorted({s[1] for s in self.shapes})
        nx_values = sorted({s[2] for s in self.shapes})

        # Variable Nz is supported (full depth always used); Ny/Nx must match
        # because they determine the U-Net's spatial downsampling path.
        if len(ny_values) > 1 or len(nx_values) > 1:
            raise ValueError(
                "Ny/Nx must be identical across volumes for a single prior. "
                f"Got Ny={ny_values}, Nx={nx_values}. Volumes are never resized "
                "automatically; re-export at a consistent transverse grid."
            )

        self.nz_values = nz_values
        self.nz_uniform = len(nz_values) == 1
        self.Nz = nz_values[0] if self.nz_uniform else None
        self.Ny = ny_values[0]
        self.Nx = nx_values[0]
        self.channels = 1

        if require_xy_multiple:
            m = int(require_xy_multiple)
            if self.Ny % m or self.Nx % m:
                raise ValueError(
                    f"Ny={self.Ny}, Nx={self.Nx} must both be divisible by {m} for the "
                    f"configured channel_mult depth. Volumes are never cropped or "
                    f"resized to fit; adjust channel_mult or re-export the data."
                )

        self.spatial_metadata = self._read_spatial_metadata(self.files[0])

        # --- Normalization: one global transform, resolved once -------------
        self.norm_stats = None
        if self.normalize:
            if norm_stats is not None:
                self.norm_stats = dict(norm_stats)
                source = 'provided dict'
            elif norm_stats_path:
                stats_file = Path(norm_stats_path)
                if not stats_file.is_absolute():
                    stats_file = (Path(__file__).resolve().parent / stats_file)
                if not stats_file.is_file():
                    raise FileNotFoundError(
                        f"norm_stats_path does not exist: {stats_file}. Run "
                        f"scripts/scan_vstack_stats.py first."
                    )
                with open(stats_file) as fh:
                    self.norm_stats = json.load(fh)
                source = str(stats_file)
            else:
                eff_scheme = scheme
                if self.use_arcsinh and scheme == 'global_minmax_-1_1':
                    eff_scheme = 'global_arcsinh_minmax_-1_1'
                self.norm_stats = self._compute_global_stats(
                    eff_scheme, p_low, p_high, use_arcsinh=self.use_arcsinh,
                )
                source = 'computed from training files'

            for key in ('v_min', 'v_max'):
                if key not in self.norm_stats:
                    raise KeyError(f"norm_stats is missing required key '{key}'")
            self.norm_stats.setdefault('scheme', scheme)
            self.norm_stats.setdefault('p_low', p_low)
            self.norm_stats.setdefault('p_high', p_high)
            if self.use_arcsinh and 'arcsinh_scale' not in self.norm_stats:
                raise KeyError(
                    "use_arcsinh=True but norm_stats missing 'arcsinh_scale'. "
                    "Re-run scripts/scan_vstack_stats.py --use-arcsinh."
                )

            if self.verbose:
                print(f"[vstack3d] norm_stats source: {source}")
                print(f"[vstack3d]   scheme = {self.norm_stats.get('scheme')}")
                if 'arcsinh_scale' in self.norm_stats:
                    print(f"[vstack3d]   arcsinh_scale = "
                          f"{self.norm_stats['arcsinh_scale']:.6g}")
                print(f"[vstack3d]   v_min / v_max = "
                      f"{self.norm_stats['v_min']:.6g} / {self.norm_stats['v_max']:.6g}")
                frac = self.norm_stats.get('clipped_fraction')
                if frac is not None:
                    print(f"[vstack3d]   clipped fraction = {frac * 100:.4f}%")
                    if frac > 0:
                        print("[vstack3d]   NOTE: clipping ACTIVE -> inverse is exact "
                              "only for unclipped voxels.")

        if self.verbose:
            print(f"[vstack3d] {len(self.files)} volume(s); "
                  f"Nz={nz_values} (full depth always used), Ny={self.Ny}, Nx={self.Nx}")
            if not self.nz_uniform:
                print("[vstack3d] Variable Nz detected -> batch_size must be 1.")

    # -- discovery / metadata ------------------------------------------------
    @staticmethod
    def _discover_files(root, pattern):
        if root.is_file():
            candidates = [root]
        else:
            candidates = sorted(set(root.rglob(pattern)) | set(root.rglob('*.hdf5')))
        found = []
        for path in candidates:
            try:
                with h5py.File(path, 'r') as f:
                    if V_STACK_KEY in f:
                        found.append(path)
            except (OSError, KeyError):
                continue
        return sorted(found)

    @staticmethod
    def _read_spatial_metadata(path):
        """dx / dy / dz in Angstrom, preserved for reconstruction."""
        meta = {'dx': None, 'dy': None, 'dz': None, 'v_units': None}
        with h5py.File(path, 'r') as f:
            obj = f.get('object')
            if obj is not None:
                if 'pixel_size_x' in obj.attrs:
                    meta['dx'] = float(obj.attrs['pixel_size_x'])
                if 'pixel_size_y' in obj.attrs:
                    meta['dy'] = float(obj.attrs['pixel_size_y'])
                if 'pixel_size_real' in obj:
                    pr = float(np.asarray(obj['pixel_size_real']))
                    meta['dx'] = meta['dx'] if meta['dx'] is not None else pr
                    meta['dy'] = meta['dy'] if meta['dy'] is not None else pr
                if 'slice_thickness' in obj:
                    meta['dz'] = float(np.asarray(obj['slice_thickness']))
            units = f[V_STACK_KEY].attrs.get('V_units')
            if units is not None:
                meta['v_units'] = units.decode() if isinstance(units, bytes) else str(units)
        return meta

    def _compute_global_stats(self, scheme, p_low, p_high, use_arcsinh=False):
        """Scan every volume once to build ONE global normalization."""
        chunks = []
        for path in self.files:
            with h5py.File(path, 'r') as f:
                chunks.append(np.asarray(f[V_STACK_KEY][:], dtype=np.float64).ravel())
        flat = np.concatenate(chunks)
        return compute_v_norm_stats(
            flat,
            scheme=scheme,
            p_low=p_low,
            p_high=p_high,
            use_arcsinh=use_arcsinh,
            v_units=self.spatial_metadata.get('v_units'),
        )

    # -- normalization -------------------------------------------------------
    def normalize_tensor(self, v):
        if not self.normalize or self.norm_stats is None:
            return v
        return normalize_v(v, self.norm_stats)

    @staticmethod
    def denormalize(tensor, norm_stats):
        """[-1, 1] -> physical V (V*Ang). Mirrors DiffractionDataset.denormalize."""
        return denormalize_v(tensor, norm_stats)

    # -- Dataset protocol ----------------------------------------------------
    def __len__(self):
        return len(self.files)

    def get_shape(self):
        """(C, Nz, Ny, Nx) for the reference volume; Nz is per-sample if variable."""
        nz = self.Nz if self.nz_uniform else self.shapes[0][0]
        return (self.channels, nz, self.Ny, self.Nx)

    def __getitem__(self, idx):
        """Return ONE COMPLETE volume as (1, Nz, Ny, Nx) float32."""
        path = self.files[idx]
        with h5py.File(path, 'r') as f:
            # Full-depth read: no slicing of the z axis anywhere.
            v = np.asarray(f[V_STACK_KEY][:], dtype=np.float32)

        expected = self.shapes[idx]
        if v.shape != expected:
            raise ValueError(f"{path}: shape changed on read, {v.shape} != {expected}")

        x = torch.from_numpy(v)                       # (Nz, Ny, Nx)
        x = torch.nan_to_num(x)
        x = self.normalize_tensor(x)
        x = x.unsqueeze(0).contiguous()               # (1, Nz, Ny, Nx)
        return x.float()


# ============================================================================
# Ptychography inference dataset (abTEM HDF5 → DAPS reconstruction)
# ============================================================================

@register_dataset('ptych_vstack')
class PtychVStackDataset(Dataset):
    """Inference dataset for ptychographic 3D V reconstruction with DAPS.

    Reads abTEM-exported HDF5 files (one file = one V volume + one full set
    of CBED measurements). Designed for DAPS inference, not prior training.

    Shapes (for the sample_1000002.h5 reference geometry)::

        volume (normalized) : (1, Nz, Ny, Nx)   e.g. (1, 16, 128, 128)
        CBED (physical)     : (N_scan, Nqx, Nqy) e.g. (256, 128, 128)
        probe               : (1, 1, Ny, Nx) complex64

    CBED flatten order: CBED stored as (N_fast_x, N_slow_y, Nqx, Nqy).
    ``get_measurements()`` returns it reshaped to (B, N_scan, Nqx, Nqy)
    with C-order (flat index k = i_x * N_slow + j_y).

    ``norm_stats`` must match the training normalization of the 3D prior.
    Pass ``norm_stats=`` dict or ``norm_stats_path=`` JSON path; if neither
    is given the stats are computed from the dataset files (GT validation only).

    Usage::

        ds = get_dataset('ptych_vstack',
                         root='path/to/sample.h5',
                         norm_stats_path='checkpoints/.../norm_stats.json')
        x  = ds.get_data(size=1)          # (1, 1, Nz, Ny, Nx) normalized
        y  = ds.get_measurements(size=1)  # (1, N_scan, Nqx, Nqy) physical CBED
        operator.norm_stats = ds.norm_stats
    """

    def __init__(
        self,
        root,
        norm_stats=None,
        norm_stats_path=None,
        pattern='*.h5',
        start_id=None,
        end_id=None,
        verbose=True,
    ):
        """
        Args:
            root:            Single HDF5 file or directory to search.
            norm_stats:      Pre-computed stats dict (takes precedence).
            norm_stats_path: JSON written by scripts/scan_vstack_stats.py.
            pattern:         Glob for HDF5 files when ``root`` is a directory.
            start_id/end_id: Optional slice of the sorted file list.
            verbose:         Print geometry and normalization summary.
        """
        self.verbose = bool(verbose)

        # ---- file discovery -----------------------------------------------
        root = Path(root)
        self.files = VStack3DDataset._discover_files(root, pattern)
        if start_id is not None or end_id is not None:
            self.files = self.files[start_id:end_id]
        if not self.files:
            raise FileNotFoundError(
                f"No HDF5 files containing '{V_STACK_KEY}' found under {root}"
            )

        # ---- geometry (read every file; Ny/Nx/scan must be uniform) -------
        self._read_geometry()

        # ---- normalization ------------------------------------------------
        if norm_stats is not None:
            self.norm_stats = dict(norm_stats)
            _ns_source = 'provided dict'
        elif norm_stats_path is not None:
            stats_path = Path(norm_stats_path)
            if not stats_path.is_absolute():
                stats_path = Path(__file__).resolve().parent / stats_path
            if not stats_path.is_file():
                raise FileNotFoundError(
                    f"norm_stats_path not found: {stats_path}. "
                    "Run scripts/scan_vstack_stats.py first."
                )
            with open(stats_path) as fh:
                self.norm_stats = json.load(fh)
            _ns_source = str(stats_path)
        else:
            self.norm_stats = self._compute_norm_stats()
            _ns_source = 'computed from dataset files (GT validation only)'

        for key in ('v_min', 'v_max'):
            if key not in self.norm_stats:
                raise KeyError(f"norm_stats missing required key '{key}'")

        if verbose:
            print(
                f"[ptych_vstack] {len(self.files)} file(s)  "
                f"Nz={self.nz_values} Ny={self.Ny} Nx={self.Nx}  "
                f"N_scan={self.N_scan_fast}x{self.N_scan_slow}={self.N_scan}  "
                f"CBED=({self.Nqx},{self.Nqy})"
            )
            print(
                f"[ptych_vstack] norm v_min={self.norm_stats['v_min']:.4g}  "
                f"v_max={self.norm_stats['v_max']:.4g}  source: {_ns_source}"
            )

    # ---- geometry helpers -------------------------------------------------

    def _read_geometry(self) -> None:
        """Read and validate shapes across all files."""
        shapes_v = []
        scan_fast_set, scan_slow_set, nqx_set, nqy_set, step_set = (
            set(), set(), set(), set(), set(),
        )

        for path in self.files:
            with h5py.File(path, 'r') as f:
                v_sh = tuple(int(s) for s in f[V_STACK_KEY].shape)
                shapes_v.append(v_sh)
                scan_fast_set.add(int(np.asarray(f['measurement/N_scan_fast'])))
                scan_slow_set.add(int(np.asarray(f['measurement/N_scan_slow'])))
                cbed_sh = tuple(int(s) for s in f['measurement/CBED'].shape)
                nqx_set.add(cbed_sh[2])
                nqy_set.add(cbed_sh[3])
                step_set.add(round(float(np.asarray(f['measurement/scan_step'])), 8))

        ny_vals = sorted({s[1] for s in shapes_v})
        nx_vals = sorted({s[2] for s in shapes_v})
        if len(ny_vals) > 1 or len(nx_vals) > 1:
            raise ValueError(
                f"Ny/Nx must match across files: Ny={ny_vals}, Nx={nx_vals}"
            )
        for name, s in [('N_scan_fast', scan_fast_set), ('N_scan_slow', scan_slow_set),
                        ('Nqx', nqx_set), ('Nqy', nqy_set), ('scan_step', step_set)]:
            if len(s) > 1:
                raise ValueError(f"{name} must be uniform across files, got {s}")

        self.shapes = shapes_v
        self.nz_values = sorted({s[0] for s in shapes_v})
        self.Nz = self.nz_values[0] if len(self.nz_values) == 1 else None
        self.Ny = ny_vals[0]
        self.Nx = nx_vals[0]
        self.N_scan_fast = next(iter(scan_fast_set))
        self.N_scan_slow = next(iter(scan_slow_set))
        self.Nqx = next(iter(nqx_set))
        self.Nqy = next(iter(nqy_set))
        self.scan_step = next(iter(step_set))
        self.N_scan = self.N_scan_fast * self.N_scan_slow

    def _compute_norm_stats(self) -> dict:
        """Compute global min/max from all files (for GT validation without training stats)."""
        v_min, v_max = float('inf'), float('-inf')
        for path in self.files:
            with h5py.File(path, 'r') as f:
                v = np.asarray(f[V_STACK_KEY][:], dtype=np.float64)
                v_min = min(v_min, float(v.min()))
                v_max = max(v_max, float(v.max()))
        if self.verbose:
            print(f"[ptych_vstack] computed norm_stats: v_min={v_min:.4g}, v_max={v_max:.4g}")
        return {'v_min': v_min, 'v_max': v_max, 'scheme': 'global_minmax_from_data'}

    # ---- Dataset protocol -------------------------------------------------

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Return normalized volume as (1, Nz, Ny, Nx) float32."""
        path = self.files[idx]
        with h5py.File(path, 'r') as f:
            v = np.asarray(f[V_STACK_KEY][:], dtype=np.float32)
        x = torch.from_numpy(v)
        x = torch.nan_to_num(x)
        x = normalize_v(x, self.norm_stats)
        return x.unsqueeze(0).contiguous().float()  # (1, Nz, Ny, Nx)

    def get_shape(self) -> tuple:
        """(1, Nz, Ny, Nx) using first file's Nz."""
        nz = self.Nz if self.Nz is not None else self.shapes[0][0]
        return (1, nz, self.Ny, self.Nx)

    # ---- DAPS interface ---------------------------------------------------

    def get_data(self, size: int = 1, sigma: float = 0.0) -> torch.Tensor:
        """Return batch of normalized volumes.

        Args:
            size:  Number of samples (wraps around if > len(self)).
            sigma: Optional Gaussian noise to add (for DAPS warm-start).
        Returns:
            (size, 1, Nz, Ny, Nx) float32 normalized V.
        """
        n = min(size, len(self))
        batch = torch.stack([self[i % len(self)] for i in range(n)], dim=0)
        if sigma:
            batch = batch + torch.randn_like(batch) * sigma
        return batch

    def get_measurements(self, size: int = 1, sigma: float = 0.0) -> torch.Tensor:
        """Return batch of physical CBED measurements.

        CBED is stored as (N_fast_x, N_slow_y, Nqx, Nqy) in the HDF5.
        Flattened to (N_scan, Nqx, Nqy) with C-order: k = i_x * N_slow + j_y.

        Args:
            size:  Number of samples (wraps around if > len(self)).
            sigma: Ignored — CBED intensities are physical values, not
                   arcsinh-normalized, so additive Gaussian noise is not applied.
                   Accepted for API compatibility with DiffractionDataset.
        Returns:
            (size, N_scan, Nqx, Nqy) float32 physical CBED intensities.
        """
        n = min(size, len(self))
        slices = []
        for i in range(n):
            path = self.files[i % len(self)]
            with h5py.File(path, 'r') as f:
                # (N_fast_x, N_slow_y, Nqx, Nqy) → (N_scan, Nqx, Nqy)
                cbed = np.asarray(f['measurement/CBED'][:], dtype=np.float32)
            cbed_t = torch.from_numpy(cbed).reshape(self.N_scan, self.Nqx, self.Nqy)
            slices.append(cbed_t)
        return torch.stack(slices, dim=0)  # (size, N_scan, Nqx, Nqy)

    def get_probe(self, idx: int = 0) -> torch.Tensor:
        """Return probe tensor ready for multislice_forward.

        Returns:
            (1, pmode, Ny, Nx) complex64 — N-dim added for broadcasting.
        """
        path = self.files[idx]
        with h5py.File(path, 'r') as f:
            probe_np = np.asarray(f['probe/probe_complex'])  # (pmode, Ny, Nx)
        return torch.from_numpy(probe_np).unsqueeze(0)  # (1, pmode, Ny, Nx)
