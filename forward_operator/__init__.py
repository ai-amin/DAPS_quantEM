from abc import ABC, abstractmethod
from .resizer import Resizer
from .motionblur.motionblur import Kernel

import torch
import torch.nn as nn
import scipy
import numpy as np
import yaml
import warnings
from torch.autograd import grad

__OPERATOR__ = {}


def register_operator(name: str):
    def wrapper(cls):
        if __OPERATOR__.get(name, None):
            if __OPERATOR__[name] != cls:
                warnings.warn(f"Name {name} is already registered!", UserWarning)
        __OPERATOR__[name] = cls
        cls.name = name
        return cls
    return wrapper


def get_operator(name: str, **kwargs):
    if __OPERATOR__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __OPERATOR__[name](**kwargs)


class Operator(ABC):
    """
    Abstract base class for operators in diffusion processes.

    Attributes:
        sigma (float): Standard deviation of measurement noise.
    """
    def __init__(self, sigma=0.05):
        """
        Initializes the operator with a noise standard deviation.

        Args:
            sigma (float, optional): Measurement noise level. Defaults to 0.05.
        """
        self.sigma = sigma
        self._device = None

    @abstractmethod
    def __call__(self, x):
        """
        Abstract method: apply operator to input data.

        Args:
            x (torch.Tensor): Input data tensor.

        Returns:
            torch.Tensor: Output after applying the operator.
        """
        pass

    def measure(self, x):
        """
        Measures input data by applying the operator and adding Gaussian noise.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Noisy measurement result.
        """
        y0 = self(x)
        return y0 + self.sigma * torch.randn_like(y0)

    def loss(self, x, y):
        """
        Computes squared-error loss between operator output and observed data.

        Args:
            x (torch.Tensor): Input data tensor.
            y (torch.Tensor): Observed measurement tensor.

        Returns:
            torch.Tensor: Loss values (one per sample).
        """
        return ((self(x) - y) ** 2).flatten(1).sum(-1)

    def gradient(self, x, y, return_loss=False):
        """
        Computes gradient of the loss with respect to input x.

        Args:
            x (torch.Tensor): Input tensor requiring gradient.
            y (torch.Tensor): Observed measurements.
            return_loss (bool, optional): If True, returns both gradient and loss. Defaults to False.

        Returns:
            torch.Tensor or tuple: Gradient tensor (and optionally the loss value).
        """
        x_tmp = x.clone().detach().requires_grad_(True)
        loss = self.loss(x_tmp, y).sum()
        x_grad = torch.autograd.grad(loss, x_tmp)[0]
        if return_loss:
            return x_grad, loss
        return x_grad

    def log_likelihood(self, x, y):
        return -self.loss(x, y) / 2 / self.sigma ** 2

    def likelihood(self, x, y):
        return torch.exp(self.log_likelihood(x, y))


# Linear Operator
@register_operator(name='down_sampling')
class DownSampling(Operator):
    def __init__(self, resolution=256, scale_factor=4, device='cuda', sigma=0.05):
        super().__init__(sigma)
        in_shape = [1, 3, resolution, resolution]
        self.down_sample = Resizer(in_shape, 1 / scale_factor).to(device)

    def __call__(self, x):
        return self.down_sample(x)


def random_sq_bbox(img, mask_shape, image_size=256, margin=(16, 16)):
    """Generate a random sqaure mask for inpainting
    """
    B, C, H, W = img.shape
    h, w = mask_shape
    margin_height, margin_width = margin
    maxt = image_size - margin_height - h
    maxl = image_size - margin_width - w

    # bb
    t = np.random.randint(margin_height, maxt)
    l = np.random.randint(margin_width, maxl)

    # make mask
    mask = torch.ones([B, C, H, W], device=img.device)
    mask[..., t:t + h, l:l + w] = 0

    return mask, t, t + h, l, l + w


class mask_generator:
    def __init__(self, mask_type, mask_len_range=None, mask_prob_range=None,
                 image_size=256, margin=(32, 32)):
        """
        (mask_len_range): given in (min, max) tuple.
        Specifies the range of box size in each dimension
        (mask_prob_range): for the case of random masking,
        specify the probability of individual pixels being masked
        """
        assert mask_type in ['box', 'random', 'both', 'extreme']
        self.mask_type = mask_type
        self.mask_len_range = mask_len_range
        self.mask_prob_range = mask_prob_range
        self.image_size = image_size
        self.margin = margin

    def _retrieve_box(self, img):
        l, h = self.mask_len_range
        l, h = int(l), int(h)
        mask_h = np.random.randint(l, h)
        mask_w = np.random.randint(l, h)
        mask, t, tl, w, wh = random_sq_bbox(img,
                                            mask_shape=(mask_h, mask_w),
                                            image_size=self.image_size,
                                            margin=self.margin)
        return mask, t, tl, w, wh

    def _retrieve_random(self, img):
        total = self.image_size ** 2
        # random pixel sampling
        l, h = self.mask_prob_range
        prob = np.random.uniform(l, h)
        mask_vec = torch.ones([1, self.image_size * self.image_size])
        samples = np.random.choice(self.image_size * self.image_size, int(total * prob), replace=False)
        mask_vec[:, samples] = 0
        mask_b = mask_vec.view(1, self.image_size, self.image_size)
        mask_b = mask_b.repeat(3, 1, 1)
        mask = torch.ones_like(img, device=img.device)
        mask[:, ...] = mask_b
        return mask

    def __call__(self, img):
        if self.mask_type == 'random':
            mask = self._retrieve_random(img)
            return mask
        elif self.mask_type == 'box':
            mask, t, th, w, wl = self._retrieve_box(img)
            return mask
        elif self.mask_type == 'extreme':
            mask, t, th, w, wl = self._retrieve_box(img)
            mask = 1. - mask
            return mask


@register_operator(name='inpainting')
class Inpainting(Operator):
    def __init__(self, mask_type, mask_len_range=None, mask_prob_range=None, resolution=256, device='cuda',
                 sigma=0.05):
        super().__init__(sigma)
        self.mask_gen = mask_generator(mask_type, mask_len_range, mask_prob_range, resolution)
        self.mask = None  # [B, 1, H, W]

    def __call__(self, x):
        if self.mask is None:
            self.mask = self.mask_gen(x)
            self.mask = self.mask[0:1, 0:1, :, :]
        return x * self.mask


class Blurkernel(nn.Module):
    def __init__(self, blur_type='gaussian', kernel_size=31, std=3.0, device=None):
        super().__init__()
        self.blur_type = blur_type
        self.kernel_size = kernel_size
        self.std = std
        self.device = device
        self.seq = nn.Sequential(
            nn.ReflectionPad2d(self.kernel_size // 2),
            nn.Conv2d(3, 3, self.kernel_size, stride=1, padding=0, bias=False, groups=3)
        )

        self.weights_init()

    def forward(self, x):
        return self.seq(x)

    def weights_init(self):
        if self.blur_type == "gaussian":
            n = np.zeros((self.kernel_size, self.kernel_size))
            n[self.kernel_size // 2, self.kernel_size // 2] = 1
            k = scipy.ndimage.gaussian_filter(n, sigma=self.std)
            k = torch.from_numpy(k)
            self.k = k
            for name, f in self.named_parameters():
                f.data.copy_(k)
        elif self.blur_type == "motion":
            k = Kernel(size=(self.kernel_size, self.kernel_size), intensity=self.std).kernelMatrix
            k = torch.from_numpy(k)
            self.k = k
            for name, f in self.named_parameters():
                f.data.copy_(k)

    def update_weights(self, k):
        if not torch.is_tensor(k):
            k = torch.from_numpy(k).to(self.device)
        for name, f in self.named_parameters():
            f.data.copy_(k)

    def get_kernel(self):
        return self.k


@register_operator(name='gaussian_blur')
class GaussianBlur(Operator):
    def __init__(self, kernel_size, intensity, device='cuda', sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.kernel_size = kernel_size
        self.conv = Blurkernel(blur_type='gaussian',
                               kernel_size=kernel_size,
                               std=intensity,
                               device=device).to(device)
        self.kernel = self.conv.get_kernel()
        self.conv.update_weights(self.kernel.type(torch.float32))
        self.conv.requires_grad_(False)

    def __call__(self, data):
        return self.conv(data)


@register_operator(name='motion_blur')
class MotionBlur(Operator):
    def __init__(self, kernel_size, intensity, device='cuda', sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.kernel_size = kernel_size
        self.conv = Blurkernel(blur_type='motion',
                               kernel_size=kernel_size,
                               std=intensity,
                               device=device).to(device)  # should we keep this device term?

        self.kernel = Kernel(size=(kernel_size, kernel_size), intensity=intensity)
        kernel = torch.tensor(self.kernel.kernelMatrix, dtype=torch.float32)
        self.conv.update_weights(kernel)
        self.conv.requires_grad_(False)

    def __call__(self, data):
        # A^T * A
        return self.conv(data)


# Non-linear Operator
@register_operator(name='phase_retrieval')
class PhaseRetrieval(Operator):
    """Phase-retrieval forward model for reciprocal-space data: V(q) -> |V(q)|.

    Input x is the complex scattering potential V(q) stored as [Re, Im] channels
    (already in reciprocal / Fourier space).  The measurement is the amplitude
    |V(q)| = sqrt(Re² + Im²) — no FFT is applied.

    When ``norm_stats`` is set the operator *denormalizes* the U-Net's [-1, 1]
    output back to physical V(q) values before computing the amplitude, ensuring
    that measurement ``y`` and ``operator(x_hat)`` live in the same physical
    amplitude space and making MCMC data-consistency well-posed.

    If ``norm_stats`` is ``None`` the operator works in whatever space the
    input already lives in (backward-compatible).
    """

    def __init__(
        self, oversample=0.0, resolution=256, sigma=0.05, device=None
    ):
        super().__init__(sigma)
        # oversample/pad not used for reciprocal-space data (kept in signature for config compat)
        self.device = device
        self.norm_stats = None  # set externally after construction

    def _to_physical(self, x):
        """Undo normalization to recover physical [Re, Im] values.

        Inverts the full normalization pipeline used during training:
          1. Linear [-1, 1] → arcsinh-space (always present)
          2. arcsinh inverse: s * sinh(x) → physical Re, Im  (only when arcsinh was used)
        """
        if self.norm_stats is None:
            import warnings
            warnings.warn(
                "PhaseRetrieval: norm_stats not set; amplitude computed from potentially normalized data.",
                UserWarning, stacklevel=3,
            )
            return x
        ch_min = self.norm_stats['ch_min']
        ch_max = self.norm_stats['ch_max']
        n_ch = len(ch_min)
        mn = torch.tensor(ch_min, dtype=x.dtype, device=x.device).view(1, n_ch, 1, 1)
        mx = torch.tensor(ch_max, dtype=x.dtype, device=x.device).view(1, n_ch, 1, 1)
        x = (x + 1.0) / 2.0 * (mx - mn) + mn   # undo linear norm → arcsinh space
        if 'arcsinh_scale' in self.norm_stats:
            s = self.norm_stats['arcsinh_scale']
            x = s * torch.sinh(x.clamp(-88.0, 88.0))   # clamp prevents float32 sinh overflow at high σ
        return x

    def __call__(self, x):
        x = self._to_physical(x)
        # clamp before squaring so float32 doesn't overflow when xt is noisy (σ >> 1)
        x = x.clamp(-1e19, 1e19)
        amplitude = torch.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2)   # [B, H, W]
        return amplitude

    def loss(self, x, y):
        """
        Log-amplitude loss for diffraction patterns.
        Compresses dynamic range so MCMC cares about high-frequency structure
        (atomic spots) rather than the dominant DC peak.
        Per-pixel mean keeps gradient magnitude independent of image/padding size,
        so tau in MCMCSampler is calibrated to gradient scale rather than pixel count.
        """
        pred = self(x)
        eps = 1e-6
        log_pred = torch.log(pred.clamp(min=0.0) + eps)
        log_y = torch.log(y.clamp(min=0.0) + eps)
        return ((log_pred - log_y) ** 2).flatten(1).mean(-1)

    def gradient(self, x, y, return_loss=False):
        """
        Gradient of per-pixel mean log-amplitude loss.
        nan_to_num guards against NaN/inf from log or sinh numerical edge cases.
        max_data_term in MCMCSampler clamps the data term after tau scaling.
        """
        x_tmp = x.clone().detach().requires_grad_(True)
        loss = self.loss(x_tmp, y).sum()
        x_grad = torch.autograd.grad(loss, x_tmp)[0]
        x_grad = torch.nan_to_num(x_grad, nan=0.0, posinf=0.0, neginf=0.0)
        if return_loss:
            return x_grad, loss
        return x_grad


@register_operator(name='nonlinear_blur')
class NonlinearBlur(Operator):
    def __init__(self, opt_yml_path, device='cuda', sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.blur_model = self.prepare_nonlinear_blur_model(opt_yml_path)
        self.blur_model.requires_grad_(False)

        np.random.seed(0)
        kernel_np = np.random.randn(1, 512, 2, 2) * 1.2
        random_kernel = (torch.from_numpy(kernel_np)).float().to(self.device)
        self.random_kernel = random_kernel

    def prepare_nonlinear_blur_model(self, opt_yml_path):
        from .bkse.models.kernel_encoding.kernel_wizard import KernelWizard

        with open(opt_yml_path, "r") as f:
            opt = yaml.safe_load(f)["KernelWizard"]
            model_path = opt["pretrained"]
        blur_model = KernelWizard(opt)
        blur_model.eval()
        blur_model.load_state_dict(torch.load(model_path))
        blur_model = blur_model.to(self.device)
        self.random_kernel = torch.randn(1, 512, 2, 2).to(self.device) * 1.2
        return blur_model

    def call_old(self, data):
        # random_kernel = torch.randn(1, 512, 2, 2).to(self.device) * 1.2
        data = (data + 1.0) / 2.0  # [-1, 1] -> [0, 1]
        blurred = []
        for i in range(data.shape[0]):
            single_blurred = self.blur_model.adaptKernel(data[i:i + 1], kernel=self.random_kernel)
            blurred.append(single_blurred)
        blurred = torch.cat(blurred, dim=0)
        blurred = (blurred * 2.0 - 1.0).clamp(-1, 1)  # [0, 1] -> [-1, 1]
        return blurred

    def __call__(self, data):
        data = (data + 1.0) / 2.0  # [-1, 1] -> [0, 1]

        random_kernel = self.random_kernel.repeat(data.shape[0], 1, 1, 1)
        blurred = self.blur_model.adaptKernel(data, kernel=random_kernel)
        blurred = (blurred * 2.0 - 1.0).clamp(-1, 1)  # [0, 1] -> [-1, 1]

        # blurred = []
        # for i in range(data.shape[0]):
        #     single_blurred = self.blur_model.adaptKernel(data[i:i + 1], kernel=self.random_kernel)
        #     blurred.append(single_blurred)
        # blurred = torch.cat(blurred, dim=0)
        # blurred = (blurred * 2.0 - 1.0).clamp(-1, 1)  # [0, 1] -> [-1, 1]
        return blurred


@register_operator(name='high_dynamic_range')
class HighDynamicRange(Operator):
    def __init__(self, device='cuda', scale=2, sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.scale = scale

    def __call__(self, data):
        return torch.clip((data * self.scale), -1, 1)


class LatentWrapper(Operator):
    def __init__(self, op, model):
        super().__init__(sigma=op.sigma)
        self.op = op
        self.model = model

    def __call__(self, x):
        decoded = self.model.decode(x)
        return self.op(decoded)


    def loss(self, pred, observation):
        decoded = self.model.decode(pred)
        return self.op.loss(decoded.float(), observation)

    def gradient(self, pred, observation, return_loss=False):
        pred_tmp = pred.clone().detach().requires_grad_(True)
        loss = self.loss(pred_tmp, observation).sum()
        pred_grad = grad(loss, pred_tmp)[0]
        pred_grad = pred_grad.to(pred.dtype)
        # clip the gradient
        pred_grad = torch.clamp(pred_grad, -1, 1)
        if return_loss:
            return pred_grad, loss
        else:
            return pred_grad

@register_operator(name='gaussian_noise')
class GaussianNoise(Operator):
    """Additive Gaussian noise operator for denoising tasks."""
    def __init__(self, noise_level=0.1, device='cuda', sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.noise_level = noise_level

    def __call__(self, data):
        noise = torch.randn_like(data) * self.noise_level
        return (data + noise).clamp(-1, 1)

@register_operator(name='poisson_noise')
class PoissonNoise(Operator):
    """Signal-dependent Poisson noise operator for denoising tasks."""
    def __init__(self, noise_level=0.1, device='cuda', sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.noise_level = noise_level

    def __call__(self, data):
        data_01 = (data + 1.0) / 2.0
        scale = 1.0 / max(self.noise_level, 1e-6)
        lam = torch.clamp(data_01, min=1e-6) * scale
        # Fallback to CPU on MPS for torch.poisson
        if lam.device.type == 'mps':
            poisson = torch.poisson(lam.cpu()).to(lam.device)
        else:
            poisson = torch.poisson(lam)
        noisy = poisson / scale
        return (noisy * 2.0 - 1.0).clamp(-1, 1)

@register_operator(name='mixed_noise')
class MixedNoise(Operator):
    """Combines Gaussian and Poisson noise for realistic diffraction patterns."""

    def __init__(self, gaussian_level=0.05, poisson_level=0.1, device='cuda',
                 sigma=0.05):
        super().__init__(sigma)
        self.device = device
        self.gaussian_level = gaussian_level
        self.poisson_level = poisson_level

    def __call__(self, data):
        """Apply mixed Gaussian + Poisson noise to data."""
        data_01 = (data + 1.0) / 2.0

        # Gaussian noise
        gaussian_noise = torch.randn_like(data_01) * self.gaussian_level

        # Poisson noise (signal-dependent)
        poisson_std = self.poisson_level * torch.sqrt(torch.clamp(data_01, min=1e-6))
        poisson_noise = torch.randn_like(data_01) * poisson_std

        # Combine noises
        total_noise = gaussian_noise + poisson_noise
        noisy_data_01 = data_01 + total_noise

        # Convert back to [-1, 1] range
        noisy_data = (noisy_data_01 * 2.0 - 1.0).clamp(-1, 1)
        return noisy_data

    def loss(self, x, y):
        """Compute loss for mixed noise."""
        x_01 = (x + 1.0) / 2.0
        y_01 = (y + 1.0) / 2.0

        # Gaussian component
        gaussian_loss = 0.5 * ((x_01 - y_01) / self.gaussian_level).pow(2)

        # Poisson component
        eps = 1e-8
        x_safe = torch.clamp(x_01, min=eps)
        poisson_loss = x_safe - y_01 * torch.log(x_safe)

        # Combined loss
        total_loss = gaussian_loss + poisson_loss
        return total_loss.flatten(1).sum(-1)

    def gradient(self, x, y, return_loss=False):
        """Compute gradient for mixed noise."""
        x_01 = (x + 1.0) / 2.0
        y_01 = (y + 1.0) / 2.0

        # Gaussian gradient
        gaussian_grad = (x_01 - y_01) / (self.gaussian_level ** 2)

        # Poisson gradient
        eps = 1e-8
        x_safe = torch.clamp(x_01, min=eps)
        poisson_grad = 1.0 - y_01 / x_safe

        # Combined gradient
        total_grad = gaussian_grad + poisson_grad
        grad = total_grad * 0.5  # Scale for [-1, 1] range

        if return_loss:
            loss = self.loss(x, y)
            return grad, loss
        return grad


@register_operator(name='speckle_noise')
class SpeckleNoise(Operator):
    """
    Multiplicative speckle noise operator for radar, ultrasound, and microscopy imaging.

    Speckle noise follows the model: I_noisy = I_clean * (1 + n_speckle)
    where n_speckle is typically Gamma-distributed noise.
    """

    def __init__(self, noise_level=0.2, noise_type='gamma', device='cuda', sigma=0.05):
        """
        Initialize speckle noise operator.

        Args:
            noise_level (float): Intensity of speckle noise (0.1-0.5 typical)
            noise_type (str): Type of speckle noise ('gamma', 'rayleigh', 'uniform')
            device (str): Device to run on
            sigma (float): Measurement noise level
        """
        super().__init__(sigma)
        # Handle device gracefully - use CPU if CUDA not available
        if device == 'cuda' and not torch.cuda.is_available():
            device = 'cpu'
        self.device = device
        self._device = device  # Store for noise generation
        self.noise_level = noise_level
        self.noise_type = noise_type

        # Validate noise type
        if noise_type not in ['gamma', 'rayleigh', 'uniform']:
            raise ValueError(f"Unknown noise_type: {noise_type}. Must be 'gamma', 'rayleigh', or 'uniform'")

    def _generate_speckle_noise(self, shape, noise_type):
        """Generate speckle noise based on the specified type."""
        if noise_type == 'gamma':
            # Gamma-distributed speckle (most common in radar)
            # Shape parameter = 1/noise_level^2, scale = noise_level^2
            shape_param = 1.0 / (self.noise_level ** 2)
            scale_param = self.noise_level ** 2

            # Generate Gamma noise and subtract 1 to center around 0
            gamma_noise = torch.distributions.Gamma(shape_param, 1.0/scale_param).sample(shape)
            speckle = gamma_noise - 1.0

        elif noise_type == 'rayleigh':
            # Rayleigh-distributed speckle (common in ultrasound)
            # Scale parameter = noise_level / sqrt(2)
            scale = self.noise_level / np.sqrt(2)
            # Generate Rayleigh noise manually: sqrt(-2*log(U)) * scale
            # where U is uniform [0,1]
            uniform_samples = torch.rand(shape)
            # Avoid log(0) by adding small epsilon
            uniform_samples = torch.clamp(uniform_samples, min=1e-8, max=1.0)
            rayleigh_noise = torch.sqrt(-2 * torch.log(uniform_samples)) * scale
            speckle = rayleigh_noise - scale * np.sqrt(np.pi / 2)  # Center around 0

        elif noise_type == 'uniform':
            # Uniform-distributed speckle (simpler model)
            # Uniform in [-noise_level, noise_level]
            speckle = torch.rand(shape) * 2 * self.noise_level - self.noise_level

        # Handle device placement more gracefully
        if hasattr(self, '_device') and self._device:
            return speckle.to(self._device)
        return speckle

    def __call__(self, data):
        """
        Apply speckle noise to input data.

        Args:
            data (torch.Tensor): Input data in [-1, 1] range

        Returns:
            torch.Tensor: Data with speckle noise applied
        """
        # Convert to [0, 1] range for noise application
        data_01 = (data + 1.0) / 2.0

        # Generate speckle noise
        speckle = self._generate_speckle_noise(data.shape, self.noise_type)

        # Apply multiplicative speckle noise
        # I_noisy = I_clean * (1 + n_speckle)
        noisy_data_01 = data_01 * (1.0 + speckle)

        # Ensure non-negative values
        noisy_data_01 = torch.clamp(noisy_data_01, min=0.0)

        # Convert back to [-1, 1] range
        noisy_data = (noisy_data_01 * 2.0 - 1.0).clamp(-1, 1)

        return noisy_data

    def loss(self, x, y):
        """
        Compute loss for speckle noise denoising.
        Uses a robust loss that accounts for multiplicative nature of speckle.
        """
        x_01 = (x + 1.0) / 2.0
        y_01 = (y + 1.0) / 2.0

        # Avoid division by zero
        eps = 1e-8
        x_safe = torch.clamp(x_01, min=eps)
        y_safe = torch.clamp(y_01, min=eps)

        # Speckle-aware loss: penalize both additive and multiplicative differences
        # Multiplicative component: log(x/y) - accounts for speckle's multiplicative nature
        multiplicative_loss = torch.log(x_safe / y_safe).pow(2)

        # Additive component: (x-y)^2 - standard L2 loss
        additive_loss = (x_01 - y_01).pow(2)

        # Combined loss with weighting
        total_loss = multiplicative_loss + 0.1 * additive_loss

        return total_loss.flatten(1).sum(-1)

    def gradient(self, x, y, return_loss=False):
        """
        Compute gradient for speckle noise denoising.
        """
        x_01 = (x + 1.0) / 2.0
        y_01 = (y + 1.0) / 2.0

        # Avoid division by zero
        eps = 1e-8
        x_safe = torch.clamp(x_01, min=eps)
        y_safe = torch.clamp(y_01, min=eps)

        # Multiplicative gradient: 2 * log(x/y) / x
        multiplicative_grad = 2.0 * torch.log(x_safe / y_safe) / x_safe

        # Additive gradient: 2 * (x - y)
        additive_grad = 2.0 * (x_01 - y_01)

        # Combined gradient
        total_grad = multiplicative_grad + 0.1 * additive_grad

        # Scale for [-1, 1] range
        grad = total_grad * 0.5

        if return_loss:
            loss = self.loss(x, y)
            return grad, loss
        return grad

    def measure(self, x):
        """
        Override measure method to add measurement noise after speckle noise.
        """
        # Apply speckle noise first
        speckled = self(x)

        # Then add measurement noise
        measurement_noise = self.sigma * torch.randn_like(speckled)
        return speckled + measurement_noise


# ---------------------------------------------------------------------------
# Ptychography operator (quantem-based multislice, periodic object)
# Imported last to avoid circular imports; Operator/register_operator are
# already defined above at this point in the execution of __init__.py.
# ---------------------------------------------------------------------------
try:
    from .ptychography_quantem import PtychographyQuantem  # noqa: F401
except ImportError as _quantem_err:
    import warnings
    warnings.warn(
        f"PtychographyQuantem not loaded ({_quantem_err}). "
        "Install quantem: pip install quantem==0.1.9",
        ImportWarning,
        stacklevel=1,
    )
