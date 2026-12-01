"""Opt-in depth (z) regularizer wrapper around any Operator, additive-only --
the base operator and cores/mcmc.py are both untouched.

Wraps a base operator so that loss()/gradient() include lambda * R(x) in addition
to the physics loss; __call__() stays pure physics (CBED prediction unaffected,
so phys_res metrics computed via operator(x) are not touched by this wrapper).
MCMCSampler (cores/mcmc.py:79) calls operator.gradient(), so the penalty enters
the DAPS data_term automatically: data_term = -grad(loss_data + lambda*R)/tau^2.

Calibration confirms these
penalties are invariant to z-flip and often *prefer* shifted/flipped volumes over
the true one -- they cannot fix the rigid shift/flip ambiguity documented in the
depth-ambiguity findings. They CAN penalize non-rigid/scrambled depth error. Use
only on materials diagnosed as non-shift-type by the shift/flip-aligned-correlation
check before trusting a positive result here.
"""
import torch
import torch.nn.functional as F

from data import denormalize_v


def gaussian_blur_z(v, kernel_size=5, std=1.0):
    """Normalized 1D Gaussian blur along dim 1 (z) of (B, Nz, Ny, Nx), replicate-padded.
    conv2d on a (B, 1, Nz, Ny*Nx) view: conv3d gives wrong results on MPS."""
    n = torch.arange(kernel_size, dtype=v.dtype, device=v.device) - (kernel_size - 1) / 2
    k = torch.exp(-0.5 * (n / std) ** 2)
    k = (k / k.sum()).view(1, 1, kernel_size, 1)
    B, Nz, Ny, Nx = v.shape
    t = v.reshape(B, 1, Nz, Ny * Nx)
    pad = kernel_size - 1
    t = F.pad(t, (0, 0, pad // 2, pad - pad // 2), mode='replicate')
    return F.conv2d(t, k).reshape(B, Nz, Ny, Nx)


class DepthRegularizedOperator:
    """Physics operator + lambda * R(x). __call__ stays pure physics."""

    def __init__(self, base, kind='tvz_huber', lam=0.0, space='normalized',
                 blur_std=1.0, blur_ks=5, huber_delta=0.05):
        self.base = base
        self.kind = kind
        self.lam = float(lam)
        self.space = space
        self.blur_std = blur_std
        self.blur_ks = blur_ks
        self.huber_delta = huber_delta

    def __getattr__(self, name):
        # delegate anything not defined here (norm_stats, sigma_interaction, ...) to base
        return getattr(self.base, name)

    def __call__(self, x):
        return self.base(x)

    def penalty(self, x):
        v = x[:, 0]  # (B, Nz, Ny, Nx), normalized space
        if self.space == 'phase':
            # regularize the physical phase sigma_interaction * V, not raw V.
            # sigma_interaction is only set on the base operator after its first __call__.
            v = self.base.sigma_interaction * denormalize_v(v, self.base.norm_stats)
        if self.kind in ('tvz_l2', 'tvz_huber'):
            d = v[:, 1:] - v[:, :-1]
            if self.kind == 'tvz_l2':
                r = d.pow(2)
            else:
                r = F.huber_loss(d, torch.zeros_like(d), delta=self.huber_delta, reduction='none')
        elif self.kind == 'zblur':
            r = (v - gaussian_blur_z(v, self.blur_ks, self.blur_std)).pow(2)
        else:
            raise ValueError(f"unknown penalty kind: {self.kind!r}")
        return r.flatten(1).mean(1)

    def loss(self, x, y):
        return self.base.loss(x, y) + self.lam * self.penalty(x)

    def gradient(self, x, y, return_loss=False):
        x_tmp = x.clone().detach().requires_grad_(True)
        loss = self.loss(x_tmp, y).sum()
        g = torch.nan_to_num(torch.autograd.grad(loss, x_tmp)[0], nan=0.0, posinf=0.0, neginf=0.0)
        return (g, loss) if return_loss else g
