from abc import ABC, abstractmethod
from piq import psnr, ssim, LPIPS
import prettytable
import torch
import torch.nn as nn
import wandb
import numpy as np
import warnings
import math


class Evaluator:
    """
        Evaluation module for computing evaluation metrics.
    """

    def __init__(self, eval_fn_list):
        """
            Initializes the evaluator with the ground truth and measurement.

            Parameters:
                eval_fn_list (tuple): List of evaluation functions to use.
        """
        super().__init__()
        self.eval_fn = {}
        for eval_fn in eval_fn_list:
            self.eval_fn[eval_fn.name] = eval_fn
        self.main_eval_fn_name = eval_fn_list[0].name

    def get_main_eval_fn(self):
        """
            return the first eval_fn by default
        """
        return self.eval_fn[self.main_eval_fn_name]

    def __call__(self, gt, measurement, x, reduction='mean'):
        """
            Computes evaluation metrics for the given input.

            Parameters:
                x (torch.Tensor): Input tensor.
                reduction (str): Reduction method ('mean' or 'none').

            Returns:
                dict: Dictionary of evaluation results.
        """
        results = {}
        for eval_fn_name, eval_fn in self.eval_fn.items():
            results[eval_fn_name] = eval_fn(gt, measurement, x, reduction)
        return results

    def to_list(self, x):
        return x.cpu().detach().tolist()

    def report(self, gt, measurement, x):
        '''x: [N, B, C, H, W] or [B, C, H, W]'''
        if len(x.shape) == 4:
            x = x[None]
        result_dicts = {}

        # eval function
        broadcasted_shape = torch.broadcast_shapes(x.shape, gt.shape)
        x0_flatten = gt.expand(broadcasted_shape).flatten(0, 1)
        x_flatten = x.expand(broadcasted_shape).flatten(0, 1)
        y_flatten = measurement.expand((broadcasted_shape[0], *measurement.shape)).flatten(0, 1)

        for key, fn in self.eval_fn.items():
            value = fn(x0_flatten, y_flatten, x_flatten, reduction='none').reshape(broadcasted_shape[0], -1)
            result_dicts[key] = {
                'sample': self.to_list(value.permute(1, 0)),
                'mean': self.to_list(value.mean(0)),
                'std': self.to_list(value.std(0) if value.shape[0] != 1 else torch.zeros_like(value.mean(0))),
                'max': self.to_list(value.max(0)[0]),
                'min': self.to_list(value.min(0)[0]),
            }
        return result_dicts

    def display(self, result_dicts):
        table = Table('results')
        average, std = {}, {}
        for key in result_dicts.keys():
            value = ['{:.3f}'.format(v) for v in result_dicts[key][get_eval_fn_cmp(key)]]
            table.add_column(key, value)
            average[key] = '{:.3f}'.format(np.mean(result_dicts[key][get_eval_fn_cmp(key)]))
            std[key] = '{:.3f}'.format(np.std(result_dicts[key][get_eval_fn_cmp(key)]))
        # for average
        table.add_row(['' for _ in result_dicts.keys()])
        table.add_row(['mean' for _ in result_dicts.keys()])
        table.add_row(average.values())
        table.add_row(['' for _ in result_dicts.keys()])
        table.add_row(['std' for _ in result_dicts.keys()])
        table.add_row(std.values())

        return table.get_string()

    def log_wandb(self, result_dicts, batch_size):
        for s in range(batch_size):
            log_dict = {key: result_dicts[key][get_eval_fn_cmp(key)][s] for key in result_dicts.keys()}
            wandb.log(log_dict)
        log_dict = {key: np.mean(result_dicts[key][get_eval_fn_cmp(key)]) for key in result_dicts.keys()}
        new_log_dict = {key + '_all': value for key, value in log_dict.items()}
        wandb.log(new_log_dict)
        return


class Table(object):
    def __init__(self, title=None, field_names=None):
        """
            title:          str
            field_names:    list of field names
        """
        self.table = prettytable.PrettyTable(title=title, field_names=field_names)

    def add_rows(self, rows):
        """
            rows: list of tuples
        """
        self.table.add_rows(rows)

    def add_row(self, row):
        self.table.add_row(row)

    def add_column(self, fieldname, column):
        self.table.add_column(fieldname=fieldname, column=column)

    def get_string(self):
        """
            a markdown format table
        """
        _junc = self.table.junction_char
        if _junc != "|":
            self.table.junction_char = "|"
        markdown = [row for row in self.table.get_string().split("\n")[1:-1]]
        self.table.junction_char = _junc
        return "\n" + "\n".join(markdown)

    def get_latex_string(self):
        # TODO: to be done in future
        pass


__EVAL_FN__ = {}
__EVAL_FN_CMP__ = {}


def _denorm(x, norm_stats):
    """Undo [-1, 1] min-max normalization → physical values.

    Mirrors DiffractionDataset.denormalize so eval.py stays self-contained
    without importing data.py (which would create a circular dependency).
    """
    ch_min = norm_stats['ch_min']
    ch_max = norm_stats['ch_max']
    n_ch = len(ch_min)
    mn = torch.tensor(ch_min, dtype=x.dtype, device=x.device)
    mx = torch.tensor(ch_max, dtype=x.dtype, device=x.device)
    mn = mn.view(*([1] * (x.dim() - 3) + [n_ch, 1, 1]))
    mx = mx.view(*([1] * (x.dim() - 3) + [n_ch, 1, 1]))
    x = (x + 1.0) / 2.0 * (mx - mn) + mn
    if 'arcsinh_scale' in norm_stats:
        s = norm_stats['arcsinh_scale']
        x = s * torch.sinh(x.clamp(-88.0, 88.0))   # clamp prevents float32 sinh overflow
    return x


def register_eval_fn(name: str):
    def wrapper(cls):
        if __EVAL_FN__.get(name, None):
            if __EVAL_FN__[name] != cls:
                warnings.warn(f"Name {name} is already registered!", UserWarning)
        __EVAL_FN__[name] = cls
        __EVAL_FN_CMP__[name] = cls.cmp
        cls.name = name
        return cls

    return wrapper


def get_eval_fn(name: str, **kwargs):
    if __EVAL_FN__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __EVAL_FN__[name](**kwargs)


def get_eval_fn_cmp(name: str):
    return __EVAL_FN_CMP__[name]


class EvalFn(ABC):
    def norm(self, x):
        return (x * 0.5 + 0.5).clip(0, 1)

    @abstractmethod
    def __call__(self, gt, measurement, sample, reduction='none'):
        pass


@register_eval_fn('psnr')
class PeakSignalNoiseRatio(EvalFn):
    cmp = 'max'  # the higher, the better

    def __call__(self, gt, measurement, sample, reduction='none'):
        return psnr(self.norm(gt), self.norm(sample), data_range=1.0, reduction=reduction)


@register_eval_fn('ssim')
class StructuralSimilarityIndexMeasure(EvalFn):
    cmp = 'max'  # the higher, the better

    def __call__(self, gt, measurement, sample, reduction='none'):
        return ssim(self.norm(gt), self.norm(sample), data_range=1.0, reduction=reduction)


@register_eval_fn('lpips')
class LearnedPerceptualImagePatchSimilarity(EvalFn):
    cmp = 'min'  # the higher, the better

    def __init__(self, batch_size=128):
        self.batch_size = batch_size
        self.lpips_fn = LPIPS(replace_pooling=True, reduction='none')

    def evaluate_in_batch(self, gt, pred):
        batch_size = self.batch_size
        results = []
        for start in range(0, gt.shape[0], batch_size):
            gt_b = self.norm(gt[start:start+batch_size])
            pr_b = self.norm(pred[start:start+batch_size])
            # LPIPS expects 3-channel input; if grayscale, replicate channels
            if gt_b.shape[1] == 1:
                gt_b = gt_b.repeat(1, 3, 1, 1)
            if pr_b.shape[1] == 1:
                pr_b = pr_b.repeat(1, 3, 1, 1)
            res = self.lpips_fn(gt_b, pr_b)
            results.append(res)
        results = torch.cat(results, dim=0)
        return results

    def __call__(self, gt, measurement, sample, reduction='none'):
        res = self.evaluate_in_batch(gt, sample)
        if reduction == 'mean':
            res = res.mean()
        return res


@register_eval_fn('speckle_ratio')
class SpeckleRatio(EvalFn):
    """
    Speckle Ratio metric for evaluating speckle noise reduction.
    Lower values indicate better speckle suppression.
    """
    cmp = 'min'  # the lower, the better

    def __call__(self, gt, measurement, sample, reduction='none'):
        """
        Compute speckle ratio: std/mean for local regions.
        """
        # Convert to [0, 1] range
        gt_norm = self.norm(gt)
        sample_norm = self.norm(sample)
        
        # Compute local statistics using 3x3 windows
        kernel_size = 3
        padding = kernel_size // 2
        
        # Local mean and variance computation
        gt_mean = torch.nn.functional.avg_pool2d(gt_norm, kernel_size, stride=1, padding=padding)
        sample_mean = torch.nn.functional.avg_pool2d(sample_norm, kernel_size, stride=1, padding=padding)
        
        # Local variance
        gt_var = torch.nn.functional.avg_pool2d(gt_norm**2, kernel_size, stride=1, padding=padding) - gt_mean**2
        sample_var = torch.nn.functional.avg_pool2d(sample_norm**2, kernel_size, stride=1, padding=padding) - sample_mean**2
        
        # Avoid division by zero
        eps = 1e-8
        gt_mean_safe = torch.clamp(gt_mean, min=eps)
        sample_mean_safe = torch.clamp(sample_mean, min=eps)
        
        # Speckle ratio = sqrt(variance) / mean
        gt_speckle_ratio = torch.sqrt(torch.clamp(gt_var, min=0)) / gt_mean_safe
        sample_speckle_ratio = torch.sqrt(torch.clamp(sample_var, min=0)) / sample_mean_safe
        
        # Speckle reduction ratio
        speckle_reduction = sample_speckle_ratio / (gt_speckle_ratio + eps)
        
        if reduction == 'mean':
            return speckle_reduction.mean()
        return speckle_reduction.flatten(1).mean(1)


@register_eval_fn('edge_preservation')
class EdgePreservationIndex(EvalFn):
    """
    Edge Preservation Index for speckle noise denoising.
    Higher values indicate better edge preservation.
    """
    cmp = 'max'  # the higher, the better

    def __call__(self, gt, measurement, sample, reduction='none'):
        """
        Compute edge preservation index using Sobel edge detection.
        """
        # Convert to [0, 1] range
        gt_norm = self.norm(gt)
        sample_norm = self.norm(sample)
        
        # Sobel kernels for edge detection
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        
        if gt_norm.is_cuda:
            sobel_x = sobel_x.cuda()
            sobel_y = sobel_y.cuda()
        
        # Compute gradients
        def compute_gradients(img):
            if img.shape[1] == 3:  # RGB
                img_gray = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
            else:  # Grayscale
                img_gray = img
            
            grad_x = torch.nn.functional.conv2d(img_gray, sobel_x, padding=1)
            grad_y = torch.nn.functional.conv2d(img_gray, sobel_y, padding=1)
            gradient_magnitude = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
            return gradient_magnitude
        
        gt_edges = compute_gradients(gt_norm)
        sample_edges = compute_gradients(sample_norm)
        
        # Edge preservation index
        eps = 1e-8
        edge_preservation = (2 * gt_edges * sample_edges + eps) / (gt_edges**2 + sample_edges**2 + eps)
        
        if reduction == 'mean':
            return edge_preservation.mean()
        return edge_preservation.flatten(1).mean(1)


@register_eval_fn('multiplicative_noise_ratio')
class MultiplicativeNoiseRatio(EvalFn):
    """
    Multiplicative Noise Ratio - measures how well multiplicative noise is suppressed.
    Lower values indicate better multiplicative noise reduction.
    """
    cmp = 'min'  # the lower, the better

    def __call__(self, gt, measurement, sample, reduction='none'):
        """
        Compute multiplicative noise ratio using log-space analysis.
        """
        # Convert to [0, 1] range and add small epsilon
        eps = 1e-8
        gt_norm = torch.clamp(self.norm(gt), min=eps)
        sample_norm = torch.clamp(self.norm(sample), min=eps)
        
        # Log-space analysis (multiplicative noise appears as additive in log space)
        log_gt = torch.log(gt_norm)
        log_sample = torch.log(sample_norm)
        
        # Compute local statistics in log space
        kernel_size = 5
        padding = kernel_size // 2
        
        log_gt_mean = torch.nn.functional.avg_pool2d(log_gt, kernel_size, stride=1, padding=padding)
        log_sample_mean = torch.nn.functional.avg_pool2d(log_sample, kernel_size, stride=1, padding=padding)
        
        log_gt_var = torch.nn.functional.avg_pool2d(log_gt**2, kernel_size, stride=1, padding=padding) - log_gt_mean**2
        log_sample_var = torch.nn.functional.avg_pool2d(log_sample**2, kernel_size, stride=1, padding=padding) - log_sample_mean**2
        
        # Multiplicative noise ratio in log space
        multiplicative_ratio = torch.sqrt(torch.clamp(log_sample_var, min=0)) / (torch.sqrt(torch.clamp(log_gt_var, min=0)) + eps)

        if reduction == 'mean':
            return multiplicative_ratio.mean()
        return multiplicative_ratio.flatten(1).mean(1)


# ---------------------------------------------------------------------------
# Physics-correct metrics for 2-channel complex data [B, 2, H, W] (Re, Im)
# These avoid the norm() clip that corrupts PSNR/SSIM on signed Re/Im data.
# ---------------------------------------------------------------------------

@register_eval_fn('amplitude_rmse')
class AmplitudeRMSE(EvalFn):
    """RMSE of complex amplitude |x| for 2-channel (Re, Im) tensors.

    When norm_stats is provided the inputs are de-normalized to physical space
    before computing amplitude.  This is required when arcsinh was used during
    training because arcsinh is non-linear and distorts amplitude ratios.
    Without norm_stats the metric is computed in normalized space (still valid
    for ranking when the normalization is a pure symmetric scaling).
    Lower is better.
    """
    cmp = 'min'

    def __init__(self, norm_stats=None):
        self.norm_stats = norm_stats

    def __call__(self, gt, measurement, sample, reduction='none'):
        if self.norm_stats is not None:
            gt = _denorm(gt, self.norm_stats)
            sample = _denorm(sample, self.norm_stats)
        mag_gt = (gt[:, 0] ** 2 + gt[:, 1] ** 2).sqrt()      # [B, H, W]
        mag_hat = (sample[:, 0] ** 2 + sample[:, 1] ** 2).sqrt()
        mse = ((mag_gt - mag_hat) ** 2).flatten(1).mean(1)    # [B]
        rmse = mse.sqrt()
        return rmse if reduction == 'none' else rmse.mean()


@register_eval_fn('phase_rmse')
class PhaseRMSE(EvalFn):
    """RMSE of complex phase arg(x) = atan2(Im, Re) for 2-channel (Re, Im) tensors.

    Phase difference is wrapped to [-pi, pi] before squaring so the metric is
    not sensitive to 2*pi ambiguities.  Result is in radians.  Lower is better.

    norm_stats must be provided when arcsinh normalization was used during
    training: arcsinh is non-linear so atan2(Im_norm, Re_norm) != atan2(Im, Re).
    Without norm_stats the metric is computed in normalized space, which is
    exact only for pure symmetric scaling (no arcsinh).
    """
    cmp = 'min'

    def __init__(self, norm_stats=None):
        self.norm_stats = norm_stats

    def __call__(self, gt, measurement, sample, reduction='none'):
        if self.norm_stats is not None:
            gt = _denorm(gt, self.norm_stats)
            sample = _denorm(sample, self.norm_stats)
        phase_gt = torch.atan2(gt[:, 1], gt[:, 0])          # [B, H, W]
        phase_hat = torch.atan2(sample[:, 1], sample[:, 0])
        diff = torch.remainder(phase_hat - phase_gt + math.pi, 2 * math.pi) - math.pi
        rmse = (diff ** 2).flatten(1).mean(1).sqrt()          # [B]
        return rmse if reduction == 'none' else rmse.mean()


@register_eval_fn('v_nrmse')
class VStackNRMSE(EvalFn):
    """Normalized RMSE of the physical 3D potential for V-stack volumes.

    Inputs are (B, 1, Nz, Ny, Nx) normalized to [-1, 1].  When norm_stats
    with 'v_min'/'v_max' is provided (the 3D V-stack convention from
    data.normalize_v), both tensors are denormalized to physical V·Å first,
    so the metric is scale-aware:

        v_nrmse = ||V̂ - V||_2 / ||V||_2

    0 means perfect reconstruction; 1 is as wrong as predicting all zeros.
    Without norm_stats the metric is computed in normalized space, which
    ranks identically because the mapping is affine, but the absolute value
    differs (normalized space is shifted by v_min).  Lower is better.
    """
    cmp = 'min'

    def __init__(self, norm_stats=None):
        self.norm_stats = norm_stats

    def _denorm_v(self, x):
        from data import denormalize_v
        return denormalize_v(x, self.norm_stats)

    def __call__(self, gt, measurement, sample, reduction='none'):
        if self.norm_stats is not None and 'v_min' in self.norm_stats:
            gt = self._denorm_v(gt)
            sample = self._denorm_v(sample)
        diff = (sample - gt).flatten(1).norm(dim=1)          # [B]
        norm_gt = gt.flatten(1).norm(dim=1).clamp(min=1e-12)
        nrmse = diff / norm_gt
        return nrmse if reduction == 'none' else nrmse.mean()


@register_eval_fn('measurement_residual')
@register_eval_fn('fourier_residual')  # deprecated alias
class MeasurementResidual(EvalFn):
    """Relative L2 residual in measurement space: ||operator(x̂) - y|| / ||y||.

    operator(x̂) = sqrt(Re² + Im²) = |V̂(q)|; y = dataPots = |V(q)|.
    0 means the reconstruction perfectly reproduces the observed amplitude.
    1 means the reconstruction is as wrong as predicting all zeros.
    Note: this uses linear operator(x), while MCMC loss uses log-amplitude.
    Requires operator to be injected at construction; falls back to zeros with a
    warning if operator is None.
    Lower is better.
    """
    cmp = 'min'

    def __init__(self, operator=None):
        self.operator = operator

    def __call__(self, gt, measurement, sample, reduction='none'):
        if self.operator is None:
            warnings.warn(
                "MeasurementResidual: operator not set — returning zeros.", UserWarning
            )
            B = sample.shape[0]
            zeros = torch.zeros(B, device=sample.device)
            return zeros if reduction == 'none' else zeros.mean()
        with torch.no_grad():
            pred_meas = self.operator(sample)                       # [B, H_m, W_m]
        residual = (pred_meas - measurement).pow(2).flatten(1).sum(1).sqrt()
        norm_y = measurement.pow(2).flatten(1).sum(1).sqrt().clamp(min=1e-8)
        rel = residual / norm_y
        return rel if reduction == 'none' else rel.mean()