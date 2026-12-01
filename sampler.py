import math

import numpy as np
import torch
import torch.nn as nn
import tqdm

from cores.mcmc import MCMCSampler
from cores.scheduler import DiffusionPFODE, get_diffusion_scheduler
from cores.trajectory import Trajectory
from forward_operator import LatentWrapper


def get_sampler(**kwargs):
    latent = kwargs['latent']
    kwargs.pop('latent')
    if latent:
        return LatentDAPS(**kwargs)
    return DAPS(**kwargs)


class DAPS(nn.Module):
    """
    Decoupled Annealing Posterior Sampling (DAPS) implementation.

    Combines diffusion models and MCMC updates for posterior sampling from noisy measurements.
    """

    def __init__(self, annealing_scheduler_config, diffusion_scheduler_config, mcmc_sampler_config,
                 local_renoise_enabled: bool = False,
                 prior_solver_switch_enabled: bool = False,
                 high_sigma_solver: str = 'score-min',
                 low_sigma_solver: str = 'gaussian',
                 sigma_switch: float = 4.0):
        """
        Initializes the DAPS sampler with the provided scheduler and sampler configurations.

        Args:
            annealing_scheduler_config (dict): Configuration for annealing scheduler.
            diffusion_scheduler_config (dict): Configuration for diffusion scheduler.
            mcmc_sampler_config (dict): Configuration for MCMC sampler.
            local_renoise_enabled (bool): opt-in, default False (preserves the original
                algorithm exactly). When False (default): step 3 is the original
                full-marginal renoise xt = x0y + sigma_{step+1}*randn_like(x0y) --
                UNCHANGED. When True: step 3 becomes the local/DDIM-style deterministic
                EDM/VE step xt = x0y + r*(xt-x0y), r = sigma_{step+1}/sigma_step -- the
                same formula already derived and validated as 'local_pf_ode' in
                sampler_dps.py (see that module's docstring for the derivation), applied
                here to the real DAPS/MCMC pipeline instead of the DPS single-gradient
                pipeline. Motivation: diagnose_score_components.py + diagnose_near_gt_loss.py
                showed the CBED-loss gradient reliably points TOWARD ground truth only
                near the true solution (delta<=10), but AWAY from it far from the truth
                (delta~38-43, where the real trajectory lives, corr(x0hat,GT) never
                builds up across the full 100-step schedule) -- consistent with the
                full-marginal renoise erasing whatever small local progress the MCMC
                correction makes at every single step. This flag tests whether a LOCAL
                renoise instead lets corr(x0hat,GT) trend upward across the schedule.
                Nothing else (mcmc_sampler.sample() call, x0y computation, clamp,
                tau_anneal, PF-ODE) is touched by this flag.
            prior_solver_switch_enabled (bool): opt-in, default False (preserves the
                original FIXED mcmc_sampler_config['prior_solver'] exactly, e.g. 'gaussian'
                for every step). When True: self.mcmc_sampler.prior_solver is mutated per
                outer step, BEFORE calling mcmc_sampler.sample() -- exactly the same
                non-invasive "mutate a public attribute per step" pattern already used by
                tau_anneal_enabled above (MCMCSampler's algorithm/code is untouched, it
                just reads a different value of its own .prior_solver attribute each
                step): high_sigma_solver while sigma > sigma_switch, low_sigma_solver
                otherwise. Motivation (see diagnose_score_components.py /
                diagnose_near_gt_loss.py): far from GT (high sigma, where the real
                trajectory lives) the CBED data_term reliably lowers measurement loss
                while moving AWAY from ground truth (72/72 'ce', 71/72 'l2' perturbation
                tests), while the current fixed 'gaussian' prior_solver is nearly inert
                (R=xt_term+prior_term ~ 0 throughout, cos(data_term,total_score) ~ 1.000)
                -- so nothing currently constrains structure while data_term is actively
                misleading. Near GT (delta<=10) the SAME data_term reliably points TOWARD
                GT (15/15 'ce', 14/15 'l2'), so a strong prior isn't needed there and
                'gaussian' (cheap, and already the calibrated/tested default) can resume.
                'score-min' (never previously used in any run in this project) instead
                sets the prior pull to the trained diffusion model's own score,
                model.score(x0hat, mcmc_sampler.prior_sigma_min) -- an existing,
                unmodified cores/mcmc.py code path (get_prior_score's 'score-min' branch),
                simply never selected by any prior_solver config until now.
            high_sigma_solver / low_sigma_solver (str): the two prior_solver values to
                switch between; passed straight through to MCMCSampler.prior_solver
                (must be one of 'gaussian', 'score-min', 'score-t', 'exact'). Ignored
                unless prior_solver_switch_enabled=True.
            sigma_switch (float): threshold on the CURRENT outer step's sigma (the
                annealing_scheduler.sigma_steps[step] value fed to mcmc_sampler.sample());
                high_sigma_solver is active while sigma > sigma_switch, low_sigma_solver
                while sigma <= sigma_switch. Ignored unless prior_solver_switch_enabled=True.
        """
        super().__init__()
        self.local_renoise_enabled = bool(local_renoise_enabled)
        self.prior_solver_switch_enabled = bool(prior_solver_switch_enabled)
        self.high_sigma_solver = str(high_sigma_solver)
        self.low_sigma_solver = str(low_sigma_solver)
        self.sigma_switch = float(sigma_switch)
        annealing_scheduler_config, diffusion_scheduler_config = self._check(annealing_scheduler_config,
                                                                             diffusion_scheduler_config)
        self.annealing_scheduler = get_diffusion_scheduler(**annealing_scheduler_config)
        self.diffusion_scheduler_config = diffusion_scheduler_config

        # Guidance-strength annealing (Belardi et al. 2025, MEP-DIFFUSION, Shifted-Sigmoid
        # schedule): a FIXED tau was found to over-fit the (ambiguous) measurement late in
        # the trajectory -- strong enough early to establish correct global structure also
        # means strong enough late to override the prior's fine-detail resolution, producing
        # a structure that satisfies the data term well but isn't the correct one. This
        # anneals tau UP (data term weaker) as sampling progresses: strong guidance at
        # ratio=0 (== the configured tau exactly), decaying toward a much weaker pull by
        # ratio=1, so the final low-sigma steps let the prior resolve detail. Implemented
        # here rather than in cores/mcmc.py by mutating the public .tau attribute per outer
        # step -- MCMCSampler's algorithm is untouched. Opt-in via tau_anneal_enabled (popped
        # from mcmc_sampler_config before it reaches MCMCSampler's constructor); off by
        # default reproduces the original fixed-tau behavior exactly.
        mcmc_sampler_config = dict(mcmc_sampler_config)
        self.tau_anneal_enabled = bool(mcmc_sampler_config.pop('tau_anneal_enabled', False))
        self.tau_anneal_midpoint = float(mcmc_sampler_config.pop('tau_anneal_midpoint', 0.4))
        self.tau_anneal_steepness = float(mcmc_sampler_config.pop('tau_anneal_steepness', 12.0))
        self.tau_anneal_floor = float(mcmc_sampler_config.pop('tau_anneal_floor', 1e-3))
        self.mcmc_sampler = MCMCSampler(**mcmc_sampler_config)
        self._tau_base = self.mcmc_sampler.tau

    def _guidance_weight(self, ratio: float) -> float:
        g = 1.0 / (1.0 + math.exp(self.tau_anneal_steepness * (ratio - self.tau_anneal_midpoint)))
        return max(g, self.tau_anneal_floor)

    def _tau_for_ratio(self, ratio: float) -> float:
        g0 = self._guidance_weight(0.0)
        g = self._guidance_weight(ratio)
        return self._tau_base / math.sqrt(g / g0)

    def sample(self, model, x_start, operator, measurement, evaluator=None, record=False, verbose=False, **kwargs):
        """
        Performs sampling using the DAPS method.

        Args:
            model (nn.Module): Diffusion model.
            x_start (torch.Tensor): Initial tensor/state.
            operator (nn.Module): Measurement operator.
            measurement (torch.Tensor): Observed measurement tensor.
            evaluator (Evaluator, optional): Evaluator for performance metrics.
            record (bool, optional): If True, records the sampling trajectory.
            verbose (bool, optional): Enables progress bar and logs.
            **kwargs:
                gt (torch.Tensor, optional): Ground truth data for evaluation.

        Returns:
            torch.Tensor: Final sampled tensor/state.
        """
        if record:
            self.trajectory = Trajectory()
        last_step = self.annealing_scheduler.num_steps - 2
        pbar = tqdm.trange(self.annealing_scheduler.num_steps - 1) if verbose else range(self.annealing_scheduler.num_steps - 1)
        xt = x_start
        for step in pbar:
            # float(): on PyTorch MPS (2.13) a 0-d view of the CPU sigma_steps tensor used
            # in an MPS op reads storage element 0 (sigma_max), so every step would
            # re-noise at sigma_max. Python floats are exact and device-safe.
            sigma = float(self.annealing_scheduler.sigma_steps[step])
            # 1. reverse diffusion
            with torch.no_grad():
                diffusion_scheduler = get_diffusion_scheduler(**self.diffusion_scheduler_config, sigma_max=sigma)
                sampler = DiffusionPFODE(model, diffusion_scheduler, solver='euler')
                x0hat = sampler.sample(xt)

            # 2. MCMC update
            ratio = step / self.annealing_scheduler.num_steps
            if self.tau_anneal_enabled:
                self.mcmc_sampler.tau = self._tau_for_ratio(ratio)
            if self.prior_solver_switch_enabled:
                self.mcmc_sampler.prior_solver = (
                    self.high_sigma_solver if sigma > self.sigma_switch else self.low_sigma_solver
                )
            x0y = self.mcmc_sampler.sample(xt, model, x0hat, operator, measurement, sigma, ratio)
            # 3D V-stack data is normalized to [-1, 1] with v_min=0 mapped exactly to
            # normalized -1.0 -- a hard physical floor (electrostatic potential V >= 0),
            # so the lower bound must NOT extend past -1.0. The upper bound is also
            # limited by training support: normalize_v() clips the corpus to
            # [-1, 1], so the score model has never been trained on x > 1 either.  With
            # arcsinh denormalization, the old upper bound 1.5 represented about
            # 10,109 V*Ang (versus 3,095 V*Ang at x=1) and allowed a few overshoots to
            # dominate physical-space V-NRMSE. The previous symmetric
            # (-1.5, 1.5) clamp let ~30% of a reconstruction's voxels wander into
            # physically-impossible negative-V territory during sampling itself (pinned
            # at the -1.5 boundary, not just slightly negative) -- found via a direct
            # check against a real reconstruction. 2D arcsinh (phase-retrieval) data has
            # no such asymmetric floor, so it stays symmetric at ±30.
            if getattr(model, 'dims', 2) == 3:
                x0y = torch.clamp(x0y, -1.0, 1.0)
            else:
                x0y = torch.clamp(x0y, -30.0, 30.0)
            # DIAG: rel_change + loss comparison — remove this block when done
            if step in (0, 49, self.annealing_scheduler.num_steps - 2):
                with torch.no_grad():
                    _nhat = x0hat.norm().item()
                    _ny   = x0y.norm().item()
                    _abs  = (x0y - x0hat).norm().item()
                    _rel  = _abs / (_nhat + 1e-8)
                    _lxt  = operator.loss(xt,    measurement).mean().item()
                    _lhat = operator.loss(x0hat, measurement).mean().item()
                    _ly   = operator.loss(x0y,   measurement).mean().item()
                print(f"[DIAG step={step:3d}] σ={float(sigma):.4f}"
                      f"  |x0hat|={_nhat:.4g}  |x0y|={_ny:.4g}  |x0y-x0hat|={_abs:.4g}  rel={_rel:.4g}"
                      f"  loss(xt)={_lxt:.4g}  loss(x0hat)={_lhat:.4g}  loss(x0y)={_ly:.4g}")
            # END DIAG

            # 3. forward diffusion
            if self.local_renoise_enabled:
                # local/DDIM-style deterministic EDM/VE step (opt-in, see __init__ docstring) --
                # xt on the RHS here is the state entering THIS step (not yet reassigned).
                if step != last_step:
                    r = float(self.annealing_scheduler.sigma_steps[step + 1]) / sigma
                    xt = x0y + r * (xt - x0y)
                else:
                    xt = x0y
            else:
                # original, UNCHANGED full-marginal renoise
                if step != last_step:
                    xt = x0y + torch.randn_like(x0y) * float(self.annealing_scheduler.sigma_steps[step + 1])
                else:
                    xt = x0y

            # 4. evaluation
            x0hat_results = x0y_results = {}
            if evaluator and 'gt' in kwargs:
                with torch.no_grad():
                    gt = kwargs['gt']
                    x0hat_results = evaluator(gt, measurement, x0hat)
                    x0y_results = evaluator(gt, measurement, x0y)

                # record
                if verbose:
                    main_eval_fn_name = evaluator.main_eval_fn_name
                    pbar.set_postfix({
                        'x0hat' + '_' + main_eval_fn_name: f"{x0hat_results[main_eval_fn_name].item():.2f}",
                        'x0y' + '_' + main_eval_fn_name: f"{x0y_results[main_eval_fn_name].item():.2f}",
                    })
            if record:
                self._record(xt, x0y, x0hat, sigma, x0hat_results, x0y_results)
        return xt

    def _record(self, xt, x0y, x0hat, sigma, x0hat_results, x0y_results):
        """Records the intermediate states during sampling."""

        self.trajectory.add_tensor(f'xt', xt)
        self.trajectory.add_tensor(f'x0y', x0y)
        self.trajectory.add_tensor(f'x0hat', x0hat)
        self.trajectory.add_value(f'sigma', sigma)
        for name in x0hat_results.keys():
            self.trajectory.add_value(f'x0hat_{name}', x0hat_results[name])
        for name in x0y_results.keys():
            self.trajectory.add_value(f'x0y_{name}', x0y_results[name])

    def _check(self, annealing_scheduler_config, diffusion_scheduler_config):
        """Checks and updates the configurations for the schedulers."""

        # sigma_max of diffusion scheduler change each step
        if 'sigma_max' in diffusion_scheduler_config:
            diffusion_scheduler_config.pop('sigma_max')

        return annealing_scheduler_config, diffusion_scheduler_config

    def get_start(self, batch_size, model):
        """
        Generates initial random state tensors from the Gaussian prior.

        Args:
            batch_size (int): Number of initial states to generate.
            model (nn.Module): Diffusion or latent diffusion model.

        Returns:
            torch.Tensor: Random initial tensor.
        """
        device = next(model.parameters()).device
        in_shape = model.get_in_shape()
        x_start = torch.randn(batch_size, *in_shape, device=device) * self.annealing_scheduler.get_prior_sigma()
        return x_start


class LatentDAPS(DAPS):
    """
    Latent Decoupled Annealing Posterior Sampling (LatentDAPS).

    Implements posterior sampling using a latent diffusion model combined with MCMC updates
    """
    def sample(self, model, z_start, operator, measurement, evaluator=None, record=False, verbose=False, **kwargs):
        """
        Performs sampling using LatentDAPS in latent space, decoding intermediate results.

        Args:
            model (LatentDiffusionModel): Latent diffusion model.
            z_start (torch.Tensor): Initial latent state tensor.
            operator (nn.Module): Measurement operator applied in data space.
            measurement (torch.Tensor): Observed measurement tensor.
            evaluator (Evaluator, optional): Evaluator for monitoring performance.
            record (bool, optional): Whether to record intermediate states and metrics.
            verbose (bool, optional): Enables progress bar and evaluation metrics.
            **kwargs:
                gt (torch.Tensor, optional): Ground truth data for evaluation.

        Returns:
            torch.Tensor: Final sampled data decoded from latent space.
        """
        if record:
            self.trajectory = Trajectory()
        last_step = self.annealing_scheduler.num_steps - 2
        pbar = tqdm.trange(self.annealing_scheduler.num_steps - 1) if verbose else range(self.annealing_scheduler.num_steps - 1)
        warpped_operator = LatentWrapper(operator, model)

        zt = z_start
        for step in pbar:
            # float(): on PyTorch MPS (2.13) a 0-d view of the CPU sigma_steps tensor used
            # in an MPS op reads storage element 0 (sigma_max), so every step would
            # re-noise at sigma_max. Python floats are exact and device-safe.
            sigma = float(self.annealing_scheduler.sigma_steps[step])
            # 1. reverse diffusion
            with torch.no_grad():
                diffusion_scheduler = get_diffusion_scheduler(**self.diffusion_scheduler_config, sigma_max=sigma)
                sampler = DiffusionPFODE(model, diffusion_scheduler, solver='euler')
                z0hat = sampler.sample(zt)
                x0hat = model.decode(z0hat)

            # 2. MCMC update
            z0y = self.mcmc_sampler.sample(zt, model, z0hat, warpped_operator, measurement, sigma, step / self.annealing_scheduler.num_steps)
            with torch.no_grad():
                x0y = model.decode(z0y)

            # 3. forward diffusion
            if step != last_step:
                zt = z0y + torch.randn_like(z0y) * float(self.annealing_scheduler.sigma_steps[step + 1])
            else:
                zt = z0y
            with torch.no_grad():
                xt = model.decode(zt)

            # 4. evaluation
            x0hat_results = x0y_results = {}
            if evaluator and 'gt' in kwargs:
                with torch.no_grad():
                    gt = kwargs['gt']
                    x0hat_results = evaluator(gt, measurement, x0hat)
                    x0y_results = evaluator(gt, measurement, x0y)

                # record
                if verbose:
                    main_eval_fn_name = evaluator.main_eval_fn_name
                    pbar.set_postfix({
                        'x0hat' + '_' + main_eval_fn_name: f"{x0hat_results[main_eval_fn_name].item():.2f}",
                        'x0y' + '_' + main_eval_fn_name: f"{x0y_results[main_eval_fn_name].item():.2f}",
                    })
            if record:
                self._record(xt, x0y, x0hat, sigma, x0hat_results, x0y_results)
        return xt
