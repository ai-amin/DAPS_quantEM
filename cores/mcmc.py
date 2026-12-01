import warnings

import numpy as np
import torch
import torch.nn as nn
import tqdm

from .trajectory import Trajectory


class MCMCSampler(nn.Module):
    """
    Monte Carlo sampler class for diffusion processes.

    Supports Langevin dynamics, Hamiltonian Monte Carlo (HMC) and Metropolis-Hastings (MH) methods.

    Attributes:
        num_steps (int): Number of sampling steps.
        lr (float): Initial learning rate.
        tau (float): Standard deviation for data-fitting term.
        lr_min_ratio (float): Minimum learning rate ratio.
        prior_solver (str): Method to compute prior score ('gaussian', 'exact', 'score-t', 'score-min').
        prior_sigma_min (float): Minimum sigma for prior computation.
        mc_algo (str): Monte Carlo algorithm ('langevin', 'mh', or 'hmc').
        momentum (float): Momentum coefficient for HMC.
    """

    def __init__(self, num_steps, lr, tau=0.01, lr_min_ratio=0.01, prior_solver='gaussian', prior_sigma_min=1e-2,
                 mc_algo='langevin', momentum=0.9, max_data_term=10.0, max_score=10.0,
                 deterministic_diagnostic=False,
                 prior_mode='raw', prior_weight=1.0, prior_ratio=0.25):
        super().__init__()
        self.num_steps = num_steps
        self.lr = lr
        self.tau = tau
        self.lr_min_ratio = lr_min_ratio
        self.prior_solver = prior_solver
        self.prior_sigma_min = prior_sigma_min
        self.mc_algo = mc_algo
        self.momentum = momentum
        self.max_data_term = max_data_term
        self.max_score = max_score
        # Config-gated diagnostic only, default OFF -- bit-identical to original
        # behavior unless explicitly enabled. When True and mc_algo='langevin',
        # drops the sqrt(2*lr)*epsilon stochastic term (x_new = x + lr*score),
        # motivated by scripts/diagnose_noise_ablation.py's finding that noise
        # dominates ||Delta||/||Delta_det|| by 95-437x in the inner loop and is
        # causally responsible for most of the V-NRMSE degradation there. Does
        # not touch tau, lr, prior_solver, clipping, or the HMC/MH branches.
        self.deterministic_diagnostic = bool(deterministic_diagnostic)
        # Config-gated, default 'raw' -- bit-identical to original behavior (prior_term used
        # exactly as get_prior_score() returns it) unless explicitly changed. Motivated by a
        # direct finding: raw score-min at the default prior_sigma_min=1e-2 over-saturated the
        # combined score (~91% clipped) because prior_sigma_min conflates WHERE the prior is
        # evaluated with HOW STRONGLY it acts (raw score magnitude ~ 1/prior_sigma_min^2).
        # 'weighted': prior_term = prior_weight * prior_raw -- separates the two, but still a
        #   fixed absolute scale, which does not adapt to data_term's own magnitude varying by
        #   orders of magnitude across sigma/regime (confirmed: ~500-1300 far from GT, ~1-2 once
        #   warm-started near GT).
        # 'norm_balanced': prior_term = prior_ratio * (||data_term|| / ||prior_raw||) * prior_raw
        #   -- makes the prior's contribution a CONTROLLED FRACTION of data_term's CURRENT norm,
        #   adapting automatically. prior_ratio=0.25 means the prior's magnitude is kept to ~25%
        #   of the data term's magnitude at every call, regardless of either term's absolute scale.
        self.prior_mode = str(prior_mode)
        if self.prior_mode not in ('raw', 'weighted', 'norm_balanced'):
            raise ValueError(f"prior_mode must be 'raw', 'weighted', or 'norm_balanced', got {prior_mode!r}")
        self.prior_weight = float(prior_weight)
        self.prior_ratio = float(prior_ratio)

    def score_fn(self, x, x0hat, model, xt, operator, measurement, sigma):
        """
        Computes the conditional score function \nabla_x \log p(x_0 = x | x_t, y).

        Returns:
            Tuple containing:
                - Current score estimate.
                - Data-fitting loss.
        """
        data_fitting_grad, data_fitting_loss = operator.gradient(x, measurement, return_loss=True)
        data_term = -data_fitting_grad / self.tau ** 2
        data_term = torch.clamp(data_term, -self.max_data_term, self.max_data_term)
        xt_term = (xt - x) / sigma ** 2
        prior_term_raw = self.get_prior_score(x, x0hat, xt, model, sigma)
        if self.prior_mode == 'raw':
            prior_term = prior_term_raw
        elif self.prior_mode == 'weighted':
            prior_term = self.prior_weight * prior_term_raw
        else:  # 'norm_balanced'
            data_norm = data_term.norm()
            prior_norm = prior_term_raw.norm().clamp_min(1e-8)
            prior_term = self.prior_ratio * (data_norm / prior_norm) * prior_term_raw
        cur_score = data_term + xt_term + prior_term
        cur_score = torch.clamp(cur_score, -self.max_score, self.max_score)
        # DIAG: clip fraction check — remove this block when done
        if getattr(self, '_diag_first_step', True):
            _dc = (data_term.abs() >= self.max_data_term - 1e-6).float().mean().item()
            _sc = (cur_score.abs() >= self.max_score - 1e-6).float().mean().item()
            print(f"  [DIAG score_fn] σ={float(sigma):.4f}  data_clipped={_dc:.3f}  score_clipped={_sc:.3f}"
                  f"  |data_term|={data_term.abs().mean().item():.4g}"
                  f"  |xt_term|={xt_term.abs().mean().item():.4g}"
                  f"  |prior_term|={prior_term.abs().mean().item():.4g}"
                  f"  |prior_raw|={prior_term_raw.abs().mean().item():.4g}"
                  f"  prior_mode={self.prior_mode}")
            self._diag_first_step = False
        # END DIAG
        return cur_score, data_fitting_loss

    def get_prior_score(self, x, x0hat, xt, model, sigma):
        if self.prior_solver == 'score-min' or self.prior_solver == 'score-t' or self.prior_solver == 'gaussian':
            prior_score = self.prior_score
        elif self.prior_solver == 'exact':
            prior_score = model.score(x, torch.tensor(self.prior_sigma_min).to(x.device)).detach()
        else:
            raise NotImplementedError
        return prior_score

    def prepare_prior_score(self, x0hat, xt, model, sigma):
        """
        Precomputes the prior score based on the specified solver method.
        """
        if self.prior_solver == 'score-min':
            self.prior_score = model.score(x0hat, self.prior_sigma_min).detach()

        elif self.prior_solver == 'score-t':
            self.prior_score = model.score(xt, sigma).detach()

        elif self.prior_solver == 'gaussian':
            self.prior_score = (x0hat - xt).detach() / sigma ** 2

        elif self.prior_solver == 'exact':
            pass

        else:
            raise NotImplementedError

    def mc_prepare(self, x0hat, xt, model, operator, measurement, sigma):
        """Prepares the sampler state before starting Monte Carlo sampling."""
        if self.mc_algo == 'hmc':
            self.velocity = torch.randn_like(x0hat)

    def mc_update(self, x, cur_score, lr, epsilon):
        """ Performs a single Monte Carlo update step (Langevin or HMC)."""
        if self.mc_algo == 'langevin':
            if self.deterministic_diagnostic:
                x_new = x + lr * cur_score
            else:
                x_new = x + lr * cur_score + np.sqrt(2 * lr) * epsilon
        elif self.mc_algo == 'hmc':  # (damping) hamiltonian monte carlo
            step_size = np.sqrt(lr)
            self.velocity = self.momentum * self.velocity + step_size * cur_score + np.sqrt(2 * (1 - self.momentum)) * epsilon
            x_new = x + self.velocity * step_size
        else:
            raise NotImplementedError
        return x_new

    def sample_mh(self, xt, model, x0hat, operator, measurement, sigma, ratio, record=False, verbose=False):
        if record:
            self.trajectory = Trajectory()

        lr = self.get_lr(ratio)
        x = x0hat.clone().detach()
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        for _ in pbar:
            # Gaussain proposal
            x_new = x + torch.randn_like(x) * np.sqrt(lr)
            # compute acceptance ratio
            loss_new = operator.loss(x_new, measurement)
            loss_old = operator.loss(x, measurement)
            log_data_ratio = (loss_old - loss_new) / (2 * self.tau ** 2)
            # compute prior p(x_0 | x_t)
            prior_loss_new = (x_new - x0hat).pow(2).flatten(1).sum(-1)
            prior_loss_old = (x - x0hat).pow(2).flatten(1).sum(-1)
            log_prior_ratio = (prior_loss_old - prior_loss_new) / (2 * sigma ** 2)
            # compute acceptance probability
            log_accept_prob= log_data_ratio + log_prior_ratio
            accept = torch.rand_like(log_accept_prob).log() < log_accept_prob
            accept = accept.view(-1, *[1] * len(x.shape[1:]))
            # update: accept new sample
            x = torch.where(accept, x_new, x)
        return x.detach()

    def sample(self, xt, model, x0hat, operator, measurement, sigma, ratio, record=False, verbose=False):
        """
        Main method for performing MCMC sampling.

        Args:
            xt (torch.Tensor): Current noisy latent tensor.
            model (nn.Module): Diffusion model providing the score function.
            x0hat (torch.Tensor): Initial estimate of x0 from PF-ODE.
            operator (Operator): Measurement operator.
            measurement (torch.Tensor): Measurement data.
            sigma (float): Noise scale at current timestep.
            ratio (float): Ratio to adjust learning rate scheduling.
            record (bool): Whether to record trajectory.
            verbose (bool): Verbosity flag.

        Returns:
            torch.Tensor: Sampled latent tensor.
        """
        if self.mc_algo == 'mh':
            return self.sample_mh(xt, model, x0hat, operator, measurement, sigma, ratio, record, verbose)
        if record:
            self.trajectory = Trajectory()
        self._diag_first_step = True  # DIAG: reset per outer step — remove with DIAG block
        lr = self.get_lr(ratio)
        self.mc_prepare(x0hat, xt, model, operator, measurement, sigma)
        self.prepare_prior_score(x0hat, xt, model, sigma)

        x = x0hat.clone().detach()
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        first_loss = last_loss = None
        for step_i in pbar:
            cur_score, fitting_loss = self.score_fn(x, x0hat, model, xt, operator, measurement, sigma)
            epsilon = torch.randn_like(x)

            x = self.mc_update(x, cur_score, lr, epsilon)

            # early stopping with NaN — fall back to the PF-ODE estimate, not zeros
            if torch.isnan(x).any():
                warnings.warn(
                    f"NaN detected in MCMC at step {step_i}; falling back to x0hat. "
                    "Consider lowering lr or tau.",
                    RuntimeWarning,
                )
                return x0hat.detach()

            # track loss for diagnostics
            with torch.no_grad():
                loss_val = fitting_loss.mean().item()
            if first_loss is None:
                first_loss = loss_val
            last_loss = loss_val

            if verbose and isinstance(pbar, tqdm.tqdm):
                pbar.set_postfix({'data_loss': f'{loss_val:.4g}'})

            # record
            if record:
                self._record(x, epsilon, fitting_loss.sqrt())

        if verbose and first_loss is not None:
            print(f"  MCMC data_loss: {first_loss:.4g} → {last_loss:.4g} "
                  f"({'improved' if last_loss < first_loss else 'diverged'})")
        return x.detach()

    def _record(self, x, epsilon, loss):
        """
            Records the intermediate states during sampling.
        """
        self.trajectory.add_tensor(f'xi', x)
        self.trajectory.add_tensor(f'epsilon', epsilon)
        self.trajectory.add_value(f'loss', loss)

    def get_lr(self, ratio):
        """
            Computes the learning rate based on the given ratio.
        """
        p = 1
        multiplier = (1 ** (1 / p) + ratio * (self.lr_min_ratio ** (1 / p) - 1 ** (1 / p))) ** p
        return multiplier * self.lr

    def summary(self):
        print('+' * 50)
        print('MCMC Sampler Summary')
        print('+' * 50)
        print(f"Prior Solver    : {self.prior_solver}")
        print(f"MCMC Algorithm  : {self.mc_algo}")
        print(f"Num Steps       : {self.num_steps}")
        print(f"Learning Rate   : {self.lr}")
        print(f"Tau             : {self.tau}")
        print(f"LR Min Ratio    : {self.lr_min_ratio}")
        print('+' * 50)
