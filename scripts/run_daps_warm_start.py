"""DAPS reconstruction driver for 3D potentials from CBED (cold or warm start).

Loads the model/data/sampler/task settings from ``<run-dir>/config.yaml`` (as written by
posterior_sample.py), then runs DAPS with the MCMC/tau settings given on the command line.
sampler.py and cores/mcmc.py are used unmodified; the start point and the annealing
schedule's sigma_max are set here:

    x_base  = normalize_v(baseline reconstruction)        (from run_quantem_baseline.py)
    x_start = x_base + sigma_start * randn_like(x_base)   (warm start), or
    x_start = sigma_start * randn_like(x_base)            (--cold-start; baseline used for metrics only)
    annealing_scheduler_config.sigma_max = sigma_start

Example (cold start from pure noise, scheduled guidance):
    python scripts/run_daps_warm_start.py --run-dir results/run_base --h5-path <sample.h5> \\
        --operator ptychography_quantem --warm-start-npy <v_stack_quantem.npy> \\
        --cold-start --sigma-starts 80 --no-local-renoise --lr 1e-3 \\
        --loss-type l2_int --tau 1.2e-6 --tau-anneal-enabled \\
        --tau-anneal-steepness -12 --tau-anneal-midpoint 0.4 \\
        --max-data-term 400 --max-score 400 --seed 42
"""
import argparse
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

sys.path.insert(0, '.')
from model import get_model
from data import get_dataset, normalize_v
from forward_operator import get_operator
from sampler import DAPS


def nrmse(pred: torch.Tensor, gt: torch.Tensor) -> float:
    return (torch.norm(pred - gt) / torch.norm(gt).clamp(min=1e-12)).item()


def corr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    a = pred.detach().flatten().cpu().double()  # MPS has no float64
    b = gt.detach().flatten().cpu().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def l2(t: torch.Tensor) -> float:
    return t.detach().flatten().norm().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', default='results/v4_LaPd_full')
    ap.add_argument('--warm-start-npy', dest='warm_start_npy',
                    default='results/quantem_baseline/v_stack_quantem.npy',
                    help='physical-V (Nz,Ny,Nx) .npy from scripts/run_quantem_baseline.py')
    ap.add_argument('--cold-start', action='store_true',
                    help='initialize from sigma_start * noise only, without adding the normalized '
                         'baseline volume. This provides an exact matched cold-start control while '
                         'leaving all DAPS/MCMC settings unchanged.')
    ap.add_argument('--out-dir-prefix', default='results/v4_daps_warmstart_lr1e-3')
    ap.add_argument('--sigma-starts', type=float, nargs='+', default=[1.0])
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--tau', type=float, default=0.002)
    ap.add_argument('--mcmc-num-steps', type=int, default=100)
    ap.add_argument('--annealing-num-steps', type=int, default=100)
    ap.add_argument('--lr-min-ratio', type=float, default=0.05)
    ap.add_argument('--max-data-term', type=float, default=10.0)
    ap.add_argument('--max-score', type=float, default=10.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--local-renoise', action='store_true', default=True)
    ap.add_argument('--no-local-renoise', dest='local_renoise', action='store_false')
    ap.add_argument('--deterministic-diagnostic', dest='deterministic_diagnostic', action='store_true', default=True,
                     help="default True (unchanged behavior, every prior run in this study): disables "
                          "the inner MCMC update's stochastic Langevin noise term, using plain "
                          "deterministic gradient ascent on the DAPS score instead. Diagnostics "
                          "originally showed Langevin noise dominated the deterministic drift at the "
                          "tested learning rates.")
    ap.add_argument('--stochastic-mcmc', dest='deterministic_diagnostic', action='store_false',
                     help="opt-in: re-enable the inner MCMC's stochastic Langevin noise term "
                          "(sqrt(2*lr)*eps added each inner step), i.e. deterministic_diagnostic=False. "
                          "Never tested in the current full-marginal-renoise, lr=1e-3 configuration.")
    ap.add_argument('--tau-anneal-enabled', action='store_true', default=False,
                     help='opt-in (default False): anneal tau UP over the trajectory (data term '
                          'weaker late), per DAPS.__init__ docstring in sampler.py. Popped from '
                          'mcmc_sampler_config by DAPS itself -- not a MCMCSampler constructor arg.')
    ap.add_argument('--tau-anneal-midpoint', type=float, default=0.4)
    ap.add_argument('--tau-anneal-steepness', type=float, default=12.0)
    ap.add_argument('--tau-anneal-floor', type=float, default=1e-3)
    ap.add_argument('--prior-solver', default='gaussian', choices=['gaussian', 'score-min', 'score-t', 'exact'],
                     help="MCMCSampler's prior_solver (default 'gaussian', UNCHANGED from every prior run in "
                          "this investigation). 'score-min' calls the REAL trained model.score(x0hat, "
                          "prior_sigma_min) instead of the self-cancelling gaussian-bridge proxy -- see "
                          "--prior-sigma-min. Only ever tested once before (prior_sigma_min=0.01 default, "
                          "badly over-saturated, ~91% score clip).")
    ap.add_argument('--prior-sigma-min', type=float, default=0.01,
                     help="scale for 'score-min': prior_term = model.score(x0hat, prior_sigma_min) = "
                          "(tweedie(x0hat,s)-x0hat)/s^2 -- SMALLER value -> LARGER prior_term (inverse-square "
                          "scaling). Default 0.01 is MCMCSampler's own default and is what over-saturated "
                          "previously; try larger values (e.g. 0.05-0.5) to tame it. Ignored unless "
                          "--prior-solver score-min.")
    ap.add_argument('--prior-mode', default='raw', choices=['raw', 'weighted', 'norm_balanced'],
                     help="default 'raw': prior_term used exactly as get_prior_score() returns it "
                          "(what every run so far used). 'weighted': prior_term *= --prior-weight. "
                          "'norm_balanced': prior_term scaled so its norm is --prior-ratio times "
                          "data_term's CURRENT norm, adapting to data_term's own scale instead of a "
                          "fixed absolute weight. See cores/mcmc.py MCMCSampler docstring.")
    ap.add_argument('--prior-weight', type=float, default=1.0, help="for --prior-mode weighted")
    ap.add_argument('--prior-ratio', type=float, default=0.25, help="for --prior-mode norm_balanced")
    ap.add_argument('--h5-path', default=None,
                     help="override the h5 file used for GT/dataset AND the operator's measurement "
                          "(cfg.data.root and cfg.task[task_group].operator.h5_path), both of which "
                          "--run-dir's saved config.yaml otherwise hardcodes to whatever material that "
                          "run was originally built for. Required when testing a different material than "
                          "--run-dir's own h5 -- otherwise GT/measurement silently stay on the OLD material "
                          "while only the warm-start seed (--warm-start-npy) changes.")
    ap.add_argument('--depth-reg', default='none', choices=['none', 'tvz_l2', 'tvz_huber', 'zblur'],
                     help="opt-in (default 'none', unchanged behavior): wrap the operator in "
                          "forward_operator.depth_regularized.DepthRegularizedOperator, adding "
                          "lambda * R(x) to the loss/gradient MCMCSampler sees (operator.__call__ "
                          "stays pure physics, so phys_res is unaffected). Calibration shows these "
                          "penalties are flip/shift-invariant (cannot fix rigid depth-placement "
                          "ambiguity) but do penalize non-rigid/scrambled depth error -- only "
                          "expect a positive effect on materials diagnosed as non-shift-type.")
    ap.add_argument('--depth-lambda', type=float, default=0.0,
                     help="penalty weight lambda; ignored if --depth-reg none. Pick via the "
                          "gradient-norm ratio rho = lambda*||grad_R||/||grad_data|| at a "
                          "representative final_x, not a raw guess.")
    ap.add_argument('--depth-space', default='normalized', choices=['normalized', 'phase'],
                     help="'normalized' for tvz_l2/tvz_huber (default); 'phase' for zblur "
                          "(regularizes the physical phase sigma_interaction*V).")
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--loss-type', default=None, choices=['ce', 'l1', 'l2', 'l2_int'],
                    help="override the operator's data loss (default: keep the run-dir config, i.e. ce)")
    ap.add_argument('--operator', default=None,
                    choices=['ptychography_quantem'],
                    help="override the forward-model operator from --run-dir's config.yaml")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cfg = OmegaConf.load(run_dir / 'config.yaml')
    task_group = cfg.task[cfg.task_group]
    if args.h5_path is not None:
        cfg.data.root = args.h5_path
        task_group.operator.h5_path = args.h5_path
    if args.operator is not None:
        task_group.operator.name = args.operator
    if args.loss_type is not None:
        task_group.operator.loss_type = args.loss_type

    model_cfg = dict(cfg.model)
    model_cfg['model_config'] = dict(model_cfg['model_config'])
    model_cfg['model_config']['use_checkpoint'] = False
    model = get_model(device=args.device, **model_cfg)
    train_norm_stats = getattr(model, 'norm_stats', None)
    dataset = get_dataset(**cfg.data, norm_stats=train_norm_stats)
    total_number = len(dataset)
    images = dataset.get_data(total_number, 0).to(args.device)  # GT, normalized

    operator = get_operator(**dict(task_group.operator), device=args.device)
    active_norm_stats = getattr(dataset, 'norm_stats', None)
    if active_norm_stats is not None and hasattr(operator, 'norm_stats'):
        operator.norm_stats = active_norm_stats
    if args.depth_reg != 'none':
        from forward_operator.depth_regularized import DepthRegularizedOperator
        operator = DepthRegularizedOperator(operator, kind=args.depth_reg, lam=args.depth_lambda,
                                             space=args.depth_space)
        print(f"[depth-reg] kind={args.depth_reg}  lambda={args.depth_lambda}  space={args.depth_space}")
    sigma_meas = getattr(operator, 'sigma', 0.0)
    measurement = dataset.get_measurements(total_number, sigma=sigma_meas).to(args.device)

    # --- load baseline volume, convert to diffusion-model coordinates (round-trip-verified by
    # scripts/check_warm_start_roundtrip.py -- run that first) ---
    import numpy as np
    v_init_physical = np.load(args.warm_start_npy).astype('float32')
    v_init_t = torch.from_numpy(v_init_physical).to(args.device)
    x_base = normalize_v(v_init_t, active_norm_stats).unsqueeze(0).unsqueeze(0)  # (1,1,Nz,Ny,Nx)

    # --- init-vs-GT metrics BEFORE any DAPS step (requirement 8) ---
    corr_init = corr(x_base, images)
    vnrmse_init = nrmse(x_base, images)
    with torch.no_grad():
        phys_res_init = ((operator(x_base) - measurement).norm() / measurement.norm().clamp(min=1e-12)).item()
    print(f"init (before DAPS): corr(init,GT)={corr_init:.4f}  v_nrmse={vnrmse_init:.4f}  "
          f"CBED_residual={phys_res_init:.4f}")

    annealing_cfg_base = dict(cfg.sampler.annealing_scheduler_config)
    annealing_cfg_base['num_steps'] = args.annealing_num_steps
    diffusion_cfg = dict(cfg.sampler.diffusion_scheduler_config)

    summary = []
    for sigma_start in args.sigma_starts:
        print(f"\n{'#'*110}\n# sigma_start={sigma_start:.3g}\n{'#'*110}")

        annealing_cfg = dict(annealing_cfg_base, sigma_max=sigma_start)
        mcmc_cfg = dict(
            num_steps=args.mcmc_num_steps, lr=args.lr, tau=args.tau, lr_min_ratio=args.lr_min_ratio,
            prior_solver=args.prior_solver, prior_sigma_min=args.prior_sigma_min, mc_algo='langevin',
            prior_mode=args.prior_mode, prior_weight=args.prior_weight, prior_ratio=args.prior_ratio,
            max_data_term=args.max_data_term, max_score=args.max_score,
            deterministic_diagnostic=args.deterministic_diagnostic,
            tau_anneal_enabled=args.tau_anneal_enabled,
            tau_anneal_midpoint=args.tau_anneal_midpoint,
            tau_anneal_steepness=args.tau_anneal_steepness,
            tau_anneal_floor=args.tau_anneal_floor,
        )
        daps = DAPS(annealing_scheduler_config=annealing_cfg,
                    diffusion_scheduler_config=dict(diffusion_cfg),
                    mcmc_sampler_config=mcmc_cfg,
                    local_renoise_enabled=args.local_renoise)
        print(f"local_renoise_enabled={daps.local_renoise_enabled}  sigma_start={sigma_start}  "
              f"annealing_num_steps={args.annealing_num_steps}  "
              f"tau_anneal_enabled={daps.tau_anneal_enabled}")

        torch.manual_seed(args.seed)
        noise = sigma_start * torch.randn_like(x_base)
        x_start = noise if args.cold_start else x_base + noise
        dist_from_init0 = (x_start - x_base).norm().item()
        print(f"initialization={'cold: sigma*noise' if args.cold_start else 'warm: init+sigma*noise'}")

        final_x = daps.sample(model, x_start, operator, measurement, evaluator=None,
                               record=True, verbose=True, gt=images)
        daps.trajectory.compile()
        traj = daps.trajectory

        has_nan = torch.isnan(final_x).any().item()
        xt_all = traj.tensor_data['xt']
        x0y_all = traj.tensor_data['x0y']
        x0hat_all = traj.tensor_data['x0hat']
        sigma_all = traj.value_data['sigma'].numpy()
        T = sigma_all.shape[0]

        header = (f"{'step':>4} {'sigma':>9} {'corr_x0hat':>10} {'corr_x0y':>9} "
                  f"{'vnrm_x0hat':>10} {'vnrm_x0y':>9} {'meas_res':>9} {'|x0hat-init0|':>15}")
        print(header)
        rows = []
        step_nan = False
        for i in range(T):
            sigma_i = float(sigma_all[i])
            x0hat_i = x0hat_all[i].to(args.device)
            x0y_i = x0y_all[i].to(args.device)
            if torch.isnan(x0hat_i).any() or torch.isnan(x0y_i).any():
                step_nan = True
            with torch.no_grad():
                corr_hat = corr(x0hat_i, images)
                corr_y = corr(x0y_i, images)
                vnrmse_hat = nrmse(x0hat_i, images)
                vnrmse_y = nrmse(x0y_i, images)
                meas_res = ((operator(x0y_i) - measurement).norm() / measurement.norm().clamp(min=1e-12)).item()
                dist_from_init = (x0hat_i - x_base).norm().item()
            row = dict(step=i, sigma=sigma_i, corr_x0hat=corr_hat, corr_x0y=corr_y,
                       vnrmse_x0hat=vnrmse_hat, vnrmse_x0y=vnrmse_y, meas_residual=meas_res,
                       dist_from_init0=dist_from_init)
            rows.append(row)
            print(f"{i:4d} {sigma_i:9.4f} {corr_hat:10.4f} {corr_y:9.4f} "
                  f"{vnrmse_hat:10.4f} {vnrmse_y:9.4f} {meas_res:9.4f} {dist_from_init:15.4f}")

        if step_nan:
            print(f"  ### sigma_start={sigma_start:.3g}: NaN detected mid-trajectory -- UNSTABLE.")

        phys_res_final = ((operator(final_x) - measurement).norm() / measurement.norm().clamp(min=1e-12)).item()
        v_nrmse_final = nrmse(final_x, images)
        corr_final = corr(final_x, images) if not (has_nan or step_nan) else float('nan')

        print(f"\n  === sigma_start={sigma_start:.3g} FINAL === corr={corr_final:.4f}  "
              f"v_nrmse={v_nrmse_final:.4f}  phys_res={phys_res_final:.4f}  NaN={has_nan or step_nan}  "
              f"|x_start-init0|={dist_from_init0:.4f}")

        out_dir = Path(f"{args.out_dir_prefix}_sigma{sigma_start:g}")
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            'final_x': final_x.cpu(), 'rows': rows, 'sigma_start': sigma_start,
            'lr': args.lr, 'tau': args.tau, 'mcmc_num_steps': args.mcmc_num_steps,
            'annealing_num_steps': args.annealing_num_steps, 'seed': args.seed,
            'cold_start': args.cold_start,
            'depth_reg': args.depth_reg, 'depth_lambda': args.depth_lambda, 'depth_space': args.depth_space,
            'local_renoise_enabled': args.local_renoise, 'deterministic_diagnostic': args.deterministic_diagnostic,
            'tau_anneal_enabled': args.tau_anneal_enabled,
            'tau_anneal_midpoint': args.tau_anneal_midpoint,
            'tau_anneal_steepness': args.tau_anneal_steepness,
            'tau_anneal_floor': args.tau_anneal_floor,
            'corr_init': corr_init, 'vnrmse_init': vnrmse_init, 'phys_res_init': phys_res_init,
            'corr_final': corr_final, 'v_nrmse_final': v_nrmse_final, 'phys_res_final': phys_res_final,
            'has_nan': has_nan or step_nan, 'dist_start_from_init0': dist_from_init0,
        }, out_dir / 'daps_warm_start_result.pt')
        print(f"  [saved] {out_dir}/daps_warm_start_result.pt")

        summary.append(dict(sigma_start=sigma_start, corr_final=corr_final, v_nrmse_final=v_nrmse_final,
                             phys_res_final=phys_res_final, has_nan=has_nan or step_nan))

    print(f"\n\n{'='*100}\nWARM-START SWEEP SUMMARY\n{'='*100}")
    print(f"init reference: corr={corr_init:.4f}  v_nrmse={vnrmse_init:.4f}  CBED_res={phys_res_init:.4f}")
    print(f"{'sigma_start':>11} {'corr_final':>11} {'v_nrmse':>9} {'phys_res':>9} {'NaN':>5}")
    for s in summary:
        print(f"{s['sigma_start']:11.3g} {s['corr_final']:11.4f} {s['v_nrmse_final']:9.4f} "
              f"{s['phys_res_final']:9.4f} {str(s['has_nan']):>5}")


if __name__ == '__main__':
    main()
