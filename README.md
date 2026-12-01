# DAPS_quantEM

<p align="center"><img src="docs/overview.jpg" alt="DAPS x quantem: 4D-STEM data, diffusion prior plus multislice physics, 3D potential" width="560"></p>

3D electrostatic-potential reconstruction from 4D-STEM (CBED) data with
Decoupled Annealing Posterior Sampling (DAPS), using a 3D EDM diffusion prior and a
differentiable multislice forward model built on [quantem](https://github.com/ophusgroup/quantem).

Each DAPS annealing level does three things:

1. **Reverse diffusion.** The probability-flow ODE denoises `x_t` into `x0_hat`.
2. **MCMC.** Langevin steps pull `x0_hat` toward the measured CBED, giving `x0_y`.
3. **Re-noise.** `x_t = x0_y + sigma_next * noise`.

The measurement weight `1/tau^2` can be held constant or scheduled over annealing progress.

## Repository layout

| Path | Contents |
|---|---|
| `sampler.py`, `cores/` | DAPS sampler (including the tau schedule), MCMC, EDM noise schedules |
| `model/` | 3D U-Net (`model/ddpm/`) and EDM preconditioning |
| `forward_operator/ptychography_quantem.py` | quantem multislice CBED operator |
| `forward_operator/depth_regularized.py` | Optional depth (z) regularization wrapper |
| `data.py` | Datasets and `normalize_v` / `denormalize_v` |
| `eval.py` | Metrics (`v_nrmse`, `measurement_residual`, ...) |
| `train_diffraction_ddpm.py` | Training of the 3D prior |
| `posterior_sample.py` | Hydra entry point for posterior sampling |
| `scripts/run_daps.py` | DAPS reconstruction driver (cold or warm start) |
| `scripts/run_quantem_baseline.py` | Iterative quantem ptychography baseline |
| `scripts/scan_vstack_stats.py` | Global normalization statistics for training |
| `scripts/verify_ptych_forward.py` | Forward-model check against stored CBED |
| `data_generation/` | Materials Project download and abTEM simulation/export |
| `configs/` | Hydra configs (model, data, task, sampler) |

## Installation

```bash
conda env create -f environment.yml
conda activate pty_daps
bash scripts/setup_pty_daps.sh          # PyTorch + requirements.txt
pip install quantem==0.1.9              # forward model / baseline
pip install abtem==1.1.0 ase pymatgen mp-api   # only for data generation
```

## 1. Generate data

```bash
cd data_generation
export MP_API_KEY="..."                 # Materials Project API key
python download_mp_metal_cifs.py        # strict-metal training pool
python download_mp_oxide_cifs.py        # oxide test structures
```

`training_materials_mp_ids.csv` lists the exact 7,144 Materials Project IDs used to train
the prior. Use it to fix the training set, because the live database changes over time.
`test_materials.txt` and `heldout_materials.txt` list the evaluation crystals.

Simulate 4D-STEM data with abTEM: a 12 x 12 x 8 Å cell, 64 x 64 px (0.1875 Å/px),
1 Å slices, 120 kV, a 25 mrad probe, and a 16 x 16 scan with a 0.6 Å step:

```bash
python export_abtem_to_h5.py --cif-dir mp_metal_cifs/cif --out-dir exports/mp_12A_64 \
  --cell 12 12 8 --sampling 0.1875 --slice-thickness 1 --energy 120e3 --semiangle 25 \
  --defocus 0 --scan-gpts 16 16 --scan-step 0.6 0.6 --detector-max-angle full --skip-existing
```

Each output `sample_<mp-id>_<formula>.h5` contains `object/V_stack (Nz, Ny, Nx)` in V·Å,
`measurement/CBED (Nx, Ny, Nqx, Nqy)`, the probe, and the microscope parameters. See the
module docstring of `export_abtem_to_h5.py` for the full layout.

## 2. Train the 3D prior

```bash
python scripts/scan_vstack_stats.py --root <exports>/mp_12A_64 --use-arcsinh
NUM_WORKERS=0 python train_diffraction_ddpm.py \
  --config configs/model/vstack3d_edm.yaml \
  --data-config configs/data/abtem-vstack.yaml
```

Set `root` and `norm_stats_path` in `configs/data/abtem-vstack.yaml` to your export folder.
The normalization statistics are stored in the checkpoint and reused automatically at inference.

## 3. Check the forward model

```bash
python scripts/verify_ptych_forward.py --h5 <sample.h5> --out-dir results/forward_check
```

The operator applied to the ground-truth potential should reproduce the stored CBED to
about 1e-4 relative error. Stop if this check fails.

## 4. quantem baseline

```bash
python scripts/run_quantem_baseline.py --h5 <sample.h5> --niter 500 --tv-z 10 --device cuda \
  --out-dir results/baseline/<material>
```

## 5. DAPS reconstruction

Create a run directory once. `posterior_sample.py` writes the resolved Hydra config to
`results/<name>/config.yaml`:

```bash
python posterior_sample.py +model=vstack3d_edm +data=ptych-vstack-inference \
  +task=ptychography_vstack +sampler=edm_daps task_group=pixel batch_size=1 num_runs=1 \
  eval_fn_list=[v_nrmse,measurement_residual] name=run_base \
  data.root=<sample.h5> task.pixel.operator.h5_path=<sample.h5>
```

Then run DAPS from pure noise:

```bash
# Constant guidance (per-frame cross-entropy loss, fixed tau = 0.002)
python scripts/run_daps.py --run-dir results/run_base --h5-path <sample.h5> \
  --operator ptychography_quantem --warm-start-npy results/baseline/<material>/v_stack_quantem.npy \
  --cold-start --sigma-starts 80 --no-local-renoise --lr 1e-3 \
  --loss-type ce --tau 0.002 \
  --mcmc-num-steps 100 --annealing-num-steps 100 --max-data-term 400 --max-score 400 --seed 42

# Scheduled guidance (squared-intensity loss, tau0 = 1.2e-6, sigmoid schedule kappa = 12, r0 = 0.4)
python scripts/run_daps.py --run-dir results/run_base --h5-path <sample.h5> \
  --operator ptychography_quantem --warm-start-npy results/baseline/<material>/v_stack_quantem.npy \
  --cold-start --sigma-starts 80 --no-local-renoise --lr 1e-3 \
  --loss-type l2_int --tau 1.2e-6 \
  --tau-anneal-enabled --tau-anneal-steepness -12 --tau-anneal-midpoint 0.4 \
  --mcmc-num-steps 100 --annealing-num-steps 100 --max-data-term 400 --max-score 400 --seed 42
```

Each run writes `<out-dir-prefix>_sigma<sigma_start>/daps_result.pt` (default prefix
`results/daps`; set `--out-dir-prefix` per crystal and seed). Omit `--cold-start` and use a
small `--sigma-starts` (e.g. 1) to warm-start from the quantem baseline instead.

The two configurations differ in both the data loss and the measurement weight. Constant
guidance uses the cross-entropy loss with a fixed `1/tau^2`. Scheduled guidance uses the
squared-intensity loss, and its `1/tau^2` grows by about 120x over annealing. With `--cold-start`,
the baseline volume is only used for the comparison metrics. If you change the data loss,
detector or dose, rescale tau so the data-term magnitude stays comparable:
`tau_new = tau_ce * sqrt(|grad L_new| / |grad L_ce|)`.

## Conventions

- `scan_order = 'xy'`: CBED axis 0 is the fast x scan and axis 1 the slow y scan.
  `V_stack` is `(Nz, Ny, Nx)`.
- The transmission function is `T = exp(i * sigma_interaction * V)` with V in V·Å per slice.
  `sigma_interaction` (physics) is unrelated to the diffusion noise level sigma.
- `operator.gradient(x, y)` returns `+grad loss`, and the MCMC step negates it.

## Current Limitations

The current framework has been evaluated using simulated 4D-STEM data under controlled,
noise-free conditions. The nominal axial slice spacing of 1 Å represents numerical
discretization and should not be interpreted as the achieved axial resolution.

Although diffusion-guided reconstruction improves diffraction consistency and
projected-potential accuracy, accurate depth localization remains challenging.
Reconstruction variability across random seeds and the limitations of residual-based
selection indicate that measurement agreement alone is insufficient to establish accurate
3D structural recovery.

Further work will investigate realistic electron doses, thicker specimens, nonuniform
surfaces, structural defects, probe uncertainties, and experimental 4D-STEM datasets.

## Acknowledgements

The sampler builds on [DAPS](https://github.com/zhangbingliang2019/DAPS) (Zhang et al., 2025).
The forward model uses [quantem](https://github.com/ophusgroup/quantem). Data are simulated with
[abTEM](https://github.com/abTEM/abTEM) from [Materials Project](https://materialsproject.org) structures.
