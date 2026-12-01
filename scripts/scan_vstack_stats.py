#!/usr/bin/env python3
"""
Scan abTEM ``object/V_stack`` volumes and report global normalization statistics.

The 3D electrostatic-potential prior uses ONE global normalization for the whole
training set (never per-volume), so the statistics must be measured up front and
frozen into ``norm_stats.json`` before training starts.

Axis convention: ``object/V_stack`` is (Nz, Ny, Nx). This is not a guess -- the
exporter transposes abTEM's native (Nz, Nx, Ny) via ``xy_to_yx`` in
``data_generation/export_abtem_to_h5.py``.

Usage:
    python scripts/scan_vstack_stats.py --root ../abTEM-dev/my_run/exports
    python scripts/scan_vstack_stats.py --root <dir> --p-low 0.1 --p-high 99.9
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

# Allow running as: python scripts/scan_vstack_stats.py
_DAPS_ROOT = Path(__file__).resolve().parent.parent
if str(_DAPS_ROOT) not in sys.path:
    sys.path.insert(0, str(_DAPS_ROOT))

from data import compute_v_norm_stats  # noqa: E402

V_STACK_KEY = 'object/V_stack'

# Percentiles reported for every scan so the choice of clipping range is made
# from evidence rather than from a single volume's extremes.
REPORT_PERCENTILES = (0.01, 0.1, 1.0, 50.0, 99.0, 99.9, 99.99)

# Candidate high-side clipping ranges whose clipped fraction is always reported.
CANDIDATE_RANGES = ((0.0, 100.0), (0.0, 99.99), (0.0, 99.9), (0.1, 99.9), (1.0, 99.0))


def find_h5_files(root: Path, pattern: str = '*.h5'):
    """Return every HDF5 file under ``root`` that actually contains V_stack."""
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
    return found


def read_spatial_metadata(f: h5py.File) -> dict:
    """Pull dx / dy / dz out of an open HDF5 file, tolerating missing keys.

    ``pixel_size_x`` / ``pixel_size_y`` are group attributes on ``object`` while
    ``pixel_size_real`` and ``slice_thickness`` are datasets, so both access
    patterns have to be tried.
    """
    meta = {'dx': None, 'dy': None, 'dz': None, 'v_units': None}
    obj = f.get('object')
    if obj is None:
        return meta

    if 'pixel_size_x' in obj.attrs:
        meta['dx'] = float(obj.attrs['pixel_size_x'])
    if 'pixel_size_y' in obj.attrs:
        meta['dy'] = float(obj.attrs['pixel_size_y'])

    if meta['dx'] is None and 'pixel_size_real' in obj:
        meta['dx'] = float(np.asarray(obj['pixel_size_real']))
    if meta['dy'] is None and 'pixel_size_real' in obj:
        meta['dy'] = float(np.asarray(obj['pixel_size_real']))

    if 'slice_thickness' in obj:
        meta['dz'] = float(np.asarray(obj['slice_thickness']))

    v_units = f[V_STACK_KEY].attrs.get('V_units')
    if v_units is not None:
        meta['v_units'] = v_units.decode() if isinstance(v_units, bytes) else str(v_units)
    return meta


def scan(paths, p_low: float, p_high: float, scheme: str, use_arcsinh: bool = False):
    """Accumulate exact global statistics across every volume.

    All voxels are concatenated so the percentiles are exact rather than an
    average of per-file percentiles, which would be wrong.
    """
    if not paths:
        raise SystemExit(f"No HDF5 files containing '{V_STACK_KEY}' were found.")

    chunks = []
    per_file = []
    count = 0
    total = 0.0
    total_sq = 0.0
    gmin = np.inf
    gmax = -np.inf
    metadata = None

    for path in paths:
        with h5py.File(path, 'r') as f:
            dset = f[V_STACK_KEY]
            if dset.ndim != 3:
                raise SystemExit(
                    f"{path}: '{V_STACK_KEY}' has ndim={dset.ndim}, expected 3 (Nz, Ny, Nx)."
                )
            v = np.asarray(dset[:], dtype=np.float64)
            if metadata is None:
                metadata = read_spatial_metadata(f)

        nz, ny, nx = v.shape
        count += v.size
        total += float(v.sum())
        total_sq += float((v ** 2).sum())
        gmin = min(gmin, float(v.min()))
        gmax = max(gmax, float(v.max()))
        chunks.append(v.ravel())
        per_file.append({
            'path': str(path),
            'shape': [int(nz), int(ny), int(nx)],
            'min': float(v.min()),
            'max': float(v.max()),
            'mean': float(v.mean()),
        })
        print(f"  {path.name:38s} shape=({nz},{ny},{nx})  "
              f"min={v.min():.6g}  max={v.max():.6g}  mean={v.mean():.6g}")

    flat = np.concatenate(chunks)
    mean = total / count
    # Guard against tiny negative variance from float cancellation.
    var = max(total_sq / count - mean ** 2, 0.0)
    std = float(np.sqrt(var))

    pct = {f'p{q}': float(np.percentile(flat, q)) for q in REPORT_PERCENTILES}

    print("\n=== GLOBAL STATISTICS (physical units) ===")
    print(f"  files          = {len(paths)}")
    print(f"  voxels         = {count}")
    print(f"  min            = {gmin:.6g}")
    print(f"  max            = {gmax:.6g}")
    print(f"  mean           = {mean:.6g}")
    print(f"  std            = {std:.6g}")
    for q in REPORT_PERCENTILES:
        print(f"  p{q:<8} = {pct[f'p{q}']:.6g}")

    print("\n=== CANDIDATE CLIPPING RANGES ===")
    print("  (clipped fraction and resulting sigma_data proxy after mapping to [-1, 1])")
    candidates = []
    for lo_q, hi_q in CANDIDATE_RANGES:
        cand_stats = compute_v_norm_stats(
            flat, scheme='candidate', p_low=lo_q, p_high=hi_q, use_arcsinh=use_arcsinh,
        )
        clipped = cand_stats['clipped_fraction']
        x_std = cand_stats['expected_sigma_data']
        work = np.arcsinh(flat / cand_stats['arcsinh_scale']) if use_arcsinh else flat
        u = np.clip((work - cand_stats['v_min']) / (cand_stats['v_max'] - cand_stats['v_min']), 0.0, 1.0)
        x_mean = float((2.0 * u - 1.0).mean())
        entry = {
            'p_low': lo_q, 'p_high': hi_q,
            'v_min': cand_stats['v_min'], 'v_max': cand_stats['v_max'],
            'clipped_fraction': clipped, 'normalized_std': x_std,
            'normalized_mean': x_mean,
        }
        if use_arcsinh:
            entry['arcsinh_scale'] = cand_stats['arcsinh_scale']
        candidates.append(entry)
        print(f"  p_low={lo_q:<6} p_high={hi_q:<7} v_min={cand_stats['v_min']:11.5g} "
              f"v_max={cand_stats['v_max']:11.5g}  clipped={clipped * 100:8.4f}%  "
              f"x_std={x_std:.4f}  x_mean={x_mean:+.4f}")

    core_stats = compute_v_norm_stats(
        flat, scheme=scheme, p_low=p_low, p_high=p_high, use_arcsinh=use_arcsinh,
        v_units=(metadata or {}).get('v_units'),
    )
    v_min = core_stats['v_min']
    v_max = core_stats['v_max']
    clipped_fraction = core_stats['clipped_fraction']
    x_selected_std = core_stats['expected_sigma_data']
    work = np.arcsinh(flat / core_stats['arcsinh_scale']) if use_arcsinh else flat
    u = np.clip((work - v_min) / (v_max - v_min), 0.0, 1.0)
    x_selected_mean = float((2.0 * u - 1.0).mean())

    print("\n=== SELECTED NORMALIZATION ===")
    print(f"  scheme            = {scheme}")
    print(f"  use_arcsinh       = {use_arcsinh}")
    if use_arcsinh:
        print(f"  arcsinh_scale     = {core_stats['arcsinh_scale']:.6g}")
    print(f"  p_low / p_high    = {p_low} / {p_high}")
    print(f"  v_min / v_max     = {v_min:.6g} / {v_max:.6g}"
          + (" (arcsinh space)" if use_arcsinh else " (physical V·Å)"))
    print(f"  clipped fraction  = {clipped_fraction * 100:.4f}%")
    print(f"  normalized std    = {x_selected_std:.6g}   (expected sigma_data)")
    print(f"  normalized mean   = {x_selected_mean:+.6g}")
    if clipped_fraction > 0:
        print("  NOTE: clipping is ACTIVE -- the inverse transform is only exact for "
              "unclipped voxels.")

    shapes = [entry['shape'] for entry in per_file]
    nz_values = sorted({s[0] for s in shapes})
    ny_values = sorted({s[1] for s in shapes})
    nx_values = sorted({s[2] for s in shapes})
    print("\n=== SHAPES ===")
    print(f"  Nz values = {nz_values}   (variable Nz is allowed; full depth always used)")
    print(f"  Ny values = {ny_values}")
    print(f"  Nx values = {nx_values}")
    if len(ny_values) > 1 or len(nx_values) > 1:
        print("  WARNING: Ny/Nx are not consistent across files; the dataset will reject this.")

    norm_stats = {
        **core_stats,
        'global': {
            'min': gmin, 'max': gmax, 'mean': mean, 'std': std,
            'voxels': int(count), 'files': len(paths),
            'percentiles': pct,
        },
        'candidates': candidates,
        'shapes': {'nz': nz_values, 'ny': ny_values, 'nx': nx_values},
        'spatial_metadata': metadata,
        'per_file': per_file,
    }
    return norm_stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', required=True,
                        help='Directory (searched recursively) or single HDF5 file.')
    parser.add_argument('--pattern', default='*.h5', help='Glob pattern for HDF5 files.')
    parser.add_argument('--p-low', type=float, default=0.0,
                        help='Lower percentile for v_min. Default 0.0 = true global min.')
    parser.add_argument('--p-high', type=float, default=100.0,
                        help='Upper percentile for v_max. Default 100.0 = true global max.')
    parser.add_argument('--scheme', default=None,
                        help="Scheme label. Defaults to 'global_arcsinh_minmax_-1_1' when "
                             "--use-arcsinh, else 'global_minmax_-1_1' (p 0/100) or "
                             "'global_percentile_-1_1'.")
    parser.add_argument('--use-arcsinh', action='store_true',
                        help='Apply asinh(V / std(V)) before global min-max to [-1, 1].')
    parser.add_argument('--out', default=None,
                        help='Where to write norm_stats.json. Default <root>/norm_stats.json.')
    args = parser.parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"Root does not exist: {root}")

    scheme = args.scheme
    if scheme is None:
        if args.use_arcsinh:
            scheme = 'global_arcsinh_minmax_-1_1'
        else:
            is_plain_minmax = args.p_low == 0.0 and args.p_high == 100.0
            scheme = 'global_minmax_-1_1' if is_plain_minmax else 'global_percentile_-1_1'

    print(f"Scanning '{V_STACK_KEY}' under: {root}")
    if args.use_arcsinh:
        print("Arcsinh compression: ENABLED (s = global std(V))")
    paths = find_h5_files(root, args.pattern)
    print(f"Found {len(paths)} file(s) containing '{V_STACK_KEY}':")

    norm_stats = scan(paths, args.p_low, args.p_high, scheme, use_arcsinh=args.use_arcsinh)

    out_path = Path(args.out) if args.out else (
        (root if root.is_dir() else root.parent) / 'norm_stats.json'
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as fh:
        json.dump(norm_stats, fh, indent=2)
    print(f"\nWrote {out_path}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
