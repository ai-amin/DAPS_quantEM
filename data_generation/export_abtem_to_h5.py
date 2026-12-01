#!/usr/bin/env python
"""Export an abTEM 4D-STEM simulation to the DAPS HDF5 exchange format.

Layout written by this script::

    attrs
      format_version          "1.1"
      scan_order              "xy"               # CBED[Nx, Ny, Nqx, Nqy]
      transmission_model      "T=exp(i*sigma*V)"
      source                  "abTEM"
      cif_path                input CIF used for the run

    structure/
      atomic_numbers          (N,) int32
      composition             string
      space_group             string

    object/
      V_stack                 (Nz, Ny, Nx) float32
        .V_units              "V*Ang"            # projected per slice, abTEM native
      pixel_size_real         scalar Angstrom
      slice_thickness         scalar Angstrom

    measurement/
      CBED                    (Nx, Ny, Nqx, Nqy) float32   # |psi|^2
      N_scan_fast             int                            # = Nx
      N_scan_slow             int                            # = Ny
      scan_step               scalar Angstrom

    probe/
      probe_complex           (1, Ny, Nx) complex64         # vacuum entrance psi(r)
      probe_pixel_size        scalar Angstrom

    microscope/
      beam_energy_kV          scalar kV
      wavelength              scalar Angstrom
      convergence_angle       scalar mrad
      defocus                 scalar Angstrom
      angular_pixel_size      scalar mrad/px
      tilt_x                  scalar mrad                   # beam tilt, fast/x axis
      tilt_y                  scalar mrad                   # beam tilt, slow/y axis
        .tilt_units           "mrad"
      sigma_interaction       scalar
        .sigma_units          "1/(V*Ang)"

abTEM orders the two trailing array axes as (x, y); this format wants (y, x), so
every array is transposed on the way out. abTEM stores each potential slice as the
z-integrated projected potential, which is what ``T = exp(i*sigma*V)`` consumes
directly, hence ``V_units = "V*Ang"`` and no division by ``slice_thickness``.

Usage
-----
Single structure::

    python export_abtem_to_h5.py                        # run/reuse simulation, write h5
    python export_abtem_to_h5.py --device cpu --scan-gpts 16 16
    python export_abtem_to_h5.py --verify-only out.h5   # inspect an existing file

Batch over a folder of CIFs, writing ``sample_<cif_stem>.h5`` per structure::

    python export_abtem_to_h5.py --cif-dir cod_cif --recursive --dry-run
    python export_abtem_to_h5.py --cif-dir cod_cif --recursive --out-dir exports
    python export_abtem_to_h5.py --cif-dir cod_cif --limit 5 --scan-gpts 8 8 --device cpu
    python export_abtem_to_h5.py --cif-dir cod_cif --out-dir exports --skip-existing
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

FORMAT_VERSION = "1.1"
SCAN_ORDER = "xy"
TRANSMISSION_MODEL = "T=exp(i*sigma*V)"
SOURCE = "abTEM"
V_UNITS = "V*Ang"
SIGMA_UNITS = "1/(V*Ang)"
TILT_UNITS = "mrad"


# ---------------------------------------------------------------------------
# configuration -- EDIT HERE to change a run
#
# Every abTEM input is a field of ``Config`` below, and every field also has a
# command-line flag (see ``parse_args``), so you can either edit the defaults
# here or override them per run, e.g.
#
#   python export_abtem_to_h5.py --cif my.cif -o out.h5 --scan-gpts 32 32 \
#       --detector-max-angle valid --device cpu
#
# ``build_simulation`` is the only place these values are consumed.
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """Simulation and export settings. Defaults mirror ``Abtem_try2.py``.

    Everything abTEM needs is in this one place. Each field maps to exactly one
    abTEM argument; see ``build_simulation`` for where it is used.
    """

    # --- INPUT / OUTPUT FILES ------------------------------------------------
    # Structure file. Supplies atom types and positions ONLY; the simulation box
    # below overrides whatever unit cell the CIF declares.
    cif_path: str = "orientation_marker_P1.cif"
    # Destination HDF5 file for DAPS.
    out_path: str = "efficient_sample_ni001.h5"
    # Optional 4D cache. Reused if it exists so a rerun skips the scan; None disables.
    zarr_path: Optional[str] = "ni_001_native_4dstem_gpu.zarr"

    # --- SPECIMEN / POTENTIAL -----------------------------------------------
    # Simulation box in Angstrom (x, y, z). x,y = field of view; z = thickness.
    # Passed to abtem.atoms.cut_cell, so it REPLACES the CIF cell.
    cell: tuple[float, float, float] = (40.0, 40.0, 16.0)
    # Multislice slice thickness in Angstrom. Number of slices = cell[2] / this.
    slice_thickness: float = 1.0
    # Scattering-factor parametrization: "lobato" or "kirkland".
    parametrization: str = "lobato"
    # Projected potential integration: "finite" (accurate) or "infinite" (faster).
    projection: str = "finite"

    # --- PROBE / OPTICS -----------------------------------------------------
    # Beam energy in eV. 120e3 eV = 120 kV.
    energy_ev: float = 120e3
    # Convergence semi-angle (aperture radius) in mrad.
    semiangle_mrad: float = 25.0
    # Defocus in Angstrom. 0 = focused at the entrance surface.
    defocus: float = 0.0
    # Beam tilt (fast/x, slow/y) in mrad, applied to the probe/propagator. The
    # potential is unaffected. (0.0, 0.0) = untilted beam.
    tilt_mrad: tuple[float, float] = (0.0, 0.0)
    # Real-space pixel size in Angstrom/px. Sets the wave grid:
    # gpts = cell[:2] / this  ->  40 Ang / 0.3125 = 128 x 128 pixels.
    # Smaller value = finer grid = higher max angle, but much slower.
    real_sampling: float = 0.3125

    # --- SCAN ---------------------------------------------------------------
    # Number of scan positions as (fast/x, slow/y). This is abTEM's axis order.
    scan_gpts: tuple[int, int] = (16, 16)
    # Scan step in Angstrom as (fast/x, slow/y). Scanned area = gpts * step,
    # centered inside the simulation box.
    scan_step: tuple[float, float] = (0.60, 0.60)

    # --- DETECTOR -----------------------------------------------------------
    # Max collection angle in mrad, or a keyword:
    #   "valid"  - largest angle free of antialiasing artefacts (recommended)
    #   "cutoff" - the antialiasing cutoff
    #   "full"   - the whole grid, including aliased corners
    # A number ABOVE the grid limit makes abTEM zero-pad the outer pixels.
    detector_max_angle: float | str = "full"

    # --- COMPUTE ------------------------------------------------------------
    # "gpu" (CuPy required) or "cpu".
    device: str = "gpu"

    # --- EXPORT (not passed to abTEM) ---------------------------------------
    # Above this size the CBED stack is streamed row-by-row instead of held in RAM.
    max_in_memory_gib: float = 4.0
    # HDF5 filter: "gzip", "lzf" or None. Note: HDFView 3.3.1 often fails to read
    # gzip data, so use None if you want to browse the file in HDFView.
    compression: Optional[str] = "gzip"
    # Replace out_path if it already exists.
    overwrite: bool = False

    def detector_angle(self) -> float | str:
        if isinstance(self.detector_max_angle, str):
            return self.detector_max_angle
        return float(self.detector_max_angle)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def to_numpy(array) -> np.ndarray:
    """Return a host numpy view, pulling back from CuPy when needed."""
    if hasattr(array, "get"):
        return np.asarray(array.get())
    return np.asarray(array)


def xy_to_yx(array: np.ndarray) -> np.ndarray:
    """Swap abTEM's trailing (x, y) axes into (y, x)."""
    return np.swapaxes(array, -2, -1)


def scalar(value, name: str) -> float:
    """Reject abTEM ensemble/distribution values where the schema needs a scalar."""
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(
            f"{name} must be a single value for this format, got {array.size} values. "
            "Export one ensemble member at a time."
        )
    return float(array.reshape(()))


def scalar_pair(pair, name: str, unit: str, rtol: float = 1e-6) -> tuple[float, float]:
    """Return (fast, slow) and warn when the schema's single scalar loses information."""
    fast, slow = float(pair[0]), float(pair[1])
    if not np.isclose(fast, slow, rtol=rtol):
        print(
            f"  warning: anisotropic {name} ({fast:.6g} vs {slow:.6g} {unit}); "
            f"storing the fast-axis value and recording both as attributes"
        )
    return fast, slow


def _reduced_composition(atoms) -> str:
    """Empirical formula reduced by gcd over element counts in the cell."""
    from collections import Counter
    from functools import reduce
    from math import gcd

    from ase.data import chemical_symbols

    counts = Counter(atoms.get_atomic_numbers())
    if not counts:
        return ""
    divisor = reduce(gcd, counts.values())
    parts: list[str] = []
    for number in sorted(counts):
        amount = counts[number] // divisor
        symbol = chemical_symbols[number]
        parts.append(f"{symbol}{amount}" if amount > 1 else symbol)
    return "".join(parts)


def _space_group_label(atoms) -> str:
    """Best-effort space-group string from ASE metadata, else ``P1``."""
    info = getattr(atoms, "info", None) or {}
    symbol = getattr(info.get("spacegroup"), "symbol", None)
    if symbol:
        return str(symbol).strip()
    for key in ("_space_group_name_H-M_alt", "_symmetry_space_group_name_H-M"):
        value = info.get(key)
        if value:
            return str(value).strip()
    return "P1"


def extract_structure(atoms) -> dict:
    """Collect atomic structure metadata from the post-cut_cell ASE Atoms object."""
    return {
        "atomic_numbers": np.asarray(atoms.get_atomic_numbers(), dtype=np.int32),
        "composition": _reduced_composition(atoms),
        "space_group": _space_group_label(atoms),
    }


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------
def build_simulation(cfg: Config):
    """Create the potential, probe, scan and detector on a matched grid."""
    import abtem
    from ase.io import read

    abtem.config.set({"device": cfg.device})

    atoms = read(cfg.cif_path)
    atoms = abtem.atoms.cut_cell(atoms, cell=cfg.cell)

    potential = abtem.Potential(
        atoms=atoms,
        slice_thickness=cfg.slice_thickness,
        parametrization=cfg.parametrization,
        projection=cfg.projection,
        plane="xy",
        periodic=True,
    )

    probe = abtem.Probe(
        energy=cfg.energy_ev,
        semiangle_cutoff=cfg.semiangle_mrad,
        defocus=cfg.defocus,
        sampling=cfg.real_sampling,
        soft=True,
        tilt=cfg.tilt_mrad,
    )
    probe.grid.match(potential)

    n_fast, n_slow = cfg.scan_gpts
    step_fast, step_slow = cfg.scan_step
    fov = (n_fast * step_fast, n_slow * step_slow)
    start = (
        (potential.extent[0] - fov[0]) / 2,
        (potential.extent[1] - fov[1]) / 2,
    )
    end = (start[0] + fov[0], start[1] + fov[1])

    scan = abtem.GridScan(
        start=start, end=end, gpts=cfg.scan_gpts, endpoint=False
    )

    detector = abtem.PixelatedDetector(
        max_angle=cfg.detector_angle(),
        resample=False,
        reciprocal_space=True,
        to_cpu=True,
    )

    print("simulation grid")
    print(f"  potential extent    {potential.extent} Ang")
    print(f"  potential gpts      {potential.gpts}")
    print(f"  potential sampling  {potential.sampling} Ang/px")
    print(f"  num slices          {potential.num_slices}")
    print(f"  probe sampling      {probe.sampling} Ang/px")
    print(f"  angular sampling    {probe.angular_sampling} mrad/px")
    print(f"  scan gpts (x, y)    {scan.gpts}")
    print(f"  scan sampling       {scan.sampling} Ang")
    print(f"  beam tilt (x, y)    {cfg.tilt_mrad} mrad")

    _warn_if_detector_pads(probe, cfg)
    return potential, probe, scan, detector, atoms


def _warn_if_detector_pads(probe, cfg: Config) -> None:
    """A numeric max_angle above the wave-grid limit makes abTEM zero-pad the CBED."""
    angle = cfg.detector_angle()
    if isinstance(angle, str):
        return

    try:
        limit = min(probe.full_cutoff_angles)
    except Exception:  # diagnostic only, never block the export
        return

    if angle > limit:
        print(
            f"  warning: detector max_angle {angle:g} mrad exceeds the wave-grid limit "
            f"{limit:.2f} mrad;\n"
            "           abTEM zero-pads the diffraction patterns beyond that angle. "
            "Consider\n"
            "           --detector-max-angle valid (or a value below the limit) to "
            "avoid empty pixels."
        )


def load_or_run_scan(cfg: Config, potential, probe, scan, detector):
    """Return the 4D measurements, reusing the zarr cache when present."""
    import abtem

    if cfg.zarr_path and os.path.exists(cfg.zarr_path):
        print(f"reusing cached 4D dataset: {cfg.zarr_path}")
        measurements = abtem.from_zarr(cfg.zarr_path)
        cached_scan = tuple(int(n) for n in measurements.shape[:2])
        if cached_scan != tuple(int(n) for n in scan.gpts):
            print(
                f"  warning: cached scan shape {cached_scan} differs from the "
                f"configured {tuple(scan.gpts)}; the cache wins. Delete "
                f"{cfg.zarr_path} or pass --zarr none to re-simulate."
            )
        return measurements

    print("running 4D-STEM simulation")
    measurements = probe.scan(
        potential,
        scan=scan,
        detectors=detector,
        max_batch="auto",
        lazy=True,
    )

    if cfg.zarr_path:
        print(f"  writing {cfg.zarr_path}")
        measurements.to_zarr(cfg.zarr_path, overwrite=True)
        return abtem.from_zarr(cfg.zarr_path)

    return measurements


# ---------------------------------------------------------------------------
# array extraction
# ---------------------------------------------------------------------------
def extract_object(potential) -> tuple[np.ndarray, dict]:
    """Return V_stack as (Nz, Ny, Nx) float32 in abTEM's native V*Ang units."""
    built = potential.build(lazy=False)
    if hasattr(built, "to_cpu"):
        built = built.to_cpu()

    array = to_numpy(built.array)
    if array.ndim != 3:
        raise ValueError(
            f"expected a single (Nz, Nx, Ny) potential, got shape {array.shape}. "
            "Frozen-phonon or other ensembles must be exported one member at a time."
        )

    v_stack = np.ascontiguousarray(xy_to_yx(array), dtype=np.float32)

    thicknesses = np.asarray(built.slice_thickness, dtype=np.float64)
    dz = float(thicknesses[0])
    if not np.allclose(thicknesses, dz):
        raise ValueError(
            "this format stores a scalar slice_thickness, but the potential has "
            f"varying slice thicknesses (min {thicknesses.min():.4g}, "
            f"max {thicknesses.max():.4g} Ang)"
        )

    dx, dy = scalar_pair(built.sampling, "real-space sampling", "Ang")
    meta = {"pixel_size_real": dx, "pixel_size_x": dx, "pixel_size_y": dy,
            "slice_thickness": dz}
    return v_stack, meta


def extract_probe(probe) -> tuple[np.ndarray, dict]:
    """Return the vacuum entrance probe as (1, Ny, Nx) complex64."""
    waves = probe.build(lazy=False)
    if hasattr(waves, "to_cpu"):
        waves = waves.to_cpu()

    array = to_numpy(waves.array)
    while array.ndim > 2:
        if array.shape[0] != 1:
            raise ValueError(
                f"expected a single probe mode, got leading axis {array.shape[0]}. "
                "Mixed-state probes need an explicit mode-stacking step."
            )
        array = array[0]

    probe_complex = np.ascontiguousarray(xy_to_yx(array), dtype=np.complex64)[None]

    dx, dy = scalar_pair(waves.sampling, "probe sampling", "Ang")
    return probe_complex, {"probe_pixel_size": dx}


def extract_microscope(probe, measurements, cfg: Config) -> dict:
    """Collect the scalar optical parameters, including abTEM's interaction constant."""
    from abtem.core.energy import energy2sigma

    energy = probe.accelerator.energy
    if energy is None:
        raise ValueError("probe energy is undefined")
    energy = scalar(energy, "energy")

    ang_fast, _ = scalar_pair(
        measurements.angular_sampling, "angular sampling", "mrad/px"
    )

    tilt_x, tilt_y = cfg.tilt_mrad

    return {
        "beam_energy_kV": energy / 1e3,
        "wavelength": scalar(probe.wavelength, "wavelength"),
        "convergence_angle": scalar(probe.semiangle_cutoff, "semiangle_cutoff"),
        "defocus": scalar(probe.aberrations.defocus, "defocus"),
        "angular_pixel_size": ang_fast,
        "tilt_x": float(tilt_x),
        "tilt_y": float(tilt_y),
        "sigma_interaction": float(energy2sigma(energy)),
    }


def _scan_steps_from_measurements(measurements) -> Optional[tuple[float, float]]:
    """Read (fast, slow) step from the measurement's scan axes, if present.

    Resolved through ``sys.modules`` so importing this module never pulls in abTEM.
    """
    axes_module = sys.modules.get("abtem.core.axes")
    if axes_module is None:
        return None

    try:
        scan_axis_cls = axes_module.ScanAxis
        axes = [a for a in measurements.axes_metadata if isinstance(a, scan_axis_cls)]
        if len(axes) != 2:
            return None
        if any(getattr(a, "sampling", None) is None for a in axes):
            return None
        return float(axes[0].sampling), float(axes[1].sampling)
    except Exception:
        return None


def extract_scan_metadata(measurements, scan) -> dict:
    """Derive scan shape and step from the measurement axes, falling back to the scan."""
    n_fast, n_slow = measurements.shape[0], measurements.shape[1]

    # Prefer the stored axes: a reused zarr cache may predate the current CLI settings.
    steps = _scan_steps_from_measurements(measurements)
    if steps is None:
        steps = tuple(scan.sampling)
    elif not np.allclose(steps, scan.sampling, rtol=1e-5):
        print(
            f"  warning: scan step in the 4D dataset {steps} differs from the "
            f"configured {tuple(scan.sampling)} Ang; using the dataset value"
        )

    step_fast, step_slow = scalar_pair(steps, "scan step", "Ang")
    return {
        "N_scan_slow": int(n_slow),
        "N_scan_fast": int(n_fast),
        "scan_step": step_fast,
        "scan_step_fast": step_fast,
        "scan_step_slow": step_slow,
    }


# ---------------------------------------------------------------------------
# HDF5 writing
# ---------------------------------------------------------------------------
def _write_cbed(group, measurements, cfg: Config) -> tuple[int, int, int, int]:
    """Write CBED as (Nx, Ny, Nqx, Nqy) in abTEM native order — no flatten."""
    array = measurements.array
    if array.ndim != 4:
        raise ValueError(
            f"expected 4D measurements (Nx, Ny, Nqx, Nqy), got shape {array.shape}. "
            "Extra ensemble axes (frozen phonons, etc.) must be reduced first."
        )

    n_x, n_y, n_qx, n_qy = (int(s) for s in array.shape)

    dset = group.create_dataset(
        "CBED",
        shape=(n_x, n_y, n_qx, n_qy),
        dtype=np.float32,
        chunks=(1, 1, n_qx, n_qy),
        compression=cfg.compression,
    )

    nbytes = n_x * n_y * n_qx * n_qy * 4
    if nbytes <= cfg.max_in_memory_gib * 1024**3:
        block = to_numpy(array.compute() if measurements.is_lazy else array)
        dset[:] = np.ascontiguousarray(block, dtype=np.float32)
    else:
        print(
            f"  streaming {nbytes / 1024**3:.2f} GiB in {n_y} scan rows "
            "(exceeds --max-in-memory-gib)"
        )
        for i_y in range(n_y):
            row = array[:, i_y]  # (Nx, Nqx, Nqy)
            row = to_numpy(row.compute() if measurements.is_lazy else row)
            dset[:, i_y] = np.ascontiguousarray(row, dtype=np.float32)

    return n_x, n_y, n_qx, n_qy


def write_h5(
    cfg: Config,
    v_stack,
    probe_complex,
    measurements,
    meta,
    structure_meta: dict,
) -> dict:
    """Write the full file and return a summary of what was stored."""
    if os.path.exists(cfg.out_path) and not cfg.overwrite:
        raise FileExistsError(
            f"{cfg.out_path} already exists; pass --overwrite to replace it"
        )

    n_slow = meta["N_scan_slow"]
    n_fast = meta["N_scan_fast"]

    out_dir = os.path.dirname(cfg.out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    str_dtype = h5py.string_dtype(encoding="utf-8")

    print(f"writing {cfg.out_path}")
    with h5py.File(cfg.out_path, "w") as f:
        f.attrs["format_version"] = FORMAT_VERSION
        f.attrs["scan_order"] = SCAN_ORDER
        f.attrs["transmission_model"] = TRANSMISSION_MODEL
        f.attrs["source"] = SOURCE
        f.attrs["cif_path"] = cfg.cif_path

        struct = f.create_group("structure")
        struct.create_dataset(
            "atomic_numbers",
            data=structure_meta["atomic_numbers"],
            compression=cfg.compression,
        )
        struct.create_dataset(
            "composition",
            data=structure_meta["composition"],
            dtype=str_dtype,
        )
        struct.create_dataset(
            "space_group",
            data=structure_meta["space_group"],
            dtype=str_dtype,
        )

        obj = f.create_group("object")
        n_z, n_y, n_x = v_stack.shape
        dset = obj.create_dataset(
            "V_stack",
            data=v_stack,
            chunks=(1, n_y, n_x),
            compression=cfg.compression,
        )
        dset.attrs["V_units"] = V_UNITS
        obj.create_dataset("pixel_size_real", data=np.float32(meta["pixel_size_real"]))
        obj.create_dataset("slice_thickness", data=np.float32(meta["slice_thickness"]))
        obj.attrs["pixel_size_x"] = float(meta["pixel_size_x"])
        obj.attrs["pixel_size_y"] = float(meta["pixel_size_y"])

        mea = f.create_group("measurement")
        cbed_shape = _write_cbed(mea, measurements, cfg)
        mea.create_dataset("N_scan_fast", data=np.int32(n_fast))
        mea.create_dataset("N_scan_slow", data=np.int32(n_slow))
        step = mea.create_dataset("scan_step", data=np.float32(meta["scan_step"]))
        step.attrs["scan_step_fast"] = float(meta["scan_step_fast"])
        step.attrs["scan_step_slow"] = float(meta["scan_step_slow"])

        prb = f.create_group("probe")
        prb.create_dataset(
            "probe_complex", data=probe_complex, compression=cfg.compression
        )
        prb.create_dataset(
            "probe_pixel_size", data=np.float32(meta["probe_pixel_size"])
        )

        mic = f.create_group("microscope")
        for key in (
            "beam_energy_kV",
            "wavelength",
            "convergence_angle",
            "defocus",
            "angular_pixel_size",
        ):
            mic.create_dataset(key, data=np.float32(meta[key]))
        tilt_x = mic.create_dataset("tilt_x", data=np.float32(meta["tilt_x"]))
        tilt_x.attrs["tilt_units"] = TILT_UNITS
        tilt_y = mic.create_dataset("tilt_y", data=np.float32(meta["tilt_y"]))
        tilt_y.attrs["tilt_units"] = TILT_UNITS
        sigma = mic.create_dataset(
            "sigma_interaction", data=np.float64(meta["sigma_interaction"])
        )
        sigma.attrs["sigma_units"] = SIGMA_UNITS

    return {"object_shape": v_stack.shape, "cbed_shape": cbed_shape}


# ---------------------------------------------------------------------------
# consistency checks
# ---------------------------------------------------------------------------
def check_consistency(meta: dict, object_shape, probe_shape, cbed_shape) -> None:
    """Report the invariants a ptychographic reconstruction depends on."""
    print("consistency")

    dx_obj = meta["pixel_size_real"]
    dx_probe = meta["probe_pixel_size"]
    if np.isclose(dx_obj, dx_probe, rtol=1e-6):
        print(f"  probe/object pixel size match  {dx_obj:.6g} Ang")
    else:
        print(
            f"  ERROR: probe_pixel_size {dx_probe:.6g} != pixel_size_real "
            f"{dx_obj:.6g} Ang; call probe.grid.match(potential) before exporting"
        )

    n_y, n_x = object_shape[1], object_shape[2]
    if probe_shape[1:] != (n_y, n_x):
        print(
            f"  ERROR: probe grid {probe_shape[1:]} != object grid {(n_y, n_x)}"
        )
    else:
        print(f"  probe/object grid match        {(n_y, n_x)}")

    n_scan_x, n_scan_y, n_qx, n_qy = cbed_shape
    if (n_scan_x, n_scan_y) != (meta["N_scan_fast"], meta["N_scan_slow"]):
        print(
            f"  ERROR: CBED scan shape {(n_scan_x, n_scan_y)} != "
            f"(N_scan_fast, N_scan_slow) = ({meta['N_scan_fast']}, {meta['N_scan_slow']})"
        )
    else:
        print(f"  CBED scan axes match           (Nx={n_scan_x}, Ny={n_scan_y})")

    if (n_qx, n_qy) != (n_x, n_y):
        print(
            f"  note: detector grid ({n_qx}, {n_qy}) differs from object grid "
            f"({n_x}, {n_y}) -- normal for a cropped CBED"
        )
    if n_qx != n_qy:
        print(f"  note: CBED detector is not square ({n_qx} x {n_qy})")

    # A ptychographic reconstruction on the detector grid resolves this pixel size.
    dk = meta["angular_pixel_size"] / (1e3 * meta["wavelength"])  # 1/Ang per px
    dx_ptycho = 1.0 / (n_qx * dk)
    print(
        f"  detector-implied pixel size   {dx_ptycho:.6g} Ang "
        f"(object grid is {dx_obj:.6g} Ang)"
    )
    if not np.isclose(dx_ptycho, dx_obj, rtol=0.05):
        print(
            "    -> reconstructions on the detector grid will be sampled differently "
            "from V_stack; resample the object or change the detector crop if the reconstruction "
            "requires them equal"
        )


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------
def verify(path: str) -> None:
    """Print a summary of an existing file."""
    print(f"verifying {path}")
    with h5py.File(path, "r") as f:
        for key, value in f.attrs.items():
            print(f"  /@{key} = {value}")

        def show(name, node):
            if isinstance(node, h5py.Dataset):
                if node.shape == ():
                    print(f"  {name} = {node[()]}")
                else:
                    print(f"  {name} {node.shape} {node.dtype}")
                for key, value in node.attrs.items():
                    print(f"    @{key} = {value}")

        f.visititems(show)

        n_slow = int(f["measurement/N_scan_slow"][()])
        n_fast = int(f["measurement/N_scan_fast"][()])

        cbed_key = "CBED" if "CBED" in f["measurement"] else "CBED_flat"
        cbed = f[f"measurement/{cbed_key}"]
        if cbed_key == "CBED":
            if cbed.shape[:2] != (n_fast, n_slow):
                print(
                    f"  ERROR: CBED scan shape {cbed.shape[:2]} != "
                    f"(N_scan_fast, N_scan_slow) = ({n_fast}, {n_slow})"
                )
            else:
                print(f"  scan axes consistent (Nx={n_fast}, Ny={n_slow})")
            first = np.asarray(cbed[0, 0], dtype=np.float64)
        else:
            n_scans = cbed.shape[0]
            if n_scans != n_slow * n_fast:
                print(
                    f"  ERROR: CBED_flat has {n_scans} patterns but "
                    f"N_scan_slow * N_scan_fast = {n_slow * n_fast}"
                )
            else:
                print(f"  scan count consistent ({n_slow} x {n_fast} = {n_scans})")
            first = np.asarray(cbed[0], dtype=np.float64)

        print(
            f"  CBED[0,0] min/max/sum = {first.min():.4g} / {first.max():.4g} / "
            f"{first.sum():.6g}"
        )
        if first.min() < 0:
            print(f"  ERROR: negative intensities in {cbed_key}")

        v = f["object/V_stack"]
        first_slice = np.asarray(v[0], dtype=np.float64)
        print(
            f"  V_stack[0] min/max = {first_slice.min():.4g} / {first_slice.max():.4g} "
            f"{v.attrs.get('V_units', '?')}"
        )

        if "structure" in f:
            n_atoms = f["structure/atomic_numbers"].shape[0]
            comp = f["structure/composition"][()]
            if isinstance(comp, bytes):
                comp = comp.decode("utf-8")
            sg = f["structure/space_group"][()]
            if isinstance(sg, bytes):
                sg = sg.decode("utf-8")
            print(f"  structure: {n_atoms} atoms, {comp}, space_group={sg}")


# ---------------------------------------------------------------------------
# batch discovery and naming
# ---------------------------------------------------------------------------
def discover_cifs(
    cif_dir: str, pattern: str = "*.cif", recursive: bool = False
) -> list[Path]:
    """Return the CIF paths under ``cif_dir``, sorted for a reproducible order."""
    root = Path(cif_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"--cif-dir is not a directory: {cif_dir}")

    paths = root.rglob(pattern) if recursive else root.glob(pattern)
    return sorted(p for p in paths if p.is_file())


def output_names(cif_paths: list[Path], cif_dir: str) -> dict[Path, str]:
    """Map each CIF to a unique output stem.

    The stem is the bare filename, which is what makes ``sample_<cif_stem>.h5``
    readable. Recursive scans can repeat a filename across subdirectories, so any
    duplicated stem falls back to its path relative to the scan root.
    """
    root = Path(cif_dir)
    counts: dict[str, int] = {}
    for path in cif_paths:
        counts[path.stem] = counts.get(path.stem, 0) + 1

    names: dict[Path, str] = {}
    for path in cif_paths:
        if counts[path.stem] == 1:
            names[path] = path.stem
            continue
        try:
            relative = path.relative_to(root)
        except ValueError:
            relative = Path(path.name)
        names[path] = "_".join(relative.with_suffix("").parts)
    return names


def config_for_cif(
    base: Config, cif_path: Path, stem: str, out_dir: str, cache_zarr: bool
) -> Config:
    """Derive a per-structure Config with unique output and cache paths."""
    out_path = os.path.join(out_dir, f"sample_{stem}.h5")
    zarr_path = os.path.join(out_dir, f"cache_{stem}.zarr") if cache_zarr else None
    return replace(
        base, cif_path=str(cif_path), out_path=out_path, zarr_path=zarr_path
    )


def _release_gpu_memory() -> None:
    """Free CuPy's pooled device memory so a long batch does not accumulate it."""
    cupy = sys.modules.get("cupy")
    if cupy is None:
        return
    try:
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def run_batch(args: argparse.Namespace, base: Config) -> int:
    """Export every CIF in a folder. Returns a process exit code."""
    cif_paths = discover_cifs(args.cif_dir, args.pattern, args.recursive)
    if args.limit is not None:
        cif_paths = cif_paths[: args.limit]

    if not cif_paths:
        print(
            f"no files matching '{args.pattern}' under {args.cif_dir}"
            f"{' (recursive)' if args.recursive else ''}"
        )
        return 1

    names = output_names(cif_paths, args.cif_dir)
    out_dir = args.out_dir or "."

    configs = [
        config_for_cif(base, path, names[path], out_dir, args.cache_zarr)
        for path in cif_paths
    ]

    if args.skip_existing:
        kept = [c for c in configs if not os.path.exists(c.out_path)]
        skipped = len(configs) - len(kept)
        if skipped:
            print(f"skipping {skipped} structure(s) with an existing output")
        configs = kept

    print(f"batch: {len(configs)} structure(s) -> {out_dir}")

    if args.dry_run:
        for cfg in configs:
            cache = cfg.zarr_path or "-"
            print(f"  {cfg.cif_path}\n    -> {cfg.out_path}  (cache: {cache})")
        print("dry run: nothing written")
        return 0

    if out_dir != ".":
        os.makedirs(out_dir, exist_ok=True)

    failures: list[tuple[str, str]] = []
    completed = 0
    started = time.time()

    for index, cfg in enumerate(configs, start=1):
        print(f"\n{'=' * 70}")
        print(f"[{index}/{len(configs)}] {cfg.cif_path}")
        print("=" * 70)
        try:
            run(cfg)
            completed += 1
        except Exception as error:
            if args.fail_fast:
                raise
            failures.append((cfg.cif_path, f"{type(error).__name__}: {error}"))
            print(f"  FAILED: {type(error).__name__}: {error}")
            if args.traceback:
                traceback.print_exc()
        finally:
            _release_gpu_memory()

    elapsed = time.time() - started
    print(f"\n{'=' * 70}")
    print(
        f"batch summary: {completed} succeeded, {len(failures)} failed, "
        f"{elapsed / 60:.1f} min"
    )
    print("=" * 70)
    for path, message in failures:
        print(f"  FAILED {path}\n         {message}")

    return 1 if failures else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    defaults = Config()
    p = argparse.ArgumentParser(
        description="Export an abTEM 4D-STEM simulation to DAPS HDF5.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--verify-only", metavar="PATH", help="inspect an existing file")
    p.add_argument("--cif", default=defaults.cif_path)
    p.add_argument("-o", "--out", default=defaults.out_path)
    p.add_argument(
        "--zarr",
        default=defaults.zarr_path,
        help="4D cache; reused if present, 'none' to disable. Single-structure only",
    )

    batch = p.add_argument_group(
        "batch mode",
        "Export every CIF in a folder as sample_<cif_stem>.h5. Overrides "
        "--cif/--out/--zarr.",
    )
    batch.add_argument("--cif-dir", metavar="DIR", help="folder of CIF files")
    batch.add_argument(
        "--pattern", default="*.cif", help="filename glob within --cif-dir"
    )
    batch.add_argument(
        "--recursive", action="store_true", help="descend into subdirectories"
    )
    batch.add_argument(
        "--out-dir", metavar="DIR", help="where to write outputs (default: cwd)"
    )
    batch.add_argument(
        "--cache-zarr",
        action="store_true",
        help="keep a per-structure zarr cache next to each output (large)",
    )
    batch.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip structures whose output file already exists (resume a batch)",
    )
    batch.add_argument(
        "--limit", type=int, metavar="N", help="only process the first N structures"
    )
    batch.add_argument(
        "--dry-run",
        action="store_true",
        help="list the planned inputs and outputs without simulating",
    )
    batch.add_argument(
        "--fail-fast",
        action="store_true",
        help="stop at the first failure instead of continuing the batch",
    )
    batch.add_argument(
        "--traceback",
        action="store_true",
        help="print a full traceback for each failed structure",
    )
    p.add_argument("--cell", nargs=3, type=float, default=list(defaults.cell))
    p.add_argument("--slice-thickness", type=float, default=defaults.slice_thickness)
    p.add_argument("--energy", type=float, default=defaults.energy_ev, help="eV")
    p.add_argument("--semiangle", type=float, default=defaults.semiangle_mrad)
    p.add_argument("--defocus", type=float, default=defaults.defocus)
    p.add_argument(
        "--tilt-mrad",
        nargs=2,
        type=float,
        default=list(defaults.tilt_mrad),
        metavar=("X", "Y"),
        help="beam tilt (fast/x, slow/y) in mrad",
    )
    p.add_argument("--sampling", type=float, default=defaults.real_sampling)
    p.add_argument(
        "--scan-gpts",
        nargs=2,
        type=int,
        default=list(defaults.scan_gpts),
        metavar=("FAST_X", "SLOW_Y"),
    )
    p.add_argument(
        "--scan-step",
        nargs=2,
        type=float,
        default=list(defaults.scan_step),
        metavar=("FAST_X", "SLOW_Y"),
    )
    p.add_argument(
        "--detector-max-angle",
        default=str(defaults.detector_max_angle),
        help="mrad, or one of valid/cutoff/full",
    )
    p.add_argument("--device", default=defaults.device, choices=("cpu", "gpu"))
    p.add_argument("--max-in-memory-gib", type=float, default=defaults.max_in_memory_gib)
    p.add_argument("--no-compression", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> Config:
    angle: float | str
    if args.detector_max_angle in ("valid", "cutoff", "full"):
        angle = args.detector_max_angle
    else:
        angle = float(args.detector_max_angle)

    zarr = None if str(args.zarr).lower() in ("none", "") else args.zarr

    return Config(
        cif_path=args.cif,
        out_path=args.out,
        zarr_path=zarr,
        cell=tuple(args.cell),
        slice_thickness=args.slice_thickness,
        energy_ev=args.energy,
        semiangle_mrad=args.semiangle,
        defocus=args.defocus,
        tilt_mrad=tuple(args.tilt_mrad),
        real_sampling=args.sampling,
        scan_gpts=tuple(args.scan_gpts),
        scan_step=tuple(args.scan_step),
        detector_max_angle=angle,
        device=args.device,
        max_in_memory_gib=args.max_in_memory_gib,
        compression=None if args.no_compression else "gzip",
        overwrite=args.overwrite,
    )


def run(cfg: Config) -> None:
    potential, probe, scan, detector, atoms = build_simulation(cfg)
    measurements = load_or_run_scan(cfg, potential, probe, scan, detector)

    print("extracting arrays")
    v_stack, object_meta = extract_object(potential)
    probe_complex, probe_meta = extract_probe(probe)
    structure_meta = extract_structure(atoms)

    meta: dict = {}
    meta.update(object_meta)
    meta.update(probe_meta)
    meta.update(extract_scan_metadata(measurements, scan))
    meta.update(extract_microscope(probe, measurements, cfg))

    summary = write_h5(
        cfg,
        v_stack,
        probe_complex,
        measurements,
        meta,
        structure_meta,
    )

    check_consistency(
        meta, summary["object_shape"], probe_complex.shape, summary["cbed_shape"]
    )

    print("done")
    print(f"  structure      {structure_meta['composition']} ({len(structure_meta['atomic_numbers'])} atoms)")
    print(f"  V_stack        {v_stack.shape} float32 [{V_UNITS}]")
    print(f"  probe_complex  {probe_complex.shape} complex64")
    print(f"  CBED           {summary['cbed_shape']} float32")
    print(f"  file           {cfg.out_path}")


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.verify_only:
        verify(args.verify_only)
        return 0

    cfg = config_from_args(args)

    if args.cif_dir:
        return run_batch(args, cfg)

    run(cfg)
    verify(cfg.out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
