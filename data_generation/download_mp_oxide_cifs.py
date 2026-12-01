#!/usr/bin/env python3
"""
Download a fixed list of reference oxide structures from Materials Project as CIFs.

Targets
-------
    Al2O3   mp-1143    corundum
    TiO2    mp-2657    rutile
    Fe3O4   mp-19306   magnetite
    MgO     mp-1265    rock salt
    SrTiO3  mp-5229    cubic perovskite
    PrScO3  (formula)  lowest energy_above_hull, non-deprecated entry

These fail the strict-metal filters of ``download_mp_metal_cifs.py`` (oxygen is
not a metal and most are insulators), so they are fetched by ID/formula here and
written to their own folder, separate from the metal set.

Materials Project now returns material IDs in a new format (``mp-1143`` comes back
as e.g. ``mp-aaaaabrz``). Legacy IDs are still accepted as queries; both are kept
in the metadata, and CIF files are named with the requested legacy ID.

The REST API is called directly with ``requests`` so ``mp-api``/``emmet`` are not
required.

Cell choice (``--cell-type``)
-----------------------------
    conventional  (default) pymatgen conventional standard cell. Cubic, tetragonal
                  and orthorhombic cells are then orthogonal, so the abTEM beam
                  (along z) is exactly the [001] zone axis.
    mp            structure exactly as returned by Materials Project (usually
                  primitive), matching ``download_mp_metal_cifs.py``.

Outputs
-------
<output_root>/
    cif/<requested_id>_<formula>.cif
    accepted_metadata.csv

API key
-------
Read from ``MP_API_KEY`` or ``PMG_MAPI_KEY``, else from pymatgen's settings file
(``~/.config/.pmgrc.yaml``).

Example
-------
    python download_mp_oxide_cifs.py
    python download_mp_oxide_cifs.py --cell-type mp --output-root mp_oxide_cifs_primitive
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import requests
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from download_mp_metal_cifs import fmt, get_icsd_ids, safe_formula

API_URL = "https://api.materialsproject.org/materials/summary/"
API_RETRIES = 3
DEFAULT_OUTPUT_ROOT = Path("mp_oxide_cifs")
SYMPREC = 0.01

# (query_type, query, formula, label)
TARGETS: list[tuple[str, str, str, str]] = [
    ("id", "mp-1143", "Al2O3", "corundum"),
    ("id", "mp-2657", "TiO2", "rutile"),
    ("id", "mp-19306", "Fe3O4", "magnetite"),
    ("id", "mp-1265", "MgO", "rock salt"),
    ("id", "mp-5229", "SrTiO3", "cubic perovskite"),
    ("formula", "PrScO3", "PrScO3", "orthorhombic perovskite"),
]

FIELDS = [
    "material_id",
    "formula_pretty",
    "structure",
    "symmetry",
    "energy_above_hull",
    "is_stable",
    "theoretical",
    "deprecated",
    "band_gap",
    "database_IDs",
]

ACCEPTED_FIELDS = [
    "requested_id",
    "material_id",
    "formula_pretty",
    "reduced_formula",
    "label",
    "query",
    "cell_type",
    "icsd_ids",
    "cif_file",
    "a_A",
    "b_A",
    "c_A",
    "alpha_deg",
    "beta_deg",
    "gamma_deg",
    "volume_A3",
    "nsites",
    "crystal_system",
    "spacegroup_symbol",
    "spacegroup_number",
    "band_gap_eV",
    "energy_above_hull_eV_atom",
    "is_stable",
    "theoretical",
]


def api_key() -> str:
    key = (
        os.environ.get("MP_API_KEY", "").strip()
        or os.environ.get("PMG_MAPI_KEY", "").strip()
    )
    if not key:
        from pymatgen.core import SETTINGS

        key = str(SETTINGS.get("PMG_MAPI_KEY") or "").strip()
    if not key:
        sys.exit(
            "ERROR: Materials Project API key not found. Set MP_API_KEY or add "
            "PMG_MAPI_KEY to ~/.config/.pmgrc.yaml"
        )
    return key


def query(key: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    params = {**params, "_fields": ",".join(FIELDS), "_limit": 100}
    for attempt in range(1, API_RETRIES + 1):
        try:
            response = requests.get(
                API_URL, headers={"X-API-KEY": key}, params=params, timeout=60
            )
            response.raise_for_status()
            return response.json().get("data", [])
        except requests.RequestException as exc:
            if attempt == API_RETRIES:
                raise
            print(f"  attempt {attempt} failed: {exc}; retrying")
            time.sleep(5 * attempt)
    return []


def fetch_by_id(key: str, mpid: str) -> dict[str, Any]:
    docs = query(key, {"material_ids": mpid})
    if len(docs) != 1:
        raise ValueError(f"expected 1 entry for {mpid}, got {len(docs)}")
    return docs[0]


def fetch_by_formula(key: str, formula: str) -> dict[str, Any]:
    docs = [d for d in query(key, {"formula": formula}) if not d.get("deprecated")]
    if not docs:
        raise ValueError(f"no non-deprecated entries for {formula}")

    docs.sort(
        key=lambda d: (
            float("inf")
            if d.get("energy_above_hull") is None
            else float(d["energy_above_hull"]),
            bool(d.get("theoretical")),
        )
    )
    print(f"  {len(docs)} candidate(s) for {formula}:")
    for d in docs:
        sym = d.get("symmetry") or {}
        print(
            f"    {d['material_id']:14s} {sym.get('symbol', '?'):10s} "
            f"E_hull={d.get('energy_above_hull')} theoretical={d.get('theoretical')}"
        )
    return docs[0]


def choose_cell(structure: Structure, cell_type: str) -> Structure:
    if cell_type == "mp":
        return structure
    return SpacegroupAnalyzer(
        structure, symprec=SYMPREC
    ).get_conventional_standard_structure()


def ase_round_trip(path: Path, reference: Structure) -> None:
    """Read the CIF with ASE (the reader the abTEM export uses) and compare."""
    from ase.io import read

    atoms = read(str(path), format="cif")
    if len(atoms) != len(reference):
        raise ValueError(f"ASE read {len(atoms)} atoms, expected {len(reference)}")

    got = sorted(atoms.get_chemical_symbols())
    want = sorted(str(site.specie.symbol) for site in reference)
    if got != want:
        raise ValueError("ASE round trip changed the composition")


def write_cif(structure: Structure, path: Path) -> str:
    """Write a symmetrized CIF when it round-trips cleanly, else a P1 CIF."""
    tmp = path.with_suffix(".cif.tmp")
    try:
        CifWriter(structure, symprec=SYMPREC).write_file(str(tmp))
        ase_round_trip(tmp, structure)
        mode = "symmetrized"
    except Exception as exc:
        print(f"  symmetrized CIF failed ({exc}); writing P1 CIF instead")
        try:
            CifWriter(structure, symprec=None).write_file(str(tmp))
            ase_round_trip(tmp, structure)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        mode = "P1"
    os.replace(tmp, path)
    return mode


def process(
    key: str,
    target: tuple[str, str, str, str],
    cif_dir: Path,
    cell_type: str,
) -> Optional[dict[str, Any]]:
    kind, value, expected_formula, label = target
    print(f"\n{expected_formula} ({label}) <- {kind} {value}")

    doc = fetch_by_id(key, value) if kind == "id" else fetch_by_formula(key, value)

    mp_structure = Structure.from_dict(doc["structure"])
    reduced = mp_structure.composition.reduced_formula
    if reduced != expected_formula:
        raise ValueError(
            f"{value} is {reduced} on Materials Project, expected {expected_formula}"
        )

    structure = choose_cell(mp_structure, cell_type)
    requested_id = value if kind == "id" else str(doc["material_id"])
    path = cif_dir / f"{requested_id}_{safe_formula(expected_formula)}.cif"
    mode = write_cif(structure, path)

    sym = doc.get("symmetry") or {}
    a, b, c = map(float, structure.lattice.abc)
    alpha, beta, gamma = map(float, structure.lattice.angles)
    print(
        f"  {doc['material_id']}  {sym.get('symbol', '?')}  "
        f"{len(structure)} atoms  a={a:.4f} b={b:.4f} c={c:.4f}  "
        f"angles=({alpha:.2f}, {beta:.2f}, {gamma:.2f})  [{mode}] -> {path}"
    )

    return {
        "requested_id": requested_id,
        "material_id": doc["material_id"],
        "formula_pretty": doc.get("formula_pretty", ""),
        "reduced_formula": reduced,
        "label": label,
        "query": f"{kind}:{value}",
        "cell_type": cell_type,
        "icsd_ids": ";".join(get_icsd_ids(doc.get("database_IDs"))),
        "cif_file": str(path),
        "a_A": fmt(a),
        "b_A": fmt(b),
        "c_A": fmt(c),
        "alpha_deg": fmt(alpha, 4),
        "beta_deg": fmt(beta, 4),
        "gamma_deg": fmt(gamma, 4),
        "volume_A3": fmt(structure.volume),
        "nsites": len(structure),
        "crystal_system": sym.get("crystal_system", ""),
        "spacegroup_symbol": sym.get("symbol", ""),
        "spacegroup_number": sym.get("number", ""),
        "band_gap_eV": fmt(doc.get("band_gap"), 6),
        "energy_above_hull_eV_atom": fmt(doc.get("energy_above_hull"), 6),
        "is_stable": doc.get("is_stable"),
        "theoretical": doc.get("theoretical"),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download reference oxide CIFs from Materials Project."
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"output directory (default: {DEFAULT_OUTPUT_ROOT})",
    )
    p.add_argument(
        "--cell-type",
        choices=("conventional", "mp"),
        default="conventional",
        help="conventional standard cell (default) or the MP structure as returned",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    key = api_key()

    cif_dir = args.output_root / "cif"
    cif_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []
    for target in TARGETS:
        try:
            row = process(key, target, cif_dir, args.cell_type)
            if row:
                rows.append(row)
        except Exception as exc:
            failures.append((target[1], f"{type(exc).__name__}: {exc}"))
            print(f"  FAILED: {type(exc).__name__}: {exc}")

    metadata = args.output_root / "accepted_metadata.csv"
    with metadata.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ACCEPTED_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{len(rows)} CIF(s) written to {cif_dir}")
    print(f"metadata: {metadata}")
    for value, message in failures:
        print(f"FAILED {value}: {message}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
