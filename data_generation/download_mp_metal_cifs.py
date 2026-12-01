#!/usr/bin/env python3
"""
Download all Materials Project structures satisfying:

1. is_metal=True
2. theoretical=False
3. deprecated=False
4. has at least one ICSD match
5. every constituent element satisfies pymatgen Element.is_metal
6. Materials Project structure has a < 20 A, b < 20 A, c < 20 A
7. CIF can be written and read back successfully

No:
- energy-above-hull cutoff
- stability cutoff
- deduplication
- atomic-number cutoff
- site-count cutoff
- orthogonalization
- abTEM filtering
- disorder rejection

Outputs
-------
<output_root>/
    cif/
    mp_candidate_cache.jsonl.gz
    accepted_metadata.csv
    rejected_metadata.csv
    processed_ids.txt

Requirements
------------
pip install mp-api pymatgen

Set API key:
    export MP_API_KEY="YOUR_KEY"

Example:
    python download_mp_strict_metal_cifs.py --stage all \
        --output-root ./mp_strict_metal_cifs \
        --max-lattice 20
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

from pymatgen.core import Element, Structure
from pymatgen.io.cif import CifParser, CifWriter


DEFAULT_OUTPUT_ROOT = Path("mp_strict_metal_cifs")
DEFAULT_MAX_LATTICE = 20.0
LIGHT_CHUNK_SIZE = 1000
HEAVY_BATCH_SIZE = 500
API_RETRIES = 3

CACHE_NAME = "mp_candidate_cache.jsonl.gz"
ACCEPTED_NAME = "accepted_metadata.csv"
REJECTED_NAME = "rejected_metadata.csv"
PROCESSED_NAME = "processed_ids.txt"


LIGHT_FIELDS = [
    "material_id",
    "formula_pretty",
    "chemsys",
    "elements",
    "nelements",
    "nsites",
    "database_IDs",
    "energy_above_hull",
    "is_stable",
    "is_metal",
    "band_gap",
    "symmetry",
]


ACCEPTED_FIELDS = [
    "material_id",
    "formula_pretty",
    "reduced_formula",
    "chemsys",
    "elements",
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
    "n_elements",
    "crystal_system",
    "spacegroup_symbol",
    "band_gap_eV",
    "energy_above_hull_eV_atom",
    "is_stable",
    "mp_is_metal",
]

REJECTED_FIELDS = [
    "material_id",
    "formula_pretty",
    "stage",
    "reason",
    "elements",
    "icsd_ids",
    "a_A",
    "b_A",
    "c_A",
]


def safe_formula(text: str) -> str:
    text = str(text).strip().replace(" ", "")
    text = re.sub(r"[^A-Za-z0-9+\-]+", "_", text)
    return text or "unknown"


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def batched(items: list[Any], n: int) -> Iterable[list[Any]]:
    for i in range(0, len(items), n):
        yield items[i : i + n]


def append_csv(path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        fh.flush()
        os.fsync(fh.fileno())


def read_id_file(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip()}


def append_id_file(path: Path, mpid: str) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(mpid + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def get_icsd_ids(database_ids: Any) -> list[str]:
    """Return ICSD identifiers from Materials Project database_IDs."""
    if not database_ids:
        return []

    try:
        raw = database_ids.get("icsd", [])
    except AttributeError:
        return []

    if raw is None:
        return []

    return sorted(str(x) for x in raw)


def strict_metal_check(symbols: Iterable[str]) -> tuple[bool, str]:
    """
    Accept only if EVERY constituent element is classified by pymatgen as a metal.
    """
    symbols = sorted(set(str(s) for s in symbols))

    if not symbols:
        return False, "empty element list"

    bad: list[str] = []

    for sym in symbols:
        try:
            element = Element(sym)
        except Exception:
            return False, f"unrecognized element {sym}"

        if not element.is_metal:
            bad.append(sym)

    if bad:
        return False, "non-metal element(s): " + ",".join(bad)

    return True, ""


def lattice_check(structure: Structure, max_lattice: float) -> tuple[bool, str]:
    """
    Strict requirement:
        a < max_lattice
        b < max_lattice
        c < max_lattice

    The Materials Project structure is tested exactly as returned by the API.
    No conventional-cell conversion or orthogonalization is performed.
    """
    a, b, c = map(float, structure.lattice.abc)

    failed = []
    if a >= max_lattice:
        failed.append(f"a={a:.6f}")
    if b >= max_lattice:
        failed.append(f"b={b:.6f}")
    if c >= max_lattice:
        failed.append(f"c={c:.6f}")

    if failed:
        return False, (
            "lattice edge(s) not < "
            f"{max_lattice:g} A: " + ", ".join(failed)
        )

    return True, ""


def iter_cache(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return

    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def cached_ids(path: Path) -> set[str]:
    return {rec["material_id"] for rec in iter_cache(path)}


def stage_fetch(api_key: str, cache_path: Path) -> None:
    """
    Query only the server-side criteria requested by the dataset definition:

      is_metal=True
      theoretical=False
      deprecated=False

    Then locally require:
      ICSD match
      every element is a metal

    The structure itself is fetched only for candidates surviving those cheap tests.
    """
    from mp_api.client import MPRester

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("STAGE 1: FETCH MATERIALS PROJECT CANDIDATES")
    print("=" * 78)
    print("Server filters:")
    print("  is_metal=True")
    print("  theoretical=False")
    print("  deprecated=False")
    print("Local pre-download filters:")
    print("  at least one ICSD identifier")
    print("  every constituent element: pymatgen Element.is_metal == True")
    print("=" * 78)

    already = cached_ids(cache_path)
    print(f"Already cached: {len(already):,}")

    with MPRester(api_key) as mpr:
        kwargs = dict(
            is_metal=True,
            theoretical=False,
            deprecated=False,
            fields=LIGHT_FIELDS,
            chunk_size=LIGHT_CHUNK_SIZE,
        )

        # GNoME structures are generally theoretical; theoretical=False should
        # already remove them. include_gnome=False is additionally requested
        # when supported by the installed mp-api version.
        try:
            docs = mpr.materials.summary.search(
                include_gnome=False,
                **kwargs,
            )
        except TypeError:
            print("Installed mp-api does not support include_gnome; retrying without it.")
            docs = mpr.materials.summary.search(**kwargs)

        print(f"Entries returned by server filters: {len(docs):,}")

        candidates: list[dict[str, Any]] = []
        no_icsd = 0
        bad_chemistry = 0

        for doc in docs:
            mpid = str(doc.material_id)

            icsd_ids = get_icsd_ids(getattr(doc, "database_IDs", None))
            if not icsd_ids:
                no_icsd += 1
                continue

            symbols = [str(x) for x in (getattr(doc, "elements", None) or [])]
            ok, _ = strict_metal_check(symbols)
            if not ok:
                bad_chemistry += 1
                continue

            sym = getattr(doc, "symmetry", None)

            candidates.append(
                {
                    "material_id": mpid,
                    "formula_pretty": str(getattr(doc, "formula_pretty", "") or ""),
                    "chemsys": str(getattr(doc, "chemsys", "") or ""),
                    "elements": symbols,
                    "icsd_ids": icsd_ids,
                    "primitive_nsites": int(getattr(doc, "nsites", 0) or 0),
                    "band_gap": (
                        None
                        if getattr(doc, "band_gap", None) is None
                        else float(doc.band_gap)
                    ),
                    "energy_above_hull": (
                        None
                        if getattr(doc, "energy_above_hull", None) is None
                        else float(doc.energy_above_hull)
                    ),
                    "is_stable": (
                        None
                        if getattr(doc, "is_stable", None) is None
                        else bool(doc.is_stable)
                    ),
                    "mp_is_metal": (
                        None
                        if getattr(doc, "is_metal", None) is None
                        else bool(doc.is_metal)
                    ),
                    "crystal_system": (
                        str(getattr(sym, "crystal_system", "") or "")
                        if sym else ""
                    ),
                    "spacegroup_symbol": (
                        str(getattr(sym, "symbol", "") or "")
                        if sym else ""
                    ),
                }
            )

        print(f"Rejected: no ICSD match             : {no_icsd:,}")
        print(f"Rejected: not strict-metal chemistry : {bad_chemistry:,}")
        print(f"Candidates needing structures        : {len(candidates):,}")

        pending = [
            rec for rec in candidates
            if rec["material_id"] not in already
        ]

        print(f"Candidates not yet cached            : {len(pending):,}")

        if not pending:
            print("Nothing new to fetch.")
            return

        by_id = {rec["material_id"]: rec for rec in pending}
        ids = list(by_id)

        written = 0

        for batch_index, chunk in enumerate(
            batched(ids, HEAVY_BATCH_SIZE),
            start=1,
        ):
            print(
                f"Fetching structure batch {batch_index}: "
                f"{len(chunk):,} IDs "
                f"({written:,}/{len(ids):,} cached this run)"
            )

            fetched = None

            for attempt in range(1, API_RETRIES + 1):
                try:
                    fetched = mpr.materials.summary.search(
                        material_ids=chunk,
                        fields=["material_id", "structure"],
                        chunk_size=HEAVY_BATCH_SIZE,
                    )
                    break
                except Exception as exc:
                    if attempt == API_RETRIES:
                        raise

                    delay = 5 * attempt
                    print(
                        f"  attempt {attempt} failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    print(f"  retrying after {delay} seconds")
                    time.sleep(delay)

            assert fetched is not None

            with gzip.open(cache_path, "at", encoding="utf-8") as fh:
                for doc in fetched:
                    mpid = str(doc.material_id)
                    rec = by_id.get(mpid)

                    if rec is None:
                        continue

                    structure = getattr(doc, "structure", None)
                    if structure is None:
                        continue

                    out = dict(rec)
                    out["structure"] = structure.as_dict()

                    fh.write(json.dumps(out) + "\n")
                    written += 1

                fh.flush()
                os.fsync(fh.fileno())

    print(f"Structures cached this run: {written:,}")
    print(f"Cache: {cache_path}")


def validate_cif(
    cif_path: Path,
    reference: Structure,
    max_lattice: float,
) -> Structure:
    """
    Read the just-written CIF back with pymatgen and verify that it still
    represents the intended composition/site count/lattice lengths.

    This validation does NOT require:
    - orthogonal angles
    - ordered sites
    - abTEM compatibility
    """
    parser = CifParser(str(cif_path))

    # Pymatgen API has changed across releases, so support both interfaces.
    try:
        structures = parser.parse_structures(primitive=False)
    except AttributeError:
        structures = parser.get_structures(primitive=False)

    if not structures:
        raise ValueError("CIF parser returned no structure")

    got = structures[0]

    if got.composition.reduced_composition != reference.composition.reduced_composition:
        raise ValueError(
            "composition changed during CIF round trip: "
            f"{reference.composition.reduced_formula} -> "
            f"{got.composition.reduced_formula}"
        )

    if len(got) != len(reference):
        raise ValueError(
            f"site count changed during CIF round trip: "
            f"{len(reference)} -> {len(got)}"
        )

    ref_abc = reference.lattice.abc
    got_abc = got.lattice.abc

    for label, ref_value, got_value in zip("abc", ref_abc, got_abc):
        if abs(float(ref_value) - float(got_value)) > 1e-3:
            raise ValueError(
                f"lattice {label} changed during CIF round trip: "
                f"{ref_value:.6f} -> {got_value:.6f}"
            )

    ok, reason = lattice_check(got, max_lattice)
    if not ok:
        raise ValueError(
            "written CIF failed lattice criterion after round trip: " + reason
        )

    return got


def stage_build(
    cache_path: Path,
    output_root: Path,
    max_lattice: float,
) -> None:
    cif_dir = output_root / "cif"
    cif_dir.mkdir(parents=True, exist_ok=True)

    accepted_csv = output_root / ACCEPTED_NAME
    rejected_csv = output_root / REJECTED_NAME
    processed_file = output_root / PROCESSED_NAME

    processed = read_id_file(processed_file)

    print("=" * 78)
    print("STAGE 2: FILTER LATTICE, WRITE CIF, VERIFY, SAVE METADATA")
    print("=" * 78)
    print(f"Cache        : {cache_path}")
    print(f"CIF folder   : {cif_dir}")
    print(f"Lattice rule : a,b,c < {max_lattice:g} A")
    print(f"Processed    : {len(processed):,}")
    print("=" * 78)

    if not cache_path.exists():
        print(
            f"ERROR: cache does not exist: {cache_path}\n"
            "Run --stage fetch or --stage all first.",
            file=sys.stderr,
        )
        sys.exit(1)

    n_accept = 0
    n_reject = 0
    n_skip = 0

    for index, rec in enumerate(iter_cache(cache_path), start=1):
        mpid = rec["material_id"]

        if mpid in processed:
            n_skip += 1
            continue

        def reject(stage: str, reason: str, abc: tuple[float, float, float] | None = None):
            nonlocal n_reject

            a = b = c = ""
            if abc is not None:
                a, b, c = (fmt(x) for x in abc)

            append_csv(
                rejected_csv,
                REJECTED_FIELDS,
                {
                    "material_id": mpid,
                    "formula_pretty": rec.get("formula_pretty", ""),
                    "stage": stage,
                    "reason": reason,
                    "elements": ";".join(rec.get("elements", [])),
                    "icsd_ids": ";".join(rec.get("icsd_ids", [])),
                    "a_A": a,
                    "b_A": b,
                    "c_A": c,
                },
            )

            append_id_file(processed_file, mpid)
            processed.add(mpid)
            n_reject += 1

        try:
            structure = Structure.from_dict(rec["structure"])
        except Exception as exc:
            reject(
                "load",
                f"structure deserialization failed: "
                f"{type(exc).__name__}: {exc}",
            )
            continue

        # Defensive re-checks so the build stage remains scientifically valid
        # even if an old or manually edited cache is supplied.
        icsd_ids = rec.get("icsd_ids", [])
        if not icsd_ids:
            reject("icsd", "no ICSD identifier")
            continue

        symbols = sorted({str(el.symbol) for el in structure.composition.elements})
        ok, reason = strict_metal_check(symbols)

        if not ok:
            reject("chemistry", reason, tuple(structure.lattice.abc))
            continue

        abc = tuple(float(x) for x in structure.lattice.abc)

        ok, reason = lattice_check(structure, max_lattice)
        if not ok:
            reject("lattice", reason, abc)
            continue

        filename = f"{mpid}_{safe_formula(rec.get('formula_pretty', ''))}.cif"
        cif_path = cif_dir / filename
        tmp_path = cif_path.with_suffix(cif_path.suffix + ".tmp")

        try:
            # symprec=None writes the actual structure rather than performing
            # symmetry reduction/standardization.
            CifWriter(structure, symprec=None).write_file(str(tmp_path))
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            reject(
                "write",
                f"CIF write failed: {type(exc).__name__}: {exc}",
                abc,
            )
            continue

        try:
            verified = validate_cif(tmp_path, structure, max_lattice)
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            reject(
                "verify",
                f"CIF verification failed: {type(exc).__name__}: {exc}",
                abc,
            )
            continue

        os.replace(tmp_path, cif_path)

        a, b, c = map(float, verified.lattice.abc)
        alpha, beta, gamma = map(float, verified.lattice.angles)

        append_csv(
            accepted_csv,
            ACCEPTED_FIELDS,
            {
                "material_id": mpid,
                "formula_pretty": rec.get("formula_pretty", ""),
                "reduced_formula": verified.composition.reduced_formula,
                "chemsys": rec.get("chemsys", ""),
                "elements": ";".join(symbols),
                "icsd_ids": ";".join(rec.get("icsd_ids", [])),
                "cif_file": str(cif_path),
                "a_A": fmt(a),
                "b_A": fmt(b),
                "c_A": fmt(c),
                "alpha_deg": fmt(alpha, 4),
                "beta_deg": fmt(beta, 4),
                "gamma_deg": fmt(gamma, 4),
                "volume_A3": fmt(verified.volume),
                "nsites": len(verified),
                "n_elements": len(symbols),
                "crystal_system": rec.get("crystal_system", ""),
                "spacegroup_symbol": rec.get("spacegroup_symbol", ""),
                "band_gap_eV": fmt(rec.get("band_gap"), 6),
                "energy_above_hull_eV_atom": fmt(
                    rec.get("energy_above_hull"), 6
                ),
                "is_stable": rec.get("is_stable"),
                "mp_is_metal": rec.get("mp_is_metal"),
            },
        )

        append_id_file(processed_file, mpid)
        processed.add(mpid)
        n_accept += 1

        if index % 100 == 0:
            print(
                f"Processed cache records: {index:,} | "
                f"accepted={n_accept:,} "
                f"rejected={n_reject:,} "
                f"previously_done={n_skip:,}"
            )

    print("=" * 78)
    print("DONE")
    print("=" * 78)
    print(f"Accepted this run        : {n_accept:,}")
    print(f"Rejected this run        : {n_reject:,}")
    print(f"Previously processed     : {n_skip:,}")
    print(f"CIF directory            : {cif_dir}")
    print(f"Accepted metadata        : {accepted_csv}")
    print(f"Rejected metadata        : {rejected_csv}")
    print(f"Resume checkpoint        : {processed_file}")
    print("=" * 78)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download experimentally linked strict-metal Materials Project CIFs "
            "whose MP-returned lattice dimensions are all below a chosen limit."
        )
    )

    parser.add_argument(
        "--stage",
        choices=["fetch", "build", "all"],
        default="all",
        help="fetch candidates, build CIFs, or do both",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"output directory (default: {DEFAULT_OUTPUT_ROOT})",
    )

    parser.add_argument(
        "--max-lattice",
        type=float,
        default=DEFAULT_MAX_LATTICE,
        help=(
            "strict upper bound for each MP lattice edge in angstrom; "
            "default 20 means a<20, b<20, c<20"
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    cache_path = output_root / CACHE_NAME

    if args.max_lattice <= 0:
        raise ValueError("--max-lattice must be positive")

    if args.stage in ("fetch", "all"):
        api_key = (
            os.environ.get("MP_API_KEY", "").strip()
            or os.environ.get("PMG_MAPI_KEY", "").strip()
        )

        if not api_key:
            print(
                "\nERROR: Materials Project API key not found.\n\n"
                "Set one of:\n"
                '    export MP_API_KEY=""\n'
                '    export PMG_MAPI_KEY=""\n',
                file=sys.stderr,
            )
            sys.exit(1)

        stage_fetch(api_key, cache_path)

    if args.stage in ("build", "all"):
        if args.stage == "all":
            print()

        stage_build(
            cache_path=cache_path,
            output_root=output_root,
            max_lattice=float(args.max_lattice),
        )


if __name__ == "__main__":
    main()
