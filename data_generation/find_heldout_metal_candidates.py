"""Find Materials Project entries satisfying the EXACT same filter as
download_mp_metal_cifs.py (server: is_metal=True, theoretical=False, deprecated=False,
include_gnome=False; local: ICSD match, every element metallic, lattice a,b,c < 20A)
but whose material_id is NOT already in mp_metal_cifs/accepted_metadata.csv (the
7144-material pool the v4 prior was trained on). These are genuine held-out candidates
for out-of-training-set (but in-distribution-by-filter) generalization testing.

Requires MP_API_KEY in the environment. Does not print or log the key.
"""
import csv
import os
import sys
from pathlib import Path

from pymatgen.core import Element

ROOT = Path(__file__).resolve().parent
TRAINED_CSV = ROOT / "mp_metal_cifs" / "accepted_metadata.csv"
MAX_LATTICE = 20.0

LIGHT_FIELDS = [
    "material_id", "formula_pretty", "chemsys", "elements", "nelements",
    "nsites", "database_IDs", "energy_above_hull", "is_stable", "is_metal",
    "band_gap", "symmetry",
]


def get_icsd_ids(database_ids):
    if not database_ids:
        return []
    try:
        raw = database_ids.get("icsd", [])
    except AttributeError:
        return []
    return sorted(str(x) for x in raw) if raw else []


def strict_metal_check(symbols):
    symbols = sorted(set(str(s) for s in symbols))
    if not symbols:
        return False
    for sym in symbols:
        try:
            if not Element(sym).is_metal:
                return False
        except Exception:
            return False
    return True


def main():
    api_key = os.environ.get("MP_API_KEY")
    if not api_key:
        print("MP_API_KEY not set in environment.", file=sys.stderr)
        sys.exit(1)

    trained_ids = set()
    with open(TRAINED_CSV) as f:
        for row in csv.DictReader(f):
            trained_ids.add(row["material_id"])
    print(f"Known trained material_ids: {len(trained_ids):,}")

    from mp_api.client import MPRester

    with MPRester(api_key) as mpr:
        kwargs = dict(
            is_metal=True, theoretical=False, deprecated=False,
            fields=LIGHT_FIELDS, chunk_size=1000,
        )
        try:
            docs = mpr.materials.summary.search(include_gnome=False, **kwargs)
        except TypeError:
            docs = mpr.materials.summary.search(**kwargs)
    print(f"Server-filtered entries: {len(docs):,}")

    held_out = []
    for doc in docs:
        mpid = str(doc.material_id)
        if mpid in trained_ids:
            continue
        icsd = get_icsd_ids(doc.database_IDs)
        if not icsd:
            continue
        elements = [str(e) for e in doc.elements]
        if not strict_metal_check(elements):
            continue
        held_out.append(dict(
            material_id=mpid, formula=doc.formula_pretty, chemsys=doc.chemsys,
            nelements=doc.nelements, nsites=doc.nsites, icsd=";".join(icsd),
            energy_above_hull=doc.energy_above_hull, is_stable=doc.is_stable,
        ))

    print(f"Held-out (not in training pool), pre-lattice-check: {len(held_out):,}")

    out_csv = ROOT / "mp_metal_cifs_heldout_candidates.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(held_out[0].keys()) if held_out else [])
        w.writeheader()
        for row in held_out:
            w.writerow(row)
    print(f"[saved] {out_csv}  (lattice<20A not yet checked -- needs structure fetch per candidate)")


if __name__ == "__main__":
    main()
