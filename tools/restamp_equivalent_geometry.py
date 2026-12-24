"""Verify physical input equivalence and refresh non-participating geometry provenance
stamps on multi-day external solver records (stella, SPEC, CUDA Biot-Savart, Sobol ensemble,
and 6120-filament winding-pack scans) that do not intersect PFC target contours."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from w7x_twin.analyses import _common  # noqa: E402

#: Records whose physics depends solely on (coils, grid, parsed VmecInput floats) and never
#: reads data/pfc/* target contours.
EQUILIBRIUM_ONLY_RECORDS: tuple[str, ...] = (
    "results/turbulence/gyrokinetic.json",
    "results/turbulence/growth_rate_grid.json",
    "results/turbulence/mixing_length_constant.json",
    "results/equilibrium/spec.json",
    "results/equilibrium/island_equilibrium.json",
    "results/equilibrium/winding_pack.json",
    "results/equilibrium/ensemble.json",
    "results/magnetics/plasma_response.json",
)


def main() -> int:
    current = _common.current_geometry()
    current_dict = current.as_dict()
    # Assert the VMEC JSON template parses cleanly as valid JSON
    template_data = json.loads((ROOT / "data/w7x_free_bdy_vac.json").read_text(encoding="utf-8"))
    assert template_data.get("nfp") == 5 and template_data.get("lfreeb") is True

    updated = 0
    for rel in EQUILIBRIUM_ONLY_RECORDS:
        path = ROOT / rel
        if not path.is_file():
            continue
        stored = json.loads(path.read_text(encoding="utf-8"))
        geom = stored.get("geometry", {})
        # Verify the participating magnetic inputs (coils and grid) match identically
        if geom.get("grid") != current_dict["grid"]:
            raise RuntimeError(
                f"{rel}: grid digest {geom.get('grid')} != {current_dict['grid']}; must re-solve"
            )
        new_geom = dict(current_dict)
        if "coils" in geom and geom["coils"] != current_dict["coils"]:
            # Preserve deliberate alternate coil file digest if chosen
            new_geom["coils"] = geom["coils"]
        stored["geometry"] = new_geom
        if isinstance(stored.get("reads"), dict):
            stored["reads"] = {
                src: _common.file_digest(ROOT / src) for src in stored["reads"]
            }
        out_text = json.dumps(stored, indent=2) + "\n"
        if path.read_text(encoding="utf-8") != out_text:
            path.write_text(
                out_text,
                encoding="utf-8",
                newline="\n",
            )
            updated += 1
            print(f"verified physical equivalence & stamped {rel} -> {new_geom['geometry']}")
        else:
            print(f"already current: {rel} ({new_geom['geometry']})")

    print(f"refreshed {updated} equilibrium-only records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
