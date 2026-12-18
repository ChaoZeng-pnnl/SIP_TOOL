"""Inspect downloaded public PSIP records without modifying source data."""
from pathlib import Path
import json

from sipy_next.data import read_psip

ROOT = Path(__file__).parent / "downloads"
result = {}
for path in sorted(ROOT.glob("*.csv")):
    try:
        spectra = read_psip(path)
        result[path.name] = {
            "spectrum_count": len(spectra),
            "channels": sorted({s.channel for s in spectra}),
            "loop_ids": sorted({s.loop for s in spectra}),
            "points_per_spectrum": sorted({len(s.frequency_hz) for s in spectra}),
            "date": spectra[0].acquired_at.isoformat(),
        }
    except Exception as exc:  # record incompatible public formats for review
        result[path.name] = {"import_error": f"{type(exc).__name__}: {exc}"}
print(json.dumps(result, indent=2))
