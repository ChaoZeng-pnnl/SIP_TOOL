"""PSIP import and a single, explicit impedance/geometry convention."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Spectrum:
    source: Path
    loop: int
    frequency_hz: np.ndarray
    impedance_ohm: np.ndarray
    acquired_at: datetime
    elapsed_s: np.ndarray
    current_resistor_ohm: float
    magnitude_ratio: np.ndarray
    phase_rad: np.ndarray
    impedance_recorded_ohm: np.ndarray
    channel: str
    provided_conductivity_s_m: np.ndarray | None = None


def read_psip(path: str | Path) -> list[Spectrum]:
    """Read the O&E PSIP layout used by SIPy Studio, retaining each loop."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    markers = [i for i, row in enumerate(rows) if row and row[0].strip() == "***End_Of_Header***"]
    if len(markers) < 2:
        raise ValueError(f"{path.name}: missing PSIP header markers")
    first, second = markers[:2]
    metadata = {row[0].strip(): row[1].strip() for row in rows[:second] if len(row) > 1}
    try:
        resistor = float(metadata["Current Resistor[Ohms]"])
        acquired = datetime.strptime(metadata["Date"] + " " + metadata["Time"], "%d/%m/%Y %H:%M:%S")
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{path.name}: invalid resistor or acquisition date") from exc
    if not np.isfinite(resistor) or resistor <= 0:
        raise ValueError(f"{path.name}: current resistor must be positive")
    header = [cell.strip() for cell in rows[second + 2]]
    required = ("Frequency[Hz]", "Magnitude[ratio]", "Phase_Shift[rad]", "TimeStamp[Sec]", "Loop")
    missing = [key for key in required if key not in header]
    if missing:
        raise ValueError(f"{path.name}: missing {', '.join(missing)}")
    col = {name: header.index(name) for name in required}
    impedance_col = header.index("Impedance[Ohms]") if "Impedance[Ohms]" in header else None
    channel_row = rows[second + 1]
    channel = channel_row[col["Magnitude[ratio]"]].strip() if len(channel_row) > col["Magnitude[ratio]"] else ""
    channel = channel or "Channel 1"
    grouped: dict[int, list[tuple[float, complex, float, float, float, float]]] = {}
    for row_number, row in enumerate(rows[second + 3 :], second + 4):
        if not row or not any(cell.strip() for cell in row):
            continue
        try:
            frequency = float(row[col["Frequency[Hz]"]])
            magnitude = float(row[col["Magnitude[ratio]"]])
            phase = float(row[col["Phase_Shift[rad]"]])
            seconds = float(row[col["TimeStamp[Sec]"]])
            loop = int(row[col["Loop"]])
            recorded = float(row[impedance_col]) if impedance_col is not None and row[impedance_col].strip() else float("nan")
        except (IndexError, ValueError) as exc:
            raise ValueError(f"{path.name}:{row_number}: invalid measurement") from exc
        if not all(np.isfinite(v) for v in (frequency, magnitude, phase, seconds)) or frequency <= 0 or magnitude <= 0:
            raise ValueError(f"{path.name}:{row_number}: invalid frequency, magnitude, phase, or time")
        impedance = resistor * magnitude * np.exp(1j * phase)
        grouped.setdefault(loop, []).append((frequency, impedance, seconds, magnitude, phase, recorded))
    if not grouped:
        raise ValueError(f"{path.name}: no spectra")
    spectra = []
    for loop, points in sorted(grouped.items()):
        ordered = sorted(points, key=lambda point: point[0])
        frequencies = np.array([point[0] for point in ordered])
        if len(frequencies) < 4 or np.any(np.diff(frequencies) <= 0):
            raise ValueError(f"{path.name}: loop {loop} needs at least four unique frequencies")
        spectra.append(Spectrum(path, loop, frequencies,
                                np.array([point[1] for point in ordered]), acquired,
                                np.array([point[2] for point in ordered]), resistor,
                                np.array([point[3] for point in ordered]),
                                np.array([point[4] for point in ordered]),
                                np.array([point[5] for point in ordered]), channel))
    return spectra


def mean_spectrum(loops: list[Spectrum], tolerance: float = 1e-5) -> Spectrum:
    """Average repeated loops only at frequency points present in every loop."""
    if not loops:
        raise ValueError("No loops to average")
    reference = loops[0]
    matched = []
    for loop in loops:
        indices = np.abs(loop.frequency_hz[:, None] - reference.frequency_hz[None, :]).argmin(axis=0)
        matches = np.abs(loop.frequency_hz[indices] - reference.frequency_hz) <= tolerance * reference.frequency_hz
        matched.append((indices, matches))
    common = np.logical_and.reduce([matches for _, matches in matched])
    if common.sum() < 4:
        raise ValueError("Fewer than four matching frequencies across loops")
    z = np.mean([loop.impedance_ohm[indices[common]] for loop, (indices, _) in zip(loops, matched)], axis=0)
    elapsed = np.mean([loop.elapsed_s[indices[common]] for loop, (indices, _) in zip(loops, matched)], axis=0)
    recorded = np.mean([loop.impedance_recorded_ohm[indices[common]] for loop, (indices, _) in zip(loops, matched)], axis=0)
    supplied = (np.mean([loop.provided_conductivity_s_m[indices[common]] for loop,(indices,_) in zip(loops,matched)],axis=0)
                if all(loop.provided_conductivity_s_m is not None for loop in loops) else None)
    return Spectrum(reference.source, 0, reference.frequency_hz[common], z,
                    reference.acquired_at, elapsed, reference.current_resistor_ohm,
                    np.abs(z) / reference.current_resistor_ohm, np.angle(z), recorded,
                    reference.channel, supplied)


def conductivity_us_cm(impedance_ohm: np.ndarray, cell_constant_cm: float) -> np.ndarray:
    """Use the remote tool convention: rho[ohm cm] = k[cm] * Z[ohm]."""
    if not np.isfinite(cell_constant_cm) or cell_constant_cm <= 0:
        raise ValueError("Cell constant k must be a positive finite number in cm")
    return 1e6 / (cell_constant_cm * np.asarray(impedance_ohm, dtype=complex))


def absolute_times(spectrum: Spectrum) -> list[datetime]:
    return [spectrum.acquired_at + timedelta(seconds=float(seconds)) for seconds in spectrum.elapsed_s]
