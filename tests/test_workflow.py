import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sipy_next.analysis import fit_cole_cole, quality_check, series_features
from sipy_next.data import conductivity_us_cm, mean_spectrum, read_psip

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "examples").glob("*.csv"))


class WorkflowTests(unittest.TestCase):
    def test_import_and_sipy_reference(self):
        groups = [read_psip(path) for path in FILES]
        self.assertEqual([len(group) for group in groups], [3, 3, 3])
        self.assertEqual([len(group[0].frequency_hz) for group in groups], [36, 31, 31])
        expected = [83894.2253, 76708.5170, 61521.7520]
        for group, target in zip(groups, expected):
            spectrum = mean_spectrum(group)
            nearest = np.argmin(abs(spectrum.frequency_hz - 1))
            self.assertAlmostEqual(abs(spectrum.impedance_ohm[nearest]), target, delta=2)

    def test_raw_columns_are_preserved(self):
        loops = read_psip(FILES[1])
        high_frequency = loops[0]
        self.assertEqual(high_frequency.channel, "Chan-2")
        self.assertAlmostEqual(high_frequency.frequency_hz[-1], 10000.0)
        self.assertAlmostEqual(high_frequency.magnitude_ratio[-1], 49.320733)
        self.assertAlmostEqual(high_frequency.phase_rad[-1], -0.014154)
        self.assertAlmostEqual(high_frequency.impedance_recorded_ohm[-1], 49320.732746)
        self.assertAlmostEqual(abs(high_frequency.impedance_ohm[-1]), 49320.733, places=3)

    def test_calendar_time_and_cell_constant(self):
        groups = [read_psip(path) for path in FILES]
        rows = series_features(groups)
        self.assertEqual((rows[2]["acquired_at"] - rows[1]["acquired_at"]).days, 13)
        z = np.array([1000 - 100j])
        self.assertTrue(np.allclose(conductivity_us_cm(z, 2), 1e6 / (2 * z)))
        with self.assertRaises(ValueError):
            conductivity_us_cm(z, 0)

    def test_kk_detects_injected_outlier(self):
        spectrum = mean_spectrum(read_psip(FILES[1]))
        clean = quality_check(spectrum)
        self.assertTrue(clean.passed)
        contaminated = spectrum.impedance_ohm.copy()
        contaminated[15] *= 1.3
        damaged = quality_check(replace(spectrum, impedance_ohm=contaminated))
        self.assertFalse(damaged.passed)
        self.assertGreater(len(damaged.outliers), 0)

    def test_multi_element_fit(self):
        spectrum = mean_spectrum(read_psip(FILES[1]))
        result = fit_cole_cole(spectrum, max_elements=2)
        self.assertEqual(result["n_elements"], 2)
        self.assertEqual(len(result["candidates"]), 2)
        self.assertTrue(result["physical"]["is_physical"])
        self.assertTrue(all(element["tau_s"] > 0 for element in result["elements"]))


if __name__ == "__main__":
    unittest.main()
