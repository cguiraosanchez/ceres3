import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.special import expit
from scipy import integrate, ndimage, special

from ceres3.instruments import whaposAIutils as utils
from ceres3.instruments.whaposAIpipe import PipelineConfig, WhaposPipeline


class WideOrderTests(unittest.TestCase):
    def test_detector_extent_is_derived_from_transformed_flat(self):
        obj = WhaposPipeline(PipelineConfig(Path("."), Path(".")))
        obj.master_flat = np.zeros((1757, 80), dtype=np.float32)
        obj._configure_detector_geometry()
        self.assertEqual(obj.instrument.max_column, 1756)

    def test_ccf_fine_width_is_not_capped_by_default(self):
        obj = WhaposPipeline(PipelineConfig(Path("."), Path(".")))
        self.assertEqual(obj._ccf_fine_width(50.0), 300.0)
        obj.instrument = replace(obj.instrument, ccf_fine_width_max=220.0)
        self.assertEqual(obj._ccf_fine_width(50.0), 220.0)

    def test_low_quality_drift_keeps_the_measured_value(self):
        obj = WhaposPipeline(PipelineConfig(Path("."), Path(".")))
        self.assertEqual(obj._drift_quality(5.9), 1.0)
        self.assertEqual(obj._drift_quality(6.1), 0.0)

    def test_line_profile_centroid_and_uncertainty(self):
        x = np.arange(5, 16, dtype=float)
        center, amplitude, sigma, radius = 9.37, 100.0, 1.1, 2.3

        def exact_pixel(pixel):
            def integrand(offset):
                lower = (pixel - center - offset) / sigma
                return (2 * np.sqrt(radius**2 - offset**2)
                        * (special.ndtr(lower + 1 / sigma) - special.ndtr(lower)))
            return amplitude * integrate.quad(integrand, 0, radius)[0] / (2 * radius)

        expected = np.array([exact_pixel(pixel) for pixel in x])
        np.testing.assert_allclose(utils.AnaliticProfile1D(
            [center, amplitude, sigma], x, radius), expected, atol=2e-4)
        noise = np.random.default_rng(42).normal(0, 0.3, len(x))
        y = expected + noise
        initial = [9.0, 95.0, 1.0]
        fitted, uncertainty = utils.FitCompProf(
            x, y, initial, radius, np.full(len(x), 1 / 0.3), True)
        _, scaled_uncertainty = utils.FitCompProf(
            x, y, initial, radius, np.full(len(x), 2 / 0.3), True)
        self.assertAlmostEqual(fitted[0], center, delta=0.1)
        self.assertGreater(uncertainty, 0.001)
        self.assertAlmostEqual(scaled_uncertainty, uncertainty / 2, delta=1e-6)

    def test_traces_follow_flat_topped_curved_orders(self):
        x = np.arange(192)
        y = np.arange(160)
        centers = np.array([24.5, 53.5, 82.5, 111.5, 140.5])
        curve = 0.0003 * (x - 96) ** 2 + 0.02 * (x - 96)
        flat = np.full((len(x), len(y)), 100.0)
        for center in centers:
            relative = y[None, :] - (center + curve[:, None])
            flat += 1000 * (expit((relative + 6) / 0.5)
                            - expit((relative - 6) / 0.5))
        rng = np.random.default_rng(42)
        flat += rng.normal(0, 0.5, flat.shape)

        self.assertGreater(utils.order_profile_width(flat), 6)
        coefficients = utils.trace_wide_orders(flat, 2)
        self.assertEqual(len(coefficients), len(centers))
        predicted = np.array([np.polyval(row, x) for row in coefficients])
        expected = centers[:, None] + curve
        self.assertLess(float(np.max(np.abs(predicted - expected))), 0.5)

    def test_background_interpolates_gaps_and_extends_edges(self):
        rows, columns = 130, 32
        y = np.arange(rows)
        centers = np.repeat(np.array([20., 45., 70., 95., 120.])[:, None],
                            columns, axis=1)
        background = 100 + 0.4 * y[:, None] + np.zeros((rows, columns))
        image = background.copy()
        for center in centers[:, 0]:
            image[np.abs(y - center) <= 6, :] += 2000
        image[32, 7] += 10000

        result = utils.flat_background(image, centers, aperture=7)
        self.assertEqual(result.shape, image.shape)
        self.assertTrue(np.all(np.isfinite(result)))
        self.assertLess(float(np.max(np.abs(result[33:108] - background[33:108]))), 1.0)
        self.assertGreater(float(result[-1, -1]), 100)

    def test_background_rejects_crossed_traces_and_no_gaps(self):
        image = np.ones((30, 8))
        crossed = np.repeat(np.array([10., 9., 20.])[:, None], 8, axis=1)
        with self.assertRaisesRegex(ValueError, "cross"):
            utils.flat_background(image, crossed, 3)
        crowded = np.repeat(np.array([8., 14., 20.])[:, None], 8, axis=1)
        with self.assertRaisesRegex(ValueError, "Too few"):
            utils.flat_background(image, crowded, 3)

    def test_identification_uses_consistent_orders_and_shift(self):
        rng = np.random.default_rng(128)
        with tempfile.TemporaryDirectory() as directory:
            order_files = {}
            positions = {}
            for order in range(58, 86):
                path = Path(directory) / f"whapos_{order}.iwdat"
                positions[order] = np.sort(rng.choice(np.arange(25, 275), 18, replace=False))
                path.write_text("".join(f"1 {p} 5000 NN\n" for p in positions[order]))
                order_files[order] = path
            spectrum = rng.normal(0, 0.1, (16, 300))
            for row in range(len(spectrum)):
                for position in positions[65 + row]:
                    spectrum[row, position - 7] += rng.uniform(2, 5)
                spectrum[row] = ndimage.gaussian_filter1d(spectrum[row], 1)
            spectrum[4] = 0

            first, shift = utils.identify_wide_orders(spectrum, order_files, window=20)
            self.assertEqual(first, 65)
            self.assertAlmostEqual(shift, -7, delta=0.6)
            with self.assertRaisesRegex(ValueError, "viable"):
                utils.identify_wide_orders(np.zeros_like(spectrum), order_files, window=20)

    def test_trace_signature_invalidates_old_cached_products(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            obj = WhaposPipeline(PipelineConfig(root, root))
            obj.trace_signature = "new-trace"
            product = root / "cached.fits"
            fits.PrimaryHDU(np.ones((2, 2))).writeto(product)
            self.assertFalse(obj._cache_matches_trace(product))
            obj._write_trace_product(product, np.ones((2, 2)))
            self.assertTrue(obj._cache_matches_trace(product))
            obj.trace_signature = "other-trace"
            self.assertFalse(obj._cache_matches_trace(product))


if __name__ == "__main__":
    unittest.main()
