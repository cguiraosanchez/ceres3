import pickle
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter1d

from ceres3.instruments import bachesAIpipe, bachesAIutils
from ceres3.utils import globalutils


class BachesTraceTests(unittest.TestCase):
    def test_default_trace_degree_follows_inclined_straight_orders(self):
        x = np.arange(192, dtype=float)
        y = np.arange(144, dtype=float)
        base_centers = np.array([18.0, 44.0, 70.0, 96.0, 122.0])
        slope = 0.06
        centers = base_centers[:, None] + slope * (x - x.mean())
        flat = np.full((len(x), len(y)), 100.0)
        for center in centers:
            flat += 1000.0 * np.exp(-0.5 * ((y[None, :] - center[:, None]) / 4.0) ** 2)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = bachesAIpipe.BachesPipeline(
                bachesAIpipe.PipelineConfig(root, root / "out")
            )

        self.assertEqual(pipeline.instrument.trace_degree, 1)
        coefficients = bachesAIutils.trace_wide_orders(
            flat, pipeline.instrument.trace_degree
        )
        predicted = np.asarray([np.polyval(row, x) for row in coefficients])
        np.testing.assert_allclose(predicted, centers, atol=0.1)

    def test_cached_products_must_match_trace_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = bachesAIpipe.BachesPipeline(
                bachesAIpipe.PipelineConfig(root, root / "out")
            )
            pipeline.trace_signature = "current-trace"
            product = root / "cached.fits"

            fits.PrimaryHDU(np.zeros((2, 2))).writeto(product)
            self.assertFalse(pipeline._cache_matches_trace(product))

            hdu = fits.PrimaryHDU(np.zeros((2, 2)))
            hdu.header["TRCSIG"] = "old-trace"
            hdu.writeto(product, overwrite=True)
            self.assertFalse(pipeline._cache_matches_trace(product))

            hdu.header["TRCSIG"] = pipeline.trace_signature
            hdu.writeto(product, overwrite=True)
            self.assertTrue(pipeline._cache_matches_trace(product))

    def test_wide_spectra_keep_reference_direction(self):
        rng = np.random.default_rng(128)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = bachesAIpipe.BachesPipeline(bachesAIpipe.PipelineConfig(root, root))
            order_files = {}
            positions = {}
            for order in range(31, 54):
                path = root / f"baches_{order}.iwdat"
                positions[order] = np.sort(rng.choice(np.arange(25, 375), 20, replace=False))
                path.write_text("".join(f"1 {p} 5000 NN\n" for p in positions[order]))
                order_files[order] = path
            spectrum = rng.normal(0, 0.1, (15, 400))
            for row in range(len(spectrum)):
                spectrum[row, positions[34 + row] - 12] += 5
                spectrum[row] = gaussian_filter1d(spectrum[row], 1)

            pipeline.wide_orders = True
            oriented = pipeline._orient_extracted_spectrum(spectrum.copy())
            first, shift = bachesAIutils.identify_wide_orders(oriented, order_files, window=25)
            self.assertEqual(first, 34)
            self.assertAlmostEqual(shift, -12, delta=0.6)
            optimal = np.arange(24).reshape(2, 3, 4)
            np.testing.assert_array_equal(
                pipeline._orient_extracted_spectrum(optimal.copy()), optimal
            )

            pipeline.wide_orders = False
            np.testing.assert_array_equal(
                pipeline._orient_extracted_spectrum(spectrum.copy()), spectrum[:, ::-1]
            )
            np.testing.assert_array_equal(
                pipeline._orient_extracted_spectrum(optimal.copy()), optimal[:, :, ::-1]
            )

    def test_wavelength_fit_masks_zero_flat_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = bachesAIpipe.BachesPipeline(bachesAIpipe.PipelineConfig(root, root))
            pipeline.order_mapping = [(0, 33)]
            pipeline.order_files = {33: root / "baches_33.iwdat"}
            pipeline.order_files[33].write_text("1 30 5000 NN\n1 130 5010 NN\n")
            pipeline.offset = 0.0
            pipeline.flat_spectrum = np.ones((1, 3, 150))
            pipeline.flat_spectrum[0, 1, :25] = 0
            raw_path = root / "ThAr1.fits"
            hdu = fits.PrimaryHDU(np.zeros((1, 1)))
            hdu.header["DATE-OBS"] = "2024-02-09T18:28:46"
            hdu.header["EXPTIME"] = 60.0
            hdu.writeto(raw_path)
            fits.PrimaryHDU(np.ones((1, 3, 150))).writeto(root / "ThAr1.spec.fits.S")

            def check_spectrum(_filename, spectrum, _order, weights, **_kwargs):
                self.assertTrue(np.all(np.isfinite(spectrum)))
                self.assertTrue(np.all(weights[:10] == 0))
                expected_sigma = 5005 / (10000 * 0.1 * 2.354820045)
                self.assertAlmostEqual(_kwargs["sigmai"], expected_sigma)
                raise bachesAIutils.InsufficientCalibrationLinesError("test")

            with patch.object(bachesAIutils, "Initial_Wav_Calibration",
                              side_effect=check_spectrum), \
                 np.errstate(divide="raise", invalid="raise"), \
                 self.assertRaisesRegex(RuntimeError, "No orders"):
                pipeline._fit_one_thar(str(raw_path), 0)

    def test_global_line_floor_adapts_to_sparse_arc(self):
        self.assertEqual(bachesAIpipe._minimum_global_fit_lines(236, 35, 500), 177)
        self.assertEqual(bachesAIpipe._minimum_global_fit_lines(50, 35, 500), 50)
        self.assertEqual(bachesAIpipe._minimum_global_fit_lines(1000, 35, 500), 500)

    def test_arc_drift_uses_matched_accepted_lines_and_resists_outlier(self):
        pipeline = bachesAIpipe.BachesPipeline(
            bachesAIpipe.PipelineConfig(Path("."), Path("."))
        )
        reference = {
            "G_ord": np.repeat([50, 51], 5),
            "G_wav": 5000. + np.arange(10),
            "G_pix": np.arange(10, dtype=float),
            "wavelength_order0": 50, "wavelength_order_span": 2,
            "thar_order": np.ones(100), "p1": [0],
        }
        permutation = np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
        arc = {key: reference[key][permutation].copy()
               for key in ("G_ord", "G_wav", "G_pix")}
        arc["G_pix"] -= 0.02
        arc["G_pix"][0] -= 10
        arc["G_wav"][1] = 9000  # unmatched
        def chebs(pixels, orders, **kwargs):
            return pixels, orders

        def polynomial(_coefficients, values, *_degrees):
            pixels, orders = values
            return orders * (5000. + 0.1 * pixels)

        with patch.object(globalutils, "Calculate_chebs", side_effect=chebs), \
             patch.object(globalutils, "Joint_Polynomial_Cheby", side_effect=polynomial):
            drift, error = pipeline._measure_arc_drift(arc, reference)
            self.assertAlmostEqual(drift, bachesAIpipe.C_MS * 0.002 / 5004., delta=0.1)
            self.assertLess(error, 0.1)
            self.assertEqual(pipeline._measure_arc_drift(reference, reference), (0., 0.))
            arc["G_wav"][:5] = 9000 + np.arange(5)
            with self.assertRaisesRegex(RuntimeError, "Too few matching"):
                pipeline._measure_arc_drift(arc, reference)

    def test_arc_drift_rejects_duplicate_line_identifiers(self):
        pipeline = bachesAIpipe.BachesPipeline(
            bachesAIpipe.PipelineConfig(Path("."), Path("."))
        )
        duplicate = {"G_ord": [50, 50], "G_wav": [5000., 5000.]}
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            pipeline._measure_arc_drift(duplicate, duplicate)

    def test_global_culling_never_crosses_minimum_or_returns_stale_residuals(self):
        pixels = np.arange(52, dtype=float)
        wavelengths = np.r_[np.full(50, 5000.), 6000., 7000.]
        for minimum, expected in ((52, 52), (51, 51)):
            with self.subTest(minimum=minimum):
                fit = globalutils.Fit_Global_Wav_Solution(
                    pixels, wavelengths, np.zeros(52), np.ones(52), np.array([5000.]),
                    minlines=minimum, maxrms=120, order0=1, ntotal=1,
                    npix=100, Cheby=True, nx=0, nm=0,
                )
                coefficients, selected_pixels, _, selected_wavelengths, indices, rms, residuals = fit
                self.assertEqual(len(indices), expected)
                self.assertEqual(len(selected_pixels), expected)
                self.assertEqual(len(residuals), expected)
                np.testing.assert_allclose(residuals, coefficients[0] - selected_wavelengths)
                self.assertAlmostEqual(rms, np.std(299792458. * residuals / selected_wavelengths))

    def test_line_calibration_rejects_nonpositive_amplitudes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "order.iwdat"
            centers = [60, 90, 120, 150, 180]
            path.write_text("".join(
                f"1 {center} {5000 + center / 10} NN\n" for center in centers
            ))

            def fit_profile(_x, _y, guess, _aperture, _weights, **_kwargs):
                parameters = guess.copy()
                if 118 < parameters[0] < 120:
                    parameters[1] = -1
                return parameters, 0.01

            with patch.object(bachesAIutils, "FitCompProf", side_effect=fit_profile):
                result = bachesAIutils.Initial_Wav_Calibration(
                    path, np.ones(240), 0, np.ones(240), porder=1, minlines=3,
                    rmsmax=400, Cheby=True, return_centroid_uncertainty=True,
                )
            self.assertEqual(len(result[3]), 4)
            self.assertNotIn(5012., result[3])

    def test_order_above_rms_limit_is_not_used_at_line_floor(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "order.iwdat"
            path.write_text("1 60 5000 NN\n1 100 5001 NN\n1 140 5005 NN\n")

            def fit_profile(_x, _y, guess, _aperture, _weights, **_kwargs):
                return guess, 0.01

            with patch.object(bachesAIutils, "FitCompProf", side_effect=fit_profile), \
                 self.assertRaisesRegex(bachesAIutils.InsufficientCalibrationLinesError,
                                        "Per-order wavelength RMS"):
                bachesAIutils.Initial_Wav_Calibration(
                    path, np.ones(220), 0, np.ones(220), porder=1, minlines=3,
                    rmsmax=400, Cheby=True, return_centroid_uncertainty=True,
                )

    def test_resolution_scales_reference_line_width(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "order.iwdat"
            path.write_text("1 200 5010 NN\n1 100 5000 NN\n1 300 5020 NN\n")
            sigma = bachesAIutils.resolution_sigma_pixels(path, 10000)
            self.assertAlmostEqual(sigma, 5010 / (10000 * 0.1 * 2.354820045))
            self.assertAlmostEqual(
                bachesAIutils.resolution_sigma_pixels(path, 20000), sigma / 2
            )
            with self.assertRaisesRegex(ValueError, "resolving_power"):
                bachesAIutils.resolution_sigma_pixels(path, 0)
            path.write_text("1 100 5000 NN\n1 100 5010 NN\n")
            with self.assertRaisesRegex(ValueError, "dispersion"):
                bachesAIutils.resolution_sigma_pixels(path, 10000)

    def test_resolution_initialized_line_fit_recovers_broadened_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "order.iwdat"
            centers = np.arange(60, 421, 30)
            path.write_text("".join(
                f"1 {center} {5000 + 0.1 * center} NN\n" for center in centers
            ))
            sigma = bachesAIutils.resolution_sigma_pixels(path, 10000)
            pixels = np.arange(480, dtype=float)
            spectrum = sum(
                bachesAIutils.AnaliticProfile1D(
                    [center - 1.15, 1000, sigma], pixels, 2.3
                )
                for center in centers
            )
            result = bachesAIutils.Initial_Wav_Calibration(
                path, spectrum, 0, np.ones_like(spectrum), porder=2,
                minlines=10, rmsmax=100, Cheby=True, sigmai=sigma,
            )
            np.testing.assert_allclose(result[7], sigma, atol=1e-4)
            self.assertLess(result[4], 1)

    def test_resolution_controls_ccf_window_and_output_header(self):
        with self.assertRaisesRegex(ValueError, "resolving_power"):
            bachesAIpipe.InstrumentConfig(resolving_power=float("nan"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = bachesAIpipe.BachesPipeline(bachesAIpipe.PipelineConfig(root, root))
            sigma = bachesAIpipe.C_KMS / (10000 * 2.354820045)
            self.assertAlmostEqual(pipeline._instrument_velocity_sigma(), sigma)
            self.assertAlmostEqual(pipeline._ccf_fine_width(4), 6 * sigma)
            self.assertAlmostEqual(pipeline._ccf_fine_width(30), 180)

            bias = fits.PrimaryHDU(np.zeros((1, 1)))
            bias.header["DATE"] = "test-bias"
            bias.writeto(root / "MasterBias.fits")
            header = fits.Header()
            source = fits.Header({"DATE-OBS": "2024-02-09T18:28:46", "EXPTIME": 60})
            pipeline._write_product_header(
                header, source, "target", 60000, 60000, 1, 0,
                SimpleNamespace(value=1), 0, 0, "arc.fits", 0, 0, 0, 0,
            )
            self.assertEqual(header["RESOL"], "10000")
            analysis = {
                "rv": 0, "rv_error": 1, "bisector": 0, "bisector_error": 1,
                "teff": 5000, "logg": 4.5, "metallicity": 0, "vsini": 0,
                "xc_min": 0.5, "dispersion": 15, "snr": 30, "spectral_type": "G2",
            }
            row = pipeline._format_result(
                "target.fits", "target", analysis, 60000,
                SimpleNamespace(value=1), 0, 0, 60,
            )
            self.assertEqual(row.split()[8], "10000")

    def test_classification_rejects_mismatched_resolution_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = bachesAIpipe.BachesPipeline(
                bachesAIpipe.PipelineConfig(root, root / "out", do_class=True)
            )
            with self.assertRaisesRegex(RuntimeError, "not supported at R=10000"):
                pipeline.run()
            pipeline.config = replace(pipeline.config, just_thar=True)
            with patch.object(pipeline, "_classify_frames", side_effect=RuntimeError("classify")), \
                 self.assertRaisesRegex(RuntimeError, "^classify$"):
                pipeline.run()

    def test_wavelength_cache_depends_on_resolving_power(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = bachesAIpipe.BachesPipeline(bachesAIpipe.PipelineConfig(root, root))
            pipeline.order_dir = root
            pipeline.trace_signature = "trace"
            pipeline.order_count = 1
            pipeline.wide_orders = True
            pipeline.master_bias = np.zeros((1, 1))
            (root / "baches_39.iwdat").write_text("1 30 5000 NN\n1 130 5010 NN\n")
            arc = root / "ThAr1.fits"
            hdu = fits.PrimaryHDU(np.zeros((1, 1)))
            hdu.header["DATE-OBS"] = "2024-02-09T18:28:46"
            hdu.header["EXPTIME"] = 60.0
            hdu.writeto(arc)
            pipeline.thars = np.array([str(arc)])
            for name in ("ThAr1.spec.fits.S", "ThAr1.spec.simple.fits.S"):
                pipeline._write_trace_product(root / name, np.ones((1, 3, 5)))
            order_info = {
                "trace_signature": "trace",
                "identification_method": bachesAIpipe.WIDE_IDENTIFICATION_METHOD,
                "start": 0, "idorder0": 39, "offset": 0.0,
            }
            with (root / "order_id.pkl").open("wb") as stream:
                pickle.dump(order_info, stream)
            solution = {
                "order_mapping": [(0, 39)], "order_offset": 0.0,
                "wavelength_fit_version": bachesAIpipe.WAVELENGTH_FIT_VERSION,
                "trace_signature": "trace", "resolving_power": 10000.0,
                "thar_order": np.zeros(5),
            }
            with (root / "ThAr1.wavsolpars.pkl").open("wb") as stream:
                pickle.dump({**solution, "resolving_power": 18000.0}, stream)
            fits.PrimaryHDU(np.zeros((2, 1, 5))).writeto(root / "ThAr1.sp.fits")

            with patch.object(pipeline, "_fit_one_thar",
                              return_value=(solution, np.zeros((2, 1, 5)))) as fit:
                pipeline._calibrate_thars()
                fit.assert_called_once()
                pipeline._calibrate_thars()
                fit.assert_called_once()

    def test_ccf_uses_instrumental_width_for_unknown_dispersion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pipeline = bachesAIpipe.BachesPipeline(bachesAIpipe.PipelineConfig(root, root))
            pipeline.order_mapping = [(0, 39)]
            pipeline.ntotal = 1
            mask = root / "mask.dat"
            mask.write_text("5000.0 5000.1 1\n5100.0 5100.1 1\n")
            spec = np.zeros((11, 1, 1200))
            spec[0, 0] = np.linspace(5500, 5600, 1200)
            spec[8, 0] = 100
            velocities = np.arange(-100.0, 101.0)
            curve = 1 - 0.2 * np.exp(-0.5 * (velocities / 15) ** 2)
            ccf_result = (velocities, np.ones((len(velocities), 2)),
                          np.ones(1), None, np.ones(1))
            fit_result = (np.zeros(3), curve, np.array([-1., 0., 15.]), curve, [])
            moon = {"state": "", "separation": 0, "lunation": 0, "moon": None}
            with patch.object(globalutils, "get_mask_reffile", return_value=("G2", mask)), \
                 patch.object(globalutils, "get_disp", return_value=0), \
                 patch.object(globalutils, "XCor", return_value=ccf_result) as xcor, \
                 patch.object(globalutils, "Average_CCF", side_effect=lambda *a, **k: curve.copy()), \
                 patch.object(globalutils, "XC_Final_Fit", return_value=fit_result) as fit, \
                 patch.object(globalutils, "calc_bss", return_value=(0,)), \
                 patch.object(bachesAIpipe, "LOWESS", return_value=np.ones_like(velocities)):
                pipeline._analyze_star(spec, "target", "target.fits",
                                       fits.Header({"EXPTIME": 60}),
                                       moon, 0, 1, True)

            sigma = pipeline._instrument_velocity_sigma()
            low, high = xcor.call_args_list[0].args[1:3]
            np.testing.assert_allclose((high - low) / (high + low), sigma / bachesAIpipe.C_KMS)
            self.assertAlmostEqual(xcor.call_args_list[1].kwargs["vel_width"], 6 * sigma)
            self.assertAlmostEqual(fit.call_args_list[0].kwargs["moons"], sigma)

    def test_curved_wide_orders_rebuild_cache_and_remove_edge_peaks(self):
        x = np.arange(256, dtype=float)
        y = np.arange(200, dtype=float)
        centers = (np.array([25, 62, 99, 136, 173])[:, None]
                   + 0.02 * (x - 128) + 2.8 * ((x - 128) / 128) ** 2)
        flat = np.full((len(x), len(y)), 100.0)
        for center in centers:
            offset = y[None, :] - center[:, None]
            flat += 2000 * (ndtr((offset + 8) / 0.8) - ndtr((offset - 8) / 0.8))
        old_coefficients = np.asarray([np.polyfit(x, center, 1) for center in centers])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bias = fits.PrimaryHDU(np.zeros_like(flat.T))
            bias.header["DATE"] = "test-bias"
            bias.writeto(root / "MasterBias.fits")
            fits.PrimaryHDU(flat.astype(np.float32)).writeto(root / "MasterFlat.fits")
            with (root / "trace.pkl").open("wb") as stream:
                pickle.dump({"c": old_coefficients, "trace_degree": 1,
                             "trace_method": bachesAIpipe.WIDE_TRACE_METHOD}, stream)

            pipeline = bachesAIpipe.BachesPipeline(bachesAIpipe.PipelineConfig(root, root))
            pipeline.flats = ["flat.fits"]
            pipeline.darks = []
            pipeline.instrument = replace(pipeline.instrument, wide_trace_degree=1)
            with patch.object(bachesAIpipe, "WIDE_EXTRACTION_VERSION", "old-orientation"):
                pipeline._prepare_calibrations()
            cached = root / "P.fits"
            pipeline._write_trace_product(cached, np.zeros((1, 1)))
            pipeline._prepare_calibrations()
            self.assertFalse(pipeline._cache_matches_trace(cached))
            pipeline._write_trace_product(cached, np.zeros((1, 1)))

            pipeline.instrument = replace(pipeline.instrument, wide_trace_degree=2)
            with patch.object(globalutils, "MedianCombine_simple",
                              return_value=np.fliplr(flat).T), \
                 patch.object(bachesAIutils, "fill_list_header",
                              side_effect=lambda hdu, _: hdu), \
                 patch.object(pipeline, "_print_detector_metadata"):
                pipeline._prepare_calibrations()

            self.assertFalse(pipeline._cache_matches_trace(cached))
            with (root / "trace.pkl").open("rb") as stream:
                trace = pickle.load(stream)
            self.assertEqual(trace["trace_degree"], 2)
            self.assertEqual(len(trace["c"]), len(centers))
            np.testing.assert_allclose(np.polyval(trace["c"][2], x), centers[2], atol=0.15)

            image = flat.T - 100
            args = (pipeline.instrument.aperture, 1.5, 1.0, 10.0, 0.4, 3, 0, 0, 255)
            old_profile = globalutils.PCoeff(image, old_coefficients[2], *args)
            new_profile = globalutils.PCoeff(image, trace["c"][2], *args)
            edge_columns = np.r_[0:64, 191:255]
            self.assertGreater(old_profile[:, edge_columns].max(), 0.07)
            self.assertLess(new_profile[:, edge_columns].max(), 0.065)
            np.testing.assert_allclose(new_profile[:, :-1].sum(axis=0), 1.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
