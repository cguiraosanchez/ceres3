import pickle
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from ceres3.instruments import whaposAIpipe as pipeline
from ceres3.instruments import whaposAIutils


class OrderMappingTests(unittest.TestCase):
    def test_intersection_handles_detector_edges_and_missing_orders(self):
        files = {order: Path(f"whapos_{order}.iwdat")
                 for order in (58, 59, 60, 68, 69, 71, 108)}
        self.assertEqual(
            pipeline._available_order_mapping(files, 1, 5),
            [(0, 68), (1, 69), (3, 71)],
        )
        self.assertEqual(
            pipeline._available_order_mapping(files, 11, 51),
            [(0, 58), (1, 59), (2, 60), (10, 68), (11, 69), (13, 71), (50, 108)],
        )
        with self.assertRaises(ValueError):
            pipeline._available_order_mapping(files, -1, 51)
        self.assertEqual(
            pipeline._available_order_mapping(files, -1, 5, allow_missing_anchor=True),
            [(1, 71)],
        )
        with self.assertRaises(ValueError):
            pipeline._available_order_mapping({100: Path("x")}, 0, 5)

    def test_files_use_numerical_names_and_reject_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "whapos_069.iwdat").touch()
            (root / "whapos_notes.iwdat").touch()
            self.assertEqual(pipeline._available_order_files(root), {69: root / "whapos_069.iwdat"})
            (root / "whapos_69.iwdat").touch()
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                pipeline._available_order_files(root)

    def test_legacy_cache_is_migrated_and_wavelength_cache_tracks_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "out"
            out.mkdir()
            cal = root / "cal"
            cal.mkdir()
            for order in range(64, 76):
                (cal / f"whapos_{order}.iwdat").touch()
            arc = root / "arc.fits"
            fits.PrimaryHDU(np.zeros((2, 2))).writeto(arc)
            fits.PrimaryHDU(np.zeros((12, 3, 32))).writeto(out / "arc.spec.fits.S")
            fits.PrimaryHDU(np.zeros((12, 3, 32))).writeto(out / "arc.spec.simple.fits.S")
            with (out / "order_id.pkl").open("wb") as stream:
                pickle.dump({"start": -4, "end": 44, "idorder0": 60, "offset": 1.0}, stream)

            obj = pipeline.WhaposPipeline(pipeline.PipelineConfig(root, out))
            obj.thars = [str(arc)]
            obj.master_bias = np.zeros((2, 2))
            obj.order_count = 12
            obj.order_dir = cal

            def fit(path, index):
                solution = {"order_mapping": obj.order_mapping.copy(),
                            "order_offset": obj.offset, "thar_order": np.zeros(32),
                            "wavelength_fit_version": pipeline.WAVELENGTH_FIT_VERSION}
                product = np.zeros((2, obj.ntotal, 32))
                product[0, :, :] = np.array([order for _, order in obj.order_mapping])[:, None]
                return solution, product

            with patch.object(whaposAIutils, "mjd_fromheader", return_value=(1.0, None)), \
                 patch.object(obj, "_fit_one_thar", side_effect=fit) as fit_mock:
                obj._calibrate_thars()
                self.assertEqual(obj.order_mapping[0], (0, 64))
                self.assertEqual(obj.order_mapping[-1], (11, 75))
                self.assertEqual(obj.reference_pixel, 75)
                self.assertEqual(fit_mock.call_count, 1)
                obj._calibrate_thars()
                self.assertEqual(fit_mock.call_count, 1)
                solution_path = out / "arc.wavsolpars.pkl"
                with solution_path.open("rb") as stream:
                    old_solution = pickle.load(stream)
                del old_solution["wavelength_fit_version"]
                with solution_path.open("wb") as stream:
                    pickle.dump(old_solution, stream)
                obj._calibrate_thars()
                self.assertEqual(fit_mock.call_count, 2)
                (cal / "whapos_70.iwdat").unlink()
                obj._calibrate_thars()
                self.assertEqual(fit_mock.call_count, 3)
                self.assertNotIn((6, 70), obj.order_mapping)
                self.assertEqual(obj.thar_products[str(arc)].shape[1], 11)

    def test_new_identification_is_limited_by_traced_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arc = root / "arc.fits"
            fits.PrimaryHDU(np.zeros((2, 2))).writeto(arc)
            for name in ("arc.spec.fits.S", "arc.spec.simple.fits.S"):
                fits.PrimaryHDU(np.zeros((5, 3, 32))).writeto(root / name)
            cal = root / "cal"
            cal.mkdir()
            for order in range(58, 109):
                (cal / f"whapos_{order}.iwdat").touch()
            obj = pipeline.WhaposPipeline(pipeline.PipelineConfig(root, root))
            obj.thars = [str(arc)]
            obj.master_bias = np.zeros((2, 2))
            obj.order_count = 5
            obj.order_dir = cal

            def fit(path, index):
                solution = {"order_mapping": obj.order_mapping.copy(),
                            "order_offset": obj.offset, "thar_order": np.zeros(32)}
                return solution, np.zeros((2, obj.ntotal, 32))

            with patch.object(whaposAIutils, "mjd_fromheader", return_value=(1.0, None)), \
                 patch.object(pipeline.GLOBALutils, "identify_order", return_value=(1, -3.0)) as identify, \
                 patch.object(obj, "_fit_one_thar", side_effect=fit):
                obj._calibrate_thars()
            self.assertEqual(obj.order_mapping, [(row, row + 68) for row in range(5)])
            self.assertEqual(obj.offset, -3.0)
            self.assertEqual(identify.call_args.args[1], str(cal / "whapos_69.iwdat"))

    def test_wide_trace_change_reidentifies_and_refits_old_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arc = root / "arc.fits"
            fits.PrimaryHDU(np.zeros((2, 2))).writeto(arc)
            cal = root / "cal"
            cal.mkdir()
            for order in range(64, 76):
                (cal / f"whapos_{order}.iwdat").touch()
            obj = pipeline.WhaposPipeline(pipeline.PipelineConfig(root, root))
            obj.thars = [str(arc)]
            obj.master_bias = np.zeros((2, 2))
            obj.order_count = 12
            obj.order_dir = cal
            obj.trace_signature = "new-trace"
            for name in ("arc.spec.fits.S", "arc.spec.simple.fits.S"):
                obj._write_trace_product(root / name, np.zeros((12, 3, 32)))
            with (root / "order_id.pkl").open("wb") as stream:
                pickle.dump({"start": 0, "end": 11, "idorder0": 64, "offset": 1.0,
                             "trace_signature": "old-trace",
                             "identification_method": pipeline.WIDE_IDENTIFICATION_METHOD}, stream)

            def fit(path, index):
                solution = {"order_mapping": obj.order_mapping.copy(),
                            "order_offset": obj.offset, "thar_order": np.zeros(32),
                            "wavelength_fit_version": pipeline.WAVELENGTH_FIT_VERSION,
                            "trace_signature": obj.trace_signature}
                return solution, np.zeros((2, obj.ntotal, 32))

            with patch.object(whaposAIutils, "mjd_fromheader", return_value=(1.0, None)), \
                 patch.object(whaposAIutils, "identify_wide_orders", return_value=(64, -3.0)) as identify, \
                 patch.object(obj, "_fit_one_thar", side_effect=fit) as fit_mock:
                obj._calibrate_thars()
                self.assertEqual(identify.call_count, 1)
                self.assertEqual(fit_mock.call_count, 1)
                obj._calibrate_thars()
                self.assertEqual(identify.call_count, 1)
                self.assertEqual(fit_mock.call_count, 1)
            with (root / "order_id.pkl").open("rb") as stream:
                self.assertEqual(pickle.load(stream)["trace_signature"], "new-trace")

    def test_fit_handles_uncalibratable_and_missing_reference_orders(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arc = root / "arc.fits"
            fits.PrimaryHDU(np.zeros((2, 2))).writeto(arc)
            extracted = np.ones((3, 3, 128))
            extracted[:, 1, :] *= np.arange(1, 4)[:, None]
            extracted[:, 2, :] = 4
            fits.PrimaryHDU(extracted).writeto(root / "arc.spec.fits.S")
            obj = pipeline.WhaposPipeline(pipeline.PipelineConfig(root, root))
            obj.instrument = replace(obj.instrument, wavelength_degree_x=0,
                                     wavelength_degree_order=1)
            obj.order_mapping = [(0, 80), (1, 81), (2, 83)]
            obj.order_files = {order: root / f"whapos_{order}.iwdat"
                               for _, order in obj.order_mapping}
            obj.ntotal = 3
            obj.offset = 0.0
            obj.flat_spectrum = np.full((3, 3, 128), 3.0)

            def fit_order(filename, spectrum, row, weights, **kwargs):
                np.testing.assert_allclose(weights[20:-20], 6)
                if row == 0:
                    raise whaposAIutils.InsufficientCalibrationLinesError("too few")
                values = np.array([30.0, 50.0, 70.0])
                return (np.array([5000.0]), None, values, values + 5000,
                        None, None, values, values, values, np.ones(3))

            def global_fit(pixels, wavelengths, orders, weights, initial, **kwargs):
                np.testing.assert_array_equal(np.unique(orders), [1, 3])
                self.assertEqual(kwargs["order0"], 80)
                self.assertEqual(kwargs["ntotal"], 4)
                return initial, pixels, orders, wavelengths, np.arange(len(pixels)), 0, pixels

            with patch.object(whaposAIutils, "mjd_fromheader", return_value=(1.0, None)), \
                 patch.object(whaposAIutils, "Initial_Wav_Calibration", side_effect=fit_order), \
                 patch.object(pipeline.GLOBALutils, "Cheby_eval", side_effect=lambda c, x, n: np.asarray(x) + 5000), \
                 patch.object(pipeline.GLOBALutils, "Fit_Global_Wav_Solution", side_effect=global_fit), \
                 patch.object(pipeline.GLOBALutils, "Calculate_chebs", return_value=np.ones((1, 128))), \
                 patch.object(pipeline.GLOBALutils, "Joint_Polynomial_Cheby", return_value=np.ones(128)):
                solution, product = obj._fit_one_thar(str(arc), 0)
            self.assertEqual(set(solution["All_Orders"]), {81, 83})
            self.assertEqual(set(solution["G_ord"]), {81, 83})
            self.assertEqual(solution["wavelength_order0"], 80)
            self.assertEqual(solution["wavelength_order_span"], 4)
            np.testing.assert_array_equal(product[1, :, 0], [1, 2, 3])
            self.assertEqual(solution["order_mapping"], obj.order_mapping)

    def test_science_product_uses_mapped_rows_across_a_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            obj = pipeline.WhaposPipeline(pipeline.PipelineConfig(root, root))
            obj.order_mapping = [(0, 68), (1, 69), (3, 71)]
            obj.ntotal = 3
            obj.reference_solution = {"p1": np.ones(1), "wavelength_order0": 68,
                                      "wavelength_order_span": 4}
            obj.flat_normalized = np.ones((4, 3, 128))
            extracted = np.ones((4, 3, 128))
            extracted[:, 1, :] *= np.arange(1, 5)[:, None]
            with patch.object(pipeline.GLOBALutils, "Calculate_chebs",
                              return_value=np.ones((1, 128))) as calculate, \
                 patch.object(pipeline.GLOBALutils, "Joint_Polynomial_Cheby",
                              return_value=np.linspace(400000, 410000, 128)), \
                 patch.object(pipeline.GLOBALutils, "ToVacuum", side_effect=lambda values: values), \
                 patch.object(pipeline.GLOBALutils, "get_cont_single", return_value=[1.0]):
                product = obj._build_spectrum(np.ones((128, 4)), extracted,
                                              np.ones((4, 128)), 1.0, 0.0)
            np.testing.assert_array_equal(product[1, :, 0], [1, 2, 4])
            self.assertEqual(product.shape, (11, 3, 128))
            self.assertEqual([call.args[1] for call in calculate.call_args_list], [68, 69, 71])
            self.assertTrue(all(call.kwargs["order0"] == 68
                                and call.kwargs["ntotal"] == 4
                                for call in calculate.call_args_list))

    def test_absolute_reference_uses_its_own_order_domain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.pkl"
            obj = pipeline.WhaposPipeline(pipeline.PipelineConfig(
                root, root, absolute_reference=reference))
            obj.ntotal = 4
            obj.thars = ["arc"]
            obj.thar_products = {"arc": np.zeros((2, 4, 128))}
            obj.reference_solution = {
                "G_pix": np.array([10., 20.]),
                "G_wav": np.array([5000., 5100.]),
                "G_ord": np.array([80, 83]),
            }
            with (root / "order_id.pkl").open("wb") as stream:
                pickle.dump({}, stream)
            for metadata, expected_order0, expected_span in (
                    ({"wavelength_order0": 78, "wavelength_order_span": 10}, 78, 10),
                    ({}, 0, 4)):
                with reference.open("wb") as stream:
                    pickle.dump({"p1": np.ones(1), **metadata}, stream)
                result = (0., None, None, None, None, 1., np.ones(2))
                with patch.object(pipeline.GLOBALutils, "Global_Wav_Solution_vel_shift",
                                  return_value=result) as shift:
                    obj._estimate_absolute_reference()
                np.testing.assert_array_equal(shift.call_args.args[2],
                                              np.array([80, 83]) - expected_order0)
                self.assertEqual(shift.call_args.kwargs["order0"], expected_order0)
                self.assertEqual(shift.call_args.kwargs["ntotal"], expected_span)


if __name__ == "__main__":
    unittest.main()
