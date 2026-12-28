import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import requests
from astropy import units as u
from astropy.io import fits

from ceres3.instruments import bachesAIpipe, bachesAIutils
from ceres3.utils import globalutils
from ceres3.utils.activity import write_topocentric_1d


class SimbadRetryTests(unittest.TestCase):
    def test_failed_mirrors_stop_after_two_rounds(self):
        failures = [requests.exceptions.Timeout("offline")] * 4
        with patch.object(globalutils.requests, "post",
                          side_effect=failures) as post:
            with self.assertRaisesRegex(RuntimeError, "after two rounds"):
                globalutils.simbad_coords("target", 60000)
        urls = [call.args[0] for call in post.call_args_list]
        self.assertEqual(len(urls), 4)
        self.assertEqual(len(set(urls[:2])), 2)
        self.assertEqual(urls[:2], urls[2:])

    def test_second_round_can_succeed(self):
        response = Mock(text="ra,dec,pmra,pmdec,sp_type\n")
        response.raise_for_status.return_value = None
        with patch.object(globalutils.requests, "post",
                          side_effect=[requests.exceptions.Timeout("offline")] * 2
                          + [response]) as post:
            self.assertEqual(globalutils.simbad_coords("target", 60000),
                             (0, 0, 0, False))
        self.assertEqual(post.call_count, 3)

    def test_successful_coordinates_are_preserved(self):
        response = Mock(text="ra,dec,pmra,pmdec,sp_type\n180,-0.5,0,0,G2\n")
        response.raise_for_status.return_value = None
        with patch.object(globalutils.requests, "post", return_value=response) as post:
            spectral_type, ra, dec, known = globalutils.simbad_coords("target", 60000)
        self.assertEqual((spectral_type, ra, dec, known), ("G2", 180., -0.5, True))
        self.assertEqual(post.call_count, 1)
        self.assertIn("/sim-tap/sync", post.call_args.args[0])
        self.assertIn("ident.id = 'target'", post.call_args.kwargs["data"]["query"])

    def test_proper_motion_and_missing_fields(self):
        response = Mock(text="ra,dec,pmra,pmdec,sp_type\n180,60,3600,,\n")
        with patch.object(globalutils.requests, "post", return_value=response):
            spectral_type, ra, dec, known = globalutils.simbad_coords("target", 51544.5 + 365.25)
        self.assertEqual((spectral_type, known), ("~", True))
        self.assertAlmostEqual(ra, 180.002, places=7)
        self.assertAlmostEqual(dec, 60., places=7)

    def test_alias_and_quoted_identifier(self):
        response = Mock(text="ra,dec,pmra,pmdec,sp_type\n")
        with patch.object(globalutils.requests, "post", return_value=response) as post:
            globalutils.simbad_coords("AlphaCent", 51544.5)
            self.assertIn("ident.id = 'alpha cent'", post.call_args.kwargs["data"]["query"])
            globalutils.simbad_coords("O'Brien", 51544.5)
            self.assertIn("ident.id = 'O''Brien'", post.call_args.kwargs["data"]["query"])

    def test_missing_coordinates_and_invalid_response(self):
        response = Mock(text="ra,dec,pmra,pmdec,sp_type\n,10,0,0,G2\n")
        with patch.object(globalutils.requests, "post", return_value=response):
            self.assertEqual(globalutils.simbad_coords("target", 60000), (0, 0, 0, False))
            response.text = "unexpected server response"
            with self.assertRaisesRegex(ValueError, "Invalid SIMBAD TAP response"):
                globalutils.simbad_coords("target", 60000)


class BachesCoordinateFallbackTests(unittest.TestCase):
    def test_missing_coordinates_produces_topocentric_spectrum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "proc").mkdir()
            pipeline = bachesAIpipe.BachesPipeline(bachesAIpipe.PipelineConfig(root, root))
            pipeline.master_bias = np.zeros((4, 8))
            pipeline.profile = np.ones((8, 4))
            pipeline.ntotal = 1
            pipeline.order_mapping = [(0, 50)]
            pipeline.reference_solution = {
                "wavelength_order0": 50, "wavelength_order_span": 1, "p1": [1],
            }
            pipeline.reference_pixel = 5000
            pipeline.thar_times = np.array([60000.0])
            pipeline.thars = ["arc.fits"]
            pipeline.wav_solutions = {"arc.fits": {
                "All_Pixel_Centers": np.arange(8), "All_Wavelengths": np.arange(8),
                "All_Orders": np.full(8, 50), "All_Intensities": np.ones(8),
                "thar_order": np.ones(8),
            }}
            pipeline.flat_normalized = np.ones((1, 3, 8))
            source = root / "target.fits"
            hdu = fits.PrimaryHDU(np.ones((4, 8)))
            hdu.header["DATE-OBS"] = "2024-02-09T18:28:46"
            hdu.header["EXPTIME"] = 60.0
            hdu.writeto(source)
            fits.PrimaryHDU(np.zeros((4, 8))).writeto(root / "MasterBias.fits")
            fits.PrimaryHDU(np.zeros((8, 4))).writeto(root / "BKG_target.fits")
            for name in ("target.spec.simple.fits.S", "target.spec.fits.S"):
                fits.PrimaryHDU(np.ones((1, 3, 8))).writeto(root / name)
            fits.PrimaryHDU(np.ones((1, 8))).writeto(root / "target.spec.bac.fits.S")

            with patch.object(bachesAIutils, "mjd_fromheader", return_value=(60000., 0)), \
                 patch.object(globalutils, "simbad_coords", side_effect=RuntimeError("offline")), \
                 patch.object(globalutils, "getcoords", return_value=(0., 0.)), \
                 patch.object(pipeline, "_set_observer") as observer, \
                 patch.object(pipeline, "_moon_velocity") as moon, \
                 patch.object(pipeline, "_analyze_star") as analyze, \
                 patch.object(pipeline, "_measure_arc_drift", return_value=(0., 1.)), \
                 patch.object(globalutils, "Calculate_chebs", return_value=None), \
                 patch.object(globalutils, "Joint_Polynomial_Cheby",
                              return_value=50 * (5000. + np.arange(8))), \
                 patch.object(globalutils, "get_cont_single", return_value=[1.]):
                pipeline._reduce_one_science(str(source), "target", {})
                one_d_path = root / "proc" / "target_1d.fits"
                self.assertTrue(one_d_path.is_file())
                one_d_path.unlink()
                pipeline.config = replace(pipeline.config, just_extract=True)
                pipeline._reduce_one_science(str(source), "target", {})
            observer.assert_not_called()
            moon.assert_not_called()
            analyze.assert_not_called()
            with fits.open(root / "proc" / "target.sp.fits") as product:
                np.testing.assert_allclose(product[0].data[0, 0],
                                           globalutils.ToVacuum(5000. + np.arange(8)))
                header = product[0].header
                self.assertEqual(header["HIERARCH WAVE FRAME"], "TOPOCENTRIC")
                self.assertEqual(header["HIERARCH BARYCENTRIC CORRECTION (KM/S)"], -999)
                self.assertEqual(header["HIERARCH MBJD"], -999)
                self.assertEqual(header["HIERARCH AIRMASS"], -999)
                expected_flux = product[0].data[5, 0]
                expected_error = 1 / np.sqrt(product[0].data[6, 0])
            with fits.open(root / "proc" / "target_1d.fits") as product:
                self.assertEqual(product[0].header["HIERARCH WAVE FRAME"], "TOPOCENTRIC")
                self.assertEqual(product[1].name, "SPECTRUM_1D")
                np.testing.assert_allclose(product[1].data["WAVELENGTH"],
                                           globalutils.ToVacuum(5000. + np.arange(8)))
                np.testing.assert_allclose(product[1].data["FLUX"], expected_flux)
                np.testing.assert_allclose(product[1].data["ERROR"], expected_error)

            pipeline.config = replace(pipeline.config, just_extract=True)
            with patch.object(bachesAIutils, "mjd_fromheader", return_value=(60000., 0)), \
                 patch.object(globalutils, "simbad_coords", return_value=(0, 0, 0, False)), \
                 patch.object(globalutils, "getcoords", return_value=(12., 0.)), \
                 patch.object(bachesAIutils, "get_airmass",
                              return_value=1.2 * u.dimensionless_unscaled), \
                 patch.object(pipeline, "_set_observer") as observer, \
                 patch.object(pipeline, "_moon_velocity",
                              return_value={"moon_velocity": 0.}) as moon, \
                 patch.object(bachesAIpipe.jplephem, "doppler_fraction",
                              return_value={"frac": [0.001]}), \
                 patch.object(bachesAIpipe.jplephem, "pulse_delay",
                              return_value={"delay": [0.]}), \
                 patch.object(pipeline, "_measure_arc_drift", return_value=(0., 1.)), \
                 patch.object(globalutils, "Calculate_chebs", return_value=None), \
                 patch.object(globalutils, "Joint_Polynomial_Cheby",
                              return_value=50 * (5000. + np.arange(8))), \
                 patch.object(globalutils, "get_cont_single", return_value=[1.]):
                pipeline._reduce_one_science(str(source), "target", {})
            observer.assert_called_once()
            moon.assert_called_once()
            with fits.open(root / "proc" / "target.sp.fits") as product:
                np.testing.assert_allclose(product[0].data[0, 0],
                                           globalutils.ToVacuum(1.001 * (5000. + np.arange(8))))
                header = product[0].header
                self.assertEqual(header["HIERARCH WAVE FRAME"], "BARYCENTRIC")
                self.assertEqual(header["HIERARCH RA"], -999)
                self.assertEqual(header["HIERARCH RA BARY"], 12)
                self.assertEqual(header["HIERARCH DEC BARY"], 0)
                self.assertAlmostEqual(header["HIERARCH BARYCENTRIC CORRECTION (KM/S)"],
                                       0.001 * bachesAIpipe.C_KMS)

    def test_topocentric_1d_merges_orders_and_filters_invalid_inverse_variance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = np.zeros((11, 2, 3))
            spec[0] = [[5003, 5004, 5005], [5000, 5001, 5002]]
            spec[5] = [[1.1, 1.2, 1.3], [0.8, 0.9, 1.0]]
            spec[6] = [[4, 0, 4], [9, 9, 9]]
            header = fits.Header({"HIERARCH WAVE FRAME": "TOPOCENTRIC"})
            path = root / "target_1d.fits"
            write_topocentric_1d(spec, header, path)
            with fits.open(path) as product:
                np.testing.assert_array_equal(product[1].data["WAVELENGTH"],
                                              [5000, 5001, 5002, 5003, 5005])
                np.testing.assert_allclose(product[1].data["FLUX"],
                                           [0.8, 0.9, 1.0, 1.1, 1.3])
                np.testing.assert_allclose(product[1].data["ERROR"],
                                           [1 / 3, 1 / 3, 1 / 3, 0.5, 0.5])
                self.assertEqual(product[1].columns["WAVELENGTH"].unit, "Angstrom")


if __name__ == "__main__":
    unittest.main()
