import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy import units as u
from astropy.io import fits

from ceres3.instruments import whaposAIpipe, whaposAIutils
from ceres3.utils import globalutils


class WhaposCoordinateFallbackTests(unittest.TestCase):
    def test_science_reduction_with_and_without_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "proc").mkdir()
            pipeline = whaposAIpipe.WhaposPipeline(whaposAIpipe.PipelineConfig(root, root))
            pipeline.master_bias = np.zeros((4, 8))
            pipeline.profile = np.ones((8, 4))
            pipeline.ntotal = 1
            pipeline.order_mapping = [(0, 70)]
            pipeline.reference_solution = {
                "wavelength_order0": 70, "wavelength_order_span": 1, "p1": [1],
            }
            pipeline.reference_pixel = 5000
            pipeline.thar_times = np.array([60000.0])
            pipeline.thars = ["arc.fits"]
            pipeline.wav_solutions = {"arc.fits": {
                "All_Pixel_Centers": np.arange(8), "All_Wavelengths": np.arange(8),
                "All_Orders": np.full(8, 70), "All_Intensities": np.ones(8),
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

            with patch.object(whaposAIutils, "mjd_fromheader", return_value=(60000., 0)), \
                 patch.object(globalutils, "simbad_coords",
                              side_effect=[RuntimeError("offline"), (0, 0, 0, False)]), \
                 patch.object(globalutils, "getcoords", return_value=(0., 0.)), \
                 patch.object(pipeline, "_set_observer") as observer, \
                 patch.object(pipeline, "_moon_velocity") as moon, \
                 patch.object(pipeline, "_analyze_star") as analyze, \
                 patch.object(globalutils, "Global_Wav_Solution_vel_shift",
                              return_value=(0., 0, 0, 0, 0, 1., np.ones(8))), \
                 patch.object(globalutils, "Calculate_chebs", return_value=None), \
                 patch.object(globalutils, "Joint_Polynomial_Cheby",
                              return_value=70 * (5000. + np.arange(8))), \
                 patch.object(globalutils, "get_cont_single", return_value=[1.]):
                for just_extract in (False, True):
                    pipeline.config = replace(pipeline.config, just_extract=just_extract)
                    one_d = root / "proc" / "target_1d.fits"
                    if one_d.exists():
                        one_d.unlink()
                    pipeline._reduce_one_science(str(source), "target", {})
                    with fits.open(one_d) as product:
                        self.assertEqual(product[0].header["HIERARCH WAVE FRAME"], "TOPOCENTRIC")
                        self.assertEqual(product[0].header["HIERARCH MBJD"], -999)
                        self.assertEqual(product[1].name, "SPECTRUM_1D")
                        np.testing.assert_allclose(product[1].data["WAVELENGTH"],
                                                   globalutils.ToVacuum(5000. + np.arange(8)))
                        np.testing.assert_allclose(product[1].data["FLUX"], 1.)
                        np.testing.assert_allclose(product[1].data["ERROR"], 1.)
            observer.assert_not_called()
            moon.assert_not_called()
            analyze.assert_not_called()
            with fits.open(root / "proc" / "target.sp.fits") as product:
                self.assertEqual(product[0].header["HIERARCH WAVE FRAME"], "TOPOCENTRIC")
                self.assertEqual(product[0].header["HIERARCH BARYCENTRIC CORRECTION (KM/S)"], -999)
                self.assertEqual(product[0].header["HIERARCH AIRMASS"], -999)

            with patch.object(whaposAIutils, "mjd_fromheader", return_value=(60000., 0)), \
                 patch.object(globalutils, "simbad_coords", return_value=(0, 0, 0, False)), \
                 patch.object(globalutils, "getcoords", return_value=(12., 0.)), \
                 patch.object(whaposAIutils, "get_airmass",
                              return_value=1.2 * u.dimensionless_unscaled), \
                 patch.object(pipeline, "_set_observer") as observer, \
                 patch.object(pipeline, "_moon_velocity",
                              return_value={"moon_velocity": 0.}) as moon, \
                 patch.object(whaposAIpipe.jplephem, "doppler_fraction",
                              return_value={"frac": [0.001]}), \
                 patch.object(whaposAIpipe.jplephem, "pulse_delay",
                              return_value={"delay": [0.]}), \
                 patch.object(globalutils, "Global_Wav_Solution_vel_shift",
                              return_value=(0., 0, 0, 0, 0, 1., np.ones(8))), \
                 patch.object(globalutils, "Calculate_chebs", return_value=None), \
                 patch.object(globalutils, "Joint_Polynomial_Cheby",
                              return_value=70 * (5000. + np.arange(8))), \
                 patch.object(globalutils, "get_cont_single", return_value=[1.]):
                pipeline._reduce_one_science(str(source), "target", {})
            observer.assert_called_once()
            moon.assert_called_once()
            with fits.open(root / "proc" / "target.sp.fits") as product:
                np.testing.assert_allclose(product[0].data[0, 0],
                                           globalutils.ToVacuum(1.001 * (5000. + np.arange(8))))
                self.assertEqual(product[0].header["HIERARCH WAVE FRAME"], "BARYCENTRIC")
                self.assertEqual(product[0].header["HIERARCH RA BARY"], 12)
                self.assertEqual(product[0].header["HIERARCH DEC BARY"], 0)


if __name__ == "__main__":
    unittest.main()
