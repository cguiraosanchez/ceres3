"""Structured Baches CCD reduction and radial-velocity pipeline.

This entrypoint preserves the products and numerical routines used by
``bachespipe.py`` while separating argument parsing, calibration, wavelength
solution, and per-science-frame work. Importing the module has no side effects;
run it with ``python -m ceres3.instruments.bachesAIpipe``.

The extraction, wavelength-fitting, barycentric, lunar, and CCF algorithms are
kept in CERES' established utility modules. This driver owns orchestration,
validation, caching, output paths, and recovery from individual bad frames.
Wide orders use quadratic traces to follow their curvature across the detector.
Their extracted spectra retain detector dispersion direction to match the
BACHES wavelength-reference tables.
The instrumental resolving power is R=10,000.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import os
import pickle
import sys
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")

import ephem
import numpy as np
import scipy
import scipy.interpolate
import scipy.signal
from statsmodels.nonparametric.smoothers_lowess import lowess as LOWESS
from astropy import units as u
from astropy.io import fits
from math import radians

from ceres3.ext import Marsh
from ceres3.instruments import bachesAIutils
from ceres3.utils import correlation, globalutils as GLOBALutils, jplephem

C_KMS = 299792.458
C_MS = 299792458.0
WIDE_TRACE_METHOD = "wide_edges_v1"
WIDE_EXTRACTION_VERSION = "native_dispersion_v1"
WIDE_IDENTIFICATION_METHOD = "multi_order_v1"
STANDARD_IDENTIFICATION_METHOD = "single_order_v1"
WAVELENGTH_FIT_VERSION = "quality_filtered_v3"


def _minimum_global_fit_lines(line_count: int, coefficient_count: int,
                              configured_minimum: int) -> int:
    """Keep enough lines to constrain the surface and limit rejection."""
    return min(line_count, configured_minimum,
               max(3 * coefficient_count, (3 * line_count + 3) // 4))


def _available_order_files(order_dir: Path) -> dict[int, Path]:
    """Find calibration tables keyed by their physical order numbers."""
    available = {}
    for path in order_dir.glob("baches_*.iwdat"):
        suffix = path.stem.removeprefix("baches_")
        if suffix.isascii() and suffix.isdigit():
            physical_order = int(suffix)
            if physical_order in available:
                raise ValueError(f"Duplicate calibration files for order {physical_order}")
            available[physical_order] = path
    return available


def _available_order_mapping(order_files: dict[int, Path], order_at_39: int,
                             order_count: int, *,
                             allow_missing_anchor: bool = False) -> list[tuple[int, int]]:
    """Map available physical order numbers to extracted spectrum rows."""
    if not allow_missing_anchor and not 0 <= order_at_39 < order_count:
        raise ValueError("The identified order 39 is outside the extracted spectrum")
    mapping = [(order_at_39 + physical_order - 39, physical_order)
               for physical_order in sorted(order_files)
               if 0 <= order_at_39 + physical_order - 39 < order_count]
    if not mapping:
        raise ValueError("No calibration orders overlap the extracted spectrum")
    return mapping


@dataclass(frozen=True)
class PipelineConfig:
    """User-selected paths and modes, independent of pipeline state."""

    input_dir: Path
    output_dir: Path
    avoid_plot: bool = False
    do_class: bool = False
    just_extract: bool = False
    npools: int = 1
    object_to_do: str = "all"
    reference_file: Path | None = None
    absolute_reference: Path | None = None
    just_bias: bool = False
    just_flats: bool = False
    just_thar: bool = False


@dataclass(frozen=True)
class InstrumentConfig:
    """Baches detector and fit parameters; aperture is resolved from the flat."""

    gain: float = 1.0
    read_noise: float = 1.5
    resolving_power: float = 10000.0
    aperture: int = 3
    trace_degree: int = 1
    wide_trace_degree: int = 2
    marsh_algorithm: int = 0
    marsh_spacing: float = 0.4
    marsh_degree: int = 3
    marsh_sigma: float = 10.0
    cosmic_sigma: float = 10.0
    min_column: int = 0
    max_column: int | None = None
    order_zero: int = 0
    wavelength_degree_x: int = 4
    wavelength_degree_order: int = 8
    min_global_lines: int = 500
    max_wavelength_rms: float = 120.0
    per_order_rmsmax: float = 400.0
    min_per_order_lines: int = 7
    per_order_line_width: float = 6.0
    flat_normalization_filter: int = 31
    arc_background_filter: int = 101
    inverse_order: bool = True
    aperture_profile_columns: int = 64
    aperture_min_profiles: int = 10
    aperture_radius_min: int = 4
    aperture_radius_max: int = 12
    drift_error_limit_ms: float = 6.0
    observatory_altitude: float = 2896.0
    observatory_latitude: float = 37.0642
    observatory_longitude: float = 3.3847
    ccf_rough_width: float = 200.0
    ccf_rough_step: float = 3.0
    ccf_fine_width_min: float = 20.0
    ccf_fine_width_multiplier: float = 6.0
    ccf_fine_width_max: float | None = None
    ccf_fine_step: float = 0.1
    ccf_continuum_fraction: float = 0.4
    ccf_continuum_iterations: int = 10
    ccf_median_filter: int = 11
    ccf_sigma_resolution: float = 4.0
    ccf_gaussian_horder: int = 8
    ccf_snr_physical_order: int = 81
    continuum_ll: float = 1.5
    continuum_lu: float = 5.0
    continuum_order: int = 3
    #bad_flux_sigma: float = 8.0
    bad_flux_sigma: float = 16.0
    bad_flux_max: float = 10.0
    bad_flux_min: float = -10.0
    moon_sigma_by_type: dict[str, float] = field(
        default_factory=lambda: {"M5": 2.5, "K5": 3.3}
    )
    moon_default_sigma: float = 4.5
    rv_error_coefficients: dict[str, tuple[float, float, float, float]] = field(
        default_factory=lambda: {
            "G2": (0.06544, 0.00146, 0.24416, 0.00181),
            "G2_hot": (0.09821, 0.00014, 0.33491, 0.00113),
            "default": (0.05348, 0.00147, 0.20695, 0.00321),
        }
    )
    telluric_mask_ranges: tuple[tuple[int, int], ...] = (
        (7030, 7050),
        (6920, 6940),
        (4300, 4340),
    )
    force_preprocess: bool = False
    force_flat_extract: bool = False
    force_thar_extract: bool = False
    force_science_extract: bool = False
    force_wavelength_fit: bool = False
    force_stellar_parameters: bool = False

    def __post_init__(self) -> None:
        if not np.isfinite(self.resolving_power) or self.resolving_power <= 0:
            raise ValueError("resolving_power must be finite and positive")
        if self.aperture_profile_columns < 1:
            raise ValueError("aperture_profile_columns must be at least 1")
        if self.aperture_min_profiles < 1:
            raise ValueError("aperture_min_profiles must be at least 1")
        if self.aperture_radius_min < 1:
            raise ValueError("aperture_radius_min must be at least 1")
        if self.aperture_radius_max < self.aperture_radius_min:
            raise ValueError("aperture_radius_max must be at least aperture_radius_min")
        if self.drift_error_limit_ms < 0:
            raise ValueError("drift_error_limit_ms must be non-negative")
        if self.ccf_fine_width_min < 0:
            raise ValueError("ccf_fine_width_min must be non-negative")
        if self.ccf_fine_width_multiplier < 0:
            raise ValueError("ccf_fine_width_multiplier must be non-negative")
        if self.ccf_fine_width_max is not None and self.ccf_fine_width_max < 0:
            raise ValueError("ccf_fine_width_max must be non-negative")


class BachesPipeline:
    """Coordinate one night's calibration and science reduction."""

    def __init__(self, config: PipelineConfig):
        if config.npools < 1:
            raise ValueError("npools must be at least 1")
        if not config.input_dir.is_dir():
            raise NotADirectoryError(f"Input directory does not exist: {config.input_dir}")

        self.config = config
        self.instrument = InstrumentConfig(
            force_preprocess=config.just_bias or config.just_flats
        )
        self.gain = self.instrument.gain
        self.read_noise = self.instrument.read_noise
        self.package_root = Path(__file__).resolve().parents[1]
        self.order_dir = self.package_root / "instruments" / "data" / "baches_wavcals"
        self.model_path = self.package_root / "data" / "COELHO_MODELS" / "R_40000b"
        self.mask_dir = self.package_root / "utils" / "data" / "xc_masks"
        self.reffile = config.reference_file or config.input_dir / "reffile.txt"
        self.log_path = config.output_dir / "night.log"
        self.results_path = config.output_dir / "proc" / "results.txt"
        self.drift_path = config.output_dir / "drifts.txt"
        self.barycenter_dir = ""
        self.ephemeris = "DEc403"
        self.drift_rows: list[np.ndarray] = []
        self.trace_signature: str | None = None

    def _cache_matches_trace(self, path: Path) -> bool:
        if not path.exists():
            return False
        return fits.getheader(path).get("TRCSIG") == self.trace_signature

    def _write_trace_product(self, path: Path, data: np.ndarray,
                             header: fits.Header | None = None) -> None:
        hdu = fits.PrimaryHDU(np.asarray(data, dtype=np.float32), header=header)
        if self.trace_signature is not None:
            hdu.header["TRCSIG"] = self.trace_signature
        hdu.writeto(path, overwrite=True)

    def _orient_extracted_spectrum(self, spectrum: np.ndarray) -> np.ndarray:
        """Match extracted dispersion direction to the applicable line lists."""
        return spectrum if self.wide_orders else GLOBALutils.invert(spectrum)

    def run(self) -> None:
        """Run calibration stages, then reduce each selected science frame."""
        if self.config.do_class and not (
            self.config.just_bias or self.config.just_flats
            or self.config.just_thar or self.config.just_extract
        ):
            raise RuntimeError(
                f"Stellar classification is not supported at R={self.instrument.resolving_power:g}: "
                "the available classifier uses higher-resolution model and width calibrations"
            )
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        (self.config.output_dir / "proc").mkdir(parents=True, exist_ok=True)
        print("\n\tBACHES Baader-Planetarium PIPELINE\n")
        print(f"\tRAW data is in {self.config.input_dir}")
        print(f"\tProducts of reduction will be in {self.config.output_dir}\n")

        with self.results_path.open("w", encoding="utf-8") as results:
            self.results = results
            self._classify_frames()
            self._prepare_calibrations()
            if self.config.just_bias:
                return
            self._extract_flat()
            if self.config.just_flats:
                return
            self._calibrate_thars()
            self._estimate_absolute_reference()
            if self.config.just_thar:
                return
            self._reduce_science_frames()

    def _classify_frames(self) -> None:
        """Classify FITS files once and reject incomplete observing nights."""
        (self.biases, self.darks, self.flats, self.flats_old,
         self.thars, self.thars_old, self.science, self.dark_science) = \
            bachesAIutils.FileClassify(str(self.config.input_dir) + os.sep, str(self.log_path))
        for label, files in (("biases", self.biases), ("darks", self.darks),
                             ("flats", self.flats), ("ThAr", self.thars),
                             ("science", self.science)):
            print(f"\tfound {label}:\t{len(files)}")
        if len(self.flats) == 0 or len(self.thars) == 0:
            raise RuntimeError("No flats or ThAr files found to work with")

    def _prepare_calibrations(self) -> None:
        """Create missing master frames and trace, or load cached products."""
        out = self.config.output_dir
        bias_path = out / "MasterBias.fits"
        flat_path = out / "MasterFlat.fits"
        trace_path = out / "trace.pkl"
        flat_rebuilt = False
        preprocess = (self.instrument.force_preprocess or not bias_path.exists()
                      or not flat_path.exists() or not trace_path.exists())

        if preprocess:
            self._make_master_bias(bias_path)
            if not self.config.just_bias:
                self._make_master_flat(flat_path, trace_path)
                flat_rebuilt = True
        elif self.config.just_flats:
            self._make_master_flat(flat_path, trace_path)
            flat_rebuilt = True

        if not bias_path.exists():
            raise FileNotFoundError(f"Master bias is missing: {bias_path}")
        with fits.open(bias_path, memmap=False) as hdul:
            self.master_bias = np.asarray(hdul[0].data, dtype=np.float32)
            self.bias_header = hdul[0].header.copy()
            self.read_noise = float(hdul[0].header.get("RON", self.instrument.read_noise))
            self.gain = float(hdul[0].header.get("EGAIN", self.instrument.gain))

        if not self.config.just_bias:
            if not flat_path.exists() or not trace_path.exists():
                raise FileNotFoundError("Master flat or order trace was not created")
            with fits.open(flat_path, memmap=False) as hdul:
                self.master_flat = np.asarray(hdul[0].data, dtype=np.float32)
                self.flat_header = hdul[0].header.copy()
            self._configure_detector_geometry()
            with trace_path.open("rb") as stream:
                trace = pickle.load(stream, encoding="latin1")
            wide_orders = bachesAIutils.order_profile_width(self.master_flat) > 6
            trace_degree = (self.instrument.wide_trace_degree if wide_orders
                            else self.instrument.trace_degree)
            rebuild_trace = (
                not flat_rebuilt
                and (
                    trace.get("trace_degree") != trace_degree
                    or (trace.get("trace_method") == WIDE_TRACE_METHOD) != wide_orders
                )
            )
            if rebuild_trace:
                print("\tRebuilding order trace for the configured trace degree")
                self._make_master_flat(flat_path, trace_path)
                flat_rebuilt = True
                with fits.open(flat_path, memmap=False) as hdul:
                    self.master_flat = np.asarray(hdul[0].data, dtype=np.float32)
                    self.flat_header = hdul[0].header.copy()
                with trace_path.open("rb") as stream:
                    trace = pickle.load(stream, encoding="latin1")
            self.trace_coefficients = np.asarray(trace["c"])
            if not flat_rebuilt:
                aperture = self._set_aperture_from_flat(
                    self.master_flat, self.trace_coefficients
                )
                self.trace_coefficients, count = bachesAIutils.good_orders(
                    self.trace_coefficients, len(self.trace_coefficients),
                    self.master_flat.shape[1], self.master_flat.shape[0], aperture,
                )
                if count == 0:
                    raise RuntimeError("No usable echelle orders found in the master flat")
            self.order_count = len(self.trace_coefficients)
            self.wide_orders = trace.get("trace_method") == WIDE_TRACE_METHOD
            digest = hashlib.sha256()
            trace_method = WIDE_TRACE_METHOD if self.wide_orders else "standard_peaks_v1"
            digest.update(trace_method.encode())
            if self.wide_orders:
                digest.update(WIDE_EXTRACTION_VERSION.encode())
            digest.update(str(trace["trace_degree"]).encode())
            digest.update(np.asarray(self.trace_coefficients, dtype="<f8").tobytes())
            digest.update(str(self.instrument.aperture).encode())
            digest.update(str(self.flat_header.get("DATE", "")).encode())
            self.trace_signature = digest.hexdigest()[:32]

        self._make_master_darks()

    def _make_master_bias(self, destination: Path) -> None:
        """Combine bias frames, handling single-frame and no-bias nights."""
        if len(self.biases):
            with fits.open(self.biases[0], memmap=False) as hdul:
                self.gain = float(hdul[0].header.get("EGAIN", self.gain))
            master = GLOBALutils.MedianCombine_simple(self.biases, ZF=0.0)
            if len(self.biases) > 1:
                self.read_noise = float(np.around(
                    bachesAIutils.compute_RON(master, self.biases, gain=self.gain), 1
                ))
            else:
                self.read_noise = self.instrument.read_noise
        else:
            with fits.open(self.flats[0], memmap=False) as hdul:
                master = np.zeros_like(hdul[0].data, dtype=np.float32)
                self.gain = float(hdul[0].header.get("EGAIN", self.gain))
            self.read_noise = self.instrument.read_noise

        hdu = fits.PrimaryHDU(np.asarray(master, dtype=np.float32))
        hdu.header["RON"] = self.read_noise
        hdu.header["EGAIN"] = self.gain
        hdu.header["DATE"] = self._now()
        hdu.writeto(destination, overwrite=True)
        print(f"\tMaster bias written: {destination}")

    def _make_master_flat(self, destination: Path, trace_path: Path) -> None:
        """Build the master flat, copy detector metadata, and trace orders."""
        with fits.open(self.config.output_dir / "MasterBias.fits", memmap=False) as hdul:
            bias_data = np.asarray(hdul[0].data)
            bias_header = hdul[0].header.copy()
        master = GLOBALutils.MedianCombine_simple(self.flats, ZF=bias_data)
        master = np.ascontiguousarray(np.fliplr(master.T), dtype=np.float32)
        self._configure_detector_geometry(master)
        hdu = fits.PrimaryHDU(master)
        hdu.header["BDATE"] = bias_header["DATE"]
        hdu.header["DATE"] = self._now()
        hdu = bachesAIutils.fill_list_header(hdu, self.flats)
        hdu.writeto(destination, overwrite=True)
        self._print_detector_metadata(self.flats[0])

        wide_orders = bachesAIutils.order_profile_width(master) > 6
        trace_degree = (self.instrument.wide_trace_degree if wide_orders
                        else self.instrument.trace_degree)
        if wide_orders:
            coefficients = bachesAIutils.trace_wide_orders(master, trace_degree)
        else:
            coefficients, _ = GLOBALutils.get_them(
                master.T, 4.0, trace_degree,
                maxords=-1, nsigmas=5, mode=1,
            )
        aperture = self._set_aperture_from_flat(master, coefficients)
        if wide_orders:
            x = np.arange(master.shape[0])
            centers = np.asarray([np.polyval(row, x) for row in coefficients])
            valid = np.all((centers - aperture >= 0)
                           & (centers + aperture < master.shape[1]), axis=1)
            edges = np.diff(np.r_[False, valid, False].astype(int))
            starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            if len(starts):
                longest = int(np.argmax(ends - starts))
                coefficients = coefficients[starts[longest]:ends[longest]]
            else:
                coefficients = coefficients[:0]
            count = len(coefficients)
        else:
            coefficients, count = bachesAIutils.good_orders(
                coefficients, len(coefficients), master.shape[1], master.shape[0],
                aperture,
            )
        if count == 0:
            raise RuntimeError("No usable echelle orders found in the master flat")
        trace = {"c": coefficients, "nord": count,
                 "trace_degree": trace_degree,
                 "bdate": hdu.header["BDATE"], "fdate": hdu.header["DATE"]}
        if wide_orders:
            trace["trace_method"] = WIDE_TRACE_METHOD
            print(f"\tTraced {count} wide orders from profile edges")
        with trace_path.open("wb") as stream:
            pickle.dump(trace, stream, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"\tMaster flat and trace written: {destination}")

    def _configure_detector_geometry(self, master_flat: np.ndarray | None = None) -> None:
        """Derive the extraction extent from the transformed master flat."""
        flat = self.master_flat if master_flat is None else master_flat
        if flat.ndim != 2:
            raise ValueError("master flat must be a non-empty 2-D array")
        max_column = max(0, int(flat.shape[0]) - 1)
        self.instrument = replace(self.instrument, max_column=max_column)
        print(f"\tConfigured extraction columns: {self.instrument.min_column} to {max_column}")

    def _ccf_fine_width(self, dispersion: float) -> float:
        """Compute a dispersion-scaled CCF fitting window without clipping broad stars."""
        width = max(
            self.instrument.ccf_fine_width_min,
            self.instrument.ccf_fine_width_multiplier
            * max(dispersion, self._instrument_velocity_sigma()),
        )
        if self.instrument.ccf_fine_width_max is not None:
            width = min(width, self.instrument.ccf_fine_width_max)
        return float(width)

    def _instrument_velocity_sigma(self) -> float:
        """Return the Gaussian instrumental width in km/s."""
        return C_KMS / (self.instrument.resolving_power * 2 * np.sqrt(2 * np.log(2)))

    def _drift_quality(self, error: float) -> float:
        """Mark drift measurements against a configurable uncertainty limit."""
        return 1.0 if error < self.instrument.drift_error_limit_ms else 0.0

    def _set_aperture_from_flat(
        self, master_flat: np.ndarray, trace_coefficients: np.ndarray
    ) -> int:
        """Set aperture to half the median spatial FWHM measured on the flat."""
        flat = np.asarray(master_flat, dtype=float)
        coefficients = np.asarray(trace_coefficients, dtype=float)
        if flat.ndim != 2 or coefficients.ndim != 2 or len(coefficients) == 0:
            raise ValueError("master flat and order traces must be non-empty 2-D arrays")

        ncolumns, nrows = flat.shape
        columns = np.unique(np.linspace(
            0, ncolumns - 1,
            min(ncolumns, self.instrument.aperture_profile_columns),
            dtype=int,
        ))
        centers = np.asarray([
            np.polyval(coefficient, columns) for coefficient in coefficients
        ])
        widths: list[float] = []
        for column_index, column in enumerate(columns):
            column_centers = centers[:, column_index]
            for order_index, center in enumerate(column_centers):
                other_centers = np.delete(column_centers, order_index)
                if not other_centers.size or not np.isfinite(center):
                    continue
                spacing = float(np.min(np.abs(other_centers - center)))
                radius = min(
                    self.instrument.aperture_radius_max,
                    max(self.instrument.aperture_radius_min, int(spacing // 3)),
                )
                pixel = int(np.rint(center))
                lo, hi = pixel - radius, pixel + radius
                if lo < 0 or hi >= nrows:
                    continue

                profile = flat[column, lo:hi + 1]
                if not np.all(np.isfinite(profile)):
                    continue
                baseline = 0.5 * (np.median(profile[:2]) + np.median(profile[-2:]))
                peak_index = int(np.argmax(profile))
                peak = profile[peak_index]
                if peak <= baseline:
                    continue
                half_max = baseline + 0.5 * (peak - baseline)

                left = peak_index
                while left > 0 and profile[left - 1] >= half_max:
                    left -= 1
                right = peak_index
                while right < len(profile) - 1 and profile[right + 1] >= half_max:
                    right += 1
                if left == 0 or right == len(profile) - 1:
                    continue

                left_denominator = profile[left] - profile[left - 1]
                right_denominator = profile[right] - profile[right + 1]
                if left_denominator <= 0 or right_denominator <= 0:
                    continue
                left_crossing = left - 1 + (half_max - profile[left - 1]) / left_denominator
                right_crossing = right + (profile[right] - half_max) / right_denominator
                width = float(right_crossing - left_crossing)
                if np.isfinite(width) and width > 0:
                    widths.append(width)

        if len(widths) < self.instrument.aperture_min_profiles:
            raise RuntimeError(
                "Could not measure enough order profiles to determine the aperture"
            )
        median_fwhm = float(np.median(widths))
        aperture = max(1, int(np.ceil(median_fwhm / 2.0))) + 1
        self.instrument = replace(self.instrument, aperture=aperture)
        print(
            f"\tEstimated extraction aperture: {aperture} px "
            f"(median order FWHM {median_fwhm:.1f} px from {len(widths)} profiles)"
        )
        return aperture

    @staticmethod
    def _print_detector_metadata(flat_path: str) -> None:
        """Print camera metadata when recorded in the source flat header."""
        header = fits.getheader(flat_path)
        size = header.get("CCD-SIZE", header.get("CCDSIZE"))
        if size is None:
            size = f"{header.get('NAXIS1', '?')} x {header.get('NAXIS2', '?')} pixels"
        pixel_size = header.get("PIXEL-SIZE", header.get("PIXSIZE"))
        if pixel_size is None:
            xpix = header.get("XPIXSZ", header.get("XPIXELSZ"))
            ypix = header.get("YPIXSZ", header.get("YPIXELSZ"))
            pixel_size = f"{xpix} x {ypix}" if xpix is not None and ypix is not None else "not recorded"
        binning = header.get("BINNING")
        if binning is None:
            xbin, ybin = header.get("XBINNING"), header.get("YBINNING")
            binning = f"{xbin} x {ybin}" if xbin is not None and ybin is not None else "not recorded"
        print(f"\tCCD size: {size}")
        print(f"\tPixel size: {pixel_size}")
        print(f"\tBinning: {binning}")
        print(f"\tCCD temperature: {header.get('CCD-TEMP', 'not recorded')}")

    def _make_master_darks(self) -> None:
        """Write dark masters grouped by exposure time for science subtraction."""
        if len(self.darks) == 0:
            return
        times = GLOBALutils.get_dark_times(self.darks, key="EXPTIME")
        for exposure in times:
            group = GLOBALutils.get_tdarks(self.darks, exposure, key="EXPTIME")
            dark = GLOBALutils.MedianCombine_simple(group, ZF=self.master_bias)
            fits.PrimaryHDU(np.asarray(dark, dtype=np.float32)).writeto(
                self.config.output_dir / f"Dark_{exposure}.fits", overwrite=True
            )

    def _extract_flat(self) -> None:
        """Create or load the flat extraction profile and normalized spectra."""
        out = self.config.output_dir
        profile_path = out / "P.fits"
        optimal_path = out / "S_flat.fits"
        simple_path = out / "S_flat_simple.fits"
        force = self.instrument.force_flat_extract or self.config.just_flats
        paths = (profile_path, optimal_path, simple_path, out / "BKG_flat.fits")
        if force or not all(self._cache_matches_trace(path) for path in paths):
            x = np.arange(self.master_flat.shape[0])
            centers = np.asarray([np.polyval(row, x) for row in self.trace_coefficients])
            if self.wide_orders:
                background = bachesAIutils.flat_background(
                    self.master_flat.T, centers, self.instrument.aperture
                )
            else:
                background = GLOBALutils.get_scat(self.master_flat.T, centers, span=8)
            self._write_trace_product(out / "BKG_flat.fits", background)
            flat = self.master_flat.T - background
            profile = GLOBALutils.obtain_P(
                flat, self.trace_coefficients, self.instrument.aperture,
                self.read_noise, self.gain, self.instrument.marsh_sigma,
                self.instrument.marsh_spacing, self.instrument.marsh_degree,
                self.instrument.marsh_algorithm, self.instrument.min_column,
                self.instrument.max_column, self.config.npools,
            )
            simple = GLOBALutils.simple_extraction(
                flat, self.trace_coefficients, self.instrument.aperture,
                self.instrument.min_column, self.instrument.max_column, self.config.npools,
            )
            optimal = GLOBALutils.optimal_extraction(
                flat, profile, self.trace_coefficients, self.instrument.aperture,
                self.read_noise, self.gain, self.instrument.marsh_spacing,
                self.instrument.cosmic_sigma, self.instrument.min_column,
                self.instrument.max_column, self.config.npools,
            )
            simple = self._orient_extracted_spectrum(simple)
            optimal = self._orient_extracted_spectrum(optimal)
            self._write_trace_product(profile_path, profile)
            self._write_trace_product(simple_path, simple)
            header = fits.Header()
            header["FDATE"] = self.flat_header.get("DATE", "")
            header["DATE"] = self._now()
            self._write_trace_product(optimal_path, optimal, header)

        self.profile = fits.getdata(profile_path)
        with fits.open(optimal_path, memmap=False) as hdul:
            self.flat_spectrum = np.asarray(hdul[0].data)
        self.flat_simple = fits.getdata(simple_path)
        self.flat_normalized, self.flat_simple_normalized = GLOBALutils.FlatNormalize(
            self.flat_spectrum, self.flat_simple
        )

    def _calibrate_thars(self) -> None:
        """Extract arc spectra and fit or reload each global wavelength solution."""
        mjds = []
        for path in self.thars:
            with fits.open(path, memmap=False) as hdul:
                mjd, _ = bachesAIutils.mjd_fromheader(hdul)
                raw = np.asarray(hdul[0].data, dtype=np.float32) - self.master_bias
            mjds.append(mjd)
            simple_path = self.config.output_dir / f"{Path(path).stem}.spec.simple.fits.S"
            optimal_path = self.config.output_dir / f"{Path(path).stem}.spec.fits.S"
            if (self.instrument.force_thar_extract or self.config.just_thar
                    or not self._cache_matches_trace(simple_path)
                    or not self._cache_matches_trace(optimal_path)):
                image = np.ascontiguousarray(np.fliplr(raw.T))
                background = bachesAIutils.get_scat(image.astype(np.float32), self.profile.astype(np.float32), 1)
                image -= background
                simple = GLOBALutils.simple_extraction(
                    image.T, self.trace_coefficients, self.instrument.aperture,
                    self.instrument.min_column, self.instrument.max_column, self.config.npools,
                )
                optimal = GLOBALutils.optimal_extraction(
                    image.T, self.profile, self.trace_coefficients, self.instrument.aperture,
                    self.read_noise, self.gain, self.instrument.marsh_spacing,
                    self.instrument.cosmic_sigma, self.instrument.min_column,
                    self.instrument.max_column, self.config.npools,
                )
                self._write_trace_product(simple_path, self._orient_extracted_spectrum(simple))
                header = fits.Header()
                header["BDATE"] = fits.getheader(self.config.output_dir / "MasterBias.fits").get("DATE", "")
                header["DATE"] = self._now()
                self._write_trace_product(
                    optimal_path, self._orient_extracted_spectrum(optimal), header
                )

        order_file = self.config.output_dir / "order_id.pkl"
        self.order_files = _available_order_files(self.order_dir)
        order_info = {}
        if order_file.exists():
            with order_file.open("rb") as stream:
                order_info = pickle.load(stream, encoding="latin1")
        identification_method = (
            WIDE_IDENTIFICATION_METHOD if self.wide_orders
            else STANDARD_IDENTIFICATION_METHOD
        )
        if (order_info and (
                order_info.get("trace_signature") != self.trace_signature
                or order_info.get("identification_method") != identification_method
        )):
            print("\tReidentifying orders for the updated trace")
            order_info = {}
        if order_info:
            self.offset = float(order_info["offset"])
            order_at_39 = int(order_info["start"]) + 39 - int(order_info["idorder0"])
            if ((not self.wide_orders and not 0 <= order_at_39 < self.order_count)
                    or not np.isfinite(self.offset)):
                raise ValueError(f"Invalid order 39 identification in {order_file}")
        else:
            first_arc = self.config.output_dir / f"{Path(self.thars[0]).stem}.spec.fits.S"
            spectrum = fits.getdata(first_arc)[:, 1, :]
            if len(spectrum) != self.order_count:
                raise ValueError("Extracted ThAr and traced-order counts differ")
            if self.wide_orders:
                first_order, self.offset = bachesAIutils.identify_wide_orders(
                    spectrum, self.order_files
                )
                order_at_39 = 39 - first_order
            else:
                order_at_39, self.offset = GLOBALutils.identify_order(
                    spectrum, str(self.order_dir / "baches_39.iwdat"), window=100, di=0.5
                )
        self.order_mapping = _available_order_mapping(
            self.order_files, order_at_39, self.order_count,
            allow_missing_anchor=self.wide_orders,
        )
        self.start, self.first_physical_order = self.order_mapping[0]
        self.end = self.order_mapping[-1][0]
        self.ntotal = len(self.order_mapping)
        order_info.update({"start": self.start, "end": self.end,
                           "offset": self.offset, "idorder0": self.first_physical_order,
                           "order_mapping": self.order_mapping})
        order_info["trace_signature"] = self.trace_signature
        order_info["identification_method"] = identification_method
        with order_file.open("wb") as stream:
            pickle.dump(order_info, stream, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"\tUsing {self.ntotal} calibrated orders: "
              f"{self.first_physical_order} to {self.order_mapping[-1][1]}")

        order = np.argsort(mjds)
        self.thar_times = np.asarray(mjds)[order]
        self.thars = np.asarray(self.thars)[order]
        self.wav_solutions = {}
        self.thar_products = {}
        for index, path in enumerate(self.thars):
            solution_path = self.config.output_dir / f"{Path(path).stem}.wavsolpars.pkl"
            calibrated_path = self.config.output_dir / f"{Path(path).stem}.sp.fits"
            solution = None
            if (not self.instrument.force_wavelength_fit and solution_path.exists()
                    and calibrated_path.exists()):
                with solution_path.open("rb") as stream:
                    cached_solution = pickle.load(stream, encoding="latin1")
                if (cached_solution.get("order_mapping") == self.order_mapping
                        and cached_solution.get("order_offset") == self.offset
                        and cached_solution.get("wavelength_fit_version") == WAVELENGTH_FIT_VERSION
                        and cached_solution.get("resolving_power") == self.instrument.resolving_power
                        and (self.trace_signature is None
                             or cached_solution.get("trace_signature") == self.trace_signature)):
                    solution = cached_solution
            if solution is None:
                solution, calibrated = self._fit_one_thar(path, index)
                fits.PrimaryHDU(np.asarray(calibrated, dtype=np.float32)).writeto(calibrated_path, overwrite=True)
                with solution_path.open("wb") as stream:
                    pickle.dump(solution, stream, protocol=pickle.HIGHEST_PROTOCOL)
            else:
                calibrated = fits.getdata(calibrated_path)
            self.wav_solutions[str(path)] = solution
            self.thar_products[str(path)] = calibrated
        self.reference_solution = self.wav_solutions[str(self.thars[0])]
        first_product = self.thar_products[str(self.thars[0])]
        reference_order = min(range(self.ntotal),
                              key=lambda index: abs(self.order_mapping[index][1] - 85))
        self.reference_pixel = first_product[0, reference_order, len(self.reference_solution["thar_order"]) // 2]

    def _fit_one_thar(self, path: str, arc_index: int) -> tuple[dict[str, Any], np.ndarray]:
        """Fit per-order line lists, then one robust 2-D wavelength surface."""
        with fits.open(path, memmap=False) as hdul:
            mjd, _ = bachesAIutils.mjd_fromheader(hdul)
        extracted_path = self.config.output_dir / f"{Path(path).stem}.spec.fits.S"
        with fits.open(extracted_path, memmap=False) as hdul:
            extracted = np.asarray(hdul[0].data)
        lines = extracted[:, 1, :]
        flux_inverse_variance = extracted[:, 2, :]
        pixels: list[np.ndarray] = []
        wavelengths: list[np.ndarray] = []
        orders: list[np.ndarray] = []
        centroids: list[np.ndarray] = []
        centroid_uncertainties: list[np.ndarray] = []
        wavelength_uncertainties: list[np.ndarray] = []
        sigmas: list[np.ndarray] = []
        intensities: list[np.ndarray] = []
        global_zero = None
        last_order = None

        for row, physical_order in self.order_mapping:
            normalization = scipy.signal.medfilt(
                self.flat_spectrum[row, 1],
                self.instrument.flat_normalization_filter,
            )
            raw = np.divide(
                lines[row], normalization, out=np.zeros_like(lines[row], dtype=float),
                where=np.isfinite(normalization) & (normalization > 0),
            )
            arc_order = raw - scipy.signal.medfilt(
                raw, self.instrument.arc_background_filter
            )
            pixel_inverse_variance = np.asarray(flux_inverse_variance[row], dtype=float)
            weights = np.zeros_like(pixel_inverse_variance)
            valid_variance = (np.isfinite(pixel_inverse_variance) & (pixel_inverse_variance > 0)
                              & np.isfinite(normalization) & (normalization > 0))
            weights[valid_variance] = (
                normalization[valid_variance] * np.sqrt(pixel_inverse_variance[valid_variance])
            )
            try:
                fit = bachesAIutils.Initial_Wav_Calibration(
                    str(self.order_files[physical_order]), arc_order,
                    row, weights,
                    rmsmax=self.instrument.per_order_rmsmax,
                    minlines=self.instrument.min_per_order_lines,
                    FixEnds=False,
                    Dump_Argon=False, Cheby=True,
                    porder=self.instrument.wavelength_degree_x,
                    rough_shift=self.offset, do_xc=False,
                    line_width=self.instrument.per_order_line_width,
                    sigmai=bachesAIutils.resolution_sigma_pixels(
                        self.order_files[physical_order], self.instrument.resolving_power
                    ),
                    pixelization=True, return_centroid_uncertainty=True,
                )
            except bachesAIutils.InsufficientCalibrationLinesError as error:
                print(f"\tSkipping calibration lines for order {physical_order}: {error}")
                continue
            (coeff_wav, _, pix, wav, _, _, line_centers, line_sigmas,
             line_intensity, line_centroid_uncertainties) = fit
            if global_zero is None or physical_order == 74:
                global_zero = physical_order * GLOBALutils.Cheby_eval(
                    coeff_wav, 0.5 * (len(arc_order) - 1), len(arc_order)
                )
            wavelength_derivative = (
                GLOBALutils.Cheby_eval(coeff_wav, pix + 0.5, len(arc_order))
                - GLOBALutils.Cheby_eval(coeff_wav, pix - 0.5, len(arc_order))
            )
            line_wavelength_uncertainties = (
                np.abs(wavelength_derivative) * line_centroid_uncertainties
            )
            valid_lines = (np.isfinite(line_wavelength_uncertainties)
                           & (line_wavelength_uncertainties > 0))
            pixels.append(pix[valid_lines])
            wavelengths.append(wav[valid_lines])
            orders.append(np.full(np.count_nonzero(valid_lines), physical_order))
            centroids.append(line_centers[valid_lines])
            centroid_uncertainties.append(line_centroid_uncertainties[valid_lines])
            wavelength_uncertainties.append(line_wavelength_uncertainties[valid_lines])
            sigmas.append(line_sigmas[valid_lines])
            intensities.append(line_intensity[valid_lines])
            last_order = arc_order

        if global_zero is None or last_order is None:
            raise RuntimeError("No orders were successfully wavelength-calibrated")
        all_pixels = np.concatenate(pixels)
        all_wavelengths = np.concatenate(wavelengths)
        all_orders = np.concatenate(orders)
        all_centroids = np.concatenate(centroids)
        all_centroid_uncertainties = np.concatenate(centroid_uncertainties)
        all_wavelength_uncertainties = np.concatenate(wavelength_uncertainties)
        all_sigmas = np.concatenate(sigmas)
        all_intensities = np.concatenate(intensities)
        
        # Enhanced weighting: account for line intensity and spectral order strength
        all_wavelength_uncertainties = np.asarray(all_wavelength_uncertainties, dtype=float)
        all_intensities = np.asarray(all_intensities, dtype=float)
        all_orders_array = np.asarray(all_orders, dtype=float)
        
        # Base uncertainty-based weighting
        base_weights = 1.0 / all_wavelength_uncertainties
        
        # Soft weighting by line intensity - avoid penalizing weak lines too much
        # Lines below 5th percentile get 0.7x weight, above 95th get 1.1x
        intensity_min = np.percentile(all_intensities, 5)
        intensity_max = np.percentile(all_intensities, 95)
        intensity_normalized = (all_intensities - intensity_min) / max(intensity_max - intensity_min, 1.0)
        intensity_weight = 0.7 + 0.4 * np.clip(intensity_normalized, 0, 1)
        
        # Gentle weighting by order position - central orders (around 75) slightly favored
        # Gaussian centered at order 75, sigma=50
        central_order = 75.0
        order_distance = np.abs(all_orders_array - central_order) / 50.0
        order_weight = 0.85 + 0.15 * np.exp(-0.5 * order_distance ** 2)
        
        # Combined weight: base × intensity × order
        global_weights = base_weights * intensity_weight * order_weight
        global_weights /= np.median(global_weights)
        initial = np.zeros((min(self.instrument.wavelength_degree_x,
                                self.instrument.wavelength_degree_order) + 1)
                           * (2 * max(self.instrument.wavelength_degree_x,
                                      self.instrument.wavelength_degree_order)
                              - min(self.instrument.wavelength_degree_x,
                                    self.instrument.wavelength_degree_order) + 2) // 2)
        if len(np.unique(all_orders)) <= self.instrument.wavelength_degree_order:
            raise RuntimeError("Too few calibrated orders for the global wavelength fit")
        if len(all_pixels) < len(initial):
            raise RuntimeError("Too few calibration lines for the global wavelength fit")
        initial[0] = global_zero
        order0 = self.order_mapping[0][1]
        order_span = self.order_mapping[-1][1] - order0 + 1
        fit = GLOBALutils.Fit_Global_Wav_Solution(
            all_pixels, all_wavelengths, all_orders - order0, global_weights,
            initial, Cheby=True, maxrms=self.instrument.max_wavelength_rms,
            Inv=self.instrument.inverse_order,
            minlines=_minimum_global_fit_lines(
                len(all_pixels), len(initial), self.instrument.min_global_lines
            ),
            order0=order0, ntotal=order_span,
            npix=len(last_order), nx=self.instrument.wavelength_degree_x,
            nm=self.instrument.wavelength_degree_order,
        )
        coefficients, gpix, gord, gwav, accepted, rms, residuals = fit
        gord = gord + order0
        if not np.isfinite(rms) or rms > self.instrument.max_wavelength_rms:
            print(f"\tWarning: global wavelength fit RMS {rms:.1f} m/s is not within "
                  f"the {self.instrument.max_wavelength_rms:.1f} m/s target")
        output = np.zeros((2, self.ntotal, lines.shape[1]))
        x = np.arange(lines.shape[1])
        for out_order, (row, physical_order) in enumerate(self.order_mapping):
            chebyshev = GLOBALutils.Calculate_chebs(
                x, physical_order, Inverse=self.instrument.inverse_order,
                order0=order0, ntotal=order_span,
                npix=len(last_order), nx=self.instrument.wavelength_degree_x,
                nm=self.instrument.wavelength_degree_order,
            )
            output[0, out_order] = (1.0 / physical_order) * GLOBALutils.Joint_Polynomial_Cheby(
                coefficients, chebyshev, self.instrument.wavelength_degree_x,
                self.instrument.wavelength_degree_order,
            )
            output[1, out_order] = lines[row]
        solution = {
            "p1": coefficients, "mjd": mjd, "G_pix": gpix, "G_ord": gord,
            "G_wav": gwav, "II": accepted, "rms_ms": rms,
            "G_res": residuals, "All_Centroids": all_centroids,
            "All_Orders": all_orders, "All_Sigmas": all_sigmas,
            "All_Centroid_Uncertainties": all_centroid_uncertainties,
            "All_Wavelength_Uncertainties": all_wavelength_uncertainties,
            "All_Pixel_Centers": all_pixels, "All_Wavelengths": all_wavelengths,
            "thar_order": last_order, "All_Intensities": all_intensities,
            "order_mapping": self.order_mapping,
            "order_offset": self.offset,
            "trace_signature": self.trace_signature,
            "wavelength_fit_version": WAVELENGTH_FIT_VERSION,
            "resolving_power": self.instrument.resolving_power,
            "wavelength_order0": order0,
            "wavelength_order_span": order_span,
        }
        return solution, output

    def _estimate_absolute_reference(self) -> None:
        """Optionally compare the night solution against an absolute pickle."""
        reference = self.config.absolute_reference
        if reference is None or not reference.is_file():
            return
        with reference.open("rb") as stream:
            absolute = pickle.load(stream, encoding="latin1")
        solution = self.reference_solution
        product = self.thar_products[str(self.thars[len(self.thars) // 2])]
        order0 = absolute.get("wavelength_order0", self.instrument.order_zero)
        order_span = absolute.get("wavelength_order_span", self.ntotal)
        shift = GLOBALutils.Global_Wav_Solution_vel_shift(
            solution["G_pix"], solution["G_wav"], solution["G_ord"] - order0,
            np.ones(len(solution["G_ord"])), absolute["p1"], Cheby=True,
            Inv=self.instrument.inverse_order, maxrms=self.instrument.max_wavelength_rms,
            minlines=self.instrument.min_global_lines,
            order0=order0, ntotal=order_span,
            npix=product.shape[2], nx=self.instrument.wavelength_degree_x,
            nm=self.instrument.wavelength_degree_order,
        )
        shift_ppm, _, _, _, _, rms, residuals = shift
        info_path = self.config.output_dir / "order_id.pkl"
        with info_path.open("rb") as stream:
            info = pickle.load(stream, encoding="latin1")
        info.update({"absref": str(reference),
                     "absp_shift": (1e-6 * shift_ppm) * C_MS,
                     "werr": rms / np.sqrt(max(len(residuals), 1))})
        with info_path.open("wb") as stream:
            pickle.dump(info, stream, protocol=pickle.HIGHEST_PROTOCOL)

    def _measure_arc_drift(self, arc: dict[str, Any],
                           reference: dict[str, Any]) -> tuple[float, float]:
        """Compare the same accepted lines in both arcs against the reference surface."""
        def line_indices(solution: dict[str, Any]) -> dict[tuple[int, float], int]:
            keys = [(int(order), float(wavelength)) for order, wavelength in
                    zip(solution["G_ord"], solution["G_wav"])]
            if len(set(keys)) != len(keys):
                raise RuntimeError("Ambiguous duplicate accepted ThAr lines in wavelength solution")
            return {key: index for index, key in enumerate(keys)}

        arc_indices = line_indices(arc)
        reference_indices = line_indices(reference)
        common = sorted(arc_indices.keys() & reference_indices.keys())
        if len(common) < 7 or len({order for order, _ in common}) < 2:
            raise RuntimeError("Too few matching accepted ThAr lines or orders to measure drift")
        orders = np.array([key[0] for key in common])
        wavelengths = np.array([key[1] for key in common])
        if not np.all(np.isfinite(wavelengths) & (wavelengths > 0)):
            raise RuntimeError("Invalid accepted ThAr wavelengths for drift measurement")
        arc_pixels = np.array([arc["G_pix"][arc_indices[key]] for key in common])
        reference_pixels = np.array(
            [reference["G_pix"][reference_indices[key]] for key in common]
        )
        kwargs = dict(
            Inverse=self.instrument.inverse_order,
            order0=reference["wavelength_order0"],
            ntotal=reference["wavelength_order_span"],
            npix=len(reference["thar_order"]),
            nx=self.instrument.wavelength_degree_x,
            nm=self.instrument.wavelength_degree_order,
        )

        def predicted(pixels: np.ndarray) -> np.ndarray:
            chebyshev = GLOBALutils.Calculate_chebs(pixels, orders, **kwargs)
            return GLOBALutils.Joint_Polynomial_Cheby(
                reference["p1"], chebyshev,
                self.instrument.wavelength_degree_x,
                self.instrument.wavelength_degree_order,
            ) / orders

        shifts = C_MS * (predicted(reference_pixels) - predicted(arc_pixels)) / wavelengths
        if not np.all(np.isfinite(shifts)):
            raise RuntimeError("Non-finite matching ThAr line drift measurements")
        drift = float(np.median(shifts))
        scatter = 1.4826 * np.median(np.abs(shifts - drift))
        error = float(1.2533 * scatter / np.sqrt(len(shifts)))
        return drift, error

    def _reduce_science_frames(self) -> None:
        """Filter science targets and isolate errors to the failing exposure."""
        all_science = np.hstack((self.science, self.dark_science))
        justdo_path = self.config.input_dir / "justdo.txt"
        if justdo_path.is_file():
            selected = [self.config.input_dir / item.strip()
                        for item in justdo_path.read_text(encoding="utf-8").splitlines()
                        if item.strip()]
            all_science = np.asarray([str(path) for path in selected])
        files = []
        for path in all_science:
            name = bachesAIutils.get_name(path)
            if self.config.object_to_do == "all" or name == self.config.object_to_do:
                files.append((str(path), name))
        print("\n\t--> The following targets will be processed:")
        for path, name in files:
            print(f"\t\t{name}\t{path}")
        moon_settings = self._read_moon_settings()
        for path, name in files:
            try:
                self._reduce_one_science(path, name, moon_settings)
            except (FileNotFoundError, KeyError) as error:
                print(f"[FILE ERROR] Missing calibration or FITS header for {path}: {error}")
            except (ValueError, IndexError, FloatingPointError) as error:
                print(f"[DATA ERROR] Invalid dimensions or fit for {path}: {error}")
            except Exception as error:
                print(f"[UNEXPECTED ERROR] Failed to reduce {path}: {error}")
                traceback.print_exc()
        np.savetxt(self.drift_path, np.vstack(self.drift_rows) if self.drift_rows else np.empty((0, 5)))

    def _read_moon_settings(self) -> dict[str, bool]:
        """Read optional per-file lunar contamination decisions."""
        settings_path = self.config.input_dir / "moon_corr.txt"
        if not settings_path.is_file():
            return {}
        settings = {}
        for line in settings_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) >= 2:
                settings[fields[0]] = fields[1] != "0"
        return settings

    def _reduce_one_science(self, path: str, object_name: str,
                            moon_settings: dict[str, bool]) -> None:
        """Correct, extract, calibrate, and analyze a single science exposure."""
        header = fits.getheader(path)
        with fits.open(path, memmap=False) as hdul:
            mjd, _ = bachesAIutils.mjd_fromheader(hdul)
            raw = np.asarray(hdul[0].data, dtype=np.float32)
        exposure = float(header["EXPTIME"])
        date_obs = str(header["DATE-OBS"])
        altitude = self.instrument.observatory_altitude
        latitude = self.instrument.observatory_latitude
        longitude = self.instrument.observatory_longitude
        try:
            _, simbad_ra, simbad_dec, known_coords = GLOBALutils.simbad_coords(object_name, mjd)
        except (RuntimeError, ValueError, IndexError) as error:
            print(f"\tWarning: SIMBAD lookup failed for {object_name}: {error}")
            known_coords = False
        if not known_coords or not (
            np.isfinite(simbad_ra) and np.isfinite(simbad_dec)
            and 0 <= simbad_ra < 360 and -90 <= simbad_dec <= 90
        ):
            simbad_ra, simbad_dec = -999.0, -999.0
        ra, dec = simbad_ra, simbad_dec
        header_ra, header_dec = GLOBALutils.getcoords(object_name, mjd, filen=str(self.reffile))
        if ((header_ra != 0 or header_dec != 0)
                and np.isfinite(header_ra) and np.isfinite(header_dec)
                and 0 <= header_ra < 360 and -90 <= header_dec <= 90):
            ra, dec = header_ra, header_dec
        have_coordinates = ra != -999.0
        if have_coordinates:
            airmass = bachesAIutils.get_airmass(ra, dec, latitude, longitude, altitude,
                                              date_obs.replace("T", " "))
            self._set_observer(latitude, longitude, altitude)
            bary_result = jplephem.doppler_fraction(ra / 15.0, dec, int(mjd), mjd % 1, 1, 0.0)
            bary_factor = 1.0 + bary_result["frac"][0]
            bary_velocity = (bary_factor - 1.0) * C_KMS
            delay = jplephem.pulse_delay(ra / 15.0, dec, int(mjd), mjd % 1, 1, 0.0)["delay"][0]
            bary_mjd = mjd + delay / 86400.0
            moon_info = self._moon_velocity(ra, dec, mjd, date_obs, latitude, longitude)
            reference_velocity = bary_velocity + moon_info["moon_velocity"]
            moon_enabled = moon_settings.get(Path(path).name, False)
        else:
            print(f"\tWarning: no coordinates for {object_name}; producing a topocentric "
                  "wavelength-calibrated spectrum without barycentric correction or RV analysis")
            airmass = -999.0 * u.dimensionless_unscaled
            bary_factor, bary_velocity, bary_mjd = 1.0, -999.0, -999.0

        dark_path = self.config.output_dir / f"Dark_{exposure}.fits"
        dark = fits.getdata(dark_path) if dark_path.exists() else np.zeros_like(self.master_bias)
        image = np.ascontiguousarray(np.fliplr((raw - self.master_bias - dark).T))
        profile = self.profile.copy()
        stem = Path(path).stem
        background_path = self.config.output_dir / f"BKG_{stem}.fits"
        if self._cache_matches_trace(background_path):
            background = fits.getdata(background_path)
        else:
            background = bachesAIutils.get_scat(image, profile, 1)
            self._write_trace_product(background_path, background)
        image -= background

        simple_path = self.config.output_dir / f"{stem}.spec.simple.fits.S"
        optimal_path = self.config.output_dir / f"{stem}.spec.fits.S"
        background_spec_path = self.config.output_dir / f"{stem}.spec.bac.fits.S"
        force = self.instrument.force_science_extract
        if force or not all(self._cache_matches_trace(item)
                            for item in (simple_path, optimal_path, background_spec_path)):
            simple = GLOBALutils.simple_extraction(
                image.T, self.trace_coefficients, self.instrument.aperture,
                self.instrument.min_column, self.instrument.max_column, self.config.npools,
            )
            background_spec = GLOBALutils.simple_extraction(
                background.T, self.trace_coefficients, self.instrument.aperture,
                self.instrument.min_column, self.instrument.max_column, self.config.npools,
            )
            optimal = GLOBALutils.optimal_extraction(
                image.T, profile, self.trace_coefficients, self.instrument.aperture,
                self.read_noise, self.gain, self.instrument.marsh_spacing,
                self.instrument.cosmic_sigma, self.instrument.min_column,
                self.instrument.max_column, self.config.npools,
            )
            for destination, array in ((simple_path, simple), (optimal_path, optimal),
                                       (background_spec_path, background_spec)):
                self._write_trace_product(destination, self._orient_extracted_spectrum(array))
        simple_spectrum = fits.getdata(simple_path)
        optimal_spectrum = fits.getdata(optimal_path)
        background_spectrum = fits.getdata(background_spec_path)

        arc_index, seconds = bachesAIutils.find_closest_index(mjd, self.thar_times)
        arc_path = str(self.thars[arc_index])
        arc_solution = self.wav_solutions[arc_path]
        reference = self.reference_solution
        drift, error = self._measure_arc_drift(arc_solution, reference)
        drift_quality = self._drift_quality(error)
        self.drift_rows.append(np.array([mjd, drift, error, exposure, drift_quality]))
        if drift_quality == 0.0:
            print(
                f"\tWarning: arc drift uncertainty {error:.2f} m/s exceeds "
                f"the {self.instrument.drift_error_limit_ms:.1f} m/s quality limit; "
                "keeping the measured drift and marking it low-quality"
            )
        np.savetxt(self.drift_path, np.vstack(self.drift_rows) if self.drift_rows else np.empty((0, 5)))
        ref_pixel = float(self.reference_pixel)
        shifted_reference_pixel = ref_pixel * (1.0 + drift / C_MS)

        spec = self._build_spectrum(
            image, optimal_spectrum, background_spectrum, bary_factor, drift,
        )
        product = self.config.output_dir / "proc" / f"{stem}.sp.fits"
        hdu = fits.PrimaryHDU(np.asarray(spec, dtype=np.float32))
        self._write_product_header(hdu.header, header, object_name, mjd,
                                   bary_mjd, bary_factor, bary_velocity,
                                   airmass, drift, error, arc_path,
                                   simbad_ra, simbad_dec, ra, dec)
        if not self.config.just_extract and have_coordinates:
            analysis = self._analyze_star(spec, object_name, path, header,
                                          moon_info, reference_velocity,
                                          bary_factor, moon_enabled)
            self._write_science_metadata(hdu.header, analysis, bary_mjd)
            ccf_path = self.config.output_dir / "proc" / f"{stem}_XCs_{analysis['spectral_type']}.pdf"
            legacy_prefix = Path(path).name[:-8]
            ccf_pickle = self.config.output_dir / f"{legacy_prefix}{object_name}_XC_{analysis['spectral_type']}.pkl"
            with ccf_pickle.open("wb") as stream:
                pickle.dump(analysis["ccf"], stream, protocol=pickle.HIGHEST_PROTOCOL)
            if not self.config.avoid_plot:
                GLOBALutils.plot_CCF(analysis["ccf"], analysis["moon"], path=str(ccf_path))
            self.results.write(self._format_result(path, object_name, analysis,
                                                   bary_mjd, airmass, shifted_reference_pixel,
                                                   drift, header["EXPTIME"]))
        hdu.writeto(product, overwrite=True)
        if not have_coordinates:
            from ceres3.utils.activity import write_topocentric_1d
            write_topocentric_1d(
                spec, hdu.header, self.config.output_dir / "proc" / f"{stem}.1d.fits"
            )
        elif not self.config.just_extract:
            self._write_activity(spec, product, analysis.get("teff"))
        print(f"\tCompleted {path}; closest ThAr is {arc_path} ({seconds:.1f} s)")

    def _set_observer(self, latitude: float, longitude: float, altitude: float) -> None:
        """Configure ephemeris routines for the Sierra Nevada Observatory."""
        radius, r0 = GLOBALutils.JPLR0(latitude, altitude)
        position = GLOBALutils.obspos(longitude, radius, r0)
        jplephem.set_ephemeris_dir(self.barycenter_dir, self.ephemeris)
        jplephem.set_observer_coordinates(*map(float, position))

    def _moon_velocity(self, ra: float, dec: float, mjd: float, date_obs: str,
                       latitude: float, longitude: float) -> dict[str, Any]:
        """Compute moonlight velocity context for the current target exposure."""
        observer = ephem.Observer()
        observer.name = "OSN1.5"
        observer.lat = radians(latitude)
        observer.long = radians(longitude)
        observer.date = date_obs.replace("T", " ")
        moon = ephem.Moon()
        moon.compute(observer)
        moon_track = jplephem.object_track("Moon", int(mjd), float(mjd % 1), 1, 0.0)
        moon_bary = jplephem.barycentric_object_track("Moon", int(mjd), float(mjd % 1), 1, 0.0)
        sun_bary = jplephem.barycentric_object_track("Sun", int(mjd), float(mjd % 1), 1, 0.0)
        doppler = jplephem.object_doppler("Moon", int(mjd), mjd % 1, 1, 0.0)
        lunation, state, separation, velocity = GLOBALutils.get_lunar_props(
            ephem, observer, moon_track, moon_bary, sun_bary, doppler, ra, dec
        )
        return {"observer": observer, "moon": moon, "lunation": lunation,
                "state": state, "separation": separation, "moon_velocity": velocity}

    def _build_spectrum(self, image: np.ndarray, extracted: np.ndarray,
                        background: np.ndarray, bary_factor: float,
                        drift: float) -> np.ndarray:
        """Assemble the legacy 11-plane, order-by-pixel spectral product."""
        spec = np.zeros((11, self.ntotal, image.shape[0]), dtype=np.float64)
        x = np.arange(image.shape[0])
        for output_order, (order, physical_order) in enumerate(self.order_mapping):
            basis = GLOBALutils.Calculate_chebs(
                x, physical_order, Inverse=self.instrument.inverse_order,
                order0=self.reference_solution["wavelength_order0"],
                ntotal=self.reference_solution["wavelength_order_span"],
                npix=len(x), nx=self.instrument.wavelength_degree_x,
                nm=self.instrument.wavelength_degree_order,
            )
            wavelengths = bary_factor * (1.0 + drift / C_MS) / physical_order * \
                GLOBALutils.Joint_Polynomial_Cheby(
                    self.reference_solution["p1"], basis,
                    self.instrument.wavelength_degree_x,
                    self.instrument.wavelength_degree_order,
                )
            spec[0, output_order] = GLOBALutils.ToVacuum(wavelengths)
            spec[1, output_order] = extracted[order, 1]
            spec[2, output_order] = extracted[order, 2]
            flat_flux = self.flat_normalized[order, 1]
            valid_flat = flat_flux > 0
            spec[3, output_order, valid_flat] = extracted[order, 1, valid_flat] / flat_flux[valid_flat]
            spec[4, output_order, valid_flat] = extracted[order, 2, valid_flat] * flat_flux[valid_flat] ** 2
            continuum = GLOBALutils.get_cont_single(
                spec[0, output_order], spec[3, output_order], spec[4, output_order],
                ll=self.instrument.continuum_ll,
                lu=self.instrument.continuum_lu,
                nc=self.instrument.continuum_order,
            )
            valid = spec[1, output_order] != 0
            spec[5, output_order, valid] = spec[3, output_order, valid] / np.polyval(
                continuum, spec[0, output_order, valid]
            )
            flux = spec[5, output_order]
            flux[~np.isfinite(flux) | (np.abs(flux) <= np.finfo(float).eps)] = 1.0
            ratio = np.ones(image.shape[0])
            normalized_flux = np.nan_to_num(spec[3, output_order], nan=0.0,
                                            posinf=0.0, neginf=0.0)
            ratio[valid] = normalized_flux[valid] / flux[valid]
            spec[6, output_order, valid] = spec[4, output_order, valid] * ratio[valid] ** 2
            spec[7, output_order, valid] = ratio[valid]
            variance = ratio[valid] * flat_flux[valid] / self.gain + \
                background[order, valid] / self.gain + \
                2 * self.instrument.aperture * (self.read_noise / self.gain) ** 2
            spec[8, output_order, valid] = ratio[valid] * flat_flux[valid] / np.sqrt(np.maximum(variance, 1e-12))
            spec[8, output_order] = np.maximum(spec[8, output_order], 0.0)
            bad = (
                (flux > 1.0 + self.instrument.bad_flux_sigma
                 / np.maximum(spec[8, output_order], 1e-12))
                | (flux > self.instrument.bad_flux_max)
                | (flux < self.instrument.bad_flux_min)
            )
            flux[bad] = 1.0
            derivative = scipy.interpolate.splev(
                np.arange(len(wavelengths)),
                scipy.interpolate.splrep(np.arange(len(wavelengths)), wavelengths, k=3),
                der=1,
            )
            derivative /= np.mean(derivative)
            spec[9, output_order, valid] = flux[valid] * derivative[valid]
            spec[10, output_order, valid] = spec[6, output_order, valid] / derivative[valid] ** 2
        return np.nan_to_num(spec, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    def _analyze_star(self, spec: np.ndarray, object_name: str, path: str,
                      header: fits.Header, moon_info: dict[str, Any],
                      reference_velocity: float,
                      bary_factor: float, moon_enabled: bool) -> dict[str, Any]:
        """Run optional stellar classification and the CCF radial-velocity fit."""
        teff = logg = metallicity = vsini = velocity0 = -999.0
        if self.config.do_class:
            parameters = self.config.output_dir / f"{Path(path).name[:-8]}_stellar_pars.txt"
            if parameters.exists() and not self.instrument.force_stellar_parameters:
                teff, logg, metallicity, vsini, velocity0 = np.loadtxt(parameters, unpack=True)
            else:
                teff, logg, metallicity, vsini, velocity0, _ = correlation.CCF(
                    spec.copy(), model_path=str(self.model_path), npools=self.config.npools
                )
                np.savetxt(parameters, np.asarray([[teff, logg, metallicity, vsini, velocity0]]))
        spectral_type, mask_path = GLOBALutils.get_mask_reffile(
            object_name, reffile=str(self.reffile), base=str(self.mask_dir) + os.sep
        )
        mask_low, mask_high, weights = np.loadtxt(mask_path, unpack=True)
        mask_low, mask_high = GLOBALutils.ToVacuum(mask_low), GLOBALutils.ToVacuum(mask_high)
        centers = 0.5 * (mask_low + mask_high)
        mask_low -= 1.5 * (centers - mask_low)
        mask_high += 1.5 * (mask_high - centers)
        dispersion = GLOBALutils.get_disp(object_name, reffile=str(self.reffile))
        known_dispersion = dispersion != 0
        if not known_dispersion:
            dispersion = max(vsini, self._instrument_velocity_sigma())
        for _ in range(2):
            half_width = centers * dispersion / (GLOBALutils.Constants.c / 1e3)
            low, high = centers - half_width, centers + half_width
            velocities, xc, sn, _, order_weights = GLOBALutils.XCor(
                spec, low, high, weights, 0, bary_factor,
                vel_width=self.instrument.ccf_rough_width,
                vel_step=self.instrument.ccf_rough_step,
                spec_order=9, iv_order=10, sn_order=8,
                max_vel_rough=self.instrument.ccf_rough_width,
            )
            self._mask_problem_orders(spec, order_weights)
            averaged = GLOBALutils.Average_CCF(xc, sn, sn_min=0.0, Simple=True,
                                               W=order_weights, start_order=2)
            continuum = LOWESS(
                scipy.signal.medfilt(averaged, self.instrument.ccf_median_filter),
                velocities,
                frac=self.instrument.ccf_continuum_fraction,
                it=self.instrument.ccf_continuum_iterations,
                return_sorted=False,
            )
            rough_velocity = velocities[np.argmin(averaged / continuum)]
            rough_state = {
                "rvels": velocities.copy(),
                "rxc_av": (averaged / continuum).copy(),
                "rpred": continuum.copy(),
                "rxc_av_orig": averaged.copy(),
                "rvel0_xc": rough_velocity,
            }
            spline = scipy.interpolate.splrep(velocities, continuum, k=1)
            width = self._ccf_fine_width(dispersion)
            velocities, xc, sn, _, order_weights = GLOBALutils.XCor(
                spec, low, high, weights, rough_velocity, bary_factor,
                vel_width=width, vel_step=self.instrument.ccf_fine_step, spec_order=9,
                iv_order=10, sn_order=8, max_vel_rough=300,
            )
            self._mask_problem_orders(spec, order_weights)
            averaged = GLOBALutils.Average_CCF(xc, sn, sn_min=0.0, Simple=True,
                                               W=order_weights, start_order=2)
            averaged /= scipy.interpolate.splev(velocities, spline)
            moon_sigma = max(
                self._instrument_velocity_sigma(),
                self.instrument.moon_sigma_by_type.get(
                    spectral_type, self.instrument.moon_default_sigma
                ),
            )
            fit = GLOBALutils.XC_Final_Fit(
                velocities, averaged,
                sigma_res=self.instrument.ccf_sigma_resolution,
                horder=self.instrument.ccf_gaussian_horder,
                moonv=reference_velocity, moons=moon_sigma, moon=False,
            )
            moon_fit = fit
            if moon_enabled:
                moon_fit = GLOBALutils.XC_Final_Fit(
                    velocities, averaged,
                    sigma_res=self.instrument.ccf_sigma_resolution,
                    horder=self.instrument.ccf_gaussian_horder,
                    moonv=reference_velocity, moons=moon_sigma, moon=True,
                )
            if known_dispersion:
                break
            dispersion = max(self._instrument_velocity_sigma(), float(np.floor(fit[2][2])))
            known_dispersion = True
        p1, model, gaussian, gaussian_model, levels = fit
        p1_m, model_m, gaussian_m, gaussian_model_m, levels_m = moon_fit
        bisector = GLOBALutils.calc_bss(velocities, averaged)[0]
        snr_order = min(range(self.ntotal),
                        key=lambda index: abs(
                            self.order_mapping[index][1]
                            - self.instrument.ccf_snr_physical_order
                        ))
        snr_values = spec[8, snr_order, 1000:min(1101, spec.shape[2])]
        snr_values = snr_values[np.isfinite(snr_values)]
        snr = max(float(np.median(snr_values)) if snr_values.size else 1.0, 1.0)
        if spectral_type == "G2":
            coeff_key = "G2" if teff < 6000 else "G2_hot"
        else:
            coeff_key = "default"
        coeffs = self.instrument.rv_error_coefficients[coeff_key]
        a, b, d, c = coeffs
        rv_error = b + (1.6 + 0.2 * gaussian[2]) * a / round(snr)
        depth = 1.0 + gaussian[0] / (gaussian[2] * np.sqrt(2 * np.pi))
        if depth >= 1.0:
            rv_error = -999.0
        else:
            depth = (1.0 - (0.62 if spectral_type == "G2" else 0.59)) / (1.0 - depth)
            rv_error = np.sqrt((rv_error * depth) ** 2 + 0.004 ** 2)
        return {"teff": teff, "logg": logg, "metallicity": metallicity,
                "vsini": vsini, "velocity0": velocity0, "spectral_type": spectral_type,
            "rv": float(gaussian_m[1]), "rv_error": float(rv_error),
                "bisector": float(bisector), "bisector_error": d / round(snr) + c,
                "dispersion": float(gaussian[2]), "snr": snr,
                "xc_min": abs(float(np.around(np.min(model), 2))),
            "ccf": {"vels": velocities, "xc_av": averaged,
                "XCmodelgau": gaussian_model, "Ls2": levels,
                "refvel": reference_velocity, **rough_state,
                "xc_full": xc, "p1": p1, "sn": sn,
                "p1gau": gaussian, "p1_m": p1_m,
                "XCmodel_m": model_m, "p1gau_m": gaussian_m,
                "Ls2_m": levels_m, "XCmodelgau_m": gaussian_model_m},
            "moon": {"moonmatters": moon_enabled,
                 "moon_state": moon_info["state"],
                 "moonsep": moon_info["separation"],
                 "lunation": moon_info["lunation"],
                 "mephem": moon_info["moon"],
                 "texp": float(header["EXPTIME"])} }

    def _mask_problem_orders(self, spec: np.ndarray, weights: np.ndarray) -> None:
        """Disable orders containing strong telluric or contaminating bands."""
        for order in range(spec.shape[1]):
            wave = spec[0, order]
            if any(np.any((wave > low) & (wave < high))
                   for low, high in self.instrument.telluric_mask_ranges):
                weights[order] = 0

    def _write_product_header(self, header_out: fits.Header, source: fits.Header,
                              object_name: str, mjd: float, bary_mjd: float,
                              bary_factor: float, bary_velocity: float,
                              airmass: Any, drift: float, error: float,
                              reference_arc: str, simbad_ra: float,
                              simbad_dec: float, bary_ra: float,
                              bary_dec: float) -> None:
        """Write stable observation and calibration metadata to the spectrum."""
        date_obs = str(source["DATE-OBS"])
        values = {
            "HIERARCH MJD": mjd, "HIERARCH MBJD": bary_mjd,
            "HIERARCH SHUTTER START DATE": date_obs[:10],
            "HIERARCH SHUTTER START UT": date_obs[11:],
            "HIERARCH TEXP (S)": source["EXPTIME"],
            "HIERARCH BARYCENTRIC CORRECTION (KM/S)": bary_velocity,
            "HIERARCH (LAMBDA_BARY / LAMBDA_TOPO)": bary_factor,
            "HIERARCH WAVE FRAME": "TOPOCENTRIC" if bary_ra == -999 else "BARYCENTRIC",
            "HIERARCH TARGET NAME": object_name,
            "HIERARCH RA": simbad_ra,
            "HIERARCH DEC": simbad_dec,
            "HIERARCH RA DEG": simbad_ra,
            "HIERARCH DEC DEG": simbad_dec,
            "HIERARCH RA BARY": bary_ra,
            "HIERARCH DEC BARY": bary_dec,
            "HIERARCH EQUINOX": 2000,
            "HIERARCH OBS LATITUDE": self.instrument.observatory_latitude,
            "HIERARCH OBS LONGITUDE": self.instrument.observatory_longitude,
            "HIERARCH OBS ALTITUDE": self.instrument.observatory_altitude,
            "HIERARCH DRIFT_CO": np.around(drift, 1),
            "HIERARCH DRIFT_CO_E": np.around(error, 1),
            "HIERARCH AIRMASS": np.around(float(np.asarray(airmass.value).flat[0]), 3),
            "BDATE": fits.getheader(self.config.output_dir / "MasterBias.fits").get("DATE", ""),
            "SFDATE": fits.getheader(self.config.output_dir / "MasterBias.fits").get("DATE", ""),
            "HIERARCH REFWAV": Path(reference_arc).name,
            "INST": "BACHES", "RESOL": f"{self.instrument.resolving_power:g}",
            "PIPELINE": "CERES",
            "DATE": self._now(),
        }
        for key, value in values.items():
            header_out[key] = value

    def _write_science_metadata(self, header: fits.Header,
                                analysis: dict[str, Any], bary_mjd: float) -> None:
        """Append RV, bisector, SNR, and classification results to the FITS header."""
        snr = np.around(analysis["snr"])
        values = {
            "RV": np.around(analysis["rv"], 4),
            "RV_E": np.around(analysis["rv_error"], 4),
            "BS": np.around(analysis["bisector"], 4),
            "BS_E": np.around(analysis["bisector_error"], 4),
            "DISP": np.around(analysis["dispersion"], 1),
            "SNR": snr, "SNR_R": np.around(snr * np.sqrt(2.9)),
            "XC_MIN": analysis["xc_min"], "BJD_OUT": 2400000.5 + bary_mjd,
            "HIERARCH TEFF": float(analysis["teff"]),
            "HIERARCH LOGG": float(analysis["logg"]),
            "HIERARCH Z": analysis["metallicity"],
            "HIERARCH VSINI": analysis["vsini"],
            "HIERARCH VEL0": analysis["velocity0"],
            "HIERARCH SIMBAD SPTYP": "None",
        }
        for key, value in values.items():
            header[key] = value

    def _format_result(self, path: str, object_name: str, result: dict[str, Any],
                       bary_mjd: float, airmass: Any, shifted_reference_pixel: float,
                       drift: float, exposure: float) -> str:
        """Format the tabular nightly summary used by existing consumers."""
        return ("%-15s %18.8f %9.4f %7.4f %9.3f %5.3f   bachesutils   ceres   %g "
                "%6d %5.2f %5.2f %5.1f %4.2f %5.2f %6.1f %4d %7.4f %7.4f %7.4f %s\n" %
                (object_name, 2400000.5 + bary_mjd, result["rv"], result["rv_error"],
                 result["bisector"], result["bisector_error"],
                 self.instrument.resolving_power, result["teff"],
                 result["logg"], result["metallicity"], result["vsini"], result["xc_min"],
                 result["dispersion"], exposure, result["snr"] * np.sqrt(2.9),
                 float(np.asarray(airmass.value).flat[0]), shifted_reference_pixel,
                 drift, self.config.output_dir / "proc" / f"{Path(path).stem}_XCs_{result['spectral_type']}.pdf"))

    def _write_activity(self, spec: np.ndarray, product: Path, teff: float | None) -> None:
        """Attempt activity indicators without invalidating the spectrum product."""
        activity_path = product.with_name(product.name.replace(".sp.fits", ".1d.fits"))
        try:
            from ceres3.utils.activity import compute_activity
            compute_activity(spec, instrument="baches", output_1d_path=str(activity_path),
                             teff=teff if teff != -999 else None)
        except Exception as error:
            print(f"\tActivity products unavailable: {error}")

    @staticmethod
    def _now() -> str:
        """Return a FITS-compatible local timestamp."""
        return dt.datetime.now().isoformat(timespec="seconds")


def parse_args(argv: list[str] | None = None) -> PipelineConfig:
    """Parse the legacy command-line options without import-time execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing raw FITS frames")
    parser.add_argument("-avoid_plot", action="store_true", default=False)
    parser.add_argument("-dirout", default="default")
    parser.add_argument("-do_class", action="store_true", default=False)
    parser.add_argument("-just_extract", action="store_true", default=False)
    parser.add_argument("-npools", type=int, default=1)
    parser.add_argument("-o2do", default="all")
    parser.add_argument("-reffile", default="default")
    parser.add_argument("-absref", default="none")
    parser.add_argument("-just_bias", action="store_true", default=False)
    parser.add_argument("-just_flats", action="store_true", default=False)
    parser.add_argument("-just_thar", action="store_true", default=False)
    args = parser.parse_args(argv)
    input_dir = args.directory.expanduser().resolve()
    output_dir = (input_dir.parent / f"{input_dir.name}_red" if args.dirout == "default"
                  else Path(args.dirout).expanduser().resolve())
    reffile = None if args.reffile == "default" else Path(args.reffile).expanduser().resolve()
    absref = None if args.absref == "none" else Path(args.absref).expanduser().resolve()
    return PipelineConfig(
        input_dir=input_dir, output_dir=output_dir, avoid_plot=args.avoid_plot,
        do_class=args.do_class, just_extract=args.just_extract, npools=args.npools,
        object_to_do=args.o2do, reference_file=reffile, absolute_reference=absref,
        just_bias=args.just_bias, just_flats=args.just_flats, just_thar=args.just_thar,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint; return a process status instead of calling ``sys.exit``."""
    try:
        BachesPipeline(parse_args(argv)).run()
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Baches pipeline failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
