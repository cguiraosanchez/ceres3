# ceres3

The Whapos AI pipeline identifies physical order 69 in the first ThAr
extraction and maps the traced rows to the available
`instruments/data/whapos_wavcals/whapos_<order>.iwdat` files. Only orders
present in both the extraction and the line lists are included; gaps in the
line lists are allowed. Orders with too few usable lines do not contribute
to the global fit, but receive wavelengths from that fit. At least nine
orders must contribute to the default global fit. The global wavelength
surface is normalized over the physical-order range, including any gaps.
ThAr line fits use the extracted inverse variance and a smoothly integrated
fibre profile to estimate centroid uncertainties. Existing wavelength
solutions are refitted when the fitting method, order mapping, or pixel offset
changes; the corresponding `*.sp.fits` products are regenerated.
Direct execution of `instruments/whaposAIpipe.py` uses modules from the same
checkout. When target coordinates are unavailable, WHAPOS AI also writes
the topocentric wavelength-calibrated `.sp.fits` and merged `_1d.fits`
products described below, without barycentric correction or RV analysis.

For wide Whapos orders, tracing uses the midpoints of the profile edges,
including flat-topped profiles. The flat background is interpolated from
inter-order gaps, and order identification uses agreement among multiple
ThAr line lists. Legacy wide-order traces and their dependent cached products
are rebuilt automatically.

The BACHES AI pipeline assumes a resolving power of R=10,000. Its ThAr
line-fit initialization and CCF velocity windows use this resolution, and
science FITS headers record it. Existing wavelength solutions are refitted.
The fit excludes invalid line profiles and orders that cannot meet the
per-order RMS limit, and conservatively rejects global outliers. Its 120 m/s
global RMS target is a quality threshold, not a resolution-derived guarantee;
the pipeline warns if the data do not reach it. Science-frame drift is the
median differential shift of accepted lines common to the selected and
reference arcs. Its reported uncertainty describes line-to-line scatter,
not systematic wavelength-calibration errors; insufficient matches stop
the reduction rather than producing an unreliable drift.
The optional stellar-classification mode is unavailable until
resolution-matched models and width calibrations are provided.
When running `python3 bachesAIpipe.py ../test_baches` from `instruments/`,
the pipeline loads its companion modules from the same checkout rather than
an older installed copy of CERES.
SIMBAD coordinate lookups use the SIMBAD TAP service and try the Strasbourg
and Harvard mirrors for at most two rounds. They propagate J2000 ICRS
coordinates to the observation MJD using the available proper motions;
missing proper-motion components are treated as zero. No distance or radial
velocity is assumed for this propagation. If neither
SIMBAD nor the reference-coordinate file provides usable coordinates, BACHES
AI still writes a drift-corrected, vacuum-wavelength spectrum in the
topocentric frame. Its FITS header marks `WAVE FRAME` as `TOPOCENTRIC` and
uses -999 for unavailable coordinates, airmass, barycentric velocity and
MBJD; the wavelength correction factor is 1 because no barycentric correction
was applied. Radial-velocity and stellar analysis are skipped for that frame.
The merged `proc/<target>.1d.fits` product contains topocentric wavelengths,
normalized flux and flux uncertainty, with the same frame metadata.
