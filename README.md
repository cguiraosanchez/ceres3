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

For wide Whapos orders, tracing uses the midpoints of the profile edges,
including flat-topped profiles. The flat background is interpolated from
inter-order gaps, and order identification uses agreement among multiple
ThAr line lists. Legacy wide-order traces and their dependent cached products
are rebuilt automatically.