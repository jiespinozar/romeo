# Gaia-4 example inputs (distributed separately)

The example expects the final compiled inputs used by the project: 46 RVs
and 93 prepared Gaia pre-release field-of-view averages. This code release
includes neither observational data nor posterior samples. Do not substitute
raw CCD astrometry for the averaged input without performing the preparation.

Place these files here, or set the `ROMEO_GAIA4_DATA` environment variable:

- `Gaia-4.csv`: columns `BJD_TDB` (full barycentric JD, TDB), `RV_mps`,
  `RV_unc_mps` (positive 1-sigma formal uncertainty), and `instrument`.
  Keep the instrument-era labels used by the configuration.
- `Gaia-4.json`: a JSON object with `time_ref` and `astrometry.Gaia`.
  The latter contains arrays `t`, `y`, `yerr`, `scan_angle`, and
  `parallax_factor`, plus `time_ref` and provenance `metadata`.
  `t` is barycentric TCB days since JD 2457936.875, `y` and `yerr` are in mas,
  `scan_angle` is in radians measured north through east, and the parallax
  factor is dimensionless. `y` is the prepared tangent-plane along-scan
  coordinate, not the raw angle from an arbitrary Gaia archive column.

Exact input SHA256 hashes are stored in `../Gaia-4.config.json`. The notebook
checks them before fitting so that the supplied priors and data stay paired.
For other inputs, review the priors, offsets, epoch conventions and selection,
update the hashes, and choose a new output directory.

Observations are separate from the software license. Obtain them from the
maintainer or the final data release, retaining their original source credits.
This directory is ignored by Git except for this README.
