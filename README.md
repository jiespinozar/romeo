# ROMEO

Maintained by [Juan Ignacio Espinoza Retamal](https://github.com/jiespinozar).

ROMEO fits Keplerian orbits jointly to radial velocities and Gaia along-scan
astrometry. It uses dynamic nested sampling (`dynesty`), supports multiple
planets and instrument groups, and marginalizes linear nuisance parameters
with normalized, proper priors. Optional terms include linear/quadratic RV
trends and independent astrometric accelerations in RA and Dec.

This small release contains ROMEO **0.4.0**, a Gaia-4 configuration, and one
example notebook. It does not include the multi-system campaign or observations.

## Installation

Use Python 3.11 (the tested version). From this repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[example]"
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.
Linux/WSL is recommended for parallel sampling. The package distribution is
`romeo-astro`; the import is `import romeo`. No LaTeX installation is needed.
To match the tested scientific dependency versions, install
`requirements-tested.txt` before installing the package.

## Gaia-4 example

1. Put the prepared `Gaia-4.csv` and `Gaia-4.json` in `examples/data/`, or set
   `ROMEO_GAIA4_DATA` to the directory containing them. Obtain these files
   separately from the maintainer; they are not bundled with this code release.
   Their schema and expected hashes are documented in `examples/data/README.md`.
2. Run `jupyter notebook Example.ipynb` and choose this environment's kernel.
3. Run the cells with `MODE = "prepare"` to check inputs and evaluate the model
   without fitting. Change to `"fit"` to run nested sampling, `"resume"` for an
   interrupted compatible run, or `"load"` to inspect completed results.

The example fits **one planet with no RV trend or astrometric acceleration**.
Optional switches allow one linear/quadratic RV trend and/or astrometric
acceleration. It is a usage example, not the six-model campaign comparison.
`examples/Gaia-4.config.json` contains the current priors and reference epochs;
the revised priors have not yet been used for a new scientific Gaia-4 fit.
Use a new output directory after changing inputs, priors, or model options.

`NTHREADS` counts worker processes; the example defaults to serial execution.
Its production-oriented settings use `nlive=1000`, `n_effective=5000`, and
`dlogz_init=0.01`. The last value controls the initial nested-sampling stage,
not the final error in the evidence. Runtime depends on the data and hardware.

## Conventions and outputs

- RV input epochs are full BJD TDB; ROMEO converts them to TCB.
- Prepared astrometric times are TCB days since J2017.5 (JD 2457936.875).
  Positions and errors are in mas; scan angles are in radians, north through east.
- Orbital periods use TCB days. Orbital angles use degrees. `omega` describes
  the **stellar reflex orbit**; `phi = (M + omega) mod 360` at J2017.5.
- The RV trend has its own fixed pivot in JD TCB and is `b1*dt + b2*dt**2`
  (no factor of 1/2). Astrometric acceleration uses `0.5*a*t**2`, with years.
- Uniform `cosi` gives isotropic orientations. Matching bounds on
  `sqrt(e)*cos(omega)` and `sqrt(e)*sin(omega)` invoke a normalized disk prior.

A completed fit saves portable JSON/NPZ files and a posterior summary under
`outputs/`. Use `romeo.load_results(path)` to reopen it without sampling.
The notebook derives the companion mass using an external stellar-mass
constraint, displays a parameter table, and plots RV and astrometric residuals.
Check convergence, posterior support, and residuals before interpreting a fit.

## Acknowledgments

The interface is inspired by `juliet`. The Gaia conventions and preparation
workflow were developed with reference to `gaiamock` and Caleb Lammers's
Gaia-4 example. Neither package is a fitting dependency of ROMEO.
Development, testing, and documentation were assisted by **OpenAI Codex**.
Scientific decisions, validation, and responsibility remain with the human
researchers. This acknowledgment does not designate an AI as a human author.

## License

ROMEO is distributed under the [MIT License](LICENSE).
Copyright (c) 2026 Juan Ignacio Espinoza Retamal and ROMEO contributors.
The license applies to the software and its documentation; separately supplied
observations retain their own source credits and applicable terms.
