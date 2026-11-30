# ROMEO

ROMEO fits Keplerian orbits jointly to radial velocities and Gaia along-scan
astrometry. It uses dynamic nested sampling (`dynesty`), supports multiple
planets and instrument groups, and marginalizes linear nuisance parameters
with normalized, proper priors. Optional terms include linear/quadratic RV
trends and independent astrometric accelerations in RA and Dec.

This release contains **ROMEO 0.4.0** and a **self-contained Gaia-4 example**:
all 46 final RVs, 93 real Gaia DR4 pre-release crossing averages, a saved
posterior, and an executed notebook with the four-panel summary figure.
The multi-system campaign is not included.

![Gaia-4 summary](examples/summary_Gaia-4.png)

## Installation

Use Python 3.11 (the tested version). Clone the repository, or download and
extract its ZIP, then open a terminal in the repository directory:

```bash
git clone https://github.com/jiespinozar/romeo.git
cd romeo
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[example]"
python -m ipykernel install --user --name romeo-example --display-name "Python (ROMEO example)"
jupyter notebook Example.ipynb
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.
Linux/WSL is recommended for parallel sampling. Select **Python (ROMEO example)**
in the notebook. The distribution is `romeo-astro`; the import is `import romeo`.
No LaTeX installation is required: the figure uses it when available and falls
back to Matplotlib otherwise. To match the tested scientific dependencies,
install `requirements-tested.txt` before installing the package.

## Run the example

Open [`Example.ipynb`](Example.ipynb) to see the saved outputs immediately.
**Run All** regenerates the parameter table and summary PNG from the included
posterior without running nested sampling or downloading data.

- `MODE = "example"` loads the archived fit (default).
- `MODE = "prepare"` validates the data and model only.
- `MODE = "fit"` performs a new fit with the selected configuration.
- `MODE = "resume"` resumes a compatible new-run checkpoint.
- `MODE = "load"` reopens a completed new fit from `OUT`.

The default example fits **one planet without an RV trend or astrometric
acceleration**. Optional switches enable those terms for a new fit. It does
not rerun the six-model comparison used to select the archived model.
`NTHREADS` is the number of worker processes (one by default); increase it on
Linux/WSL as appropriate. New fits use `nlive=1000`, `n_effective=5000`, and
**`dlogz_init=0.01`**. This tolerance controls the initial sampling stage, not
the final error in the evidence. Runtime depends on hardware and the model.

### Reference results and priors

The included posterior comes from the 2026-11-27 Stellar run, conditioned on
`rv_none__ast_none`, using the experimental marginalizing ROMEO 0.3.0 branch
and `dlogz_init=0.05`. **No new fit was run to prepare these notebook outputs.**
ROMEO 0.4.0 reopens that result and regenerates the table and figure; the
expected code-version notice is shown rather than hiding its provenance.

- `examples/Gaia-4.reference.config.json` contains its exact priors and is
  selected by default, so the displayed result and configured model agree.
- `examples/Gaia-4.config.json` retains the standardized 2026-11-29 priors
  for a **new fit**. These were not used to generate the archived posterior.

The notebook checks input hashes and refuses to load results with different
data, priors or model options. Use a new output directory when changing them.
A new stochastic fit need not reproduce the archived values bit-for-bit.

## Data, conventions and outputs

The bundled observations and their sources are documented in
[`examples/data/README.md`](examples/data/README.md). They include the complete
Kanodia et al. HPF/HARPS-N/FIES series and all ten adopted NEID visits, with
separate instrumental-era offsets and jitters. The Gaia measurements are
prepared **real pre-release data**, not simulated astrometry. An optional
`ROMEO_GAIA4_DATA` environment variable can point to another directory containing
the same files; it is not needed for the bundled example.

- RV epochs are full BJD TDB; ROMEO converts them to TCB.
- Astrometric times are TCB days since J2017.5 (JD 2457936.875); coordinates
  and errors are in mas, scan angles in radians measured north through east.
- Orbital periods use TCB days; angles use degrees. `omega` describes the
  **stellar reflex orbit**; `phi = (M + omega) mod 360` at J2017.5.
- RV trends use a separate fixed pivot in JD TCB and `b1*dt + b2*dt**2`,
  without a factor of one half. Astrometric acceleration uses `0.5*a*t**2`
  with years. The coefficients in RA and Dec are independent.
- Uniform `cosi` gives isotropic orientations. Matching bounds on
  `sqrt(e)*cos(omega)` and `sqrt(e)*sin(omega)` define a normalized disk prior.

Generated products go under `outputs/gaia4_minimal/`, including
`parameter_summary.csv` and **`summary_Gaia-4.png`** (600 dpi). The summary
contains phase-folded RVs, the projected orbit, RVs versus time, and the
along-scan orbit, with residuals. The plotting controls are in the notebook;
the small helper `examples/summary_plot.py` has no campaign dependencies.
Completed new fits save portable JSON/NPZ results; reopen them with
`romeo.load_results(path)`. The external stellar mass is propagated into the
companion mass. Inspect convergence, posterior support, and residuals before
interpreting a new fit.

## Acknowledgments

The interface is inspired by `juliet`. The Gaia conventions and preparation
workflow were developed with reference to `gaiamock` and `gaiamockplus`.
Neither package is a fitting dependency of ROMEO. Development, testing, and
documentation were assisted by **OpenAI Codex**. Scientific decisions,
validation, and responsibility remain with the human researchers. This
acknowledgment does not designate an AI as a human author.

## License

ROMEO and the example code are distributed under the **MIT License**; see
[`LICENSE`](LICENSE). Observations retain their original source attribution
and applicable terms; the software license does not relicense third-party data.
