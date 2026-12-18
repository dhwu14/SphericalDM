# SphericalDM: Spherical N-body simulations of cascading dark matter

SphericalDM is a standalone N-body code for evolving isolated, spherically symmetric dark matter halos in the presence of tower dark matter decays, motivated by the [Dark Dimension scenario](https://arxiv.org/abs/2205.12293) and [cascading dark matter](https://arxiv.org/abs/2209.09249).

The code retains the full six-dimensional phase space of the particles while computing gravity from the spherically averaged enclosed mass. It evolves halos using a leapfrog integrator and implements time-dependent decay rates and recoil velocities. In the equal-mass, radial-shell recoil prescription, pairs receive opposite impulses along their separation vector, conserving linear and angular momentum up to numerical precision. The code also supports the non-decaying cold dark matter (CDM) limit.

The implementation includes initial-condition generation for exponentially truncated Navarro–Frenk–White (NFW) halos using an adapted version of the isolated halo IC generator developed in [arXiv:2405.02388](https://arxiv.org/abs/2405.02388) and [arXiv:2512.00145](https://arxiv.org/abs/2512.00145), import of equal-mass HDF5 initial conditions, rotation-curve extraction, and a multistart fitting workflow for the [LITTLE THINGS](https://arxiv.org/abs/1502.01281) dwarf galaxies. The spherical approximation is intended for radial observables of isolated halos, rather than general cosmological or hydrodynamical simulations.

## Getting started

### Requirements

- C11 compiler and Make
- Python 3 with NumPy, SciPy, pandas, h5py, matplotlib and tqdm

### Build

Clone the repository and run from the repository root:

```bash
git clone https://github.com/dhwu14/SphericalDM.git
cd SphericalDM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make
./SphericalDM --help
```

### Example KKDDM run

Generate an equal-mass NFW halo and evolve it with the radial-shell recoil prescription. The following is a small, illustrative run using a supplied halo starting point, not a fitted cosmology or a resolution-converged calculation:

```bash
python softiso_ic.py --galaxies DDO_70 --n 10000 \
    --out examples_output/ic.json --cache examples_output/ics

python run.py --ic-config examples_output/ic.json --galaxies DDO_70 \
    --v0 30 --tau-physical 47.95 --jobs 1 \
    --start 1.16 --end 1.26 --out examples_output/kkddm
```

For a CDM comparison, reuse the same initial conditions and numerical settings with `--v0 0` and a different output directory:

```bash
python run.py --ic-config examples_output/ic.json --galaxies DDO_70 \
    --v0 0 --tau-physical 47.95 --jobs 1 \
    --start 1.16 --end 1.26 --out examples_output/cdm
```

The example uses a shortened cosmic-time interval (Gyr). To evolve to the present, set `--end 13.7` and increase the particle count as required by convergence tests. The number supplied to `--n` in `softiso_ic.py` is the total sampled particle count, not the number enclosed within the virial radius. For radial-shell recoil, use imported or generated HDF5 ICs as above. We also supply a built-in antipodal IC branch of the C solver which is a separate approximation.

The output includes radial mass and circular-velocity profiles (`*_profile.csv`), time-dependent diagnostics (`*_diagnostics.csv`), sorted particle radii (`*_final_radial.bin`) and run metadata (`*.json`).

### Decay parameters

The present-day kick velocity is specified in km/s. The time-dependent prescription uses

$$v_{\rm kick}(t)=v_{\rm kick,0}(t/t_0)^{1/7},\qquad T(t)=T_0(t/t_0).$$

`run.py --tau-physical` takes the physical number-averaged lifetime in Gyr. `--tau-mass` instead takes the physical mass-averaged lifetime, and `--tau-sim` takes the simulation trigger lifetime directly. The conversion used by the code is $T_0=2(0.5290674703636)\tau_0\simeq1.05813\tau_0$. The low-level C option `--tau` takes $T_0$, not the physical lifetime. In the fitting driver, `--tau` instead denotes the physical lifetime in units of $t_0=13.7$ Gyr.

The initial radial-shell width is 40 pc by default (`--shell-width-kpc 0.04`). If no other particle occupies that aligned shell, adjacent dyadic shells are merged until a partner exists. This is a restriction on radial coordinates, not on the three-dimensional separation. The default central recoil uses a randomly chosen sign along the pair separation. The alternative `--kick-direction isotropic` conserves linear momentum but generally not angular momentum. A separate convergence study is needed for changes in the recoil prescription, particle count, force mesh and timestep.

### Fitting rotation curves

Download the public DM-only rotation curves from the [VizieR catalogue J/AJ/149/180](https://cdsarc.cds.unistra.fr/viz-bin/cat/J/AJ/149/180):

```bash
python fetch_catalogue.py
```

The downloader converts the normalized radii and velocities in the `rotdm` table to kpc and km/s. Alternatively, supply a downloaded VizieR TSV with `--rotdm path/to/rotdm.tsv`. Custom observations can be supplied to `profile_slice.py init --obs DIRECTORY` as one CSV per galaxy with columns `r_kpc,v_kms,sigma_kms`.

Initialize a fixed-lifetime scan. For example, the following generates three tasks for one dwarf galaxy:

```bash
python profile_slice.py init --out profiles/example \
    --galaxies DDO_70 --v 20 30 40 --tau 3.5
```

Each task independently fits the initial halo mass and concentration by evolving the halo to the final time. The default two-stage search uses 100,000 and 1,000,000 total particles, respectively, with multiple starting points and independent fine-stage realizations. The halo parameters in `halo_parameters.py` are starting guesses only; previous likelihoods and best-fit decay results are not supplied. The default scan covers eight galaxies and twelve kick velocities. The WLM observations are restricted to 3 kpc by default (`--wlm-rmax`). Use `--help` for all numerical and selection options.

```bash
python profile_slice.py worker --out profiles/example --task 0 --workers 1
```

After all tasks finish:

```bash
python profile_slice.py collect --out profiles/example
python plot_slice.py --out profiles/example
```

The collector computes an analytic NFW baseline from the same retained observations. It reports per-galaxy and joint chi-squared values, completion status and convergence diagnostics. The NFW baseline includes the limiting $V\propto\sqrt{r}$ solution and is not restricted to the bounded initial-condition parameter search. Inspect numerical and optimizer flags before interpreting the likelihood. A local quadratic diagnostic can be requested using `--fit-window LOW HIGH`; it requires sufficient unflagged points around a bracketed minimum.

### Validation

```bash
make test
python validate_solver.py --out validation_local --n 2000 --duration 0.01
```

The first command checks adaptive shell selection. The second compares the optimized force implementation to the reference-force branch for both recoil directions, using identical initial conditions and random seeds, and checks central-recoil momentum conservation. These are short numerical regression tests, not validation of production-resolution likelihoods or of agreement with a general-purpose N-body code.

## Acknowledgments

For analyses using the LITTLE THINGS observations, please also cite the original survey and the rotation-curve and mass-model catalogue:

- D. A. Hunter et al., *LITTLE THINGS*, Astron. J. **144**, 134 (2012), [arXiv:1208.5834](https://arxiv.org/abs/1208.5834).
- S.-H. Oh et al., *High-resolution mass models of dwarf galaxies from LITTLE THINGS*, Astron. J. **149**, 180 (2015), [arXiv:1502.01281](https://arxiv.org/abs/1502.01281).

We thank Vinh Tran for providing the isolated halo initial-condition generator, which has been adapted for use in SphericalDM. For the implementation and application of these initial conditions, we refer to:

- V. Tran et al., *Gravothermal catastrophe in resonant self-interacting dark matter models*, Phys. Rev. D **110**, 043048 (2024), [arXiv:2405.02388](https://arxiv.org/abs/2405.02388).
- V. Tran et al., *Role of prompt cusps in driving the core collapse of self-interacting dark matter halos*, Phys. Rev. D **113**, 083030 (2026), [arXiv:2512.00145](https://arxiv.org/abs/2512.00145).

## Citation

If you use this code or its results in your research, please cite our paper:

- David Fulcher, Georges Obied, Cumrun Vafa, David H. Wu, and Oliver Zier, *The Core-Cusp Problem and the Cascading Dark Matter Tower* (2026)

### Authors

- [David H. Wu](mailto:davidhzwu@gmail.com)
- David Fulcher
- Georges Obied
- Cumrun Vafa
- Oliver Zier
