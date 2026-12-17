# enzo_model_code

Python research code for making **mock integral field unit (IFU) observations** of simulated disk galaxies. It takes young star particles from [Enzo](https://enzo-project.org/) isolated-galaxy simulations (the Goldbaum et al. 2015/2016 runs), models each as an HII region using a MAPPINGS photoionisation grid with a chosen metallicity gradient, and builds position-position-velocity (PPV) cubes. The cubes can be convolved with a telescope PSF, rebinned, given realistic noise, fitted spaxel by spaxel, and turned into emission-line maps and **metallicity gradients**. This makes it possible to study how spatial resolution, spectral resolution, S/N and inclination bias observed metallicity gradients.

The repository also includes code to compare these results with observed surveys (MaNGA, SAMI, CALIFA, TYPHOON) and to correct their gradients, plus helper scripts for running large parameter sweeps on HPC clusters (raijin/gadi at NCI, avatar at ANU).

**Author:** Ayan Acharyya (2017–2020)

---

## Contents

- [Requirements](#requirements)
- [Repository structure](#repository-structure)
- [Pipeline overview](#pipeline-overview)
- [Scripts](#scripts)
- [Command-line options of `plotobservables.py`](#command-line-options-of-plotobservablespy)
- [Usage examples](#usage-examples)
- [HPC job scripts](#hpc-job-scripts)
- [Notes](#notes)

---

## Requirements

Most scripts are written for **Python 2** (they use `print` statements and `execfile`). `plotobservables_py3.py` and `mpi4py_test_py3.py` are Python 3 ports.

Third-party packages used by the scripts:

- `numpy`, `scipy`, `matplotlib`, `pandas`, `astropy`
- `mpi4py` (and an MPI installation with `mpirun`) for the `parallel_*.py` workers
- `yt` (reading Enzo snapshots in `filterstars.py` and `plot.py`)
- `uncertainties`, `seaborn`, `h5py`, `tqdm`
- Occasionally used: `pydot` (`flowchart.py`), `requests` / `bs4`, `lsst` (only `ds9_int_trial.py`), `galanyl` (`movietry.py`)

Several scripts also import Ayan's own modules from other repositories, which they add to `sys.path`:

- `splot_util` from `~/Work/astro/ayan_codes/mageproject/ayan/`
- `rungrid` and related code from `~/Work/astro/ayan_codes/HIIgrid/` (the MAPPINGS HII-region grid used by `lookup.py`)

Many input and output locations are hard-coded relative to `$HOME`. Examples include `~/models/emissionlist*/`, `~/Mappings/lab/targetlines.txt`, `~/Desktop/bpt/` and `~/Desktop/bpt_contsub_contu_rms/`, along with cluster paths such as `/avatar/acharyya/enzo_models/` and `/short/ek9/axa100/`. Adjust these for your own setup.

---

## Repository structure

```
enzo_model_code/
├── plotobservables.py          # main driver: PPV cubes -> maps -> metallicity gradients
├── plotobservables_py3.py      # Python 3 version of the driver
├── parallel_*.py               # MPI workers called by plotobservables.py
├── filterstars.py / get_radii.py / lookup.py   # star particles -> HII-region emission lists
├── loopcall_*.py               # parameter-sweep wrappers around plotobservables.py
├── submit_multiple_*.py        # generate and submit PBS jobs for the loopcall scripts
├── jobscript_*.sh, jobscript_template_*.txt    # PBS job scripts / templates
├── plot_*.py, manga_*.py, reproduce_manga_gradient.py   # analysis & plotting
├── test_*.py, analytic_convolve.py, ...         # tests and one-off utilities
├── met_grad_Om=*_D16_*.txt     # example output tables of fitted metallicity gradients
└── README                      # original short note (typical command)
```

---

## Pipeline overview

1. **Get young stars.** `filterstars.py` reads an Enzo snapshot with `yt` and selects young (< 5 Myr) star particles and their properties.
2. **Build HII regions.** `get_radii.py` computes HII-region radii around these particles and can merge regions closer than `--mergeHII` kpc. `lookup.py` then assigns each region a metallicity from the chosen gradient and interpolates the MAPPINGS grid to get emission-line fluxes. This produces an *emission list* (`~/models/emissionlist<outtag>/emissionlist_<file>_Om<Om>.txt`).
3. **Make the PPV cube.** `plotobservables.py --ppv` (or any other mode, when no cube exists yet) builds the cube from the emission list. It uses the MPI workers `parallel_convolve.py` (PSF convolution), `parallel_makeobs.py` (noise, exposure time, saturation) and `parallel_rebin.py`.
4. **Fit the spectra.** `parallel_fitting.py` fits the emission lines in every spaxel, giving fitted line-map cubes and error cubes.
5. **Analyse.** `plotobservables.py --met / --map / --bptpix / --sfr / --vdisp_map` turns the fitted cubes into emission-line maps, BPT diagrams, SFR maps and metallicity gradients (Dopita et al. 2016 diagnostic by default, Kewley & Dopita 2002 with `--useKD`). The gradients are appended to `met_grad_*.txt` tables, which `plot_met_gradient.py` / `plot_heatmap.py` analyse.

---

## Scripts

### Core pipeline

| Script | Description |
|---|---|
| `plotobservables.py` | Main "observables generating tool". It makes PPV cubes from the HII-region emission lists, convolves them, adds noise, fits them, and produces emission/velocity-dispersion/SFR maps, BPT diagrams and metallicity gradients. See [options](#command-line-options-of-plotobservablespy). |
| `plotobservables_py3.py` | Python 3 port of `plotobservables.py` with nearly the same options (lacks `--fitmajoraxis`). |
| `parallel_convolve.py` | Takes a PPV cube and convolves each spectral slice with the PSF kernel in parallel (MPI), then writes the convolved cube. |
| `parallel_makeobs.py` | Takes an intermediate PPV cube and adds noise and/or saturation limits to every spectral slice in parallel (MPI). |
| `parallel_rebin.py` | MPI worker that processes each spectral slice of a PPV cube in parallel for rebinning; `plotobservables.py` calls it when emulating Henry's method (`--emulate_henry`). |
| `parallel_fitting.py` | Takes a final PPV cube and fits the spectra of every spaxel in parallel (MPI). It writes the fitted line-map cube, error cube and velocity-dispersion cubes. |
| `filterstars.py` | Filters young (< 5 Myr) star particles and their properties out of an Enzo simulation (uses `yt`). |
| `get_radii.py` | Computes radii of HII regions around the young star particles and can merge HII regions within `--mergeHII` kpc. |
| `lookup.py` | Computes HII-region emission-line fluxes for a given metallicity gradient by interpolating the MAPPINGS grid. It also makes diagnostic plots (phase space, metallicity in/out, luminosity maps). |
| `fixppvfit.py` | Fits and inspects the spectrum of a single spaxel (`X`, `Y`) of a PPV cube. Used with `plotobservables.py --fixfit/--fixcont`. |
| `getppv.py` | Interactive viewer for PPV or map cubes: animates through wavelength slices, plots spectra at a pixel and plots line-ratio maps. |
| `make_AO_PSF.py` | Generates an analytic PSF for AO-assisted observations on Keck/OSIRIS, following K. Glazebrook's prescription. |

### Parameter sweeps and job submission

| Script | Description |
|---|---|
| `loopcall_fixednoise.py` | Calls `plotobservables.py` in a loop over Omega, metallicity gradient, spatial resolution and fixed-noise level, to automate making noisy cubes and fitting gradients. |
| `loopcall_fixednoise_full.py` | Variant of the above covering the full set of parameters. |
| `loopcall_fixednoise_newres.py` | Variant for a new set of spatial resolutions. |
| `loopcall_fixednoise_oneOm.py` | Variant for a single Omega value. |
| `loopcall_nonoise.py` | Same kind of loop for the no-noise case, with resume-from-last-run tracking. |
| `loopcall_nonoise_newres.py` | No-noise loop for the new set of resolutions. |
| `loopcall_prettyplots.py` | Calls `plotobservables.py` / `getppv.py` in a loop to make the figures for the paper. |
| `make_inc_movie.py` | Runs `plotobservables.py` over a range of inclinations (0–90 deg) to make a movie of how inclination affects the Enzo galaxy. |
| `submit_multiple_jobs.py` | Writes PBS job scripts from `jobscript_template_<machine>.txt` and submits one job per noise realisation (`--start` … `--stop`). |
| `submit_multiple_moving_jobs.py` | Writes and submits copy-queue jobs (from `jobscript_template_gadi_moving.txt`) that tar the output cubes, move them to mass data storage (`mdss`) and can delete the originals. |
| `dlscript.py` | Downloads Goldbaum Enzo snapshots from hub.yt, unpacks them, and runs `filterstars.py`, `vreshalpha.py` and `plot_vreshalpha.py` on them. |

### Analysis and plotting

| Script | Description |
|---|---|
| `plot_met_gradient.py` | Plots trends in the apparent metallicity gradient and its scatter as telescope properties vary. It also parameterises/fits these trends; `manga_gradient.py` imports it. |
| `plot_heatmap.py` | Plots a heat map of how reliable the apparent metallicity gradient is as spatial resolution and SNR vary. |
| `emulate_henry_plotmet.py` | Plots trends in the apparent metallicity gradient using Henry's method, as telescope properties vary. |
| `plot_histogram_h2r.py` | Computes and plots HII-region statistics of the Enzo simulations (sizes, densities, pressures, PDFs, face-on/edge-on views), with optional merging. |
| `manga_gradient.py` | Measures log(O/H) gradients for publicly released MaNGA galaxies, as well as SAMI/CALIFA samples. Applies resolution corrections and makes many plots (KDE, binned, scatter, 1-D histograms). |
| `manga_emission_map.py` | Early helper for MaNGA log(O/H) gradient measurement / emission maps. |
| `plot_manga_map.py` | Plots MaNGA emission-line maps and measures the SNR at the scale length. |
| `plot_sami_map.py` | Plots SAMI emission-line maps (fluxes, ratios) with radial annuli. |
| `reproduce_manga_gradient.py` | Reproduces the metallicity-gradient plots of Belfiore+17 and Mingozzi+20 from MaNGA Pipe3D results. |
| `plot_observed_profile.py` | Fits and compares radial line profiles and metallicity profiles of observed galaxies. Pass `sami` or `typhoon` (default) as the first argument. |
| `plot_SBcont.py` | Plots the Starburst99 continuum spectrum with emission lines from the target line list. |
| `plotnoise.py` | Replots SAMI noise spectra. |
| `flowchart.py` | Generates a flowchart of the pipeline using `pydot`. |

### Tests and small utilities

| Script | Description |
|---|---|
| `analytic_convolve.py` | Analytically tests how convolution affects metallicity gradients (D16 and KD02 diagnostics). |
| `test_convolve.py` | Tests convolution and rebinning. |
| `test_interpolation.py` | Tests the interpolation scheme used to compute HII-region fluxes from the MAPPINGS grid. |
| `test_kernel_mode.py` | Finds the best discretisation mode for Gaussian kernels at small pixel scales. |
| `check_grid.py` | Checks the HII-region model grid: how line ratios depend on metallicity. |
| `change_PPV_units.py` | Rescales the units of all PPV cubes in a folder (ergs/s to ergs/s/pc^2). |
| `display_mpi_distribution.py` | Test code showing how work is distributed across cores with MPI. |
| `mpi4py_test.py`, `mpi4py_test_py3.py` | Simple `mpi4py` timing tests (by Christoph Federrath), Python 2 and 3. |
| `npercell.py` | Counts star particles per grid cell from a parameter list. |
| `plothalpha.py` | Early script: makes an H-alpha map from star particles using Starburst99 ionising-photon output. |
| `vreshalpha.py` | Early script: builds a velocity-resolved H-alpha cube from star particles. |
| `plot_vreshalpha.py` | Plots velocity slices and pixel spectra from the `vreshalpha.py` output. |
| `plotspectrum.py` | Plots a Starburst99 spectrum. |
| `plot.py` | `yt` particle plots of young stars (runs `filterstars.py` first). |
| `movietry.py` | Attempt at a Toomre-Q movie from galaxy snapshots (uses `galanyl`). |
| `ds9_int_trial.py` | Trial of LSST's DS9 interface (based on LSST Data Management code). |

### Data files

- `met_grad_Om=0.5_D16_exp_scaled_fixed_noise_binto2_fitupto3.0.txt`, `met_grad_Om=-99_D16_exp_scaled_fixed_noise_binto2_fitupto3.0.txt`: example tables of fitted metallicity gradients produced by `plotobservables.py --met --calcgradient`. Each row records the simulation, telescope spatial/spectral resolution, noise, fitted slope/intercept with uncertainties, exposure time and realisation. `Om=-99` means a radially varying Omega (see `lookup.getOmega`).
- `README`: the original short note with the typical command (reproduced below).

---

## Command-line options of `plotobservables.py`

Options are parsed with `argparse` inside `if __name__ == '__main__':`, using `parse_known_args`. argparse accepts unambiguous prefixes, e.g. `--calc` for `--calcgradient` and `--multi` for `--multi_realisation`. Defaults below are the values set in the code when an option is not given.

### What to do (task selection)

| Option | Effect |
|---|---|
| `--ppv` | Only create the PPV cube. |
| `--met` | Compute the metallicity map and radial gradient (D16 by default). |
| `--map` | Plot the emission-line map of `--line`. |
| `--vdisp_map` | Plot the velocity-dispersion map. |
| `--sfr` | Plot SFR maps (true vs. H-alpha derived). |
| `--bptpix` | Pixel-wise BPT diagram. |
| `--plotspec` | Plot the spectrum at pixel (`--X`, `--Y`). |
| `--plotintegmap` | Plot the integrated map. |
| `--fixfit`, `--fixcont` | Inspect/redo the line or continuum fit at one spaxel. |
| `--get_scale_length` | Compute the disk scale length. |
| `--inspect` | Show diagnostic maps alongside `--met`. |
| `--calcgradient` | Fit and write the metallicity gradient to the `met_grad_*.txt` file. |
| `--emulate_henry` | Emulate Henry's procedure (masks DIG via SII/Ha; optional `--target_res` in pc). |

### Simulation and physical setup

| Option | Default | Meaning |
|---|---|---|
| `--file` | `DD0600_lgf` | Simulation snapshot to use (`DD0600` = fiducial gas fraction, `DD0600_lgf` = low gas fraction). |
| `--Om` | `0.5` | Omega (HII-region model parameter). Negative values, e.g. `-99`, mean radially varying Omega. |
| `--Zgrad` | none (flat, 12+log(O/H) = 8.77) | `logOHcen,logOHgrad`: central metallicity and gradient (dex/kpc) painted onto the HII regions. |
| `--vdisp_grad` | none | `vdisp_cen,vdisp_grad`: velocity-dispersion gradient. |
| `--mergeHII` | none | Merge HII regions closer than this (kpc), e.g. `0.04`. |
| `--oneHII` | none | Use only the HII region with this serial number (test case). |
| `--galsize` | `30` | Size of the field (kpc). |
| `--center` | `0.5*1310.72` | Galaxy centre in simulation units. |
| `--res` | `0.02` | Input (simulation) resolution for building the PPV cube (kpc). |
| `--z` | `0.013` | Redshift of the mock object. |
| `--scale_length` | `4` | Disk scale length (kpc). |
| `--xcenter_offset`, `--ycenter_offset` | `0` | Offset of galaxy centre from the field centre (kpc). |
| `--inc` | none | Inclination angle in degrees (galaxy is inclined before making the cube; used by `make_inc_movie.py`). |
| `--outtag` | long default MAPPINGS-grid tag | Tag identifying the emission-list directory. |

### Spectral setup

| Option | Default | Meaning |
|---|---|---|
| `--wmin`, `--wmax` | start/end of line list | Wavelength range of the PPV cube (Å). |
| `--branch` | – | Name of the spectral branch (e.g. `blue`). |
| `--mergespec` | – | Combine several branches: `name,wmin,wmax,name,wmin,wmax,...` (e.g. `blue,3680,3780,,6400,6782.674`). |
| `--vres` | `30` | Instrumental velocity resolution (km/s). |
| `--spec_smear` | off | Apply spectral smearing to the instrumental resolution. |
| `--vdisp` | `15` | Velocity dispersion added to emission lines (km/s). |
| `--vdel` | `100` | Velocity range around each line sampled at higher resolution (km/s). |
| `--nhr` | `100` | Number of bins resolving ±5σ around emission lines. |
| `--nbin` | `1000` | Number of bins for the continuum. |
| `--nres` | `10` | Spectral resolution elements on each side included when fitting a line group. |
| `--vmask` | `100` | Velocity width masked around nebular lines before continuum fitting (km/s). |
| `--contsub` | off | Continuum-subtract before fitting. |
| `--line` | `H6562` | Emission line used for maps. |

### Telescope, PSF and resampling

| Option | Default | Meaning |
|---|---|---|
| `--arc` | `0.5` | Telescope spatial resolution (arcsec). A negative value means the no-convolution limit. |
| `--smooth` | off | Convolve the cube with the PSF. |
| `--ker` | `moff` | Convolution kernel (Moffat by default). |
| `--parm` | – | Comma-separated smoothing parameters. |
| `--strehl` | `0.1` | Strehl ratio for AO-assisted PSF. |
| `--ppb` | `6` | Pixels per beam. |
| `--binto` | – | Resample the convolved cube to this many pixels per beam. |
| `--rad` | `5` | Telescope mirror radius (m). |
| `--emulate_sami_fov` | off | Emulate the SAMI field of view. |
| `--target_res` | – | Target resolution (pc) for `--emulate_henry`. |

### Noise and exposure

| Option | Default | Meaning |
|---|---|---|
| `--addnoise` | off | Add noise to the cube. |
| `--fixed_noise` | – | Use a fixed noise level (e.g. `8`). |
| `--fixed_SNR` | – | Use a fixed SNR in `makenoisy()`. |
| `--scale_SNR` | `1` | Fine-tuning factor dividing `fixed_SNR`/`fixed_noise`. |
| `--exptime` | – | Absolute exposure time (s). |
| `--scale_exptime` | `1200` | Exposure time (s) for 1"/30 km/s resolution, scaled with resolution. |
| `--scale_exp_SNR` | – | Alternative scaling: exposure time = 1200 × this. |
| `--noskynoise` | off | Do not add sky noise. |
| `--gain` | `1.5` | Detector gain. |
| `--epp` | `0.5` | Electrons per photon (throughput). |
| `--multi_realisation` | – | Noise-realisation index (random seed). |
| `--snr` | none | SNR cut applied to fitted lines. |

### Gradient fitting

| Option | Default | Meaning |
|---|---|---|
| `--useKD` | off | Use the Kewley & Dopita 2002 (N2O2) diagnostic instead of Dopita+16. |
| `--fitupto` | – | Fit the gradient only out to this many scale lengths. |
| `--fitmajoraxis` | – | Fit along the major axis (only in `plotobservables.py`). |
| `--binback`, `--showbin`, `--fitbin` | off | Radial-binning options for the gradient fit. |
| `--noweight` | off | Unweighted fit. |
| `--nooutlier` | off | Drop HII regions outside the D16 model pressure range. |
| `--choice` | – | Colour-coding of the metallicity-gradient plot. |

### Plotting and output

| Option | Meaning |
|---|---|
| `--path` | Output directory (default `~/Desktop/bpt/`). |
| `--outfile` | Output log file (default derived from the cube name). |
| `--saveplot`, `--hide`, `--keepprev` | Save plots, close them at the end, or keep earlier figures open. |
| `--cmin`, `--cmax`, `--snr_cmin`, `--snr_cmax`, `--vdisp_cmin`, `--vdisp_cmax` | Colour-bar limits. |
| `--snrmap`, `--snrhist`, `--showerr`, `--showfit`, `--showcoord`, `--show_annulus`, `--inset`, `--add_text_to_plot` | Extra diagnostic plots/annotations. |
| `--X`, `--Y` | Pixel at which to extract a spectrum. |
| `--clobber` | Overwrite existing files. |
| `--nocreate` | Do not create missing cubes; exit instead. |
| `--nowrite`, `--silent`, `--toscreen`, `--debug` | Output and verbosity control (`--debug` implies `--toscreen --calcgradient --nowrite`). |
| `--ncores` | Number of cores for the MPI parallel parts (default: half of the available CPUs). |
| `--which_mpirun` | `mpirun` executable (default `mpirun`). |

Other flags in the parser (`--gridoverlay`, `--annotategrid`, `--theory`, `--maketheory`, `--getmap`, `--savecube`, `--basic`, `--correct_old_units`, `--plot_1dkernel`, `--fit_line_profiles`, `--nomap`, `--const`) are specialised or legacy options; see the source for details.

### Options of other scripts (summary)

- **`filterstars.py`, `get_radii.py`, `lookup.py`**: `--file`, `--Om`, `--diag` (e.g. `D16`), `--logOHgrad`, `--mergeHII`, `--outpath`, `--fontsize`, plus plotting/output flags `--plot_metgrad`, `--plot_Zinout`, `--plot_hist`, `--plot_lummap`, `--write_file`, `--saveplot`, `--clobber`, `--keep`. `lookup.py` adds `--plot_phase_space`, `--mergeOmega`, `--use_RGI`, `--xratio`, `--yratio`, etc.
- **`plot_histogram_h2r.py`**: `--file`, `--Om`, `--Zgrad`, `--diag`, `--mergeHII`, `--res`, `--arc`, and PDF/radius plotting flags (`--plot_cmfpdf`, `--plot_denpdf`, `--plot_presspdf`, `--plot_stromradius`, …).
- **`getppv.py`**: `--path`, `--line`, `--X`, `--Y`, `--wmin`, `--wmax`, `--cmin`, `--cmax`, `--plotmap`, `--plotspec`, `--plotratio`, `--mapcube`, `--noanim`, `--pause`.
- **`manga_gradient.py`**: `--sample` (`manga`, `sami_pipe3d`, `califa`, `all`), `--xcol`, `--ycol`, `--colorby_col`, `--binby_col`, `--clipby_col`/`--clip_below`/`--clip_above`, `--style`, `--nbins`, `--mangadr`, fitting flags (`--fit_1var`, `--fit_knee`, `--analytic`, `--doMC`) and plotting flags (`--plot_kde`, `--plot_scatter`, `--plot_1Dhist`, `--overplot`, `--savefig`, …).
- **`plot_manga_map.py`**: `--id`, `--line`, `--cmin`, `--cmax`, `--plot_snr`, `--snr_cmin`, `--snr_cmax`, `--psf`, `--all_gal`, `--savefig`, `--clobber`.
- **`reproduce_manga_gradient.py`**: `--infile`, `--xcol`, `--ycol`, `--yunit`, `--diagnostic_arr`, `--clipby_col`, `--noweights`, `--savefig`.
- **`loopcall_*.py`**: `--machine` (`avatar`/`raijin`/`gadi`, default `raijin`), `--gf` (`LG` low gas fraction [default] or `FG` fiducial), `--multi` (noise realisation, 0 = no noise), `--mergeHII`, `--runbig`, `--fitupto`, `--prefix`, `--test`, `--toscreen`, `--nonewcube`.
- **`submit_multiple_jobs.py`**: `--machine`, `--queue`, `--proj` (default `ek9`), `--gf`, `--start`/`--stop` (realisation range, default 0–10), `--mergeHII`, `--prefix`, `--loopcallfilesuffix`, `--fitupto`, `--test`, `--toscreen`, `--nonewcube`.
- **`submit_multiple_moving_jobs.py`**: `--machine` (default `gadi`), `--gf`, `--arc`, `--proj`, `--start`, `--stop`, `--target_dir`, `--tar`, `--mergeHII`, `--delfiles`, `--onlydel`, `--dontmaketar`, `--dontdeletefilelist`, `--ignoretar`, `--clobbertar`, `--test`.
- **`make_inc_movie.py`**: `--machine`, `--gf`, `--Om`, `--arc`, `--logOHgrad`, `--mergeHII`, `--fixed_noise`, `--snr_thresh`, `--fitmajoraxis`, `--test`, `--toscreen`, `--clobber`.

---

## Usage examples

### Typical command to generate the latest PPV cubes

This is the command from the original `README`:

```bash
python ~/Work/astro/ayan_codes/enzo_model_code/plotobservables.py --addnoise --contsub --smooth --spec_smear --res 0.04 --binto 4 --vres 30 --wmin 6400 --Zgrad 8.77,-0.1 --met --fixed_noise 8 --calc --hide --scale_exptime 1200000 --arc 4.0 --file DD0600_lgf --ncores 83 --multi 1 --path /avatar/acharyya/enzo_models/ppvcubes_fixednoise_contsub_conturms/
```

Change `--arc`, `--vres`, `--fixed_noise`, `--ncores` and `--path` as needed.

### Building HII-region emission lists (from the script headers)

```python
ipython> run filterstars.py --file DD0600_lgf --Om 0.5 --diag D16 --logOHgrad -0.1 --plot_metgrad --write_file --saveplot --mergeHII 0.04
ipython> run get_radii.py   --file DD0600_lgf --Om 0.5 --diag D16 --logOHgrad -0.1 --plot_metgrad --write_file --saveplot --mergeHII 0.04
ipython> run lookup.py      --file DD0600_lgf --Om 0.5 --diag D16 --logOHgrad -0.1 --plot_metgrad --write_file --saveplot --mergeHII 0.04
ipython> run plot_histogram_h2r.py --file DD0600_lgf --Om 0.5 --Zgrad 8.77,-0.1 --diag D16 --plot_metgrad --write_file --saveplot --mergeHII 0.04
```

### Parameter sweeps and job submission

```bash
# submit noise realisations 2-5 for the low-gas-fraction run on raijin
python ~/Work/astro/ayan_codes/enzo_model_code/submit_multiple_jobs.py --machine raijin --q small --gf LG --start 2 --stop 5 --mergeHII 0.04

# move output cubes to mass data storage (test mode)
python ~/Work/astro/ayan_codes/enzo_model_code/submit_multiple_moving_jobs.py --mergeHII --gf FG --test

# run a loop directly (as in jobscript_LG_r0.sh)
python loopcall_nonoise.py --multi 0 --mergeHII 0.04 --machine raijin --gf LG

# inclination movie (as in jobscript_loop_make_inc_movie.sh)
python make_inc_movie.py --gf FG --mergeHII 0.04 --Om 0.5 --arc 2.0 --machine gadi --toscreen --fitmajoraxis 3
```

### Observational comparison

```python
# MaNGA emission-line and SNR maps
run plot_manga_map --id 10001-12701 --cmin -18 --cmax -16 --plot_snr --snr_cmin 0 --snr_cmax 30 --line NII6584 --savefig --clobber

# corrected metallicity gradients vs. stellar mass (also with --sample sami_pipe3d / califa / all)
run manga_gradient.py --sample manga --fixed_noise 1e300 --fit_1var --omit --xcol log_mass --fit_knee --equal_xbins --clobber --rel_err --userawfile --plot_kde --style binned --nbins 1 --analytic --ycol dex/re --overplot --savefig --makebintable --makefulltable

# gradients vs. scale length / PSF
run manga_gradient.py --sample manga --fixed_noise 1e300 --fit_1var --omit --xcol rs/PSF --fit_knee --equal_xbins --clobber --rel_err --userawfile --plot_kde --style scatter --nbins 1 --analytic --overplot --showbins --showarrows --savefig
```

More example calls are in the header of `manga_gradient.py`.

---

## HPC job scripts

These are PBS job scripts for the NCI **raijin** and **gadi** clusters (project `ek9`/`jh2`) and the **avatar** cluster at ANU:

| File | Purpose |
|---|---|
| `jobscript_template_raijin.txt`, `jobscript_template_gadi.txt`, `jobscript_template_avatar.txt` | Templates that `submit_multiple_jobs.py` fills in (placeholders such as `run_name`, `ncores`, `memory`, `nhours`, `qname`, `workdir`, `callfile`, `real`, `mname`, `gfname`). Each runs a `loopcall_*.py` script and logs `top`. |
| `jobscript_template_gadi_moving.txt` | Copy-queue template used by `submit_multiple_moving_jobs.py` to tar outputs and `mdss put` them. |
| `jobscript_LG_r0.sh` | Runs `loopcall_nonoise.py` (realisation 0, low gas fraction) on raijin. |
| `jobscript_newPSF_LG_r0.sh` | Same as above in `--test` mode under project `jh2`. |
| `jobscript_bigjob_raijin.sh` | One large job running many `loopcall_nonoise.py` / `loopcall_fixednoise.py` realisations at once (FG run). |
| `jobscript_loop_make_inc_movie.sh` | Runs `make_inc_movie.py` on gadi. |
| `jobscript_move_to_g.sh` | `rsync`s PPV cubes from `/short` to `/g/data`. |

Edit the project code, paths and e-mail address before using them.

---

## Notes

- This is research code under active development during the author's PhD. Many paths, parameter grids (e.g. `arc_arr`, `logOHgrad_arr`, `fixed_noise_arr` in the `loopcall_*.py` scripts) and machine names are hard-coded and need editing to run elsewhere.
- Running `plotobservables.py` with no arguments prints an example call and the defaults it is using.
- Output file names encode the run parameters (resolution, Omega, gradient, noise, exposure time, realisation, etc.), and the code reuses an existing file unless `--clobber` is given.
- `.pyc` files and the `.idea/` folder in the directory are not part of the source.

> **Note on this README:** it was written from the author's local working copy. Some of the scripts and job files it describes (e.g. `plotobservables_py3.py`, `mpi4py_test_py3.py`, the `manga_*`/`plot_manga_map.py`/`plot_sami_map.py` scripts, `reproduce_manga_gradient.py`, `make_inc_movie.py`, `submit_multiple_moving_jobs.py`, `test_*.py`, the newer `loopcall_*` variants and most `jobscript_*.sh` files) may not yet be committed to this repository.
