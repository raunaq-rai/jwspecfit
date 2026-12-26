# Changelog

This project does not yet follow a formal release schedule. Key
additions are listed below in reverse chronological order. Commit
history on GitHub is the authoritative source.

## Unreleased

### Continuum line masks in velocity, plus an absorbed-flux check (changes results)

- `fit_continuum` masked a line only within max(3σ_inst, 20 Å), and only
  where it was 2.5σ above the continuum. At low S/N, line wings beyond that
  window were smoothed into the continuum as a hump under the line. On the
  faint UV composite this hump was +0.28 at Hα (2.4σ).
- Each line is now masked within ±max(v λ/c, n σ_inst):
  - 600 km/s and 5σ_inst by default;
  - 1500 km/s and 8σ_inst for strong lines (`STRONG_LINES`).

  The settings are `mask_kms=`, `mask_kms_strong=` and `mask_kms_lines=`
  (per line). The masked gaps are filled linearly between the medians of
  the pixels on each side, and the filters then run on the full grid. The
  polynomial path uses the same windows. `line_mask_nsigma` now defaults
  to 5 (was 6).
- New absorbed-flux check, for fits that estimate the continuum
  internally:
  - The fitted model is put on a flat continuum, and the continuum is
    re-estimated with the same settings.
  - The excess is integrated over ±3σ of each line and stored as
    `absorbed_frac` per line, `result.continuum_check` and in the npz.
  - If a line with S/N > 3 loses more than `max_absorbed_frac` (default
    1%), a warning is logged. With `auto_widen=True` (the default), that
    line's mask is widened ×1.5, up to 3 times.
  - In `jwspecmcmc`, the widening is decided on a least-squares pre-fit,
    and the check is then run on the posterior-median model.
  - With broad components (`fit_with_broad` in both packages), the check
    runs on the selected model. Widening repeats the whole BIC selection
    on the new continuum, because the continuum can change which model
    wins. In `jwspecmcmc` the masks widened in the selection carry into
    the MCMC continuum.
  - The check does not run for an external continuum.
- On narrow lines at the instrumental width, fluxes are unchanged to 0.5%.
  A core plus a 20% wing at 700 km/s recovers 0.990 of its flux at S/N 5
  (was 0.979).

## 1.2.5 — 2026-12-14

### Broad [O III] 4959 flux tied by atomic physics (changes results)

- The broad [O III] components (`OIII_4959_BROAD`/`_BROAD2`) shared the
  velocity and width of broad 5007 but had a free flux. Both lines come
  from the same upper level (¹D₂), so F(4959)/F(5007) is set by the
  A-values alone, whatever the kinematics. Each broad tier now uses the
  narrow pair's branching ratio, 1/2.984, in `jwspecfit` and `jwspecmcmc`.
  `fix_branching_ratios=False` frees it again, together with the narrow pair.
- Each broad [O III] tier now has one fewer free parameter. The BIC test
  counts free parameters from the fit's own constraints, so the broad
  models' BIC drops by about ln N per tier (the free flux had been
  penalising them); marginal cases can now select a broad [O III]
  component. On a synthetic outflow the free fit returned
  4959/5007 = 0.346 instead of 0.335. Narrow-only fits and broad Balmer
  and He I fits are unchanged.

### jwspecmcmc corner and trace plots with Lyα

- `plot_corner(result, params=[...])` plotted the wrong parameter, without
  an error, when Lyα was fitted. `params=["A_HALPHA"]` showed the Hβ
  centroid. `plot_traces(result, params=[...])` raised `ValueError`.
  Both looked names up by position in `line_names`, which lists Lyα
  first although it has no [A, μ, σ] slot. Results without Lyα are
  unchanged.
- `plot_traces` mapped `mu_`/`sigma_` of a line that was not fitted to
  column 0 and plotted the first line's amplitude under that label; such
  names are now skipped. Both plots raise a clear `ValueError` when no
  name in `params` resolves, and accept old line keys (e.g. `sigma_Ha`).

## 1.2.4 — 2026-12-14

### Broad-component BIC test with Lyα fitted

- `fit_with_broad(..., fit_balmer_broad=True)` (and the other broad
  tests) raised `IndexError` whenever `"Lya"` was among the lines. The
  broad variants were seeded from the narrow-only fit by position in
  `params`, but Lyα is a separate 4-parameter skewed profile with no
  [A, μ, σ] slot, so every index after it was shifted. Seeds now come
  from the per-line results by name. Fits without Lyα get exactly the
  same seeds as before.
- `plot_fit` raised `ValueError` (shape mismatch) on any fit that included
  Lyα, for the same reason: the x-range was sliced out of `params` with a
  line count that included Lyα. It now uses the per-line centroids and
  widths, so the range also covers Lyα; fits without Lyα are unchanged.

### Wolf-Rayet bump multiplets

- New `optical_multiplets=` in `jwspecfit.fit_lines`, `fit_with_broad`
  and `jwspecmcmc.fit_lines` (default `False`: results unchanged). N III
  4634/4641/4642, C III 4647/4650/4651, C IV 5801/5812, N V 4604/4620 and
  [Fe III] 4658–4769 are each fitted with one free flux, one velocity and
  one intrinsic width, with flux shares fixed at their optically thin LS
  values (PyNeb for [Fe III], ±30 %). The O II V1 multiplet is an opt-in
  contaminant group (`"OII"`) with free shares. Results are in
  `.multiplets`: total and member fluxes, shares, velocity, and observed,
  instrumental and intrinsic width (with posteriors in jwspecmcmc).
- A single Gaussian on N III 4640 is biased: on an unresolved R = 1000
  blend it reports σ_int ≈ 200 km/s for lines with none, and at
  R = 2700 it misses 4634's third of the flux.
- `niii_optical_ratio_mode="free"` frees 4634/4641 in [0, 0.56] for
  Bowen fluorescence.
- `tie_multiplet_width_to=` ties the multiplet (and He II) intrinsic
  width to a reference line, fixes it in km/s, or (default) leaves it free.
- New line keys: `NV_4605`, `NV_4621`, `NIII_4635`, `NIII_4643`,
  `CIII_4649`, `CIII_4653`, `FeIII_4735`, `FeIII_4756`, `FeIII_4771`,
  `HeII_5413`, `CIII_5698` and the O II V1 members `OII_4640`–`OII_4698`.
  `plot_fit` and `plot_fit_interactive` label members by ion and air
  wavelength ("N III 4634").
- Members are added wherever the spectrum covers them. An earlier version
  used a fixed 0.015 µm edge margin, which is 150 Å at z = 0, and dropped
  NIII_4635 and CIII_4653 from rest-frame stacks.

### Rest wavelengths corrected (checked against NIST ASD)

- `OIII]_2321` 2322.41 → 2321.66 Å, `OII]_2471` 2471.72 → 2471.06 Å and
  `FeII*_2396` 2397.09 → 2396.36 Å: each was a vacuum wavelength put
  through the air-to-vacuum conversion a second time, which shifted the
  fitted line 80–100 km/s to the red. `OIII]_2331` 2332.02 → 2332.11 Å.
- `CIV_1`/`CIV_2` 1548.187/1550.772 → 1548.204/1550.784 Å (≈3 km/s),
  with `CIV_doublet` and `abs_CIV*` following them; `CIV_5803`/`CIV_5814`
  5802.97/5813.62 → 5802.92/5813.58 Å.
- [Fe III] `FeIII_4660`, `FeIII_4702`, `FeIII_4756` and `FeIII_4771` move
  to the NIST Ritz values, which also match PyNeb's levels (≤ 4 km/s).

## 1.2.3 — 2026-12-10

### Extraction aperture readable per grating

- New public `jwspecfit.read_extraction_aperture(hdul, grating=None)`
  (was private). With `grating="G395M"` it reads `SPEC1D_G395M` /
  `PROF1D_G395M` from a combined multi-grating msaexp file, so code that
  builds its own `Spectrum` can set `meta["extract_y0"]` /
  `meta["extract_hw"]` and get the aperture lines on the 2-D panel.

### Balmer ratios can be iterated at the O²⁺-zone conditions

- `compute_abundances(balmer_Te_ne=...)` now also takes `"hplus"` (the
  same as `True`: O⁺/O²⁺-weighted H⁺-zone T_e and n_e) or `"Opp"`
  (T_high and n_e(O²⁺) alone). `"Opp"` avoids the T_low scaling relation
  and suits nebulae where O²⁺ dominates the H⁺ emission. Other values
  raise `ValueError`.

### The 2-D panel shows the whole slit

- `plot_spectrum_interactive`, `plot_fit_interactive` and the matplotlib
  2-D plot now default to `y_crop=None`: every slit row that holds data
  is shown, trimming only msaexp's empty padding rows. The old default,
  `(0.25, 0.75)`, kept the middle 50 % of rows (±12 rows about the trace
  on PRISM), which could hide a neighbouring source's trace and so the
  contamination the panel is meant to reveal. Pass `y_crop=(0.25, 0.75)`
  for the old view.

### Broad components are now selected line by line

- `fit_with_broad`, `jwspecfit.fit_lines`, `jwspecmcmc.fit_lines` and
  `jwspecmcmc.fit_with_broad` take `broad_selection="per_line"` (new
  default) or `"grouped"`. Before, the Balmer BIC test chose one variant
  (narrow / broad1 / broad2 / both) and gave it to every Balmer line, so a
  broad Hα forced a broad Hβ, Hγ and Hδ. Now each Balmer line, and each
  He I line, gets its own BIC test on its own ±3000 km/s window and is
  gated on its own SNR. Lines are tested strongest first, each with the
  lines already decided held at their selected model. [OIII] 4959/5007
  stay one test (same upper level).
- Each per-line test fits only a cropped window around its line
  (±max(6000 km/s, 4 instrumental FWHM)) with the narrow lines inside
  it, on the global continuum; the selected configuration is then fitted
  to the whole spectrum. About 12× faster than full-spectrum fits
  (24.5 s → 2.0 s for Hα + Hβ + He I, 20 bootstrap draws).
- With only Hα broad, jwspecabund still takes the narrow Hα and Hβ for
  the Balmer decrement and every X/H (broad components are never used).
  Checked end to end: least-squares and NUTS give the same A_V (0.200 vs
  0.205) and 12+log(O/H) (7.832 for both).
- On a synthetic G395M spectrum with a broad Hα (σ = 1300 km/s) and a
  purely narrow Hβ, grouped mode added a broad2 Hβ; per-line mode keeps
  Hβ narrow and recovers its flux (2.84 vs 3.0 × 10⁻¹⁹ input).
- New result fields: `broad_selection`, `balmer_selected`,
  `bic_balmer_lines`, `hei_selected_lines`, `bic_hei_lines` (and the
  bootstrap distributions on `BroadFitResult`). In per-line mode
  `selected_model` / `hei_selected` give the variant shared by the lines
  that took a broad, or `"mixed"`, and the grouped broad BIC fields
  are NaN.
  `save_mcmc_result` stores the selection; older files still load.
- **Results change by default** for any fit with `fit_balmer_broad` or
  `fit_hei_broad`. `broad_selection="grouped"` reproduces the previous
  output bit for bit (checked against the previous code with the
  bootstrap BIC and bootstrap fluxes).

### A missing [O III] 4959 is no longer taken as zero in T_e

- Every [O III] T_e diagnostic (`compute_Te_OIII`,
  `compute_Te_OIII_1666`, `compute_Te_ne_OIII` and the per-draw MC
  path) divides by the 5007+4959 doublet sum, and the model side always
  uses both emissivities. When λ4959 was not supplied it was silently
  taken as 0, so the auroral/nebular ratio came out 1.335× too large:
  T_e(4363) was 11–42 % high (15,000 K → 17,575 K at n_e = 10⁵) and
  the joint T_e–n_e solve 2–6 % high, with n_e pushed up. A missing
  member is now inferred from the other through the fixed 4959/5007
  branching ratio (0.33512, both from ¹D₂), with its error scaled
  rather than added in quadrature, and a warning is logged. New public
  helper `oiii_nebular_flux()`.
- Fits from jwspecfit always include λ4959, so their results are
  unchanged. External flux tables that omit it were affected. Do not
  pass the doublet sum as `flux_5007`: it would now be scaled up again.

## 1.2.2 — 2026-11-16

### Absorption-line centroids can follow outflows

- `abs_*` lines no longer take the narrow-line `centroid_max_sigma ×
  σ_inst` cap; like broad components they keep only `centroid_vmax`
  (default ±500 km/s), in both `jwspecfit.fit_lines` and jwspecmcmc.
  At R ≈ 1000–2700 the old cap was ±50–130 km/s and pinned real ISM
  offsets (Vasan et al. 2026: low-ion −140 to +73, high-ion
  −211 ± 63 km/s). Results change for absorption fits on the M/H
  gratings only; PRISM, where σ_inst already exceeds 500 km/s, is
  unchanged. Use `centroid_overrides` for per-line windows.

## 1.2.1 — 2026-11-10

### `dust_correct()` reports the Balmer lines it used

- Prints a summary by default (`verbose=False` to silence;
  `dc.summary()` to get it as a string). The summary gives A_V, the
  method, and each decrement used, with its observed and Case B ratio
  and its A_V. It also lists every rejected Balmer line with the reason
  (`not fitted`, `SNR 3.0 < 5`, `redder than the anchor`), also stored
  as `dc.balmer_rejected`.
- When no decrement is usable, the `ValueError` now lists each Balmer
  line and why it failed.
- `snr_balmer` now applies to the Hβ anchor as well. Before, a
  low-SNR Hβ could anchor the decrement.

## 1.2.0 — 2026-11-08

### Installation

- `pip install jwspecfit` now installs every runtime dependency: the
  NUTS/JAX, emcee and nautilus samplers, PyNeb, dynesty, pandas, and
  `ipywidgets`/`nbformat` for Jupyter progress bars and plotly figures.
  The `nuts`, `mcmc`, `abund` and `dla` extras remain as empty aliases.

### Abundance audit

Fixes from a source-by-source audit of `jwspecabund` (every coefficient
checked against the papers or the authors' released code, ionic
abundances against an independent PyNeb calculation, and end-to-end
recovery of known abundances).  Each fix has a regression test that fails
on the previous code.

### Verified correct (no change)

All 450 Martinez+25 N/O and C/O coefficients (and the authors' C/O
script to 2e-7), the Izotov+06 forms and coefficients, every PyNeb ionic
abundance (< 1e-5 dex), the T_e / n_e solvers, Garnett (1992) zones, the
Sanders+25 coefficients, Calzetti, Salim+18 Eqs. 3-4, CCM89, the Case B
Balmer ratios and the A_V estimators.

### Changed behaviour

- **Abundances are normalised to narrow H-beta only.**  Broad Balmer
  components (`*_BROAD`) are no longer added to HBETA/HALPHA before every
  X/H and the Balmer decrement; a BLR/outflow component biased every X/H
  low by log(1 + F_broad/F_narrow).
- **N4+ (N V 1240) is no longer used in any N/O** (stellar-wind / AGN
  dominated); it is still reported as an ionic abundance.
- **Strong-line O/H needs [O II].**  O3 and R23 are double-valued, so O3
  alone now gives O/H = NaN with the reason in `failures` instead of an
  arbitrary branch; the solution is confined to the calibrated range
  7.3-8.6.
- **S/O needs both S+ and S2+** (the Izotov ICF has no single-ion form).
- With `dust_correct=False`, `Av_err` no longer triggers a per-draw dust
  correction on MCMC input (the caller's fluxes are final).

### Fixed

- **[S III] 9069 and [Ar III] 7136 were never read from fit results**:
  the abundance code looked for `SIII_9069` / `ArIII_7136` (and the forward
  model for `NII_6550`), but the fitter names them `SIII_9071`,
  `ArIII_7138`, `NII_6549`.  S2+ and Ar2+ were never computed, so Ar/O was
  always missing and S/O used S+ alone (0.5-0.8 dex low).  The old names
  are accepted with a warning.
- **N V emissivity**: no Boltzmann factor and collision strengths ~14x too
  low (cited to a Fe X paper); N4+/H+ was 0.7-3.9 dex too low.  Now Stout
  (Lykins+2015) data with exp(-dE/kT).
- **Garnett+97 C/O fallback** applied the O+ correction twice: C/O was
  high by log(O/O2+) (+0.05 dex at O2+/O = 0.9).
- **Strong-line solver** took whichever local chi-squared minimum it met
  (true 8.5 -> 7.4 on an O3-dominated fit); now a global search.  On MCMC
  input an undetected line could enter individual draws (-1.2 dex), and
  with `Av_err > 0` the posteriors were used without any dust correction
  (-0.12 dex at A_V = 1).
- **Forward model**: N/O divided N+ by O+ + O2+ (-0.6 dex); any C II] line
  crashed; `NIV_doublet` was dropped; log n_e prior capped at 1e5
  (T_e +26% for a 3e5 cm^-3 object; now 1e6 as in Cullen+25); the shared
  H-beta error is now a full covariance (diagonal overstated the T_e error
  ~5x); a zero H-beta error no longer sets every ratio error to 10%.
- **H-beta emissivity** jumped 6.7% at 30 kK (switch to the Aller fit);
  SH95 is now continued with its own slope, and the forward model uses
  the same emissivity.
- **Uncertainties**: the N III] quintuplet members were drawn independently
  (N2+ error 1.8x too small); `Av_err` was ignored for least-squares input;
  the C/O log(U) was not marginalised without a C III] density; the Lya
  escape-fraction error counted the one Lya flux once per Balmer line
  (~sqrt(N) too small) and dropped the A_V error on the analytic path.
- The O+ upper limit used only the 3726 emissivity (2.2x too high); the
  He I 4714 deblend of [Ar IV] failed above 25 kK (He I table limit), so
  n_e(O2+) silently fell back; the Izotov N/O row of `NO_tiers` was
  ~1 dex high; a forced ICF4 tier accepted draws missing an ion; a NaN n_e
  crashed the Martinez interpolation.

## 1.1.16 — 2026-11-08

Fixes from an injection–recovery audit of the line fitting and MCMC
(synthetic lines of known flux on real NIRSpec grids; every fix has a
regression test that fails on the previous code).

### Changed defaults: C III] and N IV] doublets fitted free

- `tie_uv_widths` and `fix_blended_ratios` now default to `False` in
  `jwspecfit.fit_lines`, `fit_with_broad`, `jwspecmcmc.fit_lines` and
  `jwspecmcmc.fit_with_broad`: each UV doublet keeps its own width and
  both amplitudes stay free whatever the resolution.  Pass
  `fix_blended_ratios=True` / `tie_uv_widths=True` for the old behaviour.

### Fixed: line fitting

- **N IV] 1483 was never modelled** when C III] 1907 and N IV] 1486/1483
  were fitted with `tie_uv_widths=True`: its width was copied before
  N IV] 1486's was set, leaving σ = 0.  It was reported as noise with
  zero error and biased C III] 1907 by ~+14%.  Fits with
  `tie_uv_widths=False` were unaffected.
- **Width ties by intrinsic velocity.**  Tied widths (Balmer → [O III],
  UV) scaled the observed σ with wavelength, exact only at constant R.
  On the PRISM this biased Hα/Hβ by −14% to +23% (noise-free); ties now
  share the intrinsic dispersion and add each line's own σ_inst.
- Width bounds used σ_inst at the wrong pixel (up to 1.9× too wide on M
  gratings); merged blends (`OII_doublet` etc.) were capped below their
  intrinsic width (an R = 2500 [O II] blend lost 21%).
- A faint line with no positive pixel nearby was seeded at 1 erg/s/cm²/Å,
  wrecking the joint fit; bright lines then came back with `flux_err = 0`.
- **Lyα**: fluxes were ~0.6× (G140M) and ~3.5× (PRISM) on injected
  spectra (σ capped at 3 Å, continuum fitted through IGM-absorbed
  pixels, a pre-fit that stopped after one step, fixed-Å windows); now
  within 2%.  With Lyα fitted, every other line's bootstrap error was NaN.

### Fixed: uncertainties

- **Least-squares EWs now have errors** (`ew0_err`), and the bootstrap
  propagates the continuum uncertainty into fluxes and EWs; on faint
  continua it raised EW errors by up to 2.6×.  `cont_err_flam` and
  `cont_snr` are now filled for least-squares fits.
- **MCMC posterior widths no longer rescaled** by a pixel-width weight
  (`(median Δλ/Δλ)^0.35`), which changed PRISM MCMC errors by −33% to
  +29%; every likelihood is now plain inverse-variance χ².
- NUTS (the default sampler) ignored Gaussian / log-uniform
  `prior_overrides`, used tying rules that had drifted from the NumPy
  ones (missing C II], `niv/ciii_doublet_ratio`), and could not start
  from a seed on a prior bound.

### Fixed: broad components

- Bootstrap BIC scored draws with half their real noise variance and
  compared unpaired medians; it is now paired and correctly scaled, and
  seeded (`seed=`, default 42) so a rerun selects the same model.
- [N II] was held at ~2.6× its true flux, with zero error, by a floor
  built from the narrow-only fit; the Balmer gate ignored whether Hα was
  covered; `wave_range_A`, `clip_sigma`, `lya_break`,
  `fix_blended_ratios` and `save_path` were dropped on the broad path.

### Added

- `docs/measurement_methodology.md`: how every reported number and its
  uncertainty is computed.
- `docs/notebooks/example.ipynb` with `data/spurs437_a2744_combined-medium_spec1d.fits`.

## 1.1.15 — 2026-11-07

### Fixed: the Salim+18 attenuation curve now follows the paper

- `salim_attenuation` now implements Salim, Boquien & Lee (2018) Eqs. 3-4:
  R_V is derived from the slope deviation (new `salim_rv(delta)`; 2.64 at
  δ = −0.45) and the bump amplitude `B` is in A_bump/E(B−V), as in the
  paper. Before, the code divided by a fixed R_V = 3.15 (so A(5500 Å) was
  1.30 × A_V, not A_V) and multiplied the bump by R_V, which made it about
  2× too strong relative to the continuum.
- **What changes in results:** optical corrections from a Balmer
  decrement move by ≲0.005 dex, because the normalisation cancels. The
  *reported* A_V is now the true A(V), about 30% higher than before. UV
  lines near the 2175 Å bump were over-corrected: CIII] 1909 by ~0.08 dex
  at A_V = 1, biasing UV C/O. A user-supplied `Av=` was applied about
  1.3× too strongly.
- **New Salim defaults** (everywhere, including `compute_abundances`):
  δ = −0.45, B = 2.27, R_V from Eq. 4, i.e. the Salim+18 average curve for
  local analogues of high-redshift galaxies (Table 1, Eq. 7 at
  log M* = 10), which has an SMC-like far-UV slope. It was R_V = 3.15,
  δ = −0.35, B = 2.27. Passing `Rv=` still overrides R_V.

### Added: reddening solved with T_e and n_e (opt-in)

- `compute_abundances(..., balmer_Te_ne=True)` iterates A_V with Case B
  Balmer ratios to Hβ evaluated at the measured H⁺-zone T_e and n_e
  (PyNeb, Storey & Hummer 1995), instead of the fixed 10⁴ K, 100 cm⁻³
  values. It starts at 10⁴ K, runs the full calculation, recomputes the
  ratios at the O⁺/O²⁺-weighted T_e and n_e, re-derives A_V from the
  observed fluxes, and stops when A_V changes by less than `balmer_tol`
  (0.005 mag; `balmer_max_iter=10`). The result records `balmer_Te`,
  `balmer_ne`, `balmer_iterations` and `balmer_converged`. **Off by
  default; the default output is unchanged.** It is skipped, with a
  warning, when `Av=` is supplied or no T_e is measured.
- `balmer_intrinsic=` on `compute_abundances` and on the A_V estimators
  (`compute_Av_multi_balmer`, `compute_Av_joint_balmer`,
  `compute_Av_balmer_pair`) supplies the intrinsic ratios directly.
- New `balmer_intrinsic_ratios(Te, ne)`. T_e outside 500–30,000 K is
  clipped to the table, with a warning.
- On a mock nebula at T_e ≈ 1.9×10⁴ K, A_V goes from 0.459 to 0.515 after
  two iterations, and O/H moves by −0.008 dex.

### Added: `dust_correct()` for dust-corrected fluxes without abundances

- `jwspecfit.dust_correct(result)` (also `jwspecabund.dust_correct`)
  derives A_V from the Balmer decrement of a `fit_lines` / `jwspecmcmc`
  result and returns a `DustCorrectedFluxes` with corrected fluxes,
  errors, correction factors and the A_V used. It assumes Case B
  (T_e = 10⁴ K, n_e = 100 cm⁻³) and the Salim+18 high-z analogue curve.
- Defaults: decrements anchored on Hα when Hα has SNR ≥ 5 (otherwise on
  Hβ), Balmer SNR cut 5, and the A_V error added in quadrature to the
  flux errors (`propagate_av_err=False` to turn this off). It also
  accepts `balmer_method="joint"`, `balmer_pair=`, `Av=`/`Av_err=`, and
  `dust_law="cardelli"`.

## 1.1.14 — 2026-11-06

### Equivalent-width upper limits, and clearer EW names

- **`ew0_upper_limit(n_sigma=3)`** on every line result (`lr.ew0_upper_limit()`)
  and on the results (`fit.ew0_upper_limit(name)`, also on MCMC and MCMC
  broad results). It is `upper_limit(n_sigma) / cont_flam / (1+z)`: the
  same noise and assumed width as the flux limit, divided by the same
  continuum the EW is measured against, so a line's EW and flux limits
  always agree. NaN where the continuum at the line is not positive.
- **Rest-frame EW fields renamed**: `ew_A` → `ew0_A` (both packages),
  `ew_err` → `ew0_err` and `ew_posterior` → `ew0_posterior` (MCMC). The old
  names still read, with a `FutureWarning`. Code that *builds* a
  `LineResult` by keyword must pass `ew0_A=`.
- **New**: `ew_obs_A` (observed frame, `ew0_A × (1+z)`), `cont_flam`
  (continuum f_λ at the line), `z`, and on MCMC results `ew_obs_err`,
  `cont_err_flam` and `cont_snr`. Saved files store the new fields, and
  files from earlier versions load under the new names, with `cont_flam`
  rebuilt from the saved continuum so their EW limits work without a refit.
- `export_lines_txt` labels the EW column `EW0_A` (was `EW_A`).

## 1.1.13 — 2026-11-06

### Changed: upper limits use the error spectrum at the line

- **The flux error behind every `upper_limit()` is now the error spectrum's
  flux error for the assumed-width line at the line's own pixels, times a
  correction factor measured from the residuals.** The error-spectrum term
  is exactly local, so a limit follows the noise of whichever grating, and
  whichever part of it, the line falls in. The factor (the RMS of
  template fluxes slid across the residuals, each divided by the error
  spectrum's prediction for it) absorbs pixel correlation and any
  mis-scaling of the error array. It is measured over ±50σ blue- and
  red-ward separately, keeping the larger, with a 5σ robust clip.
- **Why:** the previous estimate (residual scatter in a ±12σ annulus) was
  local but rested on ~6 independent samples. In simulations it was ~5%
  low with ±25% object-to-object scatter, so pure noise beat its "3σ"
  ~0.9% of the time instead of 0.13%. The new limit exceeds 0.05–0.30% of
  the time and is never low on average, including next to a grating
  boundary where both the noise level and the correlation change.
- **Effect:** grating limits rise by a median of 14–24% on the test
  spectra (correction factors 1.03–1.15). On PRISM the factor is ~3
  (residuals scatter ~3× the error array at line scales), so limits rise
  ~1.4×. `ul_method` reports `"error_spectrum"`, and `FluxNoise` gains
  `corr_factor`. Without an error spectrum the old annulus estimate is
  still used. Results saved by earlier versions keep their stored
  limits until refitted.

### Fixes

- **Ionic upper limits from MCMC results now use the continuum noise.**
  `compute_abundances` gave up on the noise-based flux limits whenever the
  result had no `residuals` attribute, which `MCMCResult` never has, and
  fell back to 3 × the posterior error. So an ion's limit (e.g. N⁺/H⁺) came
  from a different, typically smaller, flux than its line's
  `upper_limit(3)`. The cached `flux_err_cont` on each line is now used
  directly, and any line without one is measured from the median-model
  residuals. jwspecfit results were not affected.

## 1.1.12 — 2026-11-06

### Changed: the joint O²⁺ solve now reports what Hsiao+26 and Arellano-Córdova+26 report

- **`self_consistent_point="intersection"` is the default** (was
  `"median"`). The adopted T_e and n_e are the crossing of the curves from
  the measured ratios, or their closest approach where they do not cross
  (Hsiao+26 §IV.3, Arellano-Córdova+26 §3). The 16th–84th percentile
  errors and the abundance posteriors still come from the per-draw
  solutions. `"median"` restores the separate posterior medians, which can
  fall off the curves.
- **`self_consistent_ne_limits=True` is the default** (was `False`). The
  joint T_e is kept when n_e(O²⁺) is only an upper limit, and when the
  curves do not cross, as both papers do (Hsiao+26 Table 2, Arellano-Córdova+26
  Table 1). Previously these objects fell back to the single-ratio T_e at a
  borrowed density. **This changes O/H for such objects**: on mocks, −0.03
  dex in the density-flat regime and about −0.1 dex where the curves do not
  cross, in both cases moving T_e towards the input value. Pass
  `self_consistent_ne_limits=False` for the previous behaviour.
- `plot_te_ne_diagnostic` no longer draws the posterior contours by default;
  pass `show_posterior=True` to add them.

### Fixes

- **The (5007+4959)/1666 curve in `plot_te_ne_diagnostic` was drawn in the
  wrong place**, up to ~20% too cool, so it missed the blue-red crossing it
  must pass through (it is the product of the other two ratios). The curve
  inversion assumed every ratio rises with T_e, and this one falls. The
  green curve and its band are plotted only. The joint solve intersects
  the 4363 and 1666/4363 curves, so no T_e, n_e or abundance changes.
- **`ne(mid)` now reports the density it actually uses.** Without a C III]
  density, the C²⁺/N²⁺/S²⁺/Ar²⁺ abundances already used the O²⁺-zone
  density (the Martinez+2025 mid-zone z-fallback, or [Ar IV] when
  measured). The diagnostic wrongly said "fallback to ne(low)", and those
  ions' 3σ upper limits were computed at ne(low), about 0.02 dex off at
  z ≈ 6. Both now match the abundances.

### Plotting

- The joint T_e–n_e posterior contours in `plot_te_ne_diagnostic` are
  labelled in the legend ("posterior 68 %", "posterior 95 %").

## 1.1.11 — 2026-11-06

### Compatibility

- The full test suite passes with JAX 0.12 and NumPyro 0.22 (as well as
  JAX 0.9 and NumPyro 0.20), with no deprecation warnings from the NUTS
  sampler path.

### The resolution curve is read from the file

- **`read_fits` loads the table's `resolution` column into `spec.R`**
  (also `resolving_power` or `R`) as a `TabulatedR` curve for the source.
  Combined medium-resolution spectra (`GRATING = "G140M+G235M+G395M"`) and
  single-grating extensions (`hdu="SPEC1D_G395M"`) therefore fit with their
  own R(λ) and need no `R=` argument. Passing `R=` to `read_fits` or
  `fit_lines` still takes precedence.
- **Fixed: upper limits crashed for a combined grating name.** The limit
  code re-derived R from `spec.grating` and ignored the `R=` given to the
  fit, so `"G140M+G235M+G395M"` raised `Unknown grating`. `fit_lines` (both
  packages) now stores the R it used on `result.spectrum`, as a picklable
  `TabulatedR` when it was a callable, and every later
  `flux_upper_limit()` / `compute_abundances` call uses that.
  The caller's spectrum is not modified.
- `R_grating` accepts combined names whose gratings share a nominal R
  (all M or all H) and asks for `R=` when they differ.

### Hα and C III] 1909 line keys renamed

- **`Ha` → `HALPHA`** (and `Ha_BROAD` / `Ha_BROAD2` → `HALPHA_BROAD` /
  `HALPHA_BROAD2`), matching `HBETA`, `HGAMMA`, `HDELTA` and the other
  Balmer keys.
- **`CIII]` → `CIII]_1909`** for the 1908.73 Å intercombination line, so
  both C III] components are named by wavelength (`CIII]_1907` is the
  1906.68 Å forbidden line, unchanged).
- Results, saved files and constraints are always keyed by the new names.
  The old names are still accepted, with a `FutureWarning`, wherever a line
  name goes in (`lines=`, `balmer_broad_lines=`, `balmer_anchor=`,
  `balmer_pair=`, `prior_overrides=` keys, flux dicts passed to the dust and
  ionic-abundance functions, plot markers), and `result.lines["Ha"]` still
  resolves. Files saved by earlier versions load under the new names. The
  old names will be removed in a future release; `jwspecfit.LEGACY_LINE_NAMES`
  lists them.

## 1.1.10 — 2026-11-06

### The joint O²⁺ T_e–n_e solution can be kept under a density limit

- **`self_consistent_ne_limits=` on `compute_abundances`** (default `False`).
  When the Hsiao+26 joint solve bounds n_e(O²⁺) only from above, T_e(O²⁺)
  normally falls back to the single-ratio diagnostic. With the switch on, the
  joint temperature is adopted, as Hsiao+26 and Arellano-Cordova+26 do. That
  temperature is the posterior median over per-draw solutions, so the density
  uncertainty is marginalised, and the density is still reported as a limit.
- **`self_consistent_point=`** (`"median"` default, or `"intersection"`).
  Sets which (T_e, n_e) the joint solve reports: either the separate
  posterior medians, or the crossing of the measured-ratio curves (their
  closest approach where they do not cross), which lies on the curves. For a
  clean crossing the two agree. Under an n_e limit the separate medians can
  fall a few hundred K below both curves. Either way, the errors and the
  abundance posteriors come from the per-draw solutions.

### N/O can measure O²⁺ from the rest-UV O III] lines

- **`no_oxygen_tracer=` on `compute_abundances`.** The Martinez+25 ICFs 2
  (N²⁺/O²⁺), 3 (N³⁺/O²⁺) and 5 ((N²⁺+N³⁺)/O²⁺) divide by O²⁺ alone, and an ICF
  is a function of the ionic ratio, log(U), Z and n_e — not of the line that
  measured O²⁺. They can therefore pair the UV nitrogen lines with
  O III] 1661,1666 instead of [O III] 5007, the nitrogen analogue of the
  pure-UV C/O. `"optical"` stays the default and is bit-identical to before;
  `"uv"` selects the UV tracer, `"auto"` switches on A_V as C/O does.
- **Why it is better conditioned**, measured with the package's own atomic data
  and dust curves: the N²⁺/O²⁺ conversion factor moves 0.09 dex across
  T_e = 10,000–25,000 K against 1.37 dex for the [O III] 5007 pairing, because
  λ1666 sits at nearly the same excitation energy as λ1749,1752 while λ5007
  (2.5 eV) does not. Reddening leverage on log(N/O) drops from +0.56 (Cardelli)
  and +1.32 (Salim) dex per magnitude of A_V to −0.006 and −0.047. For N³⁺ it is
  0.11 dex against 1.57, and +0.065/+0.166 against +0.626/+1.532. No Hβ is
  needed either, so the UV-to-optical grating calibration drops out.
- **ICF 5 is now genuinely "pure UV"**, as Martinez et al. describe it; its
  denominator had been optical all along.
- ICFs 1 and 4 keep the optical oxygen: they need O⁺, and summing a UV-traced
  O²⁺ with an optical O⁺ would put the reddening baseline back into the
  denominator. Monte-Carlo and posterior draws lock to the point estimate's
  tracer, so a resampled A_V cannot make a posterior a mixture of two tracers.
  `AbundanceResult.NO_oxygen_tracer` records which tracer produced the N/O.
- Z/Z_sun still comes from O/H, so this removes the optical oxygen from the
  ionic ratio, not from the ICF's metallicity argument.

### A He I-only broad request is no longer ignored

- `jwspecfit.fit_with_broad`'s narrow-only early return checked
  `fit_balmer_broad` and `fit_oiii_broad` but not `fit_hei_broad`, so asking
  for the He I broad test *alone* returned the narrow fit and skipped every BIC
  stage in silence. It reached `jwspecfit.fit_lines` and `jwspecmcmc` too, which
  both route He I-only requests through that function. Enabling any other broad
  flag alongside it had been masking the bug.
- **`centroid_max_sigma` now reaches the real-data broad fits.** The two
  `ThreadPoolExecutor` submissions passed their arguments positionally and
  stopped one short, so those fits used the 1.0 default whatever the caller
  set. They supply the single-point BIC values and, with `n_boot=0`, the
  best-fit handed to `jwspecmcmc`. Default runs are unaffected.

### The C/O oxygen tracer is chosen by A_V (documenting existing behaviour)

- The pure-UV C/O is not only reported alongside the optical one: above
  `CO_UV_AV_THRESHOLD` = 1 magnitude of A_V it is *adopted*, because past that
  point the reddening leverage on the UV-to-optical pairing outgrows the S/N
  cost of the faint λ1661,1666 denominator. This has been the behaviour for a
  while and was missing from both the changelog and §7.4.

### The low-ionisation density fallback is attributed correctly

- The `n_e(low)` z-fallback reported itself as `Topping+2025a`. The relation it
  actually evaluates, `54·(1+z)^1.2`, is from Abdurro'uf+2024 (arXiv:2404.16201,
  ApJ 973, 47) — as the code comment, the methodology document and the reference
  table all already said. Topping+2025a give only a slope (1.5 ± 0.6) with no
  published normalisation, which is why Abdurro'uf was adopted for the z > 6
  sample in the first place. The label was the only thing wrong: no density,
  temperature or abundance changes.

### Choose which Balmer lines get a broad component

- **`balmer_broad_lines=`** on `jwspecfit.fit_lines`,
  `jwspecfit.fit_with_broad`, `jwspecmcmc.fit_lines` and
  `jwspecmcmc.fit_with_broad`. `fit_balmer_broad=True` used to put a broad
  component on every one of Hα, Hβ, Hγ and Hδ; `balmer_broad_lines=["Ha"]`
  now tests a broad Hα alone. `None` (the default) keeps all four, and
  default results are bit-identical.
- **Why it matters for the BIC:** each broad line adds an amplitude and a
  width to the parameter count, but the bootstrap BIC is scored only on the
  Hα and Hβ pixels, so the Hγ and Hδ broads were charged a penalty they
  could never earn back. On the PRISM test spectrum `broad1` adds 8 free
  parameters with all four lines against 2 with Hα alone: a penalty of
  8 ln 17 ≈ 23 against 2 ln 11 ≈ 5, next to a ΔBIC threshold of 6.
- **The BIC window and SNR gate follow the selection.** The bootstrap BIC is
  scored on the Hα/Hβ windows among the requested lines (on the requested
  lines' own windows if neither is included). The gate uses the strongest
  requested line, Hα > Hβ > Hγ > Hδ, so an Hβ-only test at z ≳ 7, where Hα
  has left the band, is no longer gated on an absent Hα.
- Names other than Hα/Hβ/Hγ/Hδ raise: only those have their broad centroid
  tied to the narrow line.

### Upper limits are built from an assumed width and the local noise

- **`LineResult.upper_limit()` no longer returns `3 × flux_err`.** A line
  that is not detected has no meaningful fitted flux, so quoting three
  times its bootstrap error reported the degeneracies of the fit rather
  than the sensitivity of the spectrum. It now returns `n_sigma ×
  flux_err_cont`, measured from the local continuum noise. The old
  behaviour survives only as a fallback for hand-built `LineResult`s.
- **`FitResult.flux_upper_limit()` and `MCMCResult.flux_upper_limit()` no
  longer use the fitted width either.** They did measure the local
  residual RMS, but multiplied it by `lr.sigma_A` — the fitted σ of the
  undetected line, which is as unconstrained as its flux. On a synthetic
  non-detection the optimiser put [O III] 4363 at σ = 4.3 Å against an
  instrumental 13.0 Å, so the limit came out a factor of three too small.
- **The assumed width** is `σ² = σ_inst(λ)² + (σ_v/c × λ_obs)²`, with σ_v
  the intrinsic velocity width measured from the lines that *are*
  detected — so an undetected line inherits the width of the galaxy's
  real ones. Override with `sigma_v_kms=`. A measured width above
  500 km/s is warned about, never capped: narrowing the assumption
  tightens every limit, the one direction an upper limit must not err in.
- **The noise is measured, not evaluated.** The assumed profile is slid
  across the line-free residuals either side of the line and the scatter
  of the fluxes it recovers is the 1σ uncertainty. For white noise this
  reduces to `rms × √(2√π σ Δλ)` — the textbook amplitude error, and what
  "integrate the error spectrum over the line profile" evaluates to. The
  previous `rms × σ × √(2π)` assumed the noise was fully coherent across
  the line, ignoring pixel-to-pixel averaging.
- **Why measure it:** NIRSpec's 1D pixels are correlated by the 2D
  extraction and resampling, which no closed form captures. On the PRISM
  spectra tested the measured noise runs ~1.7× the white-noise value, on
  the medium gratings ~1.0×. Net effect on the limits themselves: ~0.7×
  the old values on the gratings, unchanged to within 5% on PRISM.
- New module `jwspecfit.limits`. `LineResult` and `MCMCLineResult` gain
  `flux_err_cont`, `sigma_assumed_A` and `ul_method`, all serialised and
  all optional, so old `.npz` files still load.
- **Results saved before this change are measured on load.** They carry no
  limits, so `upper_limit()` would have quietly fallen back to the
  bootstrap error — the behaviour this replaces, and ~1.5× off in the
  wrong direction. Everything needed (spectrum, model, continuum) is in
  the file, so `load_result()` and `load_mcmc_result()` now measure the
  limits rather than leave them absent. `jwspecfit.limits.backfill_flux_limits()`
  does the same for a result you already hold in memory.
- `jwspecabund` reuses the limits cached by the fit rather than
  recomputing them with the instrumental width alone, so the three
  packages now agree on what a non-detection means.

## 1.1.9 — 2026-09-04

### `jwspecabund` — flag a low-ionisation density that cannot be measured

- **The diagnostics now say when `n_e(low)` is uninformative.** [S II]
  6718/6732 and [O II] 3726/3729 have critical densities of only ~3×10³ and
  ~4×10³ cm⁻³, so their ratios sit on the high-density asymptote well before
  10⁴ and cannot distinguish 10⁴ from 10⁶ (Arellano-Córdova et al. 2026,
  arXiv:2602.13007). When the self-consistent O III solve measures the O²⁺
  zone above 10⁴ cm⁻³, `diagnostics["ne(low)"]` now records that O⁺, N⁺ and
  S⁺ are being evaluated in a zone that may be orders of magnitude denser
  than assumed, and a warning is logged. `ne_low_override` is the knob for
  following Arellano-Córdova's own prescription of 10⁴ cm⁻³.
- A measured `n_e(low)` that itself solves above 10⁴ cm⁻³ is now labelled a
  lower limit rather than reported as a value.
- Nothing is changed automatically: the low-ionisation density is still
  whatever the doublet or the redshift fallback gives. On OMEGA 77
  (n_e(O²⁺) = 1.6×10⁵) moving `ne_low` from the 673 cm⁻³ fallback to 10⁴
  raises 12+log(O/H) by 0.050 dex and lowers log(N/O) by 0.009.


### `jwspecabund` — A_V from the whole Balmer ladder at once

- **New `balmer_method="joint"` on `compute_abundances`** (and
  `compute_Av_joint_balmer()` in `jwspecabund.dust`). Instead of ratioing
  every line against a chosen anchor, it fits all the detected Balmer lines
  simultaneously with two free parameters — `A_V` and an overall
  normalisation — solving the normalisation in closed form at each `A_V` and
  scanning a profile χ². The default remains `"anchored"`; nothing changes
  unless you ask for the joint fit.
- **Why not just average more decrements?** Balmer decrements are exactly
  additive in magnitudes: `D(Hγ/Hα) = D(Hγ/Hβ) + D(Hβ/Hα)` holds to machine
  precision, noise included. A ladder of *N* lines therefore carries *N−1*
  independent constraints however many of the *N(N−1)/2* pairs you form.
  Adding the extra pairs contributes no information, and averaging them as
  though they were independent shrinks the quoted error spuriously.
- The joint fit is anchor-free, uses each *flux* exactly once, and returns
  `chi2`/`dof` — a large reduced χ² flags a ladder that no single `A_V` can
  reconcile (stellar Balmer absorption, or a flux-calibration step between
  gratings), which the anchored weighted mean silently averages away.

### `jwspecabund` — two fixes to the anchored Balmer estimator

- **Individual decrements are no longer clipped at `A_V ≥ 0` before
  averaging.** Attenuation cannot be negative, so clipping a *final* estimate
  is right, but clipping each decrement first folds every noise-driven
  negative to zero while leaving the positives alone, biasing the mean upward
  whenever the true `A_V` is near zero. Injecting `A_V = 0` into a four-line
  ladder at realistic SNR, the old estimator returned **+0.036**; it now
  returns 0.000. The clip now applies once, to the combined value.
  `compute_Av_from_balmer()` keeps its clip by default and grows a
  `clip=False` opt-out for use as an ingredient.
- **The error on the weighted mean now accounts for the shared anchor.**
  Every decrement divides by the same anchor flux, so their errors are
  positively correlated and inverse-variance weighting as if independent
  understates the result. Replaced with a generalised least squares using the
  full covariance (`C_ii = σ_i²`, `C_ij = s_i s_j` with `s` the anchor's
  share), falling back to the diagonal form if the matrix is singular. On a
  real four-line ladder anchored on Hα the quoted error went from 0.081 to
  0.100 against a Monte-Carlo truth of 0.097.


### `jwspecfit` — blended-doublet flux ratios corrected

- **O III] λ1661/λ1666 was fixed at 0.83; the true value is 0.4016.** Both
  components decay from the same upper level (⁵S₂ → ³P₁, ³P₂), so their ratio
  is a pure branching ratio set by the A-values and wavelengths — no density
  or temperature dependence whatsoever (verified against PyNEB at
  n_e = 10, 10³ and 10⁶ cm⁻³). The constant was wrong by a factor 2.07.
- **N III] λ1752/λ1749 was fixed at 0.67; PyNEB gives 2.75** at the
  low-density limit (rising to 3.5 by n_e = 10⁵). Wrong by a factor ~4.
- These ratios are applied **only when the doublet is unresolved**, so fits
  that resolve the pair are unaffected — the bug bit PRISM and other low-R
  data. The doublet *sum* was always right; what was wrong was the split
  between the two members, which matters for anything using one member alone
  (the self-consistent T_e–n_e solve uses λ1666 by itself).
- A new test pins every blended-doublet constant to PyNEB so they cannot
  drift again.

### `jwspecabund` — graceful failure on an unsolvable auroral ratio

- **A noisy or over-fit [O III] λ4363 no longer takes down the whole
  calculation.** Its ratio against λ5007 can land above the physical maximum,
  where PyNEB returns no solution; the resulting `ValueError` propagated out
  of `compute_abundances`. Each single-ratio diagnostic is now tried in turn,
  so an unsolvable λ4363 cannot hide a good O III] λ1666, and `method="auto"`
  falls back to the strong-line method with the reason recorded in
  `failures["direct method"]`. An explicit `method="direct"` still raises,
  now distinguishing an absent auroral line from an unsolvable one.

### `jwspecabund` — pure-UV C/O and an O III] doublet check

- **New `compute_CppOpp_uv()`: C/O from C III] λλ1907,1909 against
  O III] λλ1661,1666**, the classical rest-UV route (Garnett et al. 1995;
  Erb et al. 2010; Berg et al. 2016). Numerator and denominator sit ~240 Å
  apart, so it carries ~0.04 dex of reddening leverage per magnitude of A_V
  against ~0.6–1.3 dex for the C III]-vs-[O III] λ5007 pairing the adopted
  C/O uses — and it needs no Hβ, which removes the relative flux calibration
  between the gratings covering the UV and the optical. The cost is
  sensitivity to the assumed conditions (~0.03 dex per 1700 K in T_e, and
  −0.03 dex from n_e = 3×10⁴ → 10³, since C III] λ1907 has a low critical
  density).
- **It is computed and reported automatically**, with its own posterior, as
  `alt_results["CO_uv"]` whenever the four lines are present, and is *not*
  adopted in place of the existing C/O. C²⁺ is evaluated in the
  intermediate zone, matching the adopted C/O, so the comparison isolates
  the oxygen tracer; on three stacked spectra the two routes agree to
  0.06–0.14 dex (1–2σ).
- **New `check_oiii_uv_doublet()`, run automatically.** O III] λ1661 and
  λ1666 decay from the same upper level, so their ratio is a pure branching
  ratio — 0.402, with no T_e, n_e or abundance dependence. A departure is
  therefore a line-measurement problem, and it propagates into everything
  built on λ1666 (the pure-UV C/O, and the self-consistent T_e–n_e solve).
  The result lands in `AbundanceResult.oiii_uv_doublet` and `diagnostics`,
  with a warning past 3σ.
- The adopted C/O now has a `diagnostics["C/O"]` entry when the Martinez ICF
  is used; previously only the direct-sum and Garnett+97 routes described
  themselves.

### `jwspecabund` — self-consistent O²⁺ temperature and density

- **T_e and n_e are now solved together in the O²⁺ zone when O III] λ1666,
  [O III] λ4363 and [O III] λ5007 are all detected**, following Hsiao et al.
  (2026), [arXiv:2608.20339](https://arxiv.org/abs/2608.20339). [O III] λ5007
  has a critical density of only ~7 × 10⁵ cm⁻³, so above n_e ~ 10⁵ cm⁻³ it is
  collisionally de-excited and the classical λ4363/λ5007 ratio depends on both
  T_e and n_e. Solving it at an assumed low density then overestimates T_e and
  underestimates O/H — by up to 1.1 dex, which is how ordinary galaxies get
  misclassified as extremely metal-poor. λ1666 has a far higher critical
  density, so the two ratios give two independent constraints on the two
  unknowns. On a synthetic object at T_e = 13,000 K and n_e = 10⁶ cm⁻³ with
  12 + log(O/H) = 8.000, the joint solve returns 8.005 where λ4363 alone
  returns 6.849.
- **New `compute_Te_ne_OIII()`** builds the T_e(n_e) curve for each ratio over
  log(n_e/cm⁻³) = 0–7 in 1,000 steps and takes their intersection, with the
  closest approach as the fallback, exactly as the paper prescribes.
  Uncertainties come from the flux posterior.
- **Densities that cannot be constrained are reported as 1σ upper limits.**
  Below n_e ~ 10⁴·⁵ cm⁻³ both ratios go density-flat and the curves run
  parallel; the solve detects this, falls back to the single-ratio
  temperature, and caps the borrowed density at the bound the O III lines
  impose — but only when the curves genuinely cross. If they never do, the
  two ratios are not mutually consistent, the bound carries no density
  information, and nothing downstream is allowed to move because of it.
- **`compute_abundances()` gains `self_consistent_OIII` (default `"auto"`) and
  `oiii_coll_file`.** `"auto"` engages the joint solve whenever all three lines
  clear `snr_auroral`; pass `False` for the previous single-ratio behaviour.
  `oiii_coll_file="o_iii_coll_AK99.dat"` reproduces Hsiao et al.'s atomic data
  (1–2 % in T_e, ~0.02 dex in O²⁺/H⁺).
- **Which O III collision dataset to use is now argued out in the
  methodology page** rather than asserted. TZ17 stays the default on the
  strength of its 202-level close-coupling expansion against AK99's 6, with
  both comparably close to SSB14 on the quantities SSB14 can compute. The
  cost of the choice is strongly density-dependent — recovering a known
  O²⁺/H⁺ from TZ17 fluxes, AK99 differs by 0.014 dex at n_e = 10³ cm⁻³ but
  0.092 dex at 10⁶ — so above ~10⁵·⁵ cm⁻³ it is worth running both and
  quoting the spread.
- **Every result now reports what each single ratio would have given on its
  own**, in `alt_results["direct_4363"]` / `alt_results["direct_1666"]` and as
  a side-by-side table in `AbundanceResult.summary()`, so the effect of the
  adopted diagnostic is visible rather than implied. `AbundanceResult` gains
  `Te_diagnostic`, `ne_Opp_err`, `ne_Opp_is_upper_limit` and
  `Te_ne_selfconsistent`.
- **New `plot_te_ne_diagnostic()`** reproduces figure 3 of Hsiao et al.: the
  three T_e(n_e) curves with 1σ bands, the posterior contours, and the adopted
  solution.

### `jwspecfit` — N V in the default line markers

- **N V λλ1238,1242 is now drawn by `plot_spectrum_interactive` and
  `plot_2d_1d`.** It sits between Lyα and N IV] in the default marker list,
  so the highest-ionisation nitrogen line is labelled without having to pass
  a custom list.

## 1.1.8 — 2026-08-14

### Citation

- **Citation updated to the published paper.** The companion paper is now on
  arXiv and indexed on ADS — Rai & Roberts-Borsani (2026),
  arXiv:2608.10063, *"Unveiling and Characterising Ubiquitous Nitrogen
  Enhancement in 6 ≤ z ≤ 10 Galaxies with JWST Spectroscopy"*. It replaces
  the "in preparation" placeholder in the README, the docs, and
  `CITATION.cff` (as `preferred-citation`, so GitHub's "Cite this
  repository" button now returns the paper).
- **The separate software citation has been dropped.** The paper is the only
  reference for `jwspecfit`: the `@software` BibTeX entry, the DOI badge and
  the version-pinning guidance have been removed from the README,
  `docs/citation.md` and `CITATION.cff`.

### `jwspecabund` — strong-line ratios

- **R23 now uses the [O III] λ4959 + λ5007 doublet sum**, as Sanders et al.
  (2025) Eq. 3 defines it; `compute_line_ratios` previously built the
  numerator from λ5007 alone. log R23 was underestimated by 0.09–0.12 dex,
  and because R23 carries the smallest calibration scatter of the four
  ratios the bias propagated efficiently into the strong-line metallicity —
  0.1–0.4 dex too low on the rising branch. The measured λ4959 is used when
  present and above the SNR cut, otherwise it is inferred from λ5007.

### `jwspecabund` — O III] λ1666 temperature

- **The λ1666 diagnostic now measures what it claims to.** It was inverting
  the λ2321 emissivity curve, because PyNEB's default 5-level O III atom
  does not reach level 6; the λ1666 atom is now built against the Tayal &
  Zatsarinny (2017) collision data. The switch is scoped to that atom, so
  the λ4363 temperature and every other calculation keep the SSB14 default
  and existing results are bit-identical. Expect a ~400 K (~2.4%)
  atomic-data systematic on any λ1666 temperature.
- **880× faster λ1666 solve.** Passing `NLevels=6` explicitly stops PyNEB
  re-interpolating the full 202-level collision array on every emissivity
  call: 8.4 ms per solve instead of 15–25 s.
- **The λ1666 cross-check is now a point estimate**, labelled "point
  estimate, not adopted", rather than carrying its own uncertainty
  propagation — it is a sanity check on the adopted λ4363 temperature, not
  a second measurement. This removes a redundant second direct run in
  `method="auto"` and restores the previous runtime.
- **Fixed a `TypeError`** raised whenever both λ4363 and λ1666 were detected
  in `method="auto"`.

### Plotting

- **New `y_scale` argument on every plotting entry point** — `"linear"`
  (default, unchanged) or `"log"` for decade-tick y-axes. Log mode replaces
  the lower limit with a positive one, omits the y = 0 reference lines, and
  leaves signed residual panels linear. Covers `plot_fit`,
  `plot_fit_interactive`, `plot_spectrum_interactive`, `plot_2d_1d`,
  `DLAResult.plot`, `RedshiftResult.plot`, `plot_corner`, `plot_traces` and
  `plot_flux_posterior`.

### Repository

- The example notebooks under `docs/notebooks/` have been untracked pending
  a rewrite.

## 1.1.7 — 2026-07-23

### `jwspecabund` — Martinez C/O ionisation-correction factor

- **New C²⁺/O²⁺ → C/O ICF from Martinez et al. (2026, in prep.)**, selectable
  via the new `co_icf_method` argument to `compute_abundances`. The ICF is
  interpolated in electron density and evaluated at the intermediate (C²⁺)
  zone density, consistent with the ion's ionisation zone. The legacy
  Garnett (1997) C/O ICF remains available as the alternative option.

### Line database additions

- **[S III] λ6312, λ9069, λ9531** added to `REST_LINES_A` and included as
  default plot markers.

### Behaviour changes

- **Invalid `icf_tier` now raises `ValueError`** instead of silently falling
  back to the Izotov tier, and **all string-choice inputs of
  `compute_abundances` are validated up front** so mistyped options fail
  immediately with a clear message rather than mid-computation.
- **Asymmetric uncertainties are printed as `(+hi/−lo)`** in
  `AbundanceResult.summary`.

### Documentation

- Consolidated **underlying-methods and references** section in the README,
  with explicit credit to **Zorayda Martinez et al. (2025, 2026 in prep.)**
  for the N/O and C/O ICFs and the O32 / N43 log(U) calibrations.
- Added a convergence (R̂ / ESS) check to the brief MCMC tutorial and a NUTS
  multi-component line-fit animation.

## 1.1.6 — 2026-06-23

### Bug fixes — Izotov+2006 ionisation correction factors

- **Corrected the neon, sulfur, argon and nitrogen ICFs**
  (`jwspecabund.icf`). The four Izotov+2006 ICFs had been implemented as
  invented polynomials in the O⁺ fraction that dropped the dominant `c/f`
  term of the true `a·f + b + c/f` form (eqs. 18–22), returning ICF ≈ 0.3–1.0
  where the correct value is ≈ 1.0–1.5. They are now the proper
  metallicity-dependent Izotov forms (three branches in 12+log(O/H), verified
  against PyNeb), return the elemental ICF (X/H = ICF·ion/H⁺), and the
  abundance ratios divide by the total oxygen abundance. Effect on reported
  ratios: **Ne/O ~+0.45 dex** (a spuriously low log(Ne/O) ≈ −1.2 is corrected
  to ≈ −0.8, consistent with the α-element locus), **S/O ~+0.17 dex**,
  **Ar/O ~+0.10 dex**. N/O via the Izotov tier changes by < 0.04 dex; the
  default Martinez+2025 / ICF-5 nitrogen path is unaffected. Carbon
  (Garnett+1997) was already correct. Regression tests added for all four.

## 1.1.5 — 2026-06-22

### Direct-Te abundances: three-zone temperature & density framework

- **New default `Te_relation="3_tier"`** (`jwspecabund`). The direct-Te
  method now resolves three ionisation zones with Garnett (1992) Te–Te
  relations throughout (following Martinez+2025, "Under Pressure",
  arXiv:2510.21960): `Te_int = 0.83·Te_high + 1700` and
  `Te_low = 0.70·Te_high + 3000`, with `Te_high` measured from
  [O III] λ4363 (or λ1666). Ions are assigned to zones by ionisation
  potential — O²⁺/Ne²⁺/N³⁺/C³⁺ to the high zone, N²⁺/C²⁺/S²⁺/Ar²⁺ to the
  intermediate zone, and O⁺/N⁺/S⁺ to the low zone. `AbundanceResult` gains
  `Te_mid`, `Te_mid_err`, and `ne_Opp`.

- **[Ar IV] λλ4711,4740 as the preferred O²⁺-zone density**, with the
  λ4711 / He I λ4714 blend deblended via the He I λ4472 anchor and a PyNEB
  He I emissivity ratio (`compute_ne_ArIV`, `heI_4714_over_4472`); C III]
  is the fallback.

- **[Si III] λλ1883,1892 added as a UV low-ion density fallback** for the
  O⁺/N⁺ zone (`compute_ne_SiIII`), for UV-only high-z stacks where the
  optical [S II]/[O II] doublets are unavailable.

- **Redshift-dependent density fallbacks** when a doublet is missing or its
  solve fails (`ne_zone_fallback`): `ne_low = 54·(1+z)^1.2`
  (Abdurro'uf+2024), and `ne_mid = 1110·(1+z)^1.93`,
  `ne_high = 5400·(1+z)^1.62` (Martinez+2025 Eqs 4/5). Densities are solved
  at a 1.5×10⁴ K fiducial and refined once at the zone temperature.

- **New `z_ne` parameter** on `compute_abundances` decouples the redshift
  used for density fallbacks from the geometric redshift (e.g. rest-frame
  z=0 stacks of a physically high-z sample).

### Bug fixes

- Intermediate-zone ions (C²⁺/N²⁺/S²⁺/Ar²⁺) now fall back to the O²⁺-zone
  density `ne_Opp` (carrying the z-dependent intermediate fallback) rather
  than the low-zone density when the C III] solve fails.
- `ne(low)`/`ne(high)` diagnostic labels are now truthful after a
  z-fallback, and the `Te(high)` diagnostic reports the actual auroral
  line used (λ4363 vs λ1666).

## 1.1.4 — 2026-06-07

### Bug fixes

- **Corrected air/vacuum wavelengths for 12 optical lines in
  `REST_LINES_A`.** A subset of lines (Hδ, Hγ, Hβ, Hα, [O III] λλ4959,5007,
  [N II] λλ5756,6549,6585, He I λ5877, [S II] λλ6718,6732) had the
  air→vacuum transform applied twice — once to values that were already in
  vacuum — inflating them by the refractive index of air (n ≈ 1.000279,
  ≈ +1.4 Å at 5000 Å, a +84 km/s offset). They now hold the correct vacuum
  wavelengths. The inconsistency (some lines, e.g. [O III] λ4363, were
  already correct) could bias fitted redshifts and line positions at
  grating/high resolution. A regression test
  (`tests/test_line_wavelengths.py`) now pins these against literature
  vacuum values.

### Line database additions

- **Seven UV interstellar absorption lines** added to `REST_LINES_A`
  (vacuum, Morton 2003): the O I λ1302 + Si II λ1304 blend
  (`abs_OISiII1303`, single feature), Si II λ1526 (`abs_SiII1526`),
  Fe II λ1608 (`abs_FeII1608`), the Al III λλ1854,1862 doublet
  (`abs_AlIII1854`, `abs_AlIII1862`), and the C IV λλ1548,1550 doublet
  (`abs_CIV1548`, `abs_CIV1550`). All but the C IV pair are included in
  the default prism and grating line lists. **`abs_CIV1548/1550` are in
  the database but *not* the default lists**, because they coincide
  exactly with the `CIV_1`/`CIV_2` emission components — fit them
  explicitly via `lines=[...]` when C IV is in absorption / P-Cygni.

### Behaviour changes

- **Multi-Balmer A_V now uses only lines bluer than the anchor.**
  `balmer_anchor="HBETA"` (default) uses Hγ/Hβ, Hδ/Hβ, H9/Hβ, H10/Hβ and
  **excludes Hα/Hβ**; `balmer_anchor="Ha"` uses every other Balmer line
  (all are bluer than Hα). Previously the Hβ anchor also included Hα/Hβ.
  Anchor on Hα to include Hα; on Hβ to use only the bluer Balmer series.

### New

- **`balmer_pair` option in `compute_abundances`** (and the public
  `compute_Av_balmer_pair`). Forces the A_V derivation onto a single
  Balmer decrement, e.g. `balmer_pair=("Ha", "HBETA")` for Hα/Hβ only,
  instead of the multi-line fit — useful to avoid low-SNR Balmer lines.
  Overrides `balmer_anchor`/`snr_balmer` for the A_V step; ignored when
  `Av` is supplied directly.

## 1.1.3 — 2026-06-01

### Behaviour changes

- **O²⁺ and Ne²⁺ are decoupled from the N IV] density.** `T_e([O III])`
  and the O²⁺/H⁺ and Ne²⁺/H⁺ abundances are now evaluated at the
  intermediate-ionisation density (C III] λ1907/1909, with a low-zone
  fallback) instead of the high-ionisation N IV] density. The [O III]
  5007/Hβ and [Ne III] 3869/Hβ abundances are density-insensitive below
  ~10⁴–10⁵ cm⁻³, and C III] (24–48 eV) overlaps the O²⁺ zone (35–55 eV),
  whereas N IV] (47–77 eV) traces more highly-ionised gas and can
  spuriously spike — dragging `T_e` down and inflating O/H. N³⁺ and C³⁺
  keep the high-ionisation density, so the Martinez+25 ICF 5
  ((N²⁺+N³⁺)/O²⁺) still uses the correct density for each nitrogen ion.
- **log(U) from O32 / N43 now takes an electron-density input.** The
  Martinez+25 O32 and N43 log(U) diagnostics are evaluated at the
  measured density rather than a fixed default.

### Documentation

- New **Plotting & visualisation** section consolidating all static
  (matplotlib) and interactive (plotly) plotting helpers across the
  suite, with a backend-choice guide and line-marker reference.

### Fixes

- `DLAResult.plot()` no longer emits a `tight_layout` warning on the
  two-panel (data + residual) figure (now uses constrained layout).

## 1.1.2 — 2026-05-29

### Behaviour changes

- **Martinez+2025 ICF/log(U) bounds are now enforced by rejection, not
  extrapolation.** Inputs outside the calibration domain
  (`log(O32)`, `log(N43)`, `Z/Z_sun`, or the resulting `log(U)`) are set
  to `NaN` instead of being extrapolated or clipped to the boundary, so
  uncalibrated values no longer enter the reported N/O.
- **Direct-`T_e` MC and MCMC loops resample to the requested count.** The
  loop keeps drawing until `n_mc` / `n_posterior` *in-bounds* N/O draws
  are collected (capped at 20× attempts; a `WARNING` is logged and N/O is
  left under-sampled if an object is centred outside the bounds).
- **O/H is decoupled from the N/O bounds.** Only N/O is gated on the
  Martinez calibration; O/H, `T_e`, and the C/O, S/O, Ne/O, Ar/O ratios
  (which do not use the Martinez ICF) are recorded for every drawn
  sample. As a result the O/H posterior generally holds **more** finite
  draws than the N/O posterior — the two arrays are independent and need
  not share a length. See `abundance_methodology` §8.2 and §11.3.

## 1.1.0 — 2026-05-20

### New public API

- **`jwspecfit.fit_redshift`** — strong-line redshift fitter spanning
  z = 0–20, with auto-detected spectral resolution (`spec.R` →
  `grating` → pixel-spacing fallback).
- **`jwspecfit.show_lines()`** — discovery helper for the line
  database; `plot_spectrum_interactive` and `plot_2d_1d` accept
  `add_lines=[…]` for ad-hoc marker additions.
- **`jwspecfit.plot_2d_1d`** — matplotlib panel showing the 2D SCI
  image and 1D extraction for a single FITS file, auto-scaled to the
  brightest emission line in view.
- **`jwspecmcmc.fit_with_broad` + `jwspecfit.fit_hei_broad`** —
  two-tier BIC selection for HeI broad components (analogous to the
  Balmer pipeline).

### Behaviour changes

- Broad-component control moved from `mode="…"` to dedicated boolean
  kwargs `fit_balmer_broad=` and `fit_oiii_broad=`; both default to
  `False`. Two-tier BIC selects between off / single broad / double
  broad / both, with kinematics tied across [O III] doublet
  components.
- `fit_redshift` excludes [N II] and [S II] from the default line
  list (avoids false matches in low-metallicity high-z spectra).
- Resolution-aware centroid bounds: σ-instrument-scaled limits on
  narrow-line centroid drift to prevent collapse into a neighbouring
  line.
- `plot_spectrum_interactive` overhaul — emission-line markers,
  staggered labels, step error band, multi-spectrum legend, custom
  `add_lines=[…]`, configurable y-range.

### Line database additions

- **He II 4200** (Pickering 11→4, vacuum 4201.013 Å)
- **He I**: 4027, 4145, 6680, 7065 (vacuum-converted from NIST air values)
- **[O I] 6302**
- **[Ar III] 7138**

### `jwspecabund` additions

- `balmer_anchor` option on `compute_abundances` and
  `compute_Av_multi_balmer` — A_V can be derived with Hα as the
  anchor (using Hβ/Hα, Hγ/Hα, Hδ/Hα, H9/Hα, H10/Hα) instead of the
  default Hβ anchor.
- `ciii_doublet_ratio` to fix the C III] ratio from a user-supplied
  density.
- `niv_doublet_ratio` to fix the N IV] ratio from the C III] density.
- Cardelli extinction curve extended to the far-UV; DLA fitter
  overhaul.
- `snr_balmer` parameter for the Balmer-line SNR floor used in A_V
  derivation.

### Fixes

- Centroid-bounds collapse for [O III] broad components in the MCMC
  engine (mirrored from the LS fitter).
- HEI_7067 marker label corrected to air-convention "HeI 7065"
  (vacuum wavelength 7067.138 Å unchanged).
- Hard IGM cutoff blueward of Lyα (Gunn–Peterson trough), smoothed by
  the LSF convolution.

### Docs / branding

- Adopted a hex + Gaussian logo; wired into RTD sidebar (`html_logo`),
  browser favicon (`html_favicon`), and README header. SVG source +
  PNG fallbacks (16/32/64/128/256 px) under `docs/_static/logos/`.
- New notebook walkthrough for `jwspecfit.fit_redshift`.

## 1.0.2 — 2026-05-14

Maintenance release; see commit history for details.

## 1.0.1 — 2026-04-21

Patch release to retry Zenodo DOI minting. The v1.0.0 deposit failed
validation because `CITATION.cff` contained a placeholder ORCID; the
ORCID field has been removed and the citation metadata cleaned up. No
functional code changes.

## 1.0.0 — initial public development release

- `jwspecfit` — resolution-aware least-squares fitting with bootstrap
  uncertainties and BIC broad-Balmer selection.
- `jwspecmcmc` — NUTS / emcee / nautilus MCMC fitting.
- `jwspecabund` — direct-T_e, forward-model, and strong-line
  abundance pathways.
