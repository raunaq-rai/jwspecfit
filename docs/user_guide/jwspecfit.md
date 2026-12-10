# `jwspecfit` — least-squares fitting

`jwspecfit` is the least-squares engine: it fits resolution-aware,
bin-averaged Gaussian profiles to all observable emission lines
simultaneously, and returns a `FitResult` with fluxes, SNRs, centroids,
widths, and equivalent widths.

```{note}
For science-quality uncertainties the authors recommend the Bayesian MCMC
fitter, [`jwspecmcmc`](jwspecmcmc.md). Use this least-squares engine for quick
looks, initial guesses, and fast BIC model selection.
```

## Loading spectra

```python
import jwspecfit

spec = jwspecfit.read_fits("spectrum.fits", z=6.0)
```

`read_fits` accepts both the JWST `SPEC1D` BinTable convention
(default) and arbitrary 1-D FITS files: it auto-detects column names
(`wave/wavelength/lam/lambda/loglam`, `flux`, `err/sigma/ivar`),
reads units from the `TUNIT` keywords (μm/Å/nm, μJy/mJy/Jy,
erg/s/cm²/Å) and falls through to image HDUs with WCS keywords
(`CRVAL1`, `CDELT1`, `CRPIX1`, `CTYPE1`, `CUNIT1`, `BUNIT`).
Override the auto-detection with `hdu=`, `wave_col=`, `flux_col=`,
`err_col=` if needed.

If the table has a `resolution` column (msaexp combined and
single-grating files do), it becomes `spec.R`, the source's own R(λ).
That is what the fits then use, so a combined medium-resolution spectrum
needs no `R=` argument:

```python
spec = jwspecfit.read_fits(path, z=z)                       # G140M+G235M+G395M, R from file
spec_g395m = jwspecfit.read_fits(path, z=z, hdu="SPEC1D_G395M")  # that grating's own curve
fit = jwspecfit.fit_lines(spec, z=z)
```

Passing `R=` (a number or a callable `R(lam_um)`) to `read_fits` or
`fit_lines` still overrides it.

See the {doc}`quickstart guide <../quickstart>` for the full list of
readers (`read_fits`, `read_dict`, `read_npz`).

### Quick interactive view

To pop a spectrum open in plotly without first running a fit, call
`plot_spectrum_interactive` directly on a path or a `Spectrum`:

```python
fig = jwspecfit.plot_spectrum_interactive("spectrum.fits", z=6.0)
fig = jwspecfit.plot_spectrum_interactive("stack.npz", rest_frame=True)
fig = jwspecfit.plot_spectrum_interactive(spec, flux_unit="flam")
fig.show()
```

The plot has zoom/pan, hover read-outs, and a ±1σ band whenever an
error array is available.

## Fitting

```python
result = jwspecfit.fit_lines(spec, z=6.0)
```

Common options:

```python
result = jwspecfit.fit_lines(
    spec, z=6.0,
    lines=["OIII_5007", "OIII_4959", "HBETA"],   # restrict line list
    wave_range_A=(35000, 50000),                  # wavelength window
    wave_windows_A=[(13000, 17000), (35000, 52000)],  # multi-window
    n_boot=500,                                    # bootstrap iterations
    mode="auto",                                   # broad-Balmer mode
    niv_doublet_ratio=None,                        # fix NIV ratio
    ciii_doublet_ratio=None,                       # fix CIII] ratio
)
```

## Inspecting results

Each `LineResult` contains:

| Field        | Description                                         |
| ------------ | --------------------------------------------------- |
| `flux`       | Integrated line flux (erg / s / cm²)                |
| `flux_err`   | 1σ uncertainty from bootstrap                       |
| `snr`        | Signal-to-noise ratio                               |
| `ew0_A`      | Rest-frame equivalent width (Å): flux / continuum / (1+z) |
| `ew_obs_A`   | Observed-frame equivalent width (Å): `ew0_A × (1+z)` |
| `cont_flam`  | Continuum f_λ at the line that the EW is measured against |
| `amplitude`  | Peak amplitude                                      |
| `centroid_A` | Observed centroid wavelength (Å)                    |
| `sigma_A`    | Gaussian sigma (Å, incl. instrumental broadening)   |

MCMC line results also carry `ew0_err` (68 % half-widths), `ew0_posterior`,
`ew_obs_err`, `cont_err_flam` and `cont_snr`. The old names `ew_A`,
`ew_err` and `ew_posterior` still work, with a `FutureWarning`.

Upper limits, both from the same noise and the same assumed width (see
below):

```python
lr = fit.lines["OIII_4363"]
lr.upper_limit(n_sigma=3)        # flux, erg/s/cm²
lr.ew0_upper_limit(n_sigma=3)    # rest-frame EW, Å (NaN without a continuum)
fit.ew0_upper_limit("OIII_4363", n_sigma=3)   # same, from the result
```

### Upper limits for undetected lines

A line that is not detected has no usable fitted flux *and no usable
fitted width* — the optimiser lands wherever the noise and the bounds
push it.  Limits are therefore built from the data instead:

1. The line is **assumed** to have the instrumental width at its
   expected position, broadened by the galaxy's intrinsic velocity
   width measured from the lines that *are* detected.
2. That profile is slid across the line-free residuals either side of
   the line, and the scatter of the fluxes it recovers is the 1σ flux
   uncertainty.

```python
ul  = result.flux_upper_limit("OIII_4363", n_sigma=3.0)
uls = result.flux_upper_limits(n_sigma=3.0)

# Or straight off the line, which is the same number:
lr = result.lines["OIII_4363"]
lr.upper_limit(3.0)     # 3 x lr.flux_err_cont
lr.sigma_assumed_A      # the width it assumed, in Angstrom
lr.ul_method            # "matched_filter" or "matched_filter_analytic"
```

Step 2 is an empirical matched filter.  For white noise it reduces to
`rms x sqrt(2 sqrt(pi) sigma dlam)`, which is what "integrate the error
spectrum in quadrature over the line profile" evaluates to.  Measuring
the scatter rather than evaluating the formula matters because NIRSpec's
1D pixels are correlated by the 2D extraction and resampling: on a PRISM
spectrum the measured noise runs ~1.7x the white-noise value, so the
closed form would be optimistic by that factor.

Override the assumed velocity width when you have a better one — for
instance if the galaxy's broad component has been fitted separately:

```python
ul = result.flux_upper_limit("OIII_4363", sigma_v_kms=80.0)
```

A measured width above 500 km/s is warned about but **not** capped:
narrowing the assumed profile would make every limit tighter, which is
the one direction an upper limit must not be wrong in.

Fits saved before this existed are measured when you load them — the
residuals are in the file, so there is nothing to re-run:

```python
result = load_result("old_fit.npz")   # limits measured on load
result.lines["OIII_4363"].upper_limit()
```

## Broad Balmer components

With `fit_balmer_broad=True`, four nested models are tested and selected
via BIC:

1. Narrow only.
2. Narrow + intermediate broad (FWHM ~ 500–2000 km s⁻¹).
3. Narrow + very broad (FWHM ~ 2000–5000 km s⁻¹).
4. Narrow + both broad components.

```python
result = jwspecfit.fit_with_broad(spec, z=2.0, fit_balmer_broad=True, n_boot_bic=100)
print(result.selected_model)     # "narrow" | "broad1" | "broad2" | "both"
```

By default Hα, Hβ, Hγ and Hδ all get the broad component. Pass
`balmer_broad_lines` to choose which:

```python
result = jwspecfit.fit_with_broad(
    spec, z=2.0, fit_balmer_broad=True, balmer_broad_lines=["HALPHA"],
)
```

### Per-line selection (default)

Each Balmer line gets its own BIC test (`broad_selection="per_line"`), so
Hα can take a broad component while Hβ stays narrow. Lines are tested
strongest first (Hα, Hβ, Hγ, Hδ), each scored on its own ±3000 km s⁻¹
window with the lines already decided held at their chosen model, and
each gated on its own narrow SNR (`snr_threshold`). Each test fits only
the pixels around its line (and the narrow lines there, e.g. [NII] for
Hα), so it is about ten times faster than fitting the whole spectrum;
the chosen configuration is then fitted to the full spectrum. He I lines are
decided the same way, one at a time. [OIII] 4959/5007 are always tested
together, since both come from the same upper level.

```python
print(result.balmer_selected)    # {"HALPHA": "broad2", "HBETA": "narrow", ...}
print(result.bic_balmer_lines["HALPHA"])   # {"narrow": ..., "broad1": ..., ...}
print(result.hei_selected_lines)           # {"HEI_5877": "off", ...}
```

`selected_model` then reports the variant shared by the Balmer lines that
took a broad (or `"mixed"`), and the grouped `bic_broad1`/`bic_broad2`/
`bic_both` fields are NaN.

### Grouped selection

`broad_selection="grouped"` restores the earlier behaviour: one variant
is chosen for all requested Balmer lines at once (and one for all He I
lines). Each broad line adds an amplitude and a width to the parameter
count, so a line with no detectable broad wing only raises the BIC
penalty. The bootstrap BIC is scored on the Hα/Hβ windows among the
requested lines, and the SNR gate uses the strongest of them
(Hα > Hβ > Hγ > Hδ).

## UV and absorption lines

Lines prefixed with `abs_` are fit as negative Gaussians (low-ionisation
ISM absorption, DLA flanks):

```python
uv_lines = [
    "NV_1", "NV_2", "CIV_1", "CIV_2", "HEII_1640",
    "CIII]_1907", "CIII]_1909",
    "abs_SiII1260", "abs_CII1334", "abs_SiIV1394", "abs_SiIV1403",
]
result = jwspecfit.fit_lines(spec, z=6.0, lines=uv_lines)
```

## Wolf-Rayet bump multiplets

The blue (4600–4700 Å) and red (5800 Å) WR bumps are blends of
multiplets. Fitted as one Gaussian, N III 4634/4641/4642 (7.7 Å,
~500 km/s) either soaks the outlying members into its width (an
unresolved blend at R ≈ 1000 comes out with σ_int ≈ 200 km/s) or, once
resolved, loses their flux. `optical_multiplets=` fits each multiplet with
one free flux (on its anchor), one velocity (laboratory spacing fixed) and
one intrinsic σ_v (each member keeps its own instrumental width), with
fixed or bounded flux shares:

| Key | Members (anchor first) | Shares | Source |
|---|---|---|---|
| `"NIII"` | NIII_4642, NIII_4635, NIII_4643 | 1, 5/9, 1/9 | LS, optically thin (²P°–²D, 9:5:1) |
| `"CIII"` | CIII_4650, CIII_4649, CIII_4653 | 1, 5/3, 1/3 | LS, optically thin (³S–³P°, 3:5:1) |
| `"CIV"` | CIV_5803, CIV_5814 | 1, 0.5 | LS, optically thin; free in [0, 1.5] when resolved |
| `"NV"` | NV_4605, NV_4621 | 1, 0.5 | as C IV |
| `"FeIII"` | FeIII_4660, _4702, _4735, _4756, _4771 | 1, 0.30, 0.10, 0.19, 0.10 (±30 %) | PyNeb, T_e = 1.5×10⁴ K, n_e ≤ 10³ cm⁻³ |
| `"OII"` (opt-in only) | OII_4650 + 7 V1 members | free in [0, 2] | density-dependent (Storey et al.) |

`True` turns on the first five; a list picks any, including `"OII"`. With
the automatic line list, every multiplet whose anchor lies in the spectrum
is added; with an explicit `lines=` list, only those it already names (any
member will do) are completed; `"FeIII"` drops `FeII_4732`, which is most likely
[Fe III] 4733.9 misidentified. A resolvable doublet (C IV, N V) has its
share fixed only when its members are closer than 2 FWHM.

```python
res = jwspecfit.fit_lines(spec, z=3.0, R=1000, optical_multiplets=True)
m = res.multiplets["NIII"]
m.flux, m.flux_err          # total flux of the members
m.member_fluxes, m.shares   # per member, and F / F(anchor)
m.velocity_kms              # shared velocity offset
m.sigma_obs_kms, m.sigma_intrinsic_kms
```

**Bowen fluorescence.** Pumping populates 3d ²D₅/₂ (the upper level of
4641) and lowers 4634/4641 below its LS value. With
`niii_optical_ratio_mode="free"` that share is free in [0, 0.56]; 4642
stays at 1/9.

**Width ties.** Whether N III, C III and He II are broader than the
nebular lines is a science question, so the width is free by default.
`tie_multiplet_width_to="ArIV_4741"` gives every multiplet (and He II
4686/5411) the intrinsic σ_v of [Ar IV] 4741; a float fixes σ_v in km/s;
a dict sets each group on its own, e.g.
`{"NIII": "ArIV_4741", "HeII": None}`.

[Ar IV] 4711 + He I 4713 stays one feature, `ArIV_4713`; jwspecabund
removes the He I part. For reference, PyNeb gives [Ar IV] 4711/4740 =
1.37, 1.25, 0.70, 0.22 at n_e = 10², 10³, 10⁴, 10⁵ cm⁻³ (T_e = 1.5×10⁴ K).

The same arguments work in `fit_with_broad` and `jwspecmcmc.fit_lines`.
There, `res.multiplets[...]` also carries `flux_posterior` (the member
posteriors summed sample by sample) and 68 % errors on the velocity and
intrinsic width.

## DLA fitting

`jwspecfit.fit_NHI` performs a **joint Bayesian fit of the local DLA
column density and the IGM damping wing**, following the methodology
of Pollock et al. (2026) Eq. 4:

$$F(\lambda) = \big[F_0 (\lambda/\lambda_\text{piv})^{\beta_\text{UV}}
+ \mathrm{Ly}\alpha(\lambda)\big]
\;\exp(-\tau_\text{DLA})\;\exp(-\tau_\text{IGM})$$

The posterior over `(log_F0, β_UV, log_NHI)` (and optionally `x_HI`,
plus a Lyα emission profile) is sampled with `dynesty` nested
sampling. The Voigt profile is exact (Faddeeva); the IGM term uses
the Miralda-Escudé (1998) closed form integrated from `igm_z_min`
(default 5.3, Bosman+22) up to the source redshift.

Install the optional dependency first:

```bash
pip install jwspecfit[dla]   # installs dynesty
```

### Standard call

```python
import jwspecfit

spec = jwspecfit.read_npz("stack_zgt6_Muv19_21_prism.npz", z=0.0, R=400.0)

result = jwspecfit.fit_NHI(
    spec.wave_A, spec.flux_ujy, spec.err_ujy,
    z=0.0,                       # 0 for rest-frame stacks
    R=spec.R,                    # LSF convolution
    fit_x_HI=False,              # set True for individual z>6 spectra
    n_live=400, seed=42,
)
print(result.summary())
result.plot()
```

The defaults match Pollock+26: priors `log_NHI ∈ [18, 24]`,
`x_HI ∈ [0, 1]`, `β_UV ∈ [-4, 0]`, `log_F0` auto-centred ±3 dex
around the data; fit window 1216–3000 Å rest-frame; emission lines
masked with `mask_width_A=20 Å`; Lyα emission optionally added
*inside* the exp(−τ) factor.

### Useful options

| Argument          | Purpose                                                       |
| ----------------- | ------------------------------------------------------------- |
| `fit_x_HI`        | Sample IGM neutral fraction jointly (Pollock+26 z > 6 mode)    |
| `igm_z_min`       | Lower-z bound of the IGM integration (default 5.3)            |
| `b_kms`           | Voigt Doppler parameter (default 30 km s⁻¹; insensitive at log N_HI > 20.3) |
| `prior_log_NHI`, `prior_x_HI`, `prior_beta_UV`, `prior_log_F0` | Override the uniform prior bounds |
| `mask_lines`, `mask_width_A` | Default `True`, 20 Å (PRISM-appropriate)              |
| `fit_range_A`     | Default (1216, 3000) Å rest-frame                             |
| `mask_regions_A`  | Extra rest-frame regions to ignore                             |
| `Av`, `dust_law`  | Pre-correct the spectrum for foreground attenuation            |
| `fit_lya`, `lya_params` | Joint or fixed Lyα emission profile                       |
| `n_live`, `dlogz`, `seed` | dynesty controls                                       |

The returned `DLAResult` carries posterior samples for every free
parameter (`result.samples` is a dict of arrays), median ± 16/84 %
percentiles, log-evidence, and a 95th-percentile **upper limit** on
`log_NHI` (`result.log_NHI_upper95`, `result.is_upper_limit=True`)
for spectra where the wing is unconstrained — Pollock+26 do exactly
this for 21 of their 48 sources.

### D_Lyα equivalent-width statistic (Heintz+25)

When the N_HI–β degeneracy bites at low spectral resolution, the more
robust diagnostic is the rest-frame equivalent width of the Lyα
absorption integrated 1180–1350 Å (Heintz+25, Eq. 1). It is
β-prior–independent to first order and directly comparable across
the high-z DLA literature.

```python
DLya = jwspecfit.compute_D_Lya(spec.wave_A, spec.flux_ujy, spec.err_ujy, z=0.0)
print(f"D_Lyα = {DLya['D_Lya']:.1f} ± {DLya['D_Lya_err']:.1f} Å")
# Interpretation (Heintz+25 §3.1):
#   D_Lyα < 0    → Lyα emitter
#   ~0 to 35 Å   → weak / no absorption
#   35 to 50 Å   → IGM-dominated regime
#   > 50 Å       → DLA-dominated (log N_HI ≳ 21.5)
```

### Caveats at PRISM resolution

The N_HI–β posterior covariance is **r ≈ −0.96** at PRISM R~100
(Keating+25), so log N_HI shifts by ~1 dex when the β prior is
tightened from `[-4, 0]` to a star-forming-galaxy range like
`[-3, -1.5]`. For a stack at z > 6 with PRISM data, **report D_Lyα
as the primary statistic** and treat any specific log N_HI as a
prior-conditioned posterior. Robust column densities require
medium-resolution gratings (G140M / G235M, R ≳ 1000).

## Plotting

```python
fig = jwspecfit.plot_fit(result, save_path="fit.pdf")
fig = jwspecfit.plot_fit_interactive(result)   # plotly
```

See the [Plotting & visualisation](../plotting) page for the full set of
static and interactive helpers, line markers, and the 2-D + 1-D viewer.

## Save / load

```python
jwspecfit.save_result(result, "fit.npz")
loaded = jwspecfit.load_result("fit.npz")
jwspecfit.export_lines_txt(result, "lines.txt")
```

## Why resolution-aware?

NIRSpec prism resolving power R varies from ~30 at 1 μm to ~300 at 5 μm,
so narrow emission lines are often **sub-pixel** in the blue and
**super-pixel** in the red. Evaluating a Gaussian at pixel centres
biases the recovered flux systematically downward for under-sampled
lines. `jwspecfit` computes the analytic integral of each Gaussian
across each pixel's bin edges using the error function, eliminating this
bias.
