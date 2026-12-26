"""Broad Balmer component fitting with BIC model selection.

Detects broad Hα and Hβ components by comparing narrow-only vs
narrow+broad models using the Bayesian Information Criterion (BIC).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import least_squares

from .constraints import ConstraintSet
from .continuum import fit_continuum
from .fitter import FitResult, LineResult, _grating_bounds, fit_lines
from .io import Spectrum, _flam_to_ujy, _ujy_to_flam
from .lines import REST_LINES_A, canonical_line_names, get_line_list, observable_lines
from .models import build_model
from .resolution import resolve_R, sigma_inst_A

logger = logging.getLogger(__name__)

# Intermediate broad component velocity bounds (km/s).
# FWHM ~ 500–2000 km/s corresponds to σ_v ~ 210–850 km/s.
# Physical origin: AGN narrow-line region outflows, turbulent ISM.
# References: Heckman et al. (1981), Zakamska & Greene (2014),
#             Förster Schreiber et al. (2019) for star-forming outflows.
BROAD1_SIGMA_V_LO = 210.0    # km/s — lower bound (FWHM ~ 500 km/s)
BROAD1_SIGMA_V_SEED = 420.0  # km/s — seed (FWHM ~ 1000 km/s)
BROAD1_SIGMA_V_HI = 850.0    # km/s — upper bound (FWHM ~ 2000 km/s)

# Very broad (BLR) component velocity bounds (km/s).
# FWHM ~ 2000–5000 km/s corresponds to σ_v ~ 850–2120 km/s.
# Physical origin: virial motions in the broad-line region.
# References: Greene & Ho (2005), Shen et al. (2011).
BROAD2_SIGMA_V_LO = 850.0    # km/s — lower bound (FWHM ~ 2000 km/s)
BROAD2_SIGMA_V_SEED = 1270.0  # km/s — seed (FWHM ~ 3000 km/s)
BROAD2_SIGMA_V_HI = 2120.0   # km/s — upper bound (FWHM ~ 5000 km/s)

# BIC threshold for accepting a more complex model.
BIC_DELTA_THRESHOLD = 6.0

# Broad line definitions — lines that get a broad component by default;
# ``fit_with_broad(balmer_broad_lines=...)`` selects a subset.
# NII_6549 and NII_6585 are included in the Ha complex so that the
# BIC comparison accounts for the full blend and prevents broad Ha
# from absorbing narrow NII flux.
BROAD_CANDIDATES = ["HALPHA", "HBETA", "HDELTA", "HGAMMA"]

# Lines whose narrow kinematics are tied to Ha during broad fitting
# to guard against the broad component leaking into NII.
HA_NII_COMPLEX = ["HALPHA", "NII_6549", "NII_6585"]

# Forbidden [OIII] lines eligible for an independent broad (outflow)
# component.  Independent of the Balmer BIC test: an outflow can be
# present in [OIII] without showing in Hα and vice versa.
OIII_BROAD_CANDIDATES = ["OIII_5007", "OIII_4959"]

# Permitted He I lines eligible for an independent broad component.
# All trace the He+ recombination zone (IP ~24.6 eV), so within each
# broad tier they share kinematics (anchored on first present).  Order
# preference: bright optical lines first so HEI_5877 / HEI_6680 tend
# to anchor when available.
HEI_BROAD_CANDIDATES = [
    "HEI_5877", "HEI_6680", "HEI_4472", "HEI_7067",
    "HEI_3889", "HEI_4027", "HEI_4145",
]


# Speed of light in km/s for velocity calculations.
_C_KMS = 2.99792458e5

# Velocity half-window for Balmer pixel mask (km/s).
_BALMER_MASK_DV = 3000.0

# Velocity half-window for [OIII] pixel mask (km/s).
_OIII_MASK_DV = 3000.0

# Velocity half-window for He I pixel mask (km/s).
_HEI_MASK_DV = 3000.0

# Minimum velocity half-window of the cropped spectrum a per-line BIC
# test fits (km/s); widened to 4 instrumental FWHM at low resolution.
# Wider than the ±3000 km/s BIC mask so a broad2 wing (σ up to
# 2120 km/s) is constrained by pixels beyond the scored ones.
_LOCAL_FIT_DV = 6000.0


@dataclass
class BroadFitResult:
    """Result of broad component model selection.

    Attributes
    ----------
    best_fit : FitResult
        The selected best-fit result.
    selected_model : str
        Model name: ``"narrow"``, ``"broad1"``, ``"broad2"``, or ``"both"``.
        In per-line mode, the variant shared by every Balmer line that
        took a broad, or ``"mixed"``; see ``balmer_selected``.
    bic_narrow : float
        Median BIC for narrow-only model (from bootstrap when used).
        In per-line mode this is the narrow-only BIC on all pixels, the
        grouped broad BICs are NaN, and the per-line BICs are in
        ``bic_balmer_lines``.
    bic_broad1 : float
        Median BIC for narrow + BROAD1 model (NaN if not attempted).
    bic_broad2 : float
        Median BIC for narrow + BROAD2 model (NaN if not attempted).
    bic_both : float
        Median BIC for narrow + BROAD1 + BROAD2 model (NaN if not attempted).
    all_fits : dict[str, FitResult]
        All fitted models for inspection.
    bic_bootstrap : dict[str, np.ndarray]
        Full BIC distributions from bootstrap iterations.  Empty if
        bootstrap BIC was not run.
    broad_selection : str
        ``"per_line"`` or ``"grouped"``, as passed to :func:`fit_with_broad`.
    balmer_selected : dict[str, str]
        Variant chosen for each Balmer line tested (``"narrow"`` if none).
    bic_balmer_lines : dict[str, dict[str, float]]
        Per-line mode: ``{line: {variant: BIC}}``, scored on that line's
        window.
    hei_selected_lines : dict[str, str]
        Variant chosen for each He I line tested (``"off"`` if none).
    bic_hei_lines : dict[str, dict[str, float]]
        Per-line mode: ``{line: {variant: BIC}}`` for He I.
    """

    best_fit: FitResult
    selected_model: str
    bic_narrow: float
    bic_broad1: float
    bic_broad2: float
    bic_both: float
    all_fits: dict[str, FitResult]
    bic_bootstrap: dict[str, np.ndarray] = field(default_factory=dict)
    # --- Independent [OIII] outflow component selection ---
    # selected variant: one of "off" | "broad1" | "broad2" | "both"
    oiii_selected: str = "off"
    bic_oiii_off: float = float("nan")
    bic_oiii_broad1: float = float("nan")
    bic_oiii_broad2: float = float("nan")
    bic_oiii_both: float = float("nan")
    bic_oiii_bootstrap: dict[str, np.ndarray] = field(default_factory=dict)
    # --- Independent He I broad component selection ---
    hei_selected: str = "off"
    bic_hei_off: float = float("nan")
    bic_hei_broad1: float = float("nan")
    bic_hei_broad2: float = float("nan")
    bic_hei_both: float = float("nan")
    bic_hei_bootstrap: dict[str, np.ndarray] = field(default_factory=dict)
    # --- Per-line selection (``broad_selection="per_line"``) ---
    # ``balmer_selected`` / ``hei_selected_lines`` map every tested line
    # to its variant ("narrow" / "off" when rejected) in both modes; the
    # per-line BICs are filled in per-line mode only.
    broad_selection: str = "grouped"
    balmer_selected: dict[str, str] = field(default_factory=dict)
    bic_balmer_lines: dict[str, dict[str, float]] = field(default_factory=dict)
    bic_balmer_lines_bootstrap: dict[str, dict[str, np.ndarray]] = field(
        default_factory=dict
    )
    hei_selected_lines: dict[str, str] = field(default_factory=dict)
    bic_hei_lines: dict[str, dict[str, float]] = field(default_factory=dict)
    bic_hei_lines_bootstrap: dict[str, dict[str, np.ndarray]] = field(
        default_factory=dict
    )

    @property
    def oiii_broad_selected(self) -> bool:
        """Convenience: True if any OIII broad component was selected."""
        return self.oiii_selected != "off"

    @property
    def hei_broad_selected(self) -> bool:
        """Convenience: True if any HeI broad component was selected."""
        return self.hei_selected != "off"

    # Delegate common FitResult attributes to best_fit for API compatibility.

    @property
    def continuum_check(self) -> dict | None:
        """Absorbed-flux check of the selected model (see ``FitResult``)."""
        return self.best_fit.continuum_check

    @property
    def lines(self) -> dict:
        """Per-line results (delegates to ``best_fit.lines``)."""
        return self.best_fit.lines

    @property
    def multiplets(self) -> dict:
        """Optical multiplets (delegates to ``best_fit.multiplets``)."""
        return self.best_fit.multiplets

    @property
    def params(self) -> np.ndarray:
        """Best-fit parameter vector."""
        return self.best_fit.params

    @property
    def model_flux(self) -> np.ndarray:
        """Best-fit emission-line model."""
        return self.best_fit.model_flux

    @property
    def continuum(self) -> np.ndarray:
        """Best-fit continuum."""
        return self.best_fit.continuum

    @property
    def residuals(self) -> np.ndarray:
        """Fit residuals."""
        return self.best_fit.residuals

    @property
    def chi2(self) -> float:
        """Reduced chi-squared."""
        return self.best_fit.chi2

    @property
    def spectrum(self):
        """Input spectrum."""
        return self.best_fit.spectrum

    @property
    def line_names(self) -> list[str]:
        """Ordered line names."""
        return self.best_fit.line_names

    @property
    def constraints(self):
        """Applied constraints."""
        return self.best_fit.constraints

    @property
    def success(self) -> bool:
        """Whether the optimiser converged."""
        return self.best_fit.success


_SQRT2 = float(np.sqrt(2.0))


def _select_by_bic(
    bic: dict[str, float],
    ref: str,
    bic_delta: float,
    boot: dict[str, np.ndarray] | None = None,
) -> tuple[str, float]:
    """Pick the model with the largest BIC improvement over *ref*.

    The improvement of model *v* is ``BIC_ref - BIC_v``: on the real data,
    or, with bootstrap draws, the median over draws of the *paired*
    difference (the same perturbed spectrum scored by both models).  A
    model is adopted only if its improvement is finite and at least
    *bic_delta*; otherwise *ref* is kept.

    Returns
    -------
    tuple
        ``(selected model, its improvement over ref)`` (0 when ref is kept).
    """
    gains = {}
    for v in bic:
        if v == ref:
            continue
        if boot is not None and ref in boot and v in boot:
            d = np.asarray(boot[ref]) - np.asarray(boot[v])
            g = float(np.nanmedian(d)) if np.any(np.isfinite(d)) else np.nan
        else:
            g = bic[ref] - bic[v]
        if np.isfinite(g):
            gains[v] = g
    if not gains:
        return ref, 0.0
    best = max(gains, key=gains.get)
    if gains[best] < bic_delta:
        return ref, gains[best]
    return best, gains[best]


def _compute_bic(
    residuals: np.ndarray,
    errors: np.ndarray,
    valid: np.ndarray,
    n_free: int,
) -> float:
    """Compute BIC = χ² + k·ln(N) on whitened residuals."""
    r = residuals[valid] / errors[valid]
    chi2 = float(np.sum(r**2))
    N = int(np.sum(valid))
    return chi2 + n_free * np.log(N)


def _resolve_balmer_broad_lines(
    balmer_broad_lines: list[str] | None,
) -> list[str]:
    """Validate the Balmer lines that may carry a broad component.

    Parameters
    ----------
    balmer_broad_lines : list of str or None
        Requested subset of :data:`BROAD_CANDIDATES`.  ``None`` selects
        all of them.

    Returns
    -------
    list of str
        The requested lines, de-duplicated and in
        :data:`BROAD_CANDIDATES` order so the parameter vector does not
        depend on how the caller ordered them.

    Raises
    ------
    ValueError
        If a line is outside :data:`BROAD_CANDIDATES` (only those have
        their broad centroid tied to the narrow line) or none is given.
    """
    if balmer_broad_lines is None:
        return list(BROAD_CANDIDATES)
    balmer_broad_lines = canonical_line_names(balmer_broad_lines)
    unknown = [n for n in balmer_broad_lines if n not in BROAD_CANDIDATES]
    if unknown:
        raise ValueError(
            f"balmer_broad_lines {unknown} not in {BROAD_CANDIDATES}; only "
            "these have their broad centroid tied to the narrow line."
        )
    if not balmer_broad_lines:
        raise ValueError(
            "balmer_broad_lines is empty; pass fit_balmer_broad=False to "
            "skip the Balmer broad test."
        )
    return [n for n in BROAD_CANDIDATES if n in balmer_broad_lines]


def _balmer_pixel_mask(
    wave_um: np.ndarray,
    z: float,
    dv: float = _BALMER_MASK_DV,
    lines: tuple[str, ...] | list[str] = ("HALPHA", "HBETA"),
) -> np.ndarray:
    """Boolean mask selecting pixels within ±dv km/s of Balmer lines.

    Parameters
    ----------
    wave_um : np.ndarray
        Observed wavelength in microns.
    z : float
        Source redshift.
    dv : float
        Velocity half-window in km/s (default 3000).
    lines : sequence of str
        Lines whose windows are selected (default Hα and Hβ).

    Returns
    -------
    np.ndarray
        Boolean mask (True for Balmer pixels).
    """
    mask = np.zeros(len(wave_um), dtype=bool)
    for line_name in lines:
        lam_rest_A = REST_LINES_A[line_name]
        lam_obs_um = lam_rest_A * (1.0 + z) * 1e-4  # Å → µm
        # ±dv km/s → wavelength window
        lam_lo = lam_obs_um * (1.0 - dv / _C_KMS)
        lam_hi = lam_obs_um * (1.0 + dv / _C_KMS)
        mask |= (wave_um >= lam_lo) & (wave_um <= lam_hi)
    return mask


def _oiii_pixel_mask(
    wave_um: np.ndarray,
    z: float,
    dv: float = _OIII_MASK_DV,
) -> np.ndarray:
    """Boolean mask selecting pixels within ±dv km/s of [OIII] 5007 and 4959."""
    mask = np.zeros(len(wave_um), dtype=bool)
    for line_name in OIII_BROAD_CANDIDATES:
        if line_name not in REST_LINES_A:
            continue
        lam_obs_um = REST_LINES_A[line_name] * (1.0 + z) * 1e-4
        lam_lo = lam_obs_um * (1.0 - dv / _C_KMS)
        lam_hi = lam_obs_um * (1.0 + dv / _C_KMS)
        mask |= (wave_um >= lam_lo) & (wave_um <= lam_hi)
    return mask


def _hei_pixel_mask(
    wave_um: np.ndarray,
    z: float,
    candidates: list[str],
    dv: float = _HEI_MASK_DV,
) -> np.ndarray:
    """Boolean mask selecting pixels within ±dv km/s of supplied He I lines."""
    mask = np.zeros(len(wave_um), dtype=bool)
    for line_name in candidates:
        if line_name not in REST_LINES_A:
            continue
        lam_obs_um = REST_LINES_A[line_name] * (1.0 + z) * 1e-4
        lam_lo = lam_obs_um * (1.0 - dv / _C_KMS)
        lam_hi = lam_obs_um * (1.0 + dv / _C_KMS)
        mask |= (wave_um >= lam_lo) & (wave_um <= lam_hi)
    return mask


def _bic_bootstrap_single(
    noise: np.ndarray,
    spec: Spectrum,
    z: float,
    narrow_lines: list[str],
    grating: str | None,
    R: float | Callable | None,
    continuum: np.ndarray,
    deg: int,
    narrow_fit: FitResult,
    balmer_mask: np.ndarray,
    variants: list[str],
    sigma_factor: float = 1.0,
    centroid_vmax: float = 500.0,
    moving_average: bool | int = False,
    tie_uv_doublets: bool = True,
    tie_uv_centroids: bool = True,
    tie_uv_widths: bool = False,
    sigma_overrides: dict[str, tuple[float, float]] | None = None,
    centroid_overrides: dict[str, tuple[float, float]] | None = None,
    niv_doublet_ratio: float | None = None,
    ciii_doublet_ratio: float | None = None,
    oiii_variants: list[str] | None = None,
    oiii_baseline_broad: str | None = None,
    oiii_mask: np.ndarray | None = None,
    hei_variants: list[str] | None = None,
    hei_baseline_broad: str | None = None,
    hei_baseline_oiii: str | None = None,
    hei_mask: np.ndarray | None = None,
    centroid_max_sigma: float = 1.0,
    balmer_broad_lines: list[str] | None = None,
    tie_balmer_to_oiii: bool = True,
    fix_blended_ratios: bool = False,
    multiplet_kw: dict | None = None,
) -> dict[str, float]:
    """Run one BIC bootstrap iteration for all model variants.

    Module-level function for joblib pickling.

    Parameters
    ----------
    noise : np.ndarray
        Standard-normal noise vector (length = n_pix).
    spec : Spectrum
        Original spectrum.
    z : float
        Source redshift.
    narrow_lines : list of str
        Narrow line list.
    grating, R, continuum, deg
        Fitting configuration.
    narrow_fit : FitResult
        Narrow-only fit on real data (used to seed broad variants).
    balmer_mask : np.ndarray
        Boolean mask for Balmer pixels.
    variants : list of str
        Model variant names to fit (includes ``"narrow"``).
    sigma_factor : float
        Width upper-bound multiplier (default 1.0).
    tie_uv_doublets : bool
        Tie UV doublet kinematics (default ``False``).
    sigma_overrides : dict, optional
        Per-line sigma bounds in Angstroms ``{name: (lo, hi)}``.
    niv_doublet_ratio : float, optional
        Fixed F(1483)/F(1486) ratio for the NIV] doublet.
    balmer_broad_lines : list of str, optional
        Balmer lines that receive the broad variants (default
        :data:`BROAD_CANDIDATES`).

    Returns
    -------
    dict[str, float]
        ``{variant_name: bic_value}`` for each variant.
    """
    # Perturbed spectrum.  The data already carry one realisation of the
    # noise, so the perturbed data carry sqrt(2) x err: every chi-square
    # below is computed with that error, or Delta chi^2 would be doubled.
    perturbed = spec.copy()
    perturbed.flux_ujy = spec.flux_ujy + noise * spec.err_ujy

    results: dict[str, float] = {}
    for variant in variants:
        broad_type = None if variant == "narrow" else variant
        try:
            fit_v, _ = _fit_model_variant(
                perturbed, z, narrow_lines, grating, R, continuum, deg,
                broad_type=broad_type, n_boot=0,
                narrow_fit=narrow_fit if broad_type is not None else None,
                n_jobs=1, sigma_factor=sigma_factor,
                centroid_vmax=centroid_vmax,
                centroid_max_sigma=centroid_max_sigma,
                moving_average=moving_average,
                tie_uv_doublets=tie_uv_doublets,
                tie_uv_centroids=tie_uv_centroids,
                tie_uv_widths=tie_uv_widths,
                sigma_overrides=sigma_overrides,
                centroid_overrides=centroid_overrides,
                niv_doublet_ratio=niv_doublet_ratio,
                ciii_doublet_ratio=ciii_doublet_ratio,
                balmer_broad_lines=balmer_broad_lines,
                fix_blended_ratios=fix_blended_ratios,
                tie_balmer_to_oiii=tie_balmer_to_oiii,
                multiplet_kw=multiplet_kw,
            )
        except (ValueError, RuntimeError):
            results[variant] = np.nan
            continue

        # Compute BIC on Balmer pixels only.
        flam_err = _SQRT2 * _ujy_to_flam(perturbed.err_ujy, perturbed.wave_um)
        flam_data = _ujy_to_flam(
            perturbed.flux_ujy - fit_v.continuum, perturbed.wave_um
        )
        flam_model = _ujy_to_flam(fit_v.model_flux, perturbed.wave_um)
        valid = perturbed.mask_valid() & balmer_mask
        resid = flam_data - flam_model

        if fit_v.constraints is not None:
            n_free = int(np.sum(fit_v.constraints.free_mask()))
        else:
            n_free = len(fit_v.params)

        results[variant] = _compute_bic(resid, flam_err, valid, n_free)

    # ------------------------------------------------------------------
    # Optional second-stage [OIII] broad BIC test.  Independent of the
    # Balmer comparison above: variants here are ``"oiii_off"`` and
    # ``"oiii_on"``, both built on top of ``oiii_baseline_broad`` (the
    # Balmer model picked in stage 1).  BIC is evaluated on OIII pixels
    # only so the test is sensitive to outflow signatures regardless of
    # what happens in the Balmer complex.
    # ------------------------------------------------------------------
    if oiii_variants and oiii_mask is not None:
        flam_err = _SQRT2 * _ujy_to_flam(perturbed.err_ujy, perturbed.wave_um)
        for variant in oiii_variants:
            # variant is one of "off"|"broad1"|"broad2"|"both"; map to
            # the oiii_broad_type kwarg accepted by _fit_model_variant.
            oiii_type = None if variant == "off" else variant
            try:
                fit_v, _ = _fit_model_variant(
                    perturbed, z, narrow_lines, grating, R, continuum, deg,
                    broad_type=oiii_baseline_broad, n_boot=0,
                    narrow_fit=narrow_fit,
                    n_jobs=1, sigma_factor=sigma_factor,
                    centroid_vmax=centroid_vmax,
                    centroid_max_sigma=centroid_max_sigma,
                    moving_average=moving_average,
                    tie_uv_doublets=tie_uv_doublets,
                    tie_uv_centroids=tie_uv_centroids,
                    tie_uv_widths=tie_uv_widths,
                    sigma_overrides=sigma_overrides,
                    centroid_overrides=centroid_overrides,
                    niv_doublet_ratio=niv_doublet_ratio,
                    ciii_doublet_ratio=ciii_doublet_ratio,
                    oiii_broad_type=oiii_type,
                    balmer_broad_lines=balmer_broad_lines,
                    fix_blended_ratios=fix_blended_ratios,
                    tie_balmer_to_oiii=tie_balmer_to_oiii,
                    multiplet_kw=multiplet_kw,
                )
            except (ValueError, RuntimeError):
                results[variant] = np.nan
                continue

            flam_data = _ujy_to_flam(
                perturbed.flux_ujy - fit_v.continuum, perturbed.wave_um
            )
            flam_model = _ujy_to_flam(fit_v.model_flux, perturbed.wave_um)
            valid = perturbed.mask_valid() & oiii_mask
            resid = flam_data - flam_model

            if fit_v.constraints is not None:
                n_free = int(np.sum(fit_v.constraints.free_mask()))
            else:
                n_free = len(fit_v.params)

            results[variant] = _compute_bic(resid, flam_err, valid, n_free)

    # ------------------------------------------------------------------
    # Optional third-stage He I broad BIC test.  Variants are
    # ``"hei_off"`` / ``"hei_broad1"`` / ``"hei_broad2"`` / ``"hei_both"``,
    # all built on top of (hei_baseline_broad, hei_baseline_oiii) — the
    # winners of stages 1 and 2 — so the test is sensitive specifically
    # to a broad HeI signature.
    # ------------------------------------------------------------------
    if hei_variants and hei_mask is not None:
        flam_err = _SQRT2 * _ujy_to_flam(perturbed.err_ujy, perturbed.wave_um)
        for variant in hei_variants:
            hei_type = None if variant == "off" else variant
            try:
                fit_v, _ = _fit_model_variant(
                    perturbed, z, narrow_lines, grating, R, continuum, deg,
                    broad_type=hei_baseline_broad, n_boot=0,
                    narrow_fit=narrow_fit,
                    n_jobs=1, sigma_factor=sigma_factor,
                    centroid_vmax=centroid_vmax,
                    centroid_max_sigma=centroid_max_sigma,
                    moving_average=moving_average,
                    tie_uv_doublets=tie_uv_doublets,
                    tie_uv_centroids=tie_uv_centroids,
                    tie_uv_widths=tie_uv_widths,
                    sigma_overrides=sigma_overrides,
                    centroid_overrides=centroid_overrides,
                    niv_doublet_ratio=niv_doublet_ratio,
                    ciii_doublet_ratio=ciii_doublet_ratio,
                    oiii_broad_type=hei_baseline_oiii,
                    hei_broad_type=hei_type,
                    balmer_broad_lines=balmer_broad_lines,
                    fix_blended_ratios=fix_blended_ratios,
                    tie_balmer_to_oiii=tie_balmer_to_oiii,
                    multiplet_kw=multiplet_kw,
                )
            except (ValueError, RuntimeError):
                results[variant] = np.nan
                continue
            flam_data = _ujy_to_flam(
                perturbed.flux_ujy - fit_v.continuum, perturbed.wave_um
            )
            flam_model = _ujy_to_flam(fit_v.model_flux, perturbed.wave_um)
            valid = perturbed.mask_valid() & hei_mask
            resid = flam_data - flam_model
            if fit_v.constraints is not None:
                n_free = int(np.sum(fit_v.constraints.free_mask()))
            else:
                n_free = len(fit_v.params)
            results[variant] = _compute_bic(resid, flam_err, valid, n_free)

    return results


def _masked_bic(
    fit: FitResult, spec: Spectrum, mask: np.ndarray, err_scale: float = 1.0,
) -> float:
    """BIC of *fit* scored on the pixels in *mask* only."""
    flam_err = err_scale * _ujy_to_flam(spec.err_ujy, spec.wave_um)
    flam_data = _ujy_to_flam(spec.flux_ujy - fit.continuum, spec.wave_um)
    flam_model = _ujy_to_flam(fit.model_flux, spec.wave_um)
    n_free = (
        int(np.sum(fit.constraints.free_mask()))
        if fit.constraints is not None
        else len(fit.params)
    )
    return _compute_bic(
        flam_data - flam_model, flam_err, spec.mask_valid() & mask, n_free,
    )


def _score_models_on_noise(
    noise: np.ndarray,
    spec: Spectrum,
    z: float,
    narrow_lines: list[str],
    grating: str | None,
    R: float | Callable | None,
    continuum: np.ndarray,
    deg: int,
    narrow_fit: FitResult,
    models: dict[str, dict],
    mask: np.ndarray,
    fit_kw: dict,
) -> dict[str, float]:
    """One bootstrap draw of a per-line BIC stage.

    Every model in *models* (``{name: _fit_model_variant kwargs}``) is
    fitted to the same perturbed spectrum and scored on *mask* with the
    sqrt(2)-larger error the perturbed data carry.  Module-level for
    joblib pickling.
    """
    perturbed = spec.copy()
    perturbed.flux_ujy = spec.flux_ujy + noise * spec.err_ujy
    out: dict[str, float] = {}
    for name, model in models.items():
        try:
            fit_v, _ = _fit_model_variant(
                perturbed, z, narrow_lines, grating, R, continuum, deg,
                n_boot=0, narrow_fit=narrow_fit, n_jobs=1, **model, **fit_kw,
            )
        except (ValueError, RuntimeError):
            out[name] = np.nan
            continue
        out[name] = _masked_bic(fit_v, perturbed, mask, _SQRT2)
    return out


def _run_bic_stage(
    spec: Spectrum,
    z: float,
    narrow_lines: list[str],
    grating: str | None,
    R: float | Callable | None,
    continuum: np.ndarray,
    deg: int,
    narrow_fit: FitResult,
    models: dict[str, dict],
    mask: np.ndarray,
    ref: str,
    *,
    n_boot_bic: int,
    n_jobs: int,
    rng: np.random.Generator,
    bic_delta: float,
    fit_kw: dict,
    desc: str,
) -> tuple[str, dict[str, float], dict[str, np.ndarray], dict[str, FitResult]]:
    """Fit and BIC-score a set of models on one line's window.

    The models differ only in the component under test; everything else
    is held at the configuration already selected.  With
    ``n_boot_bic > 0`` the decision uses the paired bootstrap BIC
    difference, as in the grouped stages; otherwise the real-data BIC on
    *mask*.

    Returns
    -------
    tuple
        ``(selected model, {model: BIC}, {model: bootstrap BICs},
        {model: real-data FitResult})``.  Models whose real-data fit
        fails are dropped.
    """
    fits: dict[str, FitResult] = {}
    bic: dict[str, float] = {}
    for name, model in models.items():
        try:
            fit_v, _ = _fit_model_variant(
                spec, z, narrow_lines, grating, R, continuum, deg,
                n_boot=0, narrow_fit=narrow_fit, n_jobs=n_jobs,
                **model, **fit_kw,
            )
        except (ValueError, RuntimeError):
            bic[name] = np.nan
            continue
        fits[name] = fit_v
        bic[name] = _masked_bic(fit_v, spec, mask)

    boot: dict[str, np.ndarray] = {}
    if n_boot_bic > 0:
        from joblib import Parallel, delayed
        from tqdm import tqdm

        noise = rng.standard_normal((n_boot_bic, len(spec.wave_um)))
        records = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(_score_models_on_noise)(
                noise[i], spec, z, narrow_lines, grating, R, continuum, deg,
                narrow_fit, models, mask, fit_kw,
            )
            for i in range(n_boot_bic)
        )
        records = list(tqdm(records, total=n_boot_bic, desc=desc))
        for name in models:
            boot[name] = np.array([rec.get(name, np.nan) for rec in records])
            if np.any(np.isfinite(boot[name])):
                bic[name] = float(np.nanmedian(boot[name]))

    if ref not in fits:
        return ref, bic, boot, fits
    selected, delta = _select_by_bic(
        {k: v for k, v in bic.items() if k in fits}, ref, bic_delta,
        boot=boot or None,
    )
    logger.info(
        "%s (%s): %s -> %s (dBIC=%.1f)",
        desc, "median" if n_boot_bic > 0 else "single-point",
        ", ".join(f"{k}={v:.1f}" for k, v in bic.items()), selected, delta,
    )
    return selected, bic, boot, fits


def _summarise_selection(selected: dict[str, str], none: str) -> str:
    """One label for a per-line selection.

    *none* if no line took a broad, the variant if every line that took
    one took the same, else ``"mixed"``.  Which lines took it is in the
    per-line dict itself.
    """
    chosen = {v for v in selected.values() if v != none}
    if not chosen:
        return none
    return chosen.pop() if len(chosen) == 1 else "mixed"


def _local_problem(
    spectrum: Spectrum,
    z: float,
    line: str,
    narrow_lines: list[str],
    continuum: np.ndarray,
    grating: str | None,
    R: float | Callable | None,
    fit_kw: dict,
    mask_fn: Callable[[np.ndarray], np.ndarray],
) -> tuple[Spectrum, np.ndarray, list[str], dict, np.ndarray] | None:
    """Crop a per-line BIC test to the pixels around *line*.

    The window is ±max(:data:`_LOCAL_FIT_DV`, 4 instrumental FWHM) about
    the line, and only the narrow lines centred inside it are fitted, on
    the already-fitted global continuum.  Nothing outside the window can
    change the BIC, which is scored on *mask_fn* (±3000 km/s), so fitting
    it only costs time.

    Ties to lines outside the window (narrow Balmer kinematics to [OIII]
    5007, say) drop out, so the narrow line is fitted with free
    kinematics.  It is deliberately not pinned to the narrow-only fit:
    there the [OIII]-tied width is inflated by any broad Balmer wing it
    was forced to absorb (by ~35 % for a broad Hα test case), which
    would bias the narrow null model.  A free narrow line can take up a
    little wing itself, so the test is conservative.

    Returns
    -------
    tuple or None
        ``(spectrum, continuum, lines, fit_kw, BIC mask)`` for the
        window, or ``None`` if it holds too few pixels to fit.
    """
    lam_um = REST_LINES_A[line] * (1.0 + z) * 1e-4
    r_line = float(resolve_R(np.array([lam_um]), grating=grating, R=R)[0])
    dv = max(_LOCAL_FIT_DV, 4.0 * _C_KMS / r_line)
    win = np.abs(spectrum.wave_um / lam_um - 1.0) <= dv / _C_KMS
    if np.sum(win) < 10:
        return None
    sub = Spectrum(
        wave_um=spectrum.wave_um[win], flux_ujy=spectrum.flux_ujy[win],
        err_ujy=spectrum.err_ujy[win], grating=spectrum.grating,
        z=spectrum.z, R=spectrum.R, meta=spectrum.meta,
    )
    lo, hi = sub.wave_um.min(), sub.wave_um.max()
    lines = [
        n for n in narrow_lines
        if n in REST_LINES_A and lo <= REST_LINES_A[n] * (1.0 + z) * 1e-4 <= hi
    ]
    return sub, continuum[win], lines, fit_kw, mask_fn(sub.wave_um)


def _broad_map(
    broad_type: str | dict[str, str] | None,
    candidates: list[str],
) -> dict[str, str]:
    """Normalise a broad specification to ``{line: variant}``.

    A string applies one variant to every line in *candidates* (the
    grouped mode); a dict gives each line its own variant (per-line
    mode), with ``"narrow"`` / ``"off"`` entries meaning no broad.
    """
    if broad_type is None:
        return {}
    if isinstance(broad_type, dict):
        return {
            n: v for n, v in broad_type.items() if v not in ("narrow", "off", None)
        }
    return {n: broad_type for n in candidates}


def _variant_label(
    broad_type: str | dict[str, str] | None,
    oiii_broad_type: str | None = None,
    hei_broad_type: str | dict[str, str] | None = None,
) -> str:
    """Name of a model variant, e.g. ``"broad1+oiii_both"``.

    Per-line specifications are written ``"HALPHA:broad1"``, with He I
    entries wrapped as ``"hei[HEI_5877:broad1]"``.
    """

    def fmt(spec):
        return ",".join(f"{n}:{v}" for n, v in spec.items())

    parts = []
    if isinstance(broad_type, dict):
        if _broad_map(broad_type, []):
            parts.append(fmt(_broad_map(broad_type, [])))
    elif broad_type is not None:
        parts.append(broad_type)
    if oiii_broad_type is not None:
        parts.append(f"oiii_{oiii_broad_type}")
    if isinstance(hei_broad_type, dict):
        if _broad_map(hei_broad_type, []):
            parts.append(f"hei[{fmt(_broad_map(hei_broad_type, []))}]")
    elif hei_broad_type is not None:
        parts.append(f"hei_{hei_broad_type}")
    return "+".join(parts) if parts else "narrow"


def _add_broad_lines(
    line_names: list[str],
    broad_type: str | dict[str, str] | None,
    *,
    oiii_broad_type: str | None = None,
    hei_broad_type: str | dict[str, str] | None = None,
    balmer_broad_lines: list[str] | None = None,
) -> list[str]:
    """Add broad Balmer, [OIII], and/or He I entries to a line list.

    Parameters
    ----------
    line_names : list of str
        Base narrow line names.
    broad_type : {"broad1", "broad2", "both", None} or dict
        Balmer broad variant.  ``None`` skips Balmer broad lines.  A
        dict ``{line: variant}`` gives each Balmer line its own variant
        (per-line selection); *balmer_broad_lines* is then ignored.
    balmer_broad_lines : list of str, optional
        Balmer lines that receive a string *broad_type* (default
        :data:`BROAD_CANDIDATES`).
    oiii_broad_type : {"broad1", "broad2", "both", None}
        [OIII] broad variant.  ``None`` skips OIII broad lines.
        Mirrors the Balmer mapping: BROAD1 = intermediate (FWHM
        500–2000 km/s, outflow), BROAD2 = very broad (FWHM
        2000–5000 km/s, fast wind).  The ``_BROAD`` / ``_BROAD2``
        suffixes trigger the matching velocity bounds in
        ``jwspecfit.fitter`` automatically.
    hei_broad_type : {"broad1", "broad2", "both", None} or dict
        He I broad variant, for every He I candidate (string) or per
        line (dict).

    Returns
    -------
    list of str
        Extended line list with broad entries.
    """
    balmer = _broad_map(broad_type, balmer_broad_lines or BROAD_CANDIDATES)
    groups = (
        (BROAD_CANDIDATES, balmer),
        (OIII_BROAD_CANDIDATES, _broad_map(oiii_broad_type, OIII_BROAD_CANDIDATES)),
        (HEI_BROAD_CANDIDATES, _broad_map(hei_broad_type, HEI_BROAD_CANDIDATES)),
    )
    extended = list(line_names)
    for candidates, spec in groups:
        # Candidate order, not dict order, so the parameter vector does
        # not depend on the order lines were selected in.
        for base in candidates:
            if base not in line_names or base not in spec:
                continue
            suffixes = []
            if spec[base] in ("broad1", "both"):
                suffixes.append("_BROAD")
            if spec[base] in ("broad2", "both"):
                suffixes.append("_BROAD2")
            for suffix in suffixes:
                bname = f"{base}{suffix}"
                if bname not in extended:
                    extended.append(bname)
                    REST_LINES_A[bname] = REST_LINES_A[base]
    return extended


def _make_broad_constraints(line_names: list[str]) -> ConstraintSet:
    """Build constraints that do NOT tie broad Balmer widths to OIII."""
    cs = ConstraintSet(line_names, tie_nii=True, tie_balmer_to_oiii=True)

    # Override: broad lines should NOT have their widths tied.
    # We handle this by customising the free_mask and apply methods.
    # For now, the base ConstraintSet only ties narrow Balmer widths.
    # Broad lines have "_BROAD" suffix so they won't match the tie targets.
    return cs


def _fit_model_variant(
    spec: Spectrum,
    z: float,
    line_names: list[str],
    grating: str | None,
    R: float | Callable | None,
    continuum: np.ndarray,
    deg: int,
    broad_type: str | dict[str, str] | None = None,
    n_boot: int = 200,
    narrow_fit: FitResult | None = None,
    n_jobs: int = -1,
    sigma_factor: float = 1.0,
    centroid_vmax: float = 500.0,
    moving_average: bool | int = False,
    tie_uv_doublets: bool = True,
    tie_uv_centroids: bool = True,
    tie_uv_widths: bool = False,
    sigma_overrides: dict[str, tuple[float, float]] | None = None,
    centroid_overrides: dict[str, tuple[float, float]] | None = None,
    niv_doublet_ratio: float | None = None,
    ciii_doublet_ratio: float | None = None,
    oiii_broad_type: str | None = None,
    hei_broad_type: str | dict[str, str] | None = None,
    centroid_max_sigma: float = 1.0,
    balmer_broad_lines: list[str] | None = None,
    tie_balmer_to_oiii: bool = True,
    fix_blended_ratios: bool = False,
    multiplet_kw: dict | None = None,
) -> tuple[FitResult, float]:
    """Fit a specific model variant and return (FitResult, BIC).

    Parameters
    ----------
    broad_type : str, dict or None
        ``None`` for narrow-only, or ``"broad1"``, ``"broad2"``, ``"both"``
        for every line in *balmer_broad_lines*, or ``{line: variant}`` for
        a per-line Balmer configuration.
    hei_broad_type : str, dict or None
        He I broad variant, for every candidate (string) or per line (dict).
    balmer_broad_lines : list of str, optional
        Balmer lines that receive *broad_type* (default
        :data:`BROAD_CANDIDATES`).
    narrow_fit : FitResult or None
        Narrow-only fit results used to seed narrow line parameters
        when fitting broad variants.
    multiplet_kw : dict, optional
        ``optical_multiplets``, ``niii_optical_ratio_mode`` and
        ``tie_multiplet_width_to`` for :func:`~jwspecfit.fitter.fit_lines`.

    Returns
    -------
    tuple
        ``(FitResult, BIC)``.
    """
    any_broad = bool(
        _broad_map(broad_type, BROAD_CANDIDATES)
        or oiii_broad_type is not None
        or _broad_map(hei_broad_type, HEI_BROAD_CANDIDATES)
    )
    if any_broad:
        fit_lines_list = _add_broad_lines(
            line_names, broad_type,
            oiii_broad_type=oiii_broad_type,
            hei_broad_type=hei_broad_type,
            balmer_broad_lines=balmer_broad_lines,
        )
    else:
        fit_lines_list = list(line_names)

    # Build parameter hints from narrow-only fit to seed narrow lines.
    # Taken from the per-line results, not by indexing ``params``: Lya (a separate 4-parameter
    # skewed profile, not one of the Gaussians) can be among the line names without a
    # [A, mu, sigma] slot, which used to shift every index past it (IndexError).
    p0_hint = None
    if narrow_fit is not None and any_broad:
        p0_hint = {
            name: (lr.amplitude, lr.centroid_A, lr.sigma_A)
            for name, lr in narrow_fit.lines.items()
            if name != "Lya"
        }

    variant_label = _variant_label(broad_type, oiii_broad_type, hei_broad_type)
    result = fit_lines(
        spec, z, grating=grating, R=R, lines=fit_lines_list, deg=deg, n_boot=n_boot,
        n_jobs=n_jobs, sigma_factor=sigma_factor, centroid_vmax=centroid_vmax,
        centroid_max_sigma=centroid_max_sigma,
        moving_average=moving_average, tie_uv_doublets=tie_uv_doublets,
        tie_uv_centroids=tie_uv_centroids,
        tie_uv_widths=tie_uv_widths,
        sigma_overrides=sigma_overrides,
        centroid_overrides=centroid_overrides,
        niv_doublet_ratio=niv_doublet_ratio,
        ciii_doublet_ratio=ciii_doublet_ratio,
        continuum=continuum, fix_blended_ratios=fix_blended_ratios,
        tie_balmer_to_oiii=tie_balmer_to_oiii,
        **(multiplet_kw or {}),
        _label=variant_label, _p0_hint=p0_hint,
    )

    # Compute BIC.
    flam_err = _ujy_to_flam(spec.err_ujy, spec.wave_um)
    flam_data = _ujy_to_flam(spec.flux_ujy - result.continuum, spec.wave_um)
    flam_model = _ujy_to_flam(result.model_flux, spec.wave_um)
    valid = spec.mask_valid()
    resid = flam_data - flam_model

    if result.constraints is not None:
        n_free = int(np.sum(result.constraints.free_mask()))
    else:
        n_free = len(result.params)

    bic = _compute_bic(resid, flam_err, valid, n_free)

    return result, bic


def _fit_with_broad_single(
    spectrum: Spectrum,
    z: float,
    *,
    grating: str | None = None,
    R: float | Callable | None = None,
    lines: list[str] | None = None,
    deg: int = 2,
    fit_balmer_broad: bool = False,
    balmer_broad_lines: list[str] | None = None,
    fit_oiii_broad: bool = False,
    fit_hei_broad: bool = False,
    broad_selection: str = "per_line",
    n_boot: int = 1000,
    n_boot_bic: int = 100,
    n_jobs: int = -1,
    snr_threshold: float = 5.0,
    oiii_snr_threshold: float = 5.0,
    hei_snr_threshold: float = 5.0,
    bic_delta: float = BIC_DELTA_THRESHOLD,
    sigma_factor: float = 1.0,
    centroid_vmax: float = 500.0,
    centroid_max_sigma: float = 1.0,
    moving_average: bool | int = False,
    tie_uv_doublets: bool = True,
    tie_uv_centroids: bool = True,
    tie_uv_widths: bool = False,
    sigma_overrides: dict[str, tuple[float, float]] | None = None,
    centroid_overrides: dict[str, tuple[float, float]] | None = None,
    niv_doublet_ratio: float | None = None,
    ciii_doublet_ratio: float | None = None,
    wave_range_A: tuple[float, float] | None = None,
    clip_sigma: float = 2.5,
    lya_break: bool = False,
    tie_balmer_to_oiii: bool = True,
    fix_blended_ratios: bool = False,
    optical_multiplets: bool | list[str] = False,
    niii_optical_ratio_mode: str = "lte",
    tie_multiplet_width_to: str | float | dict | None = None,
    mask_kms: float | None = None,
    mask_kms_strong: float | None = None,
    mask_kms_lines: dict[str, float] | None = None,
    seed: int | None = 42,
    _print_R: bool = True,
) -> BroadFitResult:
    """Fit emission lines with optional BIC-selected broad components.

    Two independent BIC tests can be enabled:

    - **Balmer broad** (``fit_balmer_broad``): tests narrow vs.
      narrow + intermediate broad (FWHM 500–2000 km/s) vs.
      narrow + very broad (FWHM 2000–5000 km/s) vs. narrow + both.
      Gated by ``snr_threshold`` on the strongest line in
      ``balmer_broad_lines`` (Hα by default).
    - **[OIII] broad** (``fit_oiii_broad``): tests baseline vs.
      baseline + broad [OIII] 5007/4959 (outflow signature).  Gated
      by ``oiii_snr_threshold`` on [OIII] 5007 / 4959.

    The two tests are independent — both can be selected, only one,
    or neither.

    With ``broad_selection="per_line"`` (default) the Balmer and He I
    tests are run line by line: each line gets its own narrow / broad1 /
    broad2 / both comparison, scored on its own ±3000 km/s window, so
    Hα can take a broad component while Hβ does not.  Lines are tested
    strongest first (Hα, Hβ, Hγ, Hδ; He I in
    :data:`HEI_BROAD_CANDIDATES` order), each with the lines already
    decided held at their selected configuration, and each gated on its
    own narrow SNR.  Each test fits only a cropped window around its
    line (see :func:`_local_problem`), which makes it fast; the selected
    configuration is then fitted to the whole spectrum with every tie.
    [OIII] 4959/5007 stay a single test: both arise
    from the same upper level, so a broad component in one and not the
    other is unphysical.  ``broad_selection="grouped"`` restores the
    previous behaviour, in which one variant is chosen for all Balmer
    lines at once (and one for all He I lines).

    Parameters
    ----------
    spectrum : Spectrum
        Input spectrum.
    z : float
        Source redshift.
    grating : str, optional
        Grating name.
    R : float or callable, optional
        Resolving power.
    lines : list of str, optional
        Narrow line list. If ``None``, auto-detected.
    deg : int
        Continuum polynomial degree.
    fit_balmer_broad : bool
        If ``True``, run BIC model selection for a broad Balmer
        component (intermediate / very-broad / both).  Default
        ``False`` — opt in only when you want to test for a BLR or
        outflow signature on Hα/Hβ.
    balmer_broad_lines : list of str, optional
        Balmer lines that get the broad component, chosen from
        :data:`BROAD_CANDIDATES` (``"HALPHA"``, ``"HBETA"``, ``"HDELTA"``,
        ``"HGAMMA"``); e.g. ``["HALPHA"]`` tests a broad Hα alone.  ``None``
        (default) uses all four.  The bootstrap BIC is scored on the
        Hα/Hβ windows among them, or on their own windows if neither is
        included.
    fit_oiii_broad : bool
        If ``True``, run an independent BIC test for a broad component
        on [OIII] 5007/4959.  Decoupled from the Balmer test.  Default
        ``False`` — opt in only when looking for outflow signatures.
    fit_hei_broad : bool
        If ``True``, run an independent BIC test for a broad component
        on all observable He I lines (5877/6680/4472/...).  Within
        each tier all HeI broads share kinematics (anchored on first
        present).  Default ``False``.
    broad_selection : {"per_line", "grouped"}
        How the Balmer and He I tests decide.  ``"per_line"`` (default)
        gives each line its own BIC test and lets lines differ;
        ``"grouped"`` applies one BIC-selected variant to every line of
        the group (the behaviour before this option existed).
    n_boot : int
        Number of bootstrap iterations for flux uncertainties (default 1000).
    n_boot_bic : int
        Number of bootstrap draws for BIC model selection (default 100).
        Each draw adds a noise realisation to the data, scores every model
        on it (with the sqrt(2)-larger noise the perturbed data carry), and
        the decision uses the median of the paired difference
        ``BIC_simpler - BIC_complex``.  Set to 0 to decide on the real-data
        BIC alone.
    n_jobs : int
        Number of parallel jobs for bootstrap. ``-1`` uses all cores,
        ``1`` runs sequentially. Default ``-1``.
    snr_threshold : float
        Minimum SNR of the strongest requested Balmer line the spectrum
        covers (Hα > Hβ > Hγ > Hδ) to attempt the Balmer broad fit
        (default 5.0).
    oiii_snr_threshold : float
        Minimum [OIII] 5007 / 4959 SNR to attempt the OIII broad fit
        (default 5.0).
    bic_delta : float
        ΔBIC threshold for accepting a more complex model (default 6.0).
    wave_range_A : tuple of float, optional
        Observed-frame ``(lo, hi)`` window (Å); the fit and every BIC
        comparison use only these pixels.
    clip_sigma : float
        Continuum sigma-clipping threshold (default 2.5).
    lya_break : bool
        Suppress the continuum blueward of Lyα (enabled automatically
        when ``"Lya"`` is fitted).
    tie_balmer_to_oiii : bool
        Tie narrow Balmer kinematics to [OIII] 5007 (default ``True``), as
        in :func:`jwspecfit.fitter.fit_lines`; applies to every model
        compared.
    fix_blended_ratios : bool
        Fix the flux ratio of UV doublets closer than two FWHM (default
        ``False``), as in :func:`jwspecfit.fitter.fit_lines`.
    optical_multiplets, niii_optical_ratio_mode, tie_multiplet_width_to
        WR-bump multiplet fitting, as in :func:`jwspecfit.fitter.fit_lines`;
        applies to every model compared.
    mask_kms, mask_kms_strong : float, optional
        Velocity half-width (km/s) of the continuum masks around ordinary
        and strong lines (``None``: 600 and 1500); see
        :func:`jwspecfit.continuum.fit_continuum`.  Every model is fitted on
        one shared continuum.
    mask_kms_lines : dict, optional
        Per-line mask half-widths (km/s), overriding the two above.
    max_absorbed_frac : float
        Threshold of the absorbed-flux check (default 0.01), run on the
        selected model as in :func:`jwspecfit.fitter.fit_lines`; results in
        ``best_fit.continuum_check`` and each line's ``absorbed_frac``.
    auto_widen : bool
        If ``True`` (default), widen the masks of flagged lines x1.5 (up to
        three times) and repeat the whole selection on the new continuum,
        since the continuum can change which model wins.
    seed : int or None
        Seed of the BIC bootstrap noise (default 42), so a rerun selects
        the same model.  ``None`` draws fresh noise each call.

    Returns
    -------
    BroadFitResult
    """
    lines = canonical_line_names(lines)
    balmer_broad_lines = _resolve_balmer_broad_lines(balmer_broad_lines)
    if broad_selection not in ("per_line", "grouped"):
        raise ValueError(
            f"broad_selection must be 'per_line' or 'grouped', not "
            f"{broad_selection!r}."
        )
    per_line = broad_selection == "per_line"
    # One seeded stream for every BIC bootstrap stage, so a rerun selects
    # the same model.
    bic_rng = np.random.default_rng(seed)
    grating = grating or spectrum.grating
    R = R or spectrum.R

    if wave_range_A is not None:
        lo_A, hi_A = wave_range_A
        win = (spectrum.wave_A >= lo_A) & (spectrum.wave_A <= hi_A)
        if np.sum(win) < 10:
            raise ValueError(
                f"Fit window [{lo_A:.0f}, {hi_A:.0f}] Å contains only {np.sum(win)} pixels."
            )
        spectrum = Spectrum(
            wave_um=spectrum.wave_um[win], flux_ujy=spectrum.flux_ujy[win],
            err_ujy=spectrum.err_ujy[win], grating=spectrum.grating, z=spectrum.z,
            R=spectrum.R, meta=spectrum.meta,
        )

    # Print resolving power once for the top-level broad-fitting call.
    if _print_R:
        R_arr = resolve_R(spectrum.wave_um, grating=grating, R=R)
        R_med = float(np.median(R_arr))
        R_lo, R_hi = float(np.min(R_arr)), float(np.max(R_arr))
        if abs(R_hi - R_lo) < 10:
            print(f"Resolving power: R = {R_med:.0f}")
        else:
            print(f"Resolving power: R \u2248 {R_med:.0f} (range {R_lo:.0f}\u2013{R_hi:.0f})")

    # Determine narrow line list.
    if lines is None:
        if grating is not None:
            candidate = get_line_list(grating)
        else:
            candidate = get_line_list("prism")
        narrow_lines = observable_lines(
            candidate, z, spectrum.wave_um.min(), spectrum.wave_um.max()
        )
    else:
        narrow_lines = list(lines)
    from .multiplets import add_multiplet_lines, resolve_optical_multiplets

    multiplet_kw = dict(
        optical_multiplets=optical_multiplets,
        niii_optical_ratio_mode=niii_optical_ratio_mode,
        tie_multiplet_width_to=tie_multiplet_width_to,
    )
    narrow_lines = add_multiplet_lines(
        narrow_lines, resolve_optical_multiplets(optical_multiplets), z,
        spectrum.wave_um.min(), spectrum.wave_um.max(), only_listed=lines is not None,
    )

    # Continuum, shared by every model variant (passed to each fit, so all
    # models are compared on the same continuum).
    # Lines widened by the absorbed-flux check (a broad component's mask is
    # centred on its narrow line) join the mask list.
    cont_lines = narrow_lines + [n for n in (mask_kms_lines or {}) if n not in narrow_lines]
    continuum = fit_continuum(
        spectrum.wave_um, spectrum.flux_ujy, spectrum.err_ujy,
        z, cont_lines, grating=grating, R=R, deg=deg,
        clip_sigma=clip_sigma, moving_average=moving_average,
        lya_break=lya_break or "Lya" in narrow_lines,
        mask_kms=mask_kms, mask_kms_strong=mask_kms_strong,
        mask_kms_lines=mask_kms_lines,
    )

    # Settings every model variant shares (per-line stages).
    fit_kw = dict(
        sigma_factor=sigma_factor, centroid_vmax=centroid_vmax,
        centroid_max_sigma=centroid_max_sigma, moving_average=moving_average,
        tie_uv_doublets=tie_uv_doublets, tie_uv_centroids=tie_uv_centroids,
        tie_uv_widths=tie_uv_widths, sigma_overrides=sigma_overrides,
        centroid_overrides=centroid_overrides,
        niv_doublet_ratio=niv_doublet_ratio,
        ciii_doublet_ratio=ciii_doublet_ratio,
        balmer_broad_lines=balmer_broad_lines,
        fix_blended_ratios=fix_blended_ratios,
        tie_balmer_to_oiii=tie_balmer_to_oiii,
        multiplet_kw=multiplet_kw,
    )
    stage_kw = dict(
        n_boot_bic=n_boot_bic, n_jobs=n_jobs, rng=bic_rng, bic_delta=bic_delta,
    )

    # --- Phase 1: fast fits without bootstrap for BIC comparison ---
    fit_narrow, bic_narrow = _fit_model_variant(
        spectrum, z, narrow_lines, grating, R, continuum, deg,
        broad_type=None, n_boot=0, n_jobs=n_jobs,
        sigma_factor=sigma_factor, centroid_vmax=centroid_vmax,
        centroid_max_sigma=centroid_max_sigma,
        moving_average=moving_average, tie_uv_doublets=tie_uv_doublets,
        tie_uv_centroids=tie_uv_centroids,
        tie_uv_widths=tie_uv_widths,
        sigma_overrides=sigma_overrides,
        centroid_overrides=centroid_overrides,
        niv_doublet_ratio=niv_doublet_ratio,
        ciii_doublet_ratio=ciii_doublet_ratio,
        fix_blended_ratios=fix_blended_ratios,
        tie_balmer_to_oiii=tie_balmer_to_oiii,
        multiplet_kw=multiplet_kw,
    )

    bic_b1 = np.nan
    bic_b2 = np.nan
    bic_both = np.nan
    all_fits: dict[str, FitResult] = {"narrow": fit_narrow}

    bic_boot_dist: dict[str, np.ndarray] = {}

    if not fit_balmer_broad and not fit_oiii_broad and not fit_hei_broad:
        # Narrow-only: skip every BIC stage and just return the (optionally
        # bootstrapped) narrow fit.
        if n_boot > 0:
            fit_narrow, bic_narrow = _fit_model_variant(
                spectrum, z, narrow_lines, grating, R, continuum, deg,
                broad_type=None, n_boot=n_boot, n_jobs=n_jobs,
                sigma_factor=sigma_factor, centroid_vmax=centroid_vmax,
                centroid_max_sigma=centroid_max_sigma,
                moving_average=moving_average, tie_uv_doublets=tie_uv_doublets,
                tie_uv_centroids=tie_uv_centroids,
                tie_uv_widths=tie_uv_widths,
                sigma_overrides=sigma_overrides,
                centroid_overrides=centroid_overrides,
                niv_doublet_ratio=niv_doublet_ratio,
                ciii_doublet_ratio=ciii_doublet_ratio,
                fix_blended_ratios=fix_blended_ratios,
                tie_balmer_to_oiii=tie_balmer_to_oiii,
                multiplet_kw=multiplet_kw,
            )
            all_fits["narrow"] = fit_narrow
        return BroadFitResult(
            best_fit=fit_narrow,
            selected_model="narrow",
            bic_narrow=bic_narrow,
            bic_broad1=bic_b1,
            bic_broad2=bic_b2,
            bic_both=bic_both,
            all_fits=all_fits,
        )

    # Gate on the strongest requested Balmer line (Hα unless excluded).
    # Only lines the spectrum covers can gate: Halpha out of range (G395M at
    # z > 6.8, G235M) used to give SNR 0 and silently skip the test.
    gate_line = next(
        (n for n in ("HALPHA", "HBETA", "HGAMMA", "HDELTA")
         if n in balmer_broad_lines and n in fit_narrow.lines),
        None,
    )
    gate_snr = fit_narrow.lines[gate_line].snr if gate_line is not None else 0.0

    # The grouped test below; per-line mode runs its own after it.
    skip_balmer_bic = (
        (not fit_balmer_broad) or per_line or (gate_snr < snr_threshold)
    )
    if skip_balmer_bic:
        if fit_balmer_broad and not per_line:
            logger.info(
                "%s SNR=%.1f < %.1f; skipping Balmer broad fitting "
                "(OIII broad still tested if requested).",
                gate_line, gate_snr, snr_threshold,
            )
        best_name = "narrow"

    # Determine which Balmer variants to fit.
    variants_to_fit: list[str] = ["narrow"]
    if not skip_balmer_bic:
        variants_to_fit.extend(["broad1", "broad2", "both"])

    # --- Phase 2: BIC model selection ---
    if not skip_balmer_bic and n_boot_bic > 0:
        # Bootstrap BIC on Balmer pixels only.
        from joblib import Parallel, delayed
        from tqdm import tqdm

        # Score on the Hα/Hβ windows among the requested lines; Hγ/Hδ
        # set the window only when neither is requested.
        bic_lines = [
            n for n in ("HALPHA", "HBETA") if n in balmer_broad_lines
        ] or balmer_broad_lines
        balmer_mask = _balmer_pixel_mask(spectrum.wave_um, z, lines=bic_lines)
        rng = bic_rng
        noise_vectors = rng.standard_normal((n_boot_bic, len(spectrum.wave_um)))

        bic_records: list[dict[str, float]] = Parallel(
            n_jobs=n_jobs, return_as="generator"
        )(
            delayed(_bic_bootstrap_single)(
                noise_vectors[i],
                spectrum, z, narrow_lines, grating, R, continuum, deg,
                fit_narrow, balmer_mask, variants_to_fit, sigma_factor,
                centroid_vmax, moving_average, tie_uv_doublets,
                tie_uv_centroids, tie_uv_widths, sigma_overrides,
                centroid_overrides, niv_doublet_ratio, ciii_doublet_ratio,
                centroid_max_sigma=centroid_max_sigma,
                balmer_broad_lines=balmer_broad_lines,
                fix_blended_ratios=fix_blended_ratios,
                tie_balmer_to_oiii=tie_balmer_to_oiii,
                multiplet_kw=multiplet_kw,
            )
            for i in range(n_boot_bic)
        )
        bic_records = list(tqdm(
            bic_records, total=n_boot_bic, desc="BIC bootstrap",
        ))

        # Aggregate into arrays and compute medians.
        for variant in variants_to_fit:
            bic_boot_dist[variant] = np.array(
                [rec[variant] for rec in bic_records]
            )

        bic_medians = {v: float(np.nanmedian(bic_boot_dist[v])) for v in variants_to_fit}
        bic_narrow = bic_medians.get("narrow", bic_narrow)
        bic_b1 = bic_medians.get("broad1", bic_b1)
        bic_b2 = bic_medians.get("broad2", bic_b2)
        bic_both = bic_medians.get("both", bic_both)

        # Also do a single real-data fit for each variant (for all_fits dict).
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=len(variants_to_fit)) as pool:
            futures = {}
            for variant in variants_to_fit:
                if variant == "narrow":
                    continue  # already have fit_narrow
                broad_type = variant
                futures[variant] = pool.submit(
                    _fit_model_variant,
                    spectrum, z, narrow_lines, grating, R, continuum, deg,
                    broad_type, 0, fit_narrow, 1, sigma_factor, centroid_vmax,
                    moving_average, tie_uv_doublets, tie_uv_centroids, tie_uv_widths,
                    sigma_overrides, centroid_overrides, niv_doublet_ratio, ciii_doublet_ratio,
                    centroid_max_sigma=centroid_max_sigma,
                    balmer_broad_lines=balmer_broad_lines,
                    fix_blended_ratios=fix_blended_ratios,
                    tie_balmer_to_oiii=tie_balmer_to_oiii,
                    multiplet_kw=multiplet_kw,
                )
            for variant, fut in futures.items():
                fit_v, _ = fut.result()
                all_fits[variant] = fit_v

    elif not skip_balmer_bic:
        # Single-point BIC (n_boot_bic=0).
        from concurrent.futures import ThreadPoolExecutor

        broad_variants = [v for v in variants_to_fit if v != "narrow"]
        with ThreadPoolExecutor(max_workers=len(broad_variants) or 1) as pool:
            bic_futures: dict[str, any] = {}
            for variant in broad_variants:
                fut = pool.submit(
                    _fit_model_variant,
                    spectrum, z, narrow_lines, grating, R, continuum, deg,
                    variant, 0, fit_narrow, n_jobs, sigma_factor, centroid_vmax,
                    moving_average, tie_uv_doublets, tie_uv_centroids, tie_uv_widths,
                    sigma_overrides, centroid_overrides, niv_doublet_ratio, ciii_doublet_ratio,
                    centroid_max_sigma=centroid_max_sigma,
                    balmer_broad_lines=balmer_broad_lines,
                    fix_blended_ratios=fix_blended_ratios,
                    tie_balmer_to_oiii=tie_balmer_to_oiii,
                    multiplet_kw=multiplet_kw,
                )
                bic_futures[variant] = fut

            for variant, fut in bic_futures.items():
                fit_v, bic_v = fut.result()
                all_fits[variant] = fit_v
                if variant == "broad1":
                    bic_b1 = bic_v
                elif variant == "broad2":
                    bic_b2 = bic_v
                elif variant == "both":
                    bic_both = bic_v

    # --- Phase 3: select best Balmer model by BIC ---
    if not skip_balmer_bic:
        candidates = {
            "narrow": bic_narrow,
            "broad1": bic_b1,
            "broad2": bic_b2,
            "both": bic_both,
        }
        best_name, delta = _select_by_bic(
            candidates, "narrow", bic_delta, boot=bic_boot_dist or None,
        )
        if best_name == "narrow":
            logger.info("Best ΔBIC=%.1f < %.1f; keeping narrow model.", delta, bic_delta)

        bic_src = "median" if n_boot_bic > 0 else "single-point"
        logger.info(
            "BIC selection (%s): narrow=%.1f, broad1=%.1f, broad2=%.1f, both=%.1f → %s",
            bic_src, bic_narrow, bic_b1, bic_b2, bic_both, best_name,
        )

    # --- Phase 3 (per-line): one BIC test per Balmer line ---
    def per_line_tests(candidates, ref, snr_min, model_for, mask_for):
        """Run one local BIC test per line; returns selections and BICs."""
        chosen: dict[str, str] = {}
        selected: dict[str, str] = {}
        bics: dict[str, dict[str, float]] = {}
        boots: dict[str, dict[str, np.ndarray]] = {}
        for line in candidates:
            lr = fit_narrow.lines.get(line)
            snr = lr.snr if lr is not None else 0.0
            if snr < snr_min:
                logger.info(
                    "%s SNR=%.1f < %.1f; no broad test for it.", line, snr, snr_min,
                )
                continue
            local = _local_problem(
                spectrum, z, line, narrow_lines, continuum,
                grating, R, fit_kw, mask_for(line),
            )
            if local is None:
                logger.info("%s: too few pixels around it; no broad test.", line)
                continue
            sub, sub_cont, sub_lines, sub_kw, mask = local
            models = {
                v: model_for(chosen, line, v)
                for v in (ref, "broad1", "broad2", "both")
            }
            sel, bic, boot, fits = _run_bic_stage(
                sub, z, sub_lines, grating, R, sub_cont, deg, fit_narrow,
                models, mask, ref, desc=f"{line} BIC", fit_kw=sub_kw,
                **stage_kw,
            )
            selected[line], bics[line], boots[line] = sel, bic, boot
            # Local-window fits, keyed apart from the full-model labels
            # ("HALPHA:broad2"), which name the final per-line model.
            for v, fit_v in fits.items():
                all_fits[f"local:{line}:{v}"] = fit_v
            if sel != ref:
                chosen[line] = sel
        return chosen, selected, bics, boots

    balmer_selected: dict[str, str] = {}
    bic_balmer_lines: dict[str, dict[str, float]] = {}
    bic_balmer_lines_boot: dict[str, dict[str, np.ndarray]] = {}
    if per_line and fit_balmer_broad:
        balmer_map, balmer_selected, bic_balmer_lines, bic_balmer_lines_boot = (
            per_line_tests(
                [n for n in ("HALPHA", "HBETA", "HGAMMA", "HDELTA")
                 if n in balmer_broad_lines and n in fit_narrow.lines],
                "narrow", snr_threshold,
                lambda chosen, line, v: {"broad_type": {**chosen, line: v}},
                lambda line: lambda w: _balmer_pixel_mask(w, z, lines=(line,)),
            )
        )
        balmer_baseline = balmer_map or None
        balmer_baseline_fit = fit_narrow
        best_name = _summarise_selection(balmer_selected, "narrow")
    else:
        balmer_baseline = None if best_name == "narrow" else best_name
        balmer_baseline_fit = all_fits.get(best_name, fit_narrow)
        if not skip_balmer_bic:
            balmer_selected = {
                n: best_name for n in balmer_broad_lines if n in fit_narrow.lines
            }

    # --- Phase 3.5: independent [OIII] outflow BIC test ---
    # Mirrors the Balmer Phase 3 logic but on OIII pixels.  Variants:
    # "off" / "broad1" / "broad2" / "both", with the same BROAD1 /
    # BROAD2 velocity bounds as Balmer (outflow / fast wind).
    oiii_selected = "off"
    bic_oiii = {
        "off": float("nan"),
        "broad1": float("nan"),
        "broad2": float("nan"),
        "both": float("nan"),
    }
    bic_oiii_boot: dict[str, np.ndarray] = {}

    baseline_broad = balmer_baseline
    oiii_candidates_present = [
        n for n in OIII_BROAD_CANDIDATES if n in narrow_lines
    ]

    if fit_oiii_broad and oiii_candidates_present:
        # SNR gate: use the best narrow OIII SNR from the Stage-1 baseline.
        baseline_fit = balmer_baseline_fit
        oiii_snr = 0.0
        for cand in oiii_candidates_present:
            lr = baseline_fit.lines.get(cand)
            if lr is not None and lr.snr > oiii_snr:
                oiii_snr = lr.snr

        if oiii_snr < oiii_snr_threshold:
            logger.info(
                "[OIII] SNR=%.1f < %.1f; skipping OIII broad test.",
                oiii_snr, oiii_snr_threshold,
            )
        else:
            oiii_mask = _oiii_pixel_mask(spectrum.wave_um, z)
            balmer_mask_for_oiii = _balmer_pixel_mask(spectrum.wave_um, z)
            oiii_variants = ["off", "broad1", "broad2", "both"]

            if n_boot_bic > 0:
                from joblib import Parallel, delayed
                from tqdm import tqdm

                rng = bic_rng
                noise_vectors = rng.standard_normal(
                    (n_boot_bic, len(spectrum.wave_um))
                )
                oiii_records: list[dict[str, float]] = Parallel(
                    n_jobs=n_jobs, return_as="generator"
                )(
                    delayed(_bic_bootstrap_single)(
                        noise_vectors[i],
                        spectrum, z, narrow_lines, grating, R, continuum, deg,
                        fit_narrow, balmer_mask_for_oiii,
                        [],  # skip Balmer variants in this pass
                        sigma_factor, centroid_vmax, moving_average,
                        tie_uv_doublets, tie_uv_centroids, tie_uv_widths,
                        sigma_overrides, centroid_overrides,
                        niv_doublet_ratio, ciii_doublet_ratio,
                        oiii_variants, baseline_broad, oiii_mask,
                        centroid_max_sigma=centroid_max_sigma,
                        balmer_broad_lines=balmer_broad_lines,
                        fix_blended_ratios=fix_blended_ratios,
                        tie_balmer_to_oiii=tie_balmer_to_oiii,
                        multiplet_kw=multiplet_kw,
                    )
                    for i in range(n_boot_bic)
                )
                oiii_records = list(tqdm(
                    oiii_records, total=n_boot_bic, desc="OIII BIC bootstrap",
                ))
                for v in oiii_variants:
                    bic_oiii_boot[v] = np.array(
                        [rec.get(v, np.nan) for rec in oiii_records]
                    )
                    bic_oiii[v] = float(np.nanmedian(bic_oiii_boot[v]))
            else:
                # Single-point BIC on real data.
                flam_err = _ujy_to_flam(spectrum.err_ujy, spectrum.wave_um)
                for v in oiii_variants:
                    oiii_type = None if v == "off" else v
                    try:
                        fit_v, _ = _fit_model_variant(
                            spectrum, z, narrow_lines, grating, R, continuum, deg,
                            broad_type=baseline_broad, n_boot=0,
                            narrow_fit=fit_narrow,
                            n_jobs=n_jobs, sigma_factor=sigma_factor,
                            centroid_vmax=centroid_vmax,
                            centroid_max_sigma=centroid_max_sigma,
                            moving_average=moving_average,
                            tie_uv_doublets=tie_uv_doublets,
                            tie_uv_centroids=tie_uv_centroids,
                            tie_uv_widths=tie_uv_widths,
                            sigma_overrides=sigma_overrides,
                            centroid_overrides=centroid_overrides,
                            niv_doublet_ratio=niv_doublet_ratio,
                            ciii_doublet_ratio=ciii_doublet_ratio,
                            oiii_broad_type=oiii_type,
                            balmer_broad_lines=balmer_broad_lines,
                            fix_blended_ratios=fix_blended_ratios,
                            tie_balmer_to_oiii=tie_balmer_to_oiii,
                            multiplet_kw=multiplet_kw,
                        )
                    except (ValueError, RuntimeError):
                        bic_oiii[v] = float("nan")
                        continue
                    flam_data = _ujy_to_flam(
                        spectrum.flux_ujy - fit_v.continuum, spectrum.wave_um
                    )
                    flam_model = _ujy_to_flam(fit_v.model_flux, spectrum.wave_um)
                    valid = spectrum.mask_valid() & oiii_mask
                    resid = flam_data - flam_model
                    nf = (
                        int(np.sum(fit_v.constraints.free_mask()))
                        if fit_v.constraints is not None
                        else len(fit_v.params)
                    )
                    bic_oiii[v] = _compute_bic(resid, flam_err, valid, nf)

            # Selection: pick lowest BIC; require ΔBIC ≥ bic_delta vs "off".
            if any(np.isfinite(v) for v in bic_oiii.values()):
                best_oiii, delta = _select_by_bic(
                    bic_oiii, "off", bic_delta, boot=bic_oiii_boot or None,
                )
                if best_oiii == "off":
                    logger.info(
                        "[OIII] best ΔBIC=%.1f < %.1f; keeping no OIII broad.",
                        delta, bic_delta,
                    )
                oiii_selected = best_oiii
                bic_src = "median" if n_boot_bic > 0 else "single-point"
                logger.info(
                    "[OIII] BIC (%s): off=%.1f, broad1=%.1f, broad2=%.1f, "
                    "both=%.1f → %s",
                    bic_src, bic_oiii["off"], bic_oiii["broad1"],
                    bic_oiii["broad2"], bic_oiii["both"], oiii_selected,
                )

    oiii_broad_type_sel = None if oiii_selected == "off" else oiii_selected

    # --- Phase 3.6: independent He I broad BIC test ---
    # Built on top of (best_name Balmer + selected OIII broad), so the
    # comparison isolates the He I broad signal.  Uses HeI pixels only.
    hei_selected = "off"
    bic_hei = {
        "off": float("nan"),
        "broad1": float("nan"),
        "broad2": float("nan"),
        "both": float("nan"),
    }
    bic_hei_boot: dict[str, np.ndarray] = {}

    hei_candidates_present = [
        n for n in HEI_BROAD_CANDIDATES if n in narrow_lines
    ]

    if fit_hei_broad and hei_candidates_present and not per_line:
        baseline_fit = balmer_baseline_fit
        hei_snr = 0.0
        for cand in hei_candidates_present:
            lr = baseline_fit.lines.get(cand)
            if lr is not None and lr.snr > hei_snr:
                hei_snr = lr.snr

        if hei_snr < hei_snr_threshold:
            logger.info(
                "He I SNR=%.1f < %.1f; skipping HeI broad test.",
                hei_snr, hei_snr_threshold,
            )
        else:
            hei_mask = _hei_pixel_mask(
                spectrum.wave_um, z, hei_candidates_present,
            )
            balmer_mask_for_hei = _balmer_pixel_mask(spectrum.wave_um, z)
            hei_variants = ["off", "broad1", "broad2", "both"]

            if n_boot_bic > 0:
                from joblib import Parallel, delayed
                from tqdm import tqdm

                rng = bic_rng
                noise_vectors = rng.standard_normal(
                    (n_boot_bic, len(spectrum.wave_um))
                )
                hei_records: list[dict[str, float]] = Parallel(
                    n_jobs=n_jobs, return_as="generator"
                )(
                    delayed(_bic_bootstrap_single)(
                        noise_vectors[i],
                        spectrum, z, narrow_lines, grating, R, continuum, deg,
                        fit_narrow, balmer_mask_for_hei,
                        [],  # skip Balmer variants in this pass
                        sigma_factor, centroid_vmax, moving_average,
                        tie_uv_doublets, tie_uv_centroids, tie_uv_widths,
                        sigma_overrides, centroid_overrides,
                        niv_doublet_ratio, ciii_doublet_ratio,
                        None, None, None,
                        hei_variants, baseline_broad, oiii_broad_type_sel,
                        hei_mask,
                        centroid_max_sigma=centroid_max_sigma,
                        balmer_broad_lines=balmer_broad_lines,
                        fix_blended_ratios=fix_blended_ratios,
                        tie_balmer_to_oiii=tie_balmer_to_oiii,
                        multiplet_kw=multiplet_kw,
                    )
                    for i in range(n_boot_bic)
                )
                hei_records = list(tqdm(
                    hei_records, total=n_boot_bic, desc="HeI BIC bootstrap",
                ))
                for v in hei_variants:
                    bic_hei_boot[v] = np.array(
                        [rec.get(v, np.nan) for rec in hei_records]
                    )
                    bic_hei[v] = float(np.nanmedian(bic_hei_boot[v]))
            else:
                flam_err = _ujy_to_flam(spectrum.err_ujy, spectrum.wave_um)
                for v in hei_variants:
                    hei_type = None if v == "off" else v
                    try:
                        fit_v, _ = _fit_model_variant(
                            spectrum, z, narrow_lines, grating, R, continuum, deg,
                            broad_type=baseline_broad, n_boot=0,
                            narrow_fit=fit_narrow,
                            n_jobs=n_jobs, sigma_factor=sigma_factor,
                            centroid_vmax=centroid_vmax,
                            centroid_max_sigma=centroid_max_sigma,
                            moving_average=moving_average,
                            tie_uv_doublets=tie_uv_doublets,
                            tie_uv_centroids=tie_uv_centroids,
                            tie_uv_widths=tie_uv_widths,
                            sigma_overrides=sigma_overrides,
                            centroid_overrides=centroid_overrides,
                            niv_doublet_ratio=niv_doublet_ratio,
                            ciii_doublet_ratio=ciii_doublet_ratio,
                            oiii_broad_type=oiii_broad_type_sel,
                            hei_broad_type=hei_type,
                            balmer_broad_lines=balmer_broad_lines,
                            fix_blended_ratios=fix_blended_ratios,
                            tie_balmer_to_oiii=tie_balmer_to_oiii,
                            multiplet_kw=multiplet_kw,
                        )
                    except (ValueError, RuntimeError):
                        bic_hei[v] = float("nan")
                        continue
                    flam_data = _ujy_to_flam(
                        spectrum.flux_ujy - fit_v.continuum, spectrum.wave_um
                    )
                    flam_model = _ujy_to_flam(fit_v.model_flux, spectrum.wave_um)
                    valid = spectrum.mask_valid() & hei_mask
                    resid = flam_data - flam_model
                    nf = (
                        int(np.sum(fit_v.constraints.free_mask()))
                        if fit_v.constraints is not None
                        else len(fit_v.params)
                    )
                    bic_hei[v] = _compute_bic(resid, flam_err, valid, nf)

            if any(np.isfinite(v) for v in bic_hei.values()):
                best_hei, delta = _select_by_bic(
                    bic_hei, "off", bic_delta, boot=bic_hei_boot or None,
                )
                if best_hei == "off":
                    logger.info(
                        "HeI best ΔBIC=%.1f < %.1f; keeping no HeI broad.",
                        delta, bic_delta,
                    )
                hei_selected = best_hei
                bic_src = "median" if n_boot_bic > 0 else "single-point"
                logger.info(
                    "HeI BIC (%s): off=%.1f, broad1=%.1f, broad2=%.1f, "
                    "both=%.1f → %s",
                    bic_src, bic_hei["off"], bic_hei["broad1"],
                    bic_hei["broad2"], bic_hei["both"], hei_selected,
                )

    # --- Phase 3.6 (per-line): one BIC test per He I line ---
    hei_selected_lines: dict[str, str] = {}
    bic_hei_lines: dict[str, dict[str, float]] = {}
    bic_hei_lines_boot: dict[str, dict[str, np.ndarray]] = {}
    if per_line and fit_hei_broad:
        hei_map, hei_selected_lines, bic_hei_lines, bic_hei_lines_boot = (
            per_line_tests(
                hei_candidates_present, "off", hei_snr_threshold,
                lambda chosen, line, v: {
                    "broad_type": balmer_baseline,
                    "oiii_broad_type": oiii_broad_type_sel,
                    "hei_broad_type": {**chosen, line: v},
                },
                lambda line: lambda w: _hei_pixel_mask(w, z, [line]),
            )
        )
        hei_selected = _summarise_selection(hei_selected_lines, "off")
        hei_broad_type_sel = hei_map or None
    else:
        hei_broad_type_sel = None if hei_selected == "off" else hei_selected
        if any(np.isfinite(v) for v in bic_hei.values()):
            hei_selected_lines = {n: hei_selected for n in hei_candidates_present}

    # --- Phase 4: re-fit only the selected model with bootstrap ---
    selected_key = _variant_label(
        balmer_baseline, oiii_broad_type_sel, hei_broad_type_sel,
    )
    any_broad_sel = selected_key != "narrow"

    if n_boot > 0:
        best_fit, _ = _fit_model_variant(
            spectrum, z, narrow_lines, grating, R, continuum, deg,
            broad_type=balmer_baseline, n_boot=n_boot,
            narrow_fit=fit_narrow if any_broad_sel else None,
            n_jobs=n_jobs, sigma_factor=sigma_factor,
            centroid_vmax=centroid_vmax,
            centroid_max_sigma=centroid_max_sigma,
            moving_average=moving_average, tie_uv_doublets=tie_uv_doublets,
            tie_uv_centroids=tie_uv_centroids,
            tie_uv_widths=tie_uv_widths,
            sigma_overrides=sigma_overrides,
            centroid_overrides=centroid_overrides,
            niv_doublet_ratio=niv_doublet_ratio,
            ciii_doublet_ratio=ciii_doublet_ratio,
            oiii_broad_type=oiii_broad_type_sel,
            hei_broad_type=hei_broad_type_sel,
            balmer_broad_lines=balmer_broad_lines,
            fix_blended_ratios=fix_blended_ratios,
            tie_balmer_to_oiii=tie_balmer_to_oiii,
            multiplet_kw=multiplet_kw,
        )
        all_fits[selected_key] = best_fit
    elif any_broad_sel and selected_key not in all_fits:
        best_fit, _ = _fit_model_variant(
            spectrum, z, narrow_lines, grating, R, continuum, deg,
            broad_type=balmer_baseline,
            n_boot=0,
            narrow_fit=fit_narrow,
            n_jobs=n_jobs, sigma_factor=sigma_factor,
            centroid_vmax=centroid_vmax,
            centroid_max_sigma=centroid_max_sigma,
            moving_average=moving_average,
            tie_uv_doublets=tie_uv_doublets,
            tie_uv_centroids=tie_uv_centroids,
            tie_uv_widths=tie_uv_widths,
            sigma_overrides=sigma_overrides,
            centroid_overrides=centroid_overrides,
            niv_doublet_ratio=niv_doublet_ratio,
            ciii_doublet_ratio=ciii_doublet_ratio,
            oiii_broad_type=oiii_broad_type_sel,
            hei_broad_type=hei_broad_type_sel,
            balmer_broad_lines=balmer_broad_lines,
            fix_blended_ratios=fix_blended_ratios,
            tie_balmer_to_oiii=tie_balmer_to_oiii,
            multiplet_kw=multiplet_kw,
        )
        all_fits[selected_key] = best_fit

    return BroadFitResult(
        best_fit=all_fits[selected_key],
        selected_model=best_name,
        bic_narrow=bic_narrow,
        bic_broad1=bic_b1,
        bic_broad2=bic_b2,
        bic_both=bic_both,
        all_fits=all_fits,
        bic_bootstrap=bic_boot_dist,
        oiii_selected=oiii_selected,
        bic_oiii_off=bic_oiii["off"],
        bic_oiii_broad1=bic_oiii["broad1"],
        bic_oiii_broad2=bic_oiii["broad2"],
        bic_oiii_both=bic_oiii["both"],
        bic_oiii_bootstrap=bic_oiii_boot,
        hei_selected=hei_selected,
        bic_hei_off=bic_hei["off"],
        bic_hei_broad1=bic_hei["broad1"],
        bic_hei_broad2=bic_hei["broad2"],
        bic_hei_both=bic_hei["both"],
        bic_hei_bootstrap=bic_hei_boot,
        broad_selection=broad_selection,
        balmer_selected=balmer_selected,
        bic_balmer_lines=bic_balmer_lines,
        bic_balmer_lines_bootstrap=bic_balmer_lines_boot,
        hei_selected_lines=hei_selected_lines,
        bic_hei_lines=bic_hei_lines,
        bic_hei_lines_bootstrap=bic_hei_lines_boot,
    )

def fit_with_broad(
    spectrum: Spectrum,
    z: float,
    *,
    grating: str | None = None,
    R: float | Callable | None = None,
    lines: list[str] | None = None,
    deg: int = 2,
    fit_balmer_broad: bool = False,
    balmer_broad_lines: list[str] | None = None,
    fit_oiii_broad: bool = False,
    fit_hei_broad: bool = False,
    broad_selection: str = "per_line",
    n_boot: int = 1000,
    n_boot_bic: int = 100,
    n_jobs: int = -1,
    snr_threshold: float = 5.0,
    oiii_snr_threshold: float = 5.0,
    hei_snr_threshold: float = 5.0,
    bic_delta: float = BIC_DELTA_THRESHOLD,
    sigma_factor: float = 1.0,
    centroid_vmax: float = 500.0,
    centroid_max_sigma: float = 1.0,
    moving_average: bool | int = False,
    tie_uv_doublets: bool = True,
    tie_uv_centroids: bool = True,
    tie_uv_widths: bool = False,
    sigma_overrides: dict[str, tuple[float, float]] | None = None,
    centroid_overrides: dict[str, tuple[float, float]] | None = None,
    niv_doublet_ratio: float | None = None,
    ciii_doublet_ratio: float | None = None,
    wave_range_A: tuple[float, float] | None = None,
    clip_sigma: float = 2.5,
    lya_break: bool = False,
    tie_balmer_to_oiii: bool = True,
    fix_blended_ratios: bool = False,
    optical_multiplets: bool | list[str] = False,
    niii_optical_ratio_mode: str = "lte",
    tie_multiplet_width_to: str | float | dict | None = None,
    mask_kms: float | None = None,
    mask_kms_strong: float | None = None,
    mask_kms_lines: dict[str, float] | None = None,
    max_absorbed_frac: float = 0.01,
    auto_widen: bool = True,
    seed: int | None = 42,
    _print_R: bool = True,
) -> BroadFitResult:
    from .continuum_check import continuum_check, widen_until_clean

    kw = dict(locals())
    for k in ("spectrum", "z", "max_absorbed_frac", "auto_widen", "continuum_check",
              "widen_until_clean"):
        kw.pop(k)
    res_grating, res_R = grating or spectrum.grating, R or spectrum.R

    def fit_once(overrides, it):
        res = _fit_with_broad_single(
            spectrum, z, **{**kw, "mask_kms_lines": overrides, "_print_R": _print_R and not it},
        )
        best = res.best_fit
        names = list(best.line_names) + [n for n in (overrides or {}) if n not in best.line_names]
        cont_kw = dict(
            z=z, line_names=names, grating=res_grating, R=res_R, deg=deg,
            clip_sigma=clip_sigma, moving_average=moving_average, lya_break=False,
            mask_kms=mask_kms, mask_kms_strong=mask_kms_strong, mask_kms_lines=overrides,
        )
        check = continuum_check(best.spectrum.wave_um, best.spectrum.err_ujy,
                                best.model_flux, best.continuum, best.lines, cont_kw)
        best.continuum_check = check
        for name, frac in check["absorbed_frac"].items():
            best.lines[name].absorbed_frac = frac
        return res, check, best.lines

    return widen_until_clean(fit_once, mask_kms_lines, max_absorbed_frac, auto_widen,
                             log=logger)


fit_with_broad.__doc__ = _fit_with_broad_single.__doc__
