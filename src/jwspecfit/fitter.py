"""Core emission-line fitting engine.

The main entry point is :func:`fit_lines`, which:
1. Subtracts a polynomial continuum.
2. Sets up Gaussian line models with resolution-aware widths.
3. Optimises via ``scipy.optimize.least_squares`` with bounds.
4. Returns a :class:`FitResult` with per-line fluxes, EWs, and SNR.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from math import sqrt, pi
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import least_squares

from .constraints import ConstraintSet
from .continuum import fit_continuum
from .io import Spectrum
from .limits import flux_noise_for_lines, resolution_of
from .lines import (
    REST_LINES_A,
    LineDict,
    canonical_line_names,
    get_line_list,
    merged_sigma_A,
    observable_lines,
)
from .models import asymmetric_gaussian, build_model, gaussian_binned
from .resolution import resolve_R, sigma_inst_A

logger = logging.getLogger(__name__)

_SQRT2PI = sqrt(2.0 * pi)


def _ew_obs(ew0: float, z: float | None) -> float:
    """Observed-frame EW from the rest-frame one."""
    return float("nan") if z is None else ew0 * (1.0 + z)


def _ew0_limit(flux_limit: float, cont: float | None, z: float | None) -> float:
    """Rest-frame EW limit for a flux limit against a continuum."""
    if cont is None or z is None or not np.isfinite(cont) or cont <= 0:
        return float("nan")
    return flux_limit / cont / (1.0 + z)


def _cont_snr(lr) -> float | None:
    """Continuum SNR at a line, when its continuum error is known."""
    if lr.cont_flam is None or not lr.cont_err_flam or not np.isfinite(lr.cont_err_flam):
        return None
    return lr.cont_flam / lr.cont_err_flam


def _renamed(obj, old: str, new: str):
    """Read *new* through its deprecated name *old*, with a warning."""
    import warnings

    warnings.warn(
        f"{type(obj).__name__}.{old} was renamed to {new} in jwspecfit 1.1.14; "
        "the old name will stop working in a future release.",
        FutureWarning, stacklevel=3,
    )
    return getattr(obj, new)


@dataclass
class LineResult:
    """Fit result for a single emission line.

    Attributes
    ----------
    name : str
        Line name.
    rest_wave_A : float
        Rest-frame wavelength (Å).
    amplitude : float
        Best-fit amplitude (flux × Å, in flux-density units × Å).
    centroid_A : float
        Best-fit observed centroid (Å).
    sigma_A : float
        Best-fit observed Gaussian σ (Å).
    flux : float
        Integrated line flux (amplitude, since profile is area-normalised).
    flux_err : float
        Bootstrap uncertainty on flux.
    ew0_A : float
        Rest-frame equivalent width (Å): flux / continuum f_λ / (1+z).
        (``ew_A`` is the deprecated name.)  The observed-frame value is
        :attr:`ew_obs_A`.
    snr_int_err : float
        Integrated SNR: flux / bootstrap flux error.
    snr_int_cont : float
        Integrated SNR: flux / (local continuum RMS × √N_pix).
    snr_peak_err : float
        Peak SNR: model peak / uncertainty array at peak pixel.
    snr_peak_cont : float
        Peak SNR: model peak / local continuum RMS.
    flux_err_cont : float or None
        1σ flux uncertainty for a line of *assumed* width at this
        position, measured from the local continuum noise by
        :func:`jwspecfit.limits.matched_filter_flux_error`.  This, not
        ``flux_err``, is what :meth:`upper_limit` quotes: for a
        non-detection the fitted flux and width are unconstrained, so
        their bootstrap error describes the fit rather than the
        spectrum.  ``None`` when there were too few usable pixels.
    sigma_assumed_A : float or None
        The assumed Gaussian σ (Angstrom) behind ``flux_err_cont`` —
        the instrumental width broadened by the galaxy's intrinsic
        velocity width, measured from the detected lines.
    ul_method : str or None
        How ``flux_err_cont`` was obtained; see
        :class:`jwspecfit.limits.FluxNoise` (``"error_spectrum"`` normally).
    cont_flam : float or None
        Continuum f_λ (erg/s/cm²/Å) at the line that ``ew0_A`` was
        computed with, and that :meth:`ew0_upper_limit` divides by.
    cont_err_flam : float or None
        1σ uncertainty on ``cont_flam`` from the continuum fit's covariance
        (``None`` for an external or median-filter continuum).
    ew0_err : float or None
        Bootstrap 1σ error on ``ew0_A``.  Each draw refits the continuum,
        so both the line-flux and the continuum terms are included
        (only the flux term for an external continuum).  ``None`` without
        a bootstrap (``n_boot=0``).
    z : float or None
        Redshift used for the rest-frame conversion.
    """

    name: str
    rest_wave_A: float
    amplitude: float
    centroid_A: float
    sigma_A: float
    flux: float
    flux_err: float
    ew0_A: float
    snr_int_err: float
    snr_int_cont: float
    snr_peak_err: float
    snr_peak_cont: float
    flux_err_cont: float | None = None
    sigma_assumed_A: float | None = None
    ul_method: str | None = None
    cont_flam: float | None = None
    cont_err_flam: float | None = None
    z: float | None = None
    ew0_err: float | None = None
    absorbed_frac: float | None = None

    @property
    def ew_obs_A(self) -> float:
        """Observed-frame equivalent width (Å): ``ew0_A * (1 + z)``."""
        return _ew_obs(self.ew0_A, self.z)

    @property
    def cont_snr(self) -> float | None:
        """Continuum SNR at the line (``None`` without a continuum error)."""
        return _cont_snr(self)

    @property
    def ew_A(self) -> float:
        """Deprecated name of :attr:`ew0_A`."""
        return _renamed(self, "ew_A", "ew0_A")

    def ew0_upper_limit(self, n_sigma: float = 3.0) -> float:
        """Return the n-sigma rest-frame equivalent-width upper limit.

        ``upper_limit(n_sigma) / cont_flam / (1 + z)``: the flux limit
        (same noise, same assumed width) divided by the continuum the EW
        is measured against, so a line's EW limit and flux limit always
        agree.

        Parameters
        ----------
        n_sigma : float
            Number of sigma for the limit (default 3).

        Returns
        -------
        float
            Rest-frame EW upper limit (Å); NaN when there is no positive
            continuum at the line (an EW limit is then undefined).  Check
            :attr:`cont_snr` where available: against a barely detected
            continuum the limit is itself very uncertain.
        """
        return _ew0_limit(self.upper_limit(n_sigma), self.cont_flam, self.z)

    def upper_limit(self, n_sigma: float = 3.0) -> float:
        """Return the n-sigma flux upper limit.

        Uses the local continuum noise filtered through a line of
        assumed width (``flux_err_cont``).  Falls back to the bootstrap
        flux error only when that could not be measured — too few usable
        pixels around the line, or a ``LineResult`` built by hand.

        Parameters
        ----------
        n_sigma : float
            Number of sigma for the limit (default 3).

        Returns
        -------
        float
            Integrated flux upper limit, in the flux units of the fit.
        """
        if self.flux_err_cont is not None and self.flux_err_cont > 0:
            return n_sigma * self.flux_err_cont
        logger.debug(
            "%s: no continuum-noise limit available; falling back to the "
            "bootstrap flux error.", self.name,
        )
        return n_sigma * self.flux_err

    @property
    def snr(self) -> float:
        """Backward-compatible alias for snr_int_err."""
        return self.snr_int_err


def _canonicalise_result_names(result) -> None:
    """Store a result's lines under their current names (see LEGACY_LINE_NAMES).

    Results built before a key was renamed (saved files, older code) are
    brought up to date, and ``result.lines`` becomes a :class:`LineDict` so
    lookups by an old name still resolve, with a warning.
    """
    result.lines = LineDict(result.lines)
    for name, lr in result.lines.items():
        if getattr(lr, "name", name) != name:
            lr.name = name
    result.line_names = canonical_line_names(list(result.line_names), warn=False)


@dataclass
class FitResult:
    """Container for a complete line-fit result.

    Attributes
    ----------
    lines : dict of LineResult
        Per-line results, keyed by line name.
    params : np.ndarray
        Full best-fit parameter vector.
    model_flux : np.ndarray
        Best-fit emission-line model (continuum-subtracted flux density).
    continuum : np.ndarray
        Best-fit continuum (µJy).
    residuals : np.ndarray
        Fit residuals (data − continuum − model), in µJy.
    chi2 : float
        Reduced χ² of the fit.
    spectrum : Spectrum
        Input spectrum.
    line_names : list of str
        Ordered line names.
    constraints : ConstraintSet
        Applied constraints.
    success : bool
        Whether the optimiser converged.
    lya_params : np.ndarray or None
        Lyα asymmetric-Gaussian parameters ``[A_peak, mu, sigma, alpha]``.
    multiplet_flux_err : dict of str to float
        Bootstrap error of each optical multiplet's total flux (see
        :attr:`multiplets`).
    continuum_check : dict or None
        How much line flux the internal continuum absorbed (``None`` for an
        external continuum): ``absorbed_frac`` and final ``mask_kms`` per
        line, ``flagged``, ``widened``, ``iterations``, ``estimator`` and
        ``max_absorbed_frac``.  Per line also in
        :attr:`LineResult.absorbed_frac`.
    """

    lines: dict[str, LineResult]
    params: np.ndarray
    model_flux: np.ndarray
    continuum: np.ndarray
    residuals: np.ndarray
    chi2: float
    spectrum: Spectrum
    line_names: list[str] = field(default_factory=list)
    constraints: ConstraintSet | None = None
    success: bool = True
    lya_params: np.ndarray | None = None  # [A_peak, mu, sigma, alpha]
    multiplet_flux_err: dict[str, float] = field(default_factory=dict)
    continuum_check: dict | None = None

    def __post_init__(self) -> None:
        _canonicalise_result_names(self)

    @property
    def multiplets(self) -> dict:
        """Fitted optical multiplets (``optical_multiplets=``), keyed by name.

        Returns
        -------
        dict of str to :class:`jwspecfit.multiplets.MultipletResult`
            Total and member fluxes, shares, and the shared velocity and
            (observed, instrumental, intrinsic) width; empty if none.
        """
        from .multiplets import summarise_multiplets

        return summarise_multiplets(self, flux_errs=self.multiplet_flux_err)

    def flux_upper_limit(
        self,
        line_name: str,
        n_sigma: float = 3.0,
        sigma_v_kms: float | None = None,
    ) -> float | None:
        """Noise-based flux upper limit for a line.

        The line is assumed to have the instrumental width at its
        expected position broadened by the galaxy's intrinsic velocity
        width; that profile is then slid across the line-free residuals
        either side of the line and the scatter of the fluxes it
        recovers is the 1σ uncertainty.  Neither the fitted flux nor the
        fitted width enters, both being unconstrained for a line that is
        not detected.

        Parameters
        ----------
        line_name : str
            Line name.
        n_sigma : float
            Number of sigma for the upper limit (default 3).
        sigma_v_kms : float, optional
            Override the intrinsic velocity width (km/s).  When
            ``None`` the value cached at fit time is used, which was
            measured from the detected lines.

        Returns
        -------
        float or None
            Integrated flux upper limit in f_lam units, or ``None``
            if there are insufficient pixels near the line.

        See Also
        --------
        jwspecfit.limits : How the assumed width and the noise are set.
        """
        if line_name not in self.lines:
            raise KeyError(f"Line '{line_name}' not found in result.")

        lr = self.lines[line_name]
        if sigma_v_kms is None:
            if lr.flux_err_cont is None:
                return None
            return n_sigma * lr.flux_err_cont

        from .io import _ujy_to_flam
        from .limits import assumed_sigma_A, flux_upper_limit, resolution_of

        spec = self.spectrum
        resid_flam = _ujy_to_flam(self.residuals, spec.wave_um)
        grating, R = resolution_of(spec)
        _z = getattr(spec, "z", None)
        lam_obs = lr.rest_wave_A * (1.0 + _z) if _z is not None else lr.centroid_A
        sig_A = assumed_sigma_A(lam_obs, sigma_v_kms, grating=grating, R=R)
        return flux_upper_limit(
            spec.wave_A, resid_flam, np.isfinite(resid_flam),
            lam_obs, sig_A, n_sigma=n_sigma, err=spec.err_flam,
        )

    def ew0_upper_limit(
        self,
        line_name: str,
        n_sigma: float = 3.0,
        sigma_v_kms: float | None = None,
    ) -> float:
        """Rest-frame equivalent-width upper limit for a line.

        :meth:`flux_upper_limit` divided by the continuum f_λ at the line
        and by (1 + z), so it uses the same noise and the same assumed
        width as the flux limit.

        Parameters
        ----------
        line_name : str
            Key into :attr:`lines`.
        n_sigma : float
            Number of sigma for the limit (default 3).
        sigma_v_kms : float, optional
            Override the assumed intrinsic velocity width, as for
            :meth:`flux_upper_limit`.

        Returns
        -------
        float
            Rest-frame EW upper limit (Å); NaN without a positive
            continuum at the line or a measurable flux limit.
        """
        flux_ul = self.flux_upper_limit(line_name, n_sigma, sigma_v_kms)
        lr = self.lines[line_name]
        return _ew0_limit(np.nan if flux_ul is None else flux_ul, lr.cont_flam, lr.z)

    def flux_upper_limits(
        self,
        line_names: list[str] | None = None,
        n_sigma: float = 3.0,
        snr_threshold: float = 3.0,
        sigma_v_kms: float | None = None,
    ) -> dict[str, float]:
        """Compute noise-based upper limits for low-SNR lines.

        Parameters
        ----------
        line_names : list of str, optional
            Lines to check.  If ``None``, checks all fitted lines.
        n_sigma : float
            Number of sigma for the upper limit (default 3).
        snr_threshold : float
            Only compute upper limits for lines with SNR below this
            (default 3.0).
        sigma_v_kms : float, optional
            Override the assumed intrinsic velocity width (km/s).

        Returns
        -------
        dict of {str: float}
            ``{line_name: flux_upper_limit}`` for each line below
            the SNR threshold.
        """
        names = line_names if line_names is not None else list(self.lines.keys())
        uls: dict[str, float] = {}
        for name in names:
            if name not in self.lines:
                continue
            if self.lines[name].snr_int_err >= snr_threshold:
                continue
            ul = self.flux_upper_limit(
                name, n_sigma=n_sigma, sigma_v_kms=sigma_v_kms,
            )
            if ul is not None:
                uls[name] = ul
        return uls


def _seed_peak(
    flam: np.ndarray,
    flam_err: np.ndarray,
    valid: np.ndarray,
    idx_near: np.ndarray,
    is_abs: bool,
) -> float:
    """Peak flux density used to seed and bound a line's amplitude.

    The peak (or, for absorption, the trough depth) of the valid pixels
    near the line, floored at the local noise level.  The floor keeps
    the seed on the data's flux scale when a faint line sits on a
    negative noise dip, where the old fallback of 1.0 erg/s/cm^2/A put
    the seed and bound ~1e19 times too high and broke the joint fit.

    Parameters
    ----------
    flam, flam_err : np.ndarray
        Continuum-subtracted flux density and its error (F_lambda).
    valid : np.ndarray
        Valid-pixel mask.
    idx_near : np.ndarray
        Pixel indices near the line.
    is_abs : bool
        Absorption line (seed from the trough depth).

    Returns
    -------
    float
        Positive peak flux density.
    """
    near = idx_near[valid[idx_near]] if len(idx_near) else idx_near
    if len(near) == 0:
        near = np.where(valid)[0]
    if len(near) == 0:
        return 1e-30
    vals = flam[near]
    peak = abs(np.nanmin(vals)) if is_abs else np.nanmax(vals)
    noise = float(np.nanmedian(flam_err[near]))
    peak = max(peak if np.isfinite(peak) else 0.0, noise if np.isfinite(noise) else 0.0)
    return peak if peak > 0 else 1e-30


def _grating_bounds(
    grating: str | None,
    sigma_inst: np.ndarray,
    dlam_A: np.ndarray,
    line_wave_obs_A: float,
    sigma_factor: float = 1.0,
    *,
    wave_A: np.ndarray,
) -> tuple[float, float, float]:
    """Return (sigma_lo, sigma_seed, sigma_hi) in Å for a given grating.

    Parameters
    ----------
    grating : str or None
        Grating name.
    sigma_inst : np.ndarray
        Instrumental σ array (Å).
    dlam_A : np.ndarray
        Pixel widths (Å).
    line_wave_obs_A : float
        Observed wavelength of the line (Å).
    sigma_factor : float
        Multiplicative factor applied to the upper width bound.
        Use values > 1 for stacked spectra where redshift scatter
        broadens lines beyond the instrumental resolution (default 1.0).
    wave_A : np.ndarray
        Pixel-centre wavelengths (Å), on which *sigma_inst* is sampled.

    Returns
    -------
    tuple of float
        ``(sigma_lo, sigma_seed, sigma_hi)`` in Å.
    """
    # σ_inst at the pixel nearest the line.
    sig = sigma_inst[np.argmin(np.abs(wave_A - line_wave_obs_A))]
    pix = np.median(dlam_A)

    g = (grating or "").upper()
    if "PRISM" in g:
        return (0.40 * pix, 0.90 * sig, 1.70 * sig * sigma_factor)
    if any(k in g for k in ("G140M", "G235M", "G395M")):
        return (max(0.12 * pix, 0.22 * sig), 0.60 * sig, 2.0 * sig * sigma_factor)
    if any(k in g for k in ("G140H", "G235H", "G395H")):
        return (0.10 * pix, 0.50 * sig, 1.8 * sig * sigma_factor)
    # Default (e.g. stacked spectra): generous bounds — lines are broadened
    # by galaxy velocity dispersions and the stacking process.
    return (0.20 * pix, 1.0 * sig, 5.0 * sig * sigma_factor)


def _fit_lines_single(
    spectrum: Spectrum,
    z: float,
    *,
    grating: str | None = None,
    R: float | Callable | None = None,
    lines: list[str] | None = None,
    wave_range_A: tuple[float, float] | None = None,
    deg: int = 2,
    n_boot: int = 1000,
    clip_sigma: float = 2.5,
    n_jobs: int = -1,
    save_path: str | Path | None = None,
    sigma_factor: float = 1.0,
    centroid_vmax: float = 500.0,
    centroid_max_sigma: float = 1.0,
    moving_average: bool | int = False,
    tie_balmer_to_oiii: bool = True,
    tie_uv_doublets: bool = True,
    tie_uv_centroids: bool = True,
    tie_uv_widths: bool = False,
    sigma_overrides: dict[str, tuple[float, float]] | None = None,
    centroid_overrides: dict[str, tuple[float, float]] | None = None,
    lya_break: bool = False,
    niv_doublet_ratio: float | None = None,
    ciii_doublet_ratio: float | None = None,
    fix_blended_ratios: bool = False,
    continuum: np.ndarray | None = None,
    optical_multiplets: bool | list[str] = False,
    niii_optical_ratio_mode: str = "lte",
    tie_multiplet_width_to: str | float | dict | None = None,
    mask_kms: float | None = None,
    mask_kms_strong: float | None = None,
    mask_kms_lines: dict[str, float] | None = None,
    _label: str = "",
    _p0_hint: dict[str, tuple[float, float, float]] | None = None,
) -> FitResult:
    """Fit emission lines in a spectrum.

    Parameters
    ----------
    spectrum : Spectrum
        Input spectrum.
    z : float
        Source redshift.
    grating : str, optional
        Grating name.  If ``None``, uses ``spectrum.grating``.
    R : float or callable, optional
        Resolving power.  If ``None``, uses ``spectrum.R`` or derives from *grating*.
    lines : list of str, optional
        Lines to fit.  If ``None``, auto-detected from grating and wavelength coverage.
    wave_range_A : tuple of float, optional
        ``(lo, hi)`` observed wavelength range in Angstroms.  If given, only
        pixels within this range are used for continuum fitting and line
        fitting.  Lines outside the range are excluded.
    deg : int
        Continuum polynomial degree (default 2).
    n_boot : int
        Number of bootstrap iterations for uncertainty estimation (default 200).
    clip_sigma : float
        Continuum sigma-clipping threshold.
    n_jobs : int
        Number of parallel jobs for bootstrap. ``-1`` uses all cores,
        ``1`` runs sequentially. Default ``-1``.
    save_path : str or Path, optional
        If given, export per-line measurements to this text file after fitting.
    sigma_factor : float
        Multiplicative factor applied to the upper line-width bound.
        Use values > 1 for stacked spectra where redshift scatter
        broadens lines beyond the instrumental resolution (default 1.0).
    centroid_vmax : float
        Maximum centroid offset in km/s (default 500).  Sets the
        velocity ceiling on how far any line's centroid can wander
        from its systemic prediction.  Increase for stacked spectra
        with larger velocity offsets between lines.
    centroid_max_sigma : float
        Resolution-aware cap on narrow-line centroids: each narrow
        line's centroid can drift at most ``centroid_max_sigma ×
        σ_inst`` from its systemic prediction, where σ_inst is the
        instrumental Gaussian σ evaluated at the line.  The actual
        bound is ``min(centroid_vmax/c × λ_obs, centroid_max_sigma ×
        σ_inst)``.  Broad components (``_BROAD``/``_BROAD2``) and
        absorption lines (``abs_*``) bypass this cap so real outflow
        blueshifts aren't clipped; they keep only ``centroid_vmax``.
        Default
        1.0 (≈ ±130 km/s at G395M OIII; ≈ ±60 km/s at G395H).
    moving_average : bool or int
        If ``False`` (default), use polynomial continuum.  If ``True``,
        use a median filter with a default window of 75 pixels.  If an
        ``int``, use that as the median-filter window size.
    tie_balmer_to_oiii : bool
        Tie Balmer line widths and centroids to [OIII] 5007 in velocity
        space (default ``True``).  Set to ``False`` for stacked spectra
        where OIII may be broader than the true narrow component, causing
        Ha to absorb flux from neighbouring lines like [NII] 6585.
    tie_uv_doublets : bool
        Tie UV doublet kinematics and fix resonance-line flux ratios.
        Recommended for stacked spectra where doublets are poorly
        resolved (default ``False``).
    sigma_overrides : dict, optional
        Per-line sigma (width) bounds in Angstroms, keyed by line name.
        Each value is ``(sigma_lo, sigma_hi)``.  Overrides the automatic
        grating-based bounds for the specified lines.  Convert from
        velocity: ``sigma_A = sigma_kms / 299792.458 * lambda_obs_A``.
    centroid_overrides : dict, optional
        Per-line centroid bounds in observed-frame Angstroms, keyed by
        line name.  Each value is ``(mu_lo, mu_hi)``.  Overrides the
        automatic centroid bounds for the specified lines.  Useful for
        anchoring closely-spaced doublet members in noisy spectra.
    fix_blended_ratios : bool
        If ``True``, a UV doublet closer than 4.71 sigma_inst (2 x FWHM)
        has its flux ratio fixed to the low-density limit.  Default
        ``False``: both amplitudes stay free whatever the resolution
        (kinematics stay tied); fix the ratio only when you judge the
        doublet unresolved.
    continuum : np.ndarray, optional
        External continuum in µJy on the input spectrum's pixel grid (e.g.
        an SPS fit with the lines masked).  Replaces the internal
        polynomial / median-filter continuum; ``deg``, ``clip_sigma`` and
        ``moving_average`` are then ignored.  NaN pixels are excluded.
    optical_multiplets : bool or list of str
        Fit the WR-bump multiplets (:mod:`jwspecfit.multiplets`) with one
        free flux, one shared velocity and one shared intrinsic width each,
        and fixed (or bounded) flux shares.  ``True`` turns on ``"NIII"``,
        ``"CIII"``, ``"CIV"``, ``"NV"`` and ``"FeIII"``; a list picks keys,
        including the optional O II V1 contaminant group ``"OII"``.  The
        members are added to the line list: of every observable multiplet
        when ``lines`` is None, else of those ``lines`` already names.
        Default ``False``: every line is its own Gaussian.
        Results: :attr:`FitResult.multiplets`.
    niii_optical_ratio_mode : {"lte", "free"}
        ``"lte"`` fixes N III 4634/4641 at the optically thin 5/9;
        ``"free"`` (Bowen fluorescence) lets it vary in [0, 0.56].  4642
        stays at 1/9 of 4641 either way.
    tie_multiplet_width_to : str, float, dict or None
        A line key (e.g. ``"ArIV_4741"``): the multiplets share that line's
        intrinsic sigma_v.  A float: that sigma_v in km/s.  ``None``
        (default): width free.  A str or float applies to every multiplet
        and to He II 4686/5411; a dict sets each on its own, e.g.
        ``{"NIII": "ArIV_4741", "HeII": None}``.
    mask_kms, mask_kms_strong, mask_kms_lines : optional
        Continuum line masks: velocity half-widths (km/s) for ordinary
        lines (``None``: 600), for strong lines (``None``: 1500) and per
        line.  See :func:`jwspecfit.continuum.fit_continuum`.
    max_absorbed_frac : float
        After the fit the internal continuum estimator is run on a flat
        continuum plus the best-fit line model, with the data's errors.  A
        line with S/N > 3 whose window gains more than this fraction of its
        flux is logged as a warning (default 0.01).  Skipped for an
        external ``continuum``.
    auto_widen : bool
        If ``True`` (default), widen each flagged line's mask by 1.5 and
        refit, up to 3 times.  Results are in
        :attr:`FitResult.continuum_check`.

    Returns
    -------
    FitResult
    """
    from . import multiplets as _mp

    lines = canonical_line_names(lines)
    _mp_keys = _mp.resolve_optical_multiplets(optical_multiplets)
    _mp.validate_niii_mode(niii_optical_ratio_mode)
    _mp_ties = _mp.resolve_width_ties(tie_multiplet_width_to, _mp_keys)
    if continuum is not None:
        continuum = np.asarray(continuum, dtype=float)
        if continuum.shape != spectrum.flux_ujy.shape:
            raise ValueError(
                f"continuum has shape {continuum.shape}, spectrum has "
                f"{spectrum.flux_ujy.shape}"
            )
    spec = spectrum
    grating = grating or spec.grating
    R = R or spec.R

    if grating is None and R is None:
        from .resolution import R_from_pixels
        logger.info("No grating or R specified; estimating R from pixel spacing.")
        R = R_from_pixels(spec.wave_um)

    # Keep the R this fit uses on the spectrum the result carries, so the
    # upper limits (here and in every later flux_upper_limit() call) use it
    # too instead of re-deriving R from the grating name.
    if R is not None and R is not spec.R:
        from .resolution import as_stored_R

        spec = spec.copy()
        spec.R = as_stored_R(R, spec.wave_um)

    # Apply fit window: crop spectrum to wavelength range.
    if wave_range_A is not None:
        lo_A, hi_A = wave_range_A
        mask_win = (spec.wave_A >= lo_A) & (spec.wave_A <= hi_A)
        if np.sum(mask_win) < 10:
            raise ValueError(
                f"Fit window [{lo_A:.0f}, {hi_A:.0f}] Å contains only "
                f"{np.sum(mask_win)} pixels."
            )
        spec = Spectrum(
            wave_um=spec.wave_um[mask_win],
            flux_ujy=spec.flux_ujy[mask_win],
            err_ujy=spec.err_ujy[mask_win],
            grating=spec.grating,
            z=spec.z,
            R=spec.R,
            meta=spec.meta,
        )
        if continuum is not None:
            continuum = continuum[mask_win]
        logger.info(
            "Fit window: %.0f–%.0f Å (%d pixels)", lo_A, hi_A, spec.n_pix,
        )

    # Determine which lines to fit.
    if lines is None:
        if grating is not None:
            candidate_lines = get_line_list(grating)
        else:
            # Infer line list from estimated resolving power.
            # Prism: R ~ 30–300; gratings/stacks: R ≥ 500.
            R_arr = resolve_R(spec.wave_um, R=R)
            R_med = float(np.median(R_arr))
            if R_med > 500:
                candidate_lines = get_line_list("grating")
                logger.info("Median R ≈ %.0f → using resolved line list.", R_med)
            else:
                candidate_lines = get_line_list("prism")
                logger.info("Median R ≈ %.0f → using prism line list.", R_med)
        line_names = observable_lines(
            candidate_lines, z, spec.wave_um.min(), spec.wave_um.max()
        )
    else:
        line_names = list(lines)
    if _mp_keys:
        line_names = _mp.add_multiplet_lines(
            line_names, _mp_keys, z, spec.wave_um.min(), spec.wave_um.max(),
            only_listed=lines is not None,
        )

    if len(line_names) == 0:
        logger.warning("No observable lines for z=%.4f in wavelength range.", z)
        return FitResult(
            lines={},
            params=np.array([]),
            model_flux=np.zeros(spec.n_pix),
            continuum=np.zeros(spec.n_pix),
            residuals=spec.flux_ujy.copy(),
            chi2=np.nan,
            spectrum=spec,
            line_names=[],
            success=False,
        )

    logger.info("Fitting %d lines at z=%.4f: %s", len(line_names), z, line_names)

    # Resolution.
    sig_inst = sigma_inst_A(spec.wave_um, grating=grating, R=R)
    R_arr = resolve_R(spec.wave_um, grating=grating, R=R)
    R_med = float(np.median(R_arr))
    R_lo, R_hi = float(np.min(R_arr)), float(np.max(R_arr))
    if not _label:
        if abs(R_hi - R_lo) < 10:
            print(f"Resolving power: R = {R_med:.0f}")
        else:
            print(f"Resolving power: R ≈ {R_med:.0f} (range {R_lo:.0f}–{R_hi:.0f})")

    # Continuum subtraction.
    # Auto-enable lya_break when Lya is in the line list.
    _lya_in_lines = "Lya" in line_names
    _lya_break = lya_break or _lya_in_lines

    # The bootstrap refits an internal continuum in every draw with these
    # settings, so its uncertainty reaches the flux and EW errors; an
    # external continuum is held fixed.
    _cont_kwargs = dict(
        z=z, line_names=list(line_names), grating=grating, R=R, deg=deg,
        clip_sigma=clip_sigma, moving_average=moving_average, lya_break=_lya_break,
        mask_kms=mask_kms, mask_kms_strong=mask_kms_strong, mask_kms_lines=mask_kms_lines,
    )
    cont_err = None
    if continuum is None:
        continuum, cont_err = fit_continuum(
            spec.wave_um, spec.flux_ujy, spec.err_ujy, return_err=True, **_cont_kwargs,
        )
        cont_refit = dict(cont_ujy=continuum, err_ujy=spec.err_ujy,
                          wave_um=spec.wave_um, kwargs=_cont_kwargs)
    else:
        cont_refit = None
    flux_sub = spec.flux_ujy - continuum

    # Convert to F_λ for fitting.
    from .io import _ujy_to_flam, _flam_to_ujy

    flam = _ujy_to_flam(flux_sub, spec.wave_um)
    flam_err = _ujy_to_flam(spec.err_ujy, spec.wave_um)

    valid = np.isfinite(flam) & np.isfinite(flam_err) & (flam_err > 0)

    # Exclude pixels blueward of NV (IGM-absorbed / Lyman-break region).
    # When fitting Lyα, extend to cover the Lyα region (down to ~1150 Å rest).
    if _lya_in_lines:
        _blue_cutoff_A = 1150.0 * (1.0 + z)
        valid &= spec.wave_A >= _blue_cutoff_A
    else:
        nv_obs_A = REST_LINES_A["NV_1"] * (1.0 + z)
        valid &= spec.wave_A >= nv_obs_A

    # Drop lines that fall in detector gaps (< 50% valid pixels within ±5σ).
    _kept: list[str] = []
    for name in line_names:
        lam_obs_A = REST_LINES_A[name] * (1.0 + z)
        _, sig_seed, _ = _grating_bounds(
            grating, sig_inst, spec.dlam_A, lam_obs_A, sigma_factor, wave_A=spec.wave_A,
        )
        near_mask = np.abs(spec.wave_A - lam_obs_A) < 5 * sig_seed
        n_valid = int(np.sum(valid & near_mask))
        n_total = int(np.sum(near_mask))
        frac = n_valid / n_total if n_total > 0 else 0.0
        if frac >= 0.5:
            _kept.append(name)
        else:
            logger.info(
                "Dropping %s (obs %.0f A): %d/%d valid pixels (%.0f%%) in ±5sigma",
                name, lam_obs_A, n_valid, n_total, 100 * frac,
            )
    if len(_kept) < len(line_names):
        logger.info(
            "Kept %d / %d lines after gap filtering.", len(_kept), len(line_names),
        )
        line_names = _kept
    line_names = _mp.drop_orphans(line_names, _mp_keys)

    if len(line_names) == 0:
        logger.warning("All lines fall in detector gaps.")
        return FitResult(
            lines={},
            params=np.array([]),
            model_flux=np.zeros(spec.n_pix),
            continuum=np.zeros(spec.n_pix),
            residuals=spec.flux_ujy.copy(),
            chi2=np.nan,
            spectrum=spec,
            line_names=[],
            success=False,
        )

    # Pixel info.
    edges = spec.wave_edges_A
    dlam = spec.dlam_A
    left = edges[:-1]
    right = edges[1:]

    # Detect unresolved intercombination doublets: if the doublet
    # separation is < 2×FWHM (≈ 4.71 × sigma_inst), the components
    # cannot be reliably decomposed.  Fix the amplitude ratio to the
    # low-density limit for fitting stability.
    from .constraints import _INTERCOM_LOW_DENSITY_RATIOS

    _BLEND_THRESHOLD = 4.71  # 2 × FWHM in sigma units

    _blended: set[str] = set()
    if tie_uv_doublets and fix_blended_ratios:
        for (pri, sec) in _INTERCOM_LOW_DENSITY_RATIOS:
            if pri in line_names and sec in line_names:
                lam_pri = REST_LINES_A[pri] * (1.0 + z)
                lam_sec = REST_LINES_A[sec] * (1.0 + z)
                sep = abs(lam_pri - lam_sec)
                idx_near_pri = np.argmin(np.abs(spec.wave_A - lam_pri))
                sig_at_line = sig_inst[idx_near_pri]
                if sep < _BLEND_THRESHOLD * sig_at_line:
                    _blended.add(sec)
                    print(
                        f"  Blended: {pri}–{sec} "
                        f"(sep={sep:.1f} Å < {_BLEND_THRESHOLD:.1f}×σ_inst="
                        f"{_BLEND_THRESHOLD * sig_at_line:.1f} Å) "
                        f"→ fixing ratio"
                    )
    # Two-line resonance multiplets (C IV 5801/5812, N V 4604/4620): share
    # fixed at 2:1 when blended, free when resolved.
    _blended |= _mp.blended_members(line_names, _mp_keys, z, spec.wave_A, sig_inst)

    # --- Separate Lyα from regular Gaussian lines ---
    # Single asymmetric Gaussian (Owen/Bolan+2025 parameterisation):
    #   f(λ) = A_peak × exp(-(λ-μ)²/(2σ²)) × [1 + erf(α(λ-μ)/(√2 σ))]
    # Parameters: [A_peak, mu, sigma, alpha]
    _lya_params = None  # (p0, lb, ub) for 4-element vector
    if _lya_in_lines:
        line_names = [n for n in line_names if n != "Lya"]
        lya_obs_A = REST_LINES_A["Lya"] * (1.0 + z)

        idx_lya = np.argmin(np.abs(spec.wave_A - lya_obs_A))
        local_sig = sig_inst[idx_lya]
        lya_sig_inst = local_sig
        near_lya = np.abs(spec.wave_A - lya_obs_A) < 10 * local_sig
        # Find the actual peak pixel location.
        _near_idx = np.where(near_lya & valid)[0]
        if len(_near_idx) > 0:
            _peak_idx = _near_idx[np.argmax(flam[_near_idx])]
            peak_lya = flam[_peak_idx]
            peak_wave_A = spec.wave_A[_peak_idx]
        else:
            peak_lya = 1.0
            peak_wave_A = lya_obs_A + 1.0
        if not np.isfinite(peak_lya) or peak_lya <= 0:
            peak_lya = 1.0

        _C_KMS = 299792.458
        cent_margin = max(centroid_vmax / _C_KMS * lya_obs_A, 5.0)

        # σ controls the blue-side sharpness of the profile; the red
        # tail width comes from α (the skewness).
        sig_lo, sig_seed, sig_hi = _lya_sigma_bounds(local_sig, sigma_factor)

        # A_peak seed: with α>0 the actual peak exceeds A_peak, so
        # seed below the observed peak to leave room.
        A_peak_seed = 0.5 * peak_lya

        # α seed: Lyα is generically red-asymmetric; start with
        # moderate skewness.
        alpha_seed = 3.0

        # mu is the location parameter, not the peak: for alpha > 0 the peak
        # lies redward of mu by ~ sigma * delta * sqrt(2/pi), so seed mu that
        # far blueward of the peak pixel.
        _delta = alpha_seed / np.sqrt(1.0 + alpha_seed**2)
        mu_seed = peak_wave_A - sig_seed * _delta * np.sqrt(2.0 / np.pi)
        lya_p0 = np.array([A_peak_seed, mu_seed, sig_seed, alpha_seed])
        lya_lb = np.array([0.0, lya_obs_A - cent_margin, sig_lo, 0.0])
        lya_ub = np.array([
            150.0 * peak_lya, lya_obs_A + cent_margin, sig_hi, 30.0,
        ])
        _lya_params = (lya_p0, lya_lb, lya_ub)
        logger.info(
            "Lyα asymmetric Gaussian: σ [%.1f, %.1f] Å, α [0, 30], "
            "peak at %.1f Å (%.3e)",
            sig_lo, sig_hi, peak_wave_A, peak_lya,
        )

    # Setup constraints.
    constraints = ConstraintSet(
        line_names,
        tie_balmer_to_oiii=tie_balmer_to_oiii,
        tie_uv_doublets=tie_uv_doublets,
        tie_uv_centroids=tie_uv_centroids,
        tie_uv_widths=tie_uv_widths,
        blended_doublets=_blended if _blended else None,
        niv_doublet_ratio=niv_doublet_ratio,
        ciii_doublet_ratio=ciii_doublet_ratio,
        sigma_inst_A=dict(zip(line_names, sigma_inst_A(
            np.array([REST_LINES_A[n] * (1.0 + z) * 1e-4 for n in line_names]),
            grating=grating, R=R,
        ).tolist())),
        optical_multiplets=_mp_keys or None,
        niii_optical_ratio_mode=niii_optical_ratio_mode,
        multiplet_width_ties=_mp_ties or None,
    )
    _mp.warn_missing_width_refs(_mp_ties, line_names, _mp_keys)

    # Initial parameters: [amplitudes, centroids, sigmas].
    nL = len(line_names)
    p0 = np.zeros(3 * nL)
    lb = np.zeros(3 * nL)
    ub = np.zeros(3 * nL)

    for i, name in enumerate(line_names):
        lam_obs_A = REST_LINES_A[name] * (1.0 + z)
        sig_lo, sig_seed, sig_hi = _grating_bounds(
            grating, sig_inst, dlam, lam_obs_A, sigma_factor, wave_A=spec.wave_A,
        )
        # A merged blend is wider than one line by its components' spread.
        spread = merged_sigma_A(name) * (1.0 + z)
        if spread > 0:
            sig_seed, sig_hi = np.hypot(sig_seed, spread), np.hypot(sig_hi, spread)

        # Find peak/trough flux near the line for amplitude seeding.
        near = np.abs(spec.wave_A - lam_obs_A)
        idx_near = np.where(near < 5 * sig_seed)[0]
        is_abs = name.startswith("abs_")

        peak_flam = _seed_peak(flam, flam_err, valid, idx_near, is_abs)

        # Amplitude seed = peak × sqrt(2π) × σ (area under Gaussian).
        A_seed = max(peak_flam * _SQRT2PI * sig_seed, 1e-30)

        # Amplitude bounds.
        if is_abs:
            # Absorption: amplitude must be ≤ 0 (negative Gaussian).
            p0[i] = -A_seed
            lb[i] = -150.0 * max(peak_flam, 1e-30) * _SQRT2PI * sig_hi
            ub[i] = 0.0
        else:
            p0[i] = A_seed
            lb[i] = 0.0
            ub[i] = 150.0 * max(peak_flam, 1e-30) * _SQRT2PI * sig_hi

        # Centroid bounds — combine a physical-velocity cap with a
        # resolution-aware cap of ``centroid_max_sigma × σ_inst`` at the
        # line so narrow lines can't wander further than ~1 instrumental
        # σ from systemic at high R.  Broad components keep the
        # velocity-only cap so real outflow blueshifts aren't clipped.
        # The margin is then floored at 2 pixel widths (coarse
        # sampling) and capped at half the distance to the nearest
        # neighbour so centroids cannot blend.
        local_sig = sig_inst[np.argmin(np.abs(spec.wave_A - lam_obs_A))]
        _C_KMS_CENT = 299792.458
        cent_margin_v = centroid_vmax / _C_KMS_CENT * lam_obs_A
        # Absorption lines also skip the resolution cap: ISM centroids sit
        # at -270 to +73 km/s (Vasan et al. 2026), well past 1 sigma_inst
        # on the M/H gratings.
        if "BROAD" in name or name.startswith("abs_"):
            cent_margin = cent_margin_v
        else:
            cent_margin_res = centroid_max_sigma * local_sig
            cent_margin = min(cent_margin_v, cent_margin_res)
        # Floor: at least 2 pixel widths for coarsely sampled spectra.
        cent_margin = max(cent_margin, 2.0 * np.median(dlam))

        # Cap at half the distance to the nearest neighbour to prevent
        # lines from drifting into each other.
        # Exclude the narrow counterpart of a broad line: it sits at the
        # same rest wavelength, so naive nearest-neighbour distance would
        # be 0 Å and collapse the centroid bounds.  For Balmer broads
        # this is masked by the centroid tie in ConstraintSet, but
        # untied broads (e.g. OIII outflow components) need this filter.
        # Members of the same multiplet move together, so they never blend
        # into the anchor's centroid.
        own_rest = REST_LINES_A[name]
        _own_mp = _mp.partners(name, _mp_keys)
        other_obs = [
            REST_LINES_A[n] * (1.0 + z)
            for j, n in enumerate(line_names)
            if j != i and "BROAD" not in n and REST_LINES_A[n] != own_rest
            and n not in _own_mp
        ]
        if other_obs:
            min_sep = min(abs(lam_obs_A - o) for o in other_obs)
            cent_margin = min(cent_margin, 0.5 * min_sep)

        # Apply per-line centroid overrides if provided.
        if centroid_overrides and name in centroid_overrides:
            cent_lo, cent_hi = centroid_overrides[name]
            p0[nL + i] = 0.5 * (cent_lo + cent_hi)
            lb[nL + i] = cent_lo
            ub[nL + i] = cent_hi
        else:
            p0[nL + i] = lam_obs_A
            lb[nL + i] = lam_obs_A - cent_margin
            ub[nL + i] = lam_obs_A + cent_margin

        # Sigma bounds — broad components use physically motivated velocity
        # widths (km/s) converted to σ_λ at the observed wavelength.
        _C_KMS = 299792.458  # speed of light (km/s)
        if "_BROAD2" in name:
            # Very broad (BLR): FWHM ~ 2000–5000 km/s.
            from .broad import (
                BROAD2_SIGMA_V_LO, BROAD2_SIGMA_V_SEED, BROAD2_SIGMA_V_HI,
            )
            sig_lo = BROAD2_SIGMA_V_LO / _C_KMS * lam_obs_A
            sig_seed = BROAD2_SIGMA_V_SEED / _C_KMS * lam_obs_A
            sig_hi = BROAD2_SIGMA_V_HI / _C_KMS * lam_obs_A
        elif "_BROAD" in name:
            # Intermediate broad (outflows / NLR): FWHM ~ 500–2000 km/s.
            from .broad import (
                BROAD1_SIGMA_V_LO, BROAD1_SIGMA_V_SEED, BROAD1_SIGMA_V_HI,
            )
            sig_lo = BROAD1_SIGMA_V_LO / _C_KMS * lam_obs_A
            sig_seed = BROAD1_SIGMA_V_SEED / _C_KMS * lam_obs_A
            sig_hi = BROAD1_SIGMA_V_HI / _C_KMS * lam_obs_A

        # Hard cap: no component wider than 500 Å (prevents fitting noise).
        _MAX_SIGMA_A = 500.0
        sig_hi = min(sig_hi, _MAX_SIGMA_A)
        sig_seed = min(sig_seed, 0.9 * sig_hi)

        # Apply per-line sigma overrides if provided.
        if sigma_overrides and name in sigma_overrides:
            sig_lo, sig_hi = sigma_overrides[name]
            sig_hi = min(sig_hi, _MAX_SIGMA_A)
            sig_seed = 0.5 * (sig_lo + sig_hi)

        p0[2 * nL + i] = sig_seed
        lb[2 * nL + i] = sig_lo
        ub[2 * nL + i] = sig_hi

    # Seed UV doublet secondaries at the expected flux ratio of the
    # primary.  Without this, both members pick up the same peak flux
    # as their seed, and the optimiser often dumps all flux into one
    # member.  The amplitude remains free — this just gives a
    # physically motivated starting point.
    from .constraints import _INTERCOM_LOW_DENSITY_RATIOS, NV_RATIO

    idx = {name: i for i, name in enumerate(line_names)}
    _ALL_DOUBLETS = [
        *[(*pair, ratio) for pair, ratio in _INTERCOM_LOW_DENSITY_RATIOS.items()],
        ("NV_1", "NV_2", NV_RATIO),
    ]
    for pri, sec, ratio in _ALL_DOUBLETS:
        if pri in idx and sec in idx:
            i_pri = idx[pri]
            i_sec = idx[sec]
            p0[i_sec] = np.clip(p0[i_pri] * ratio, lb[i_sec], ub[i_sec])
            # Cap the secondary's upper bound: physically the secondary
            # can never exceed ~2× the primary (even at extreme densities
            # the ratio stays < 1.5).  Without this cap, the optimizer
            # can push the secondary to 150× peak and fit noise.
            # Use 3× the primary seed as a generous ceiling.
            ub_cap = max(3.0 * p0[i_pri], p0[i_sec] * 5.0)
            ub[i_sec] = min(ub[i_sec], ub_cap)

    # Override seeds from a previous fit (e.g. narrow-only results).  Seeds
    # only: no bound is derived from the hint.  A narrow-only fit absorbs any
    # broad wings into the narrow lines, so a floor built from it (formerly
    # 0.3 x the hint) pinned [NII] at several times its true flux with zero
    # error once the broad component was added.
    if _p0_hint is not None:
        for hint_name, (hint_A, hint_mu, hint_sig) in _p0_hint.items():
            if hint_name in idx:
                j = idx[hint_name]
                p0[j] = np.clip(hint_A, lb[j], ub[j])
                p0[nL + j] = np.clip(hint_mu, lb[nL + j], ub[nL + j])
                p0[2 * nL + j] = np.clip(hint_sig, lb[2 * nL + j], ub[2 * nL + j])

    # Bounded multiplet shares: these parameters hold F / F(anchor).
    constraints.seed_shares(
        p0, lb, ub, amps={k: v[0] for k, v in _p0_hint.items()} if _p0_hint else None,
    )

    # Mask constrained parameters: only optimise free ones.
    free_mask = constraints.free_mask()

    # Build combined parameter vector:
    # [gaussian_free..., A_peak, mu, sigma, alpha]
    _n_lya = 4 if _lya_params is not None else 0

    # Pixel centres for truncation mask.
    _centres = 0.5 * (left + right)

    # Cap inflated errors near the Lyα peak.  In stacked spectra the
    # galaxy-to-galaxy Lyα scatter inflates the error at the peak to
    # 2-3× the wing error, making the peak invisible to chi-squared.
    # Capping at the local median gives the peak proper weight.
    if _n_lya > 0:
        _lya_vicinity = np.abs(spec.wave_A - lya_obs_A) < 15.0
        _med_err = np.nanmedian(flam_err[_lya_vicinity & valid])
        if np.isfinite(_med_err) and _med_err > 0:
            _peak_region = np.abs(spec.wave_A - peak_wave_A) < 3.0
            flam_err = flam_err.copy()  # don't mutate the original
            flam_err[_peak_region] = np.minimum(flam_err[_peak_region], _med_err)
            logger.debug(
                "Lyα error cap: median=%.3e, capped %d pixels",
                _med_err, int(np.sum(_peak_region)),
            )

    def _lya_component(p_lya: np.ndarray) -> np.ndarray:
        """Evaluate the asymmetric Gaussian Lyα model.

        p_lya = [A_peak, mu, sigma, alpha].
        Blue-side suppression comes from the α parameter (erf term)
        and the lya_break continuum, not a hard cutoff on the line.
        """
        return asymmetric_gaussian(_centres, p_lya[0], p_lya[1], p_lya[2], p_lya[3])

    def residual_fn(p_combined: np.ndarray) -> np.ndarray:
        """Weighted residuals for least_squares."""
        p_free = p_combined[:len(p_combined) - _n_lya]
        p_full = constraints.expand_free_to_full(p_free)
        model = build_model(p_full, edges, nL)
        if _n_lya > 0:
            model = model + _lya_component(p_combined[-_n_lya:])
        resid = (flam - model) / flam_err
        resid[~valid] = 0.0
        return resid

    p0_free = p0[free_mask]
    lb_free = lb[free_mask]
    ub_free = ub[free_mask]

    # Append Lyα parameters if present.
    if _lya_params is not None:
        lya_p0, lya_lb, lya_ub = _lya_params

        # --- Pre-fit: asymmetric Gaussian near the peak, unweighted residuals ---
        # Locks onto peak shape before the full error-weighted joint fit.
        # At least +/-5 sigma_inst: a fixed 10 A held only ~3 G140M pixels
        # for 4 parameters, and the degenerate pre-fit then seeded the
        # joint fit into a half-Gaussian.
        _lya_region = np.abs(spec.wave_A - peak_wave_A) < max(10.0, 5.0 * lya_sig_inst)
        _centres_lya = _centres[_lya_region]
        _flam_lya = flam[_lya_region]
        _valid_lya = valid[_lya_region]

        def _lya_prefit_resid(p: np.ndarray) -> np.ndarray:
            """Unweighted residuals for Lyα pre-fit."""
            model = asymmetric_gaussian(_centres_lya, p[0], p[1], p[2], p[3])
            # In units of the peak: raw ~1e-19 residuals tripped
            # least_squares' absolute gradient tolerance on the first
            # evaluation, returning an unfitted (bounds-midpoint) amplitude.
            resid = (_flam_lya - model) / peak_lya
            resid[~_valid_lya] = 0.0
            return resid

        _pre_p0 = np.clip(lya_p0, lya_lb + 1e-30, lya_ub - 1e-30)
        _pre_result = least_squares(
            _lya_prefit_resid, _pre_p0,
            bounds=(lya_lb, lya_ub),
            max_nfev=10000, xtol=1e-8, ftol=1e-8, x_scale="jac",
        )
        lya_p0[:] = _pre_result.x
        # Tighten μ bounds around pre-fit centroid.
        _prefit_mu = _pre_result.x[1]
        # The pre-fit centroid sits on the peak pixel, so the window must
        # span at least the resolution (a fixed 1 A pinned mu on G140M's
        # 6 A pixels).
        _mu_win = max(1.0, 2.0 * lya_sig_inst)
        lya_lb[1] = max(lya_lb[1], _prefit_mu - _mu_win)
        lya_ub[1] = min(lya_ub[1], _prefit_mu + _mu_win)
        logger.info(
            "Lyα pre-fit: A=%.3e, μ=%.1f Å, σ=%.2f Å, α=%.1f",
            *_pre_result.x,
        )

        p0_free = np.concatenate([p0_free, lya_p0])
        lb_free = np.concatenate([lb_free, lya_lb])
        ub_free = np.concatenate([ub_free, lya_ub])

    # Clip seeds to bounds.
    p0_free = np.clip(p0_free, lb_free + 1e-30, ub_free - 1e-30)

    result = least_squares(
        residual_fn,
        p0_free,
        bounds=(lb_free, ub_free),
        max_nfev=80000,
        xtol=1e-8,
        ftol=1e-8,
        x_scale="jac",
    )

    # Unpack results.
    p_gauss_free = result.x[:len(result.x) - _n_lya]
    p_best = constraints.expand_free_to_full(p_gauss_free)
    model_flam = build_model(p_best, edges, nL)

    _lya_best = None
    if _n_lya > 0:
        _lya_best = result.x[-_n_lya:]
        model_flam = model_flam + _lya_component(_lya_best)

    model_ujy = _flam_to_ujy(model_flam, spec.wave_um)
    resid_ujy = flux_sub - model_ujy

    # Chi-squared.
    r = (flam - model_flam) / flam_err
    r[~valid] = np.nan
    n_data = np.sum(valid)
    n_free = np.sum(free_mask)
    dof = max(n_data - n_free, 1)
    chi2_red = float(np.nansum(r**2)) / dof

    # Bootstrap uncertainties: fluxes and rest-frame EWs of every line,
    # Gaussians first, then Lyα.
    _cont_flam_all = _ujy_to_flam(continuum, spec.wave_um)
    _mu_all = list(p_best[nL:2 * nL]) + ([_lya_best[1]] if _lya_best is not None else [])
    _cont_idx = np.array([int(np.argmin(np.abs(spec.wave_A - m))) for m in _mu_all], dtype=int)
    _mp_groups = {
        m.key: [line_names.index(n) for n in m.members if n in line_names]
        for m, _, _ in constraints._multiplet_plan()
    }
    _boot = _bootstrap_uncertainties(
        flam, flam_err, valid, edges, nL, constraints, free_mask,
        lb_free, ub_free, p0_free, n_boot, label=_label,
        n_jobs=n_jobs, n_lya=_n_lya, cont_refit=cont_refit,
        cont_idx=_cont_idx, cont_fixed=_cont_flam_all[_cont_idx], z=z,
        groups=_mp_groups,
    )
    flux_errs, ew0_errs, group_errs = _boot if _boot is not None else (None, None, {})
    cont_err_flam = (_ujy_to_flam(cont_err, spec.wave_um) if cont_err is not None
                     else np.full(spec.n_pix, np.nan))

    # Build per-line results.
    line_results = {}
    cont_flam = _ujy_to_flam(continuum, spec.wave_um)

    # Pre-compute the continuum-subtracted residual in f_lam space for
    # local continuum RMS estimates.
    resid_flam = flam - build_model(p_best, edges, nL)
    # Also need the f_lam error array for peak SNR from the uncertainty array.
    # (flam_err is already available from earlier.)

    for i, name in enumerate(line_names):
        A = p_best[i]
        mu = p_best[nL + i]
        sig = p_best[2 * nL + i]
        flux_line = A  # Area-normalised Gaussian: integral = amplitude.
        f_err = flux_errs[i] if flux_errs is not None else _analytic_flux_err(
            A, sig, flam_err, spec.wave_A, mu, valid
        )

        # --- SNR 1: integrated, bootstrap error ---
        snr_int_err = flux_line / f_err if f_err > 0 else 0.0

        # --- Peak of the Gaussian model (f_lam units) ---
        model_peak = A / (sig * _SQRT2PI) if sig > 0 else 0.0

        # --- SNR 3: peak, uncertainty array ---
        idx_peak = np.argmin(np.abs(spec.wave_A - mu))
        err_at_peak = flam_err[idx_peak] if valid[idx_peak] else 0.0
        snr_peak_err = model_peak / err_at_peak if err_at_peak > 0 else 0.0

        # --- Local continuum RMS (±15σ window, excluding ±3σ) ---
        outer_mask = np.abs(spec.wave_A - mu) < 15.0 * sig
        inner_mask = np.abs(spec.wave_A - mu) < 3.0 * sig
        cont_region = outer_mask & ~inner_mask & valid
        if np.sum(cont_region) >= 3:
            cont_rms = float(np.std(resid_flam[cont_region]))
        else:
            # Fallback: use the uncertainty array median near the line.
            fallback = outer_mask & valid
            cont_rms = float(np.median(flam_err[fallback])) if np.any(fallback) else 0.0

        # --- SNR 4: peak, continuum RMS ---
        snr_peak_cont = model_peak / cont_rms if cont_rms > 0 else 0.0

        # --- SNR 2: integrated, continuum RMS ---
        # Noise on integrated flux = cont_rms × √(N_pix in ±3σ window).
        n_pix_line = int(np.sum(inner_mask & valid))
        int_noise_cont = cont_rms * sqrt(n_pix_line) if n_pix_line > 0 else 0.0
        snr_int_cont = flux_line / int_noise_cont if int_noise_cont > 0 else 0.0

        # Equivalent width (rest-frame).
        # Use continuum at the line centroid.  If the polynomial continuum
        # is unreliable (near-zero or negative), fall back to the local
        # median flux in a ±5σ window around the line.  If that is also
        # non-positive, report EW as NaN.
        lam_rest_A = REST_LINES_A[name]
        idx_cont = np.argmin(np.abs(spec.wave_A - mu))
        cont_at_line = cont_flam[idx_cont]
        if cont_at_line <= 0:
            near_mask = np.abs(spec.wave_A - mu) < 5.0 * sig
            near_valid = near_mask & valid
            if np.any(near_valid):
                local_median_ujy = np.nanmedian(spec.flux_ujy[near_valid])
                cont_at_line = _ujy_to_flam(
                    np.array([max(local_median_ujy, 0.0)]),
                    np.array([spec.wave_um[idx_cont]]),
                )[0]
        ew_rest = flux_line / cont_at_line / (1.0 + z) if cont_at_line > 0 else np.nan

        line_results[name] = LineResult(
            name=name,
            rest_wave_A=lam_rest_A,
            amplitude=A,
            centroid_A=mu,
            sigma_A=sig,
            flux=flux_line,
            flux_err=f_err,
            ew0_A=ew_rest,
            ew0_err=float(ew0_errs[i]) if ew0_errs is not None else None,
            snr_int_err=snr_int_err,
            snr_int_cont=snr_int_cont,
            snr_peak_err=snr_peak_err,
            snr_peak_cont=snr_peak_cont,
            cont_flam=float(cont_at_line),
            cont_err_flam=_finite_or_none(cont_err_flam[idx_cont]),
            z=float(z),
        )

    # Add Lyα result if fitted.
    if _lya_best is not None:
        A_peak_lya = _lya_best[0]
        mu_lya = _lya_best[1]
        sig_lya = _lya_best[2]
        alpha_lya = _lya_best[3]

        # Integrated flux: numerical integration of the asymmetric Gaussian.
        _lya_profile = _lya_component(_lya_best)
        dlam = np.diff(edges)
        flux_lya = float(np.sum(_lya_profile * dlam))

        # Uncertainty from local noise.
        f_err_lya = float(flux_errs[nL]) if flux_errs is not None else _analytic_flux_err(
            flux_lya, sig_lya, flam_err, spec.wave_A, mu_lya, valid,
        )

        snr_lya = flux_lya / f_err_lya if f_err_lya > 0 else 0.0

        # EW.
        idx_cont_lya = np.argmin(np.abs(spec.wave_A - mu_lya))
        cont_at_lya = cont_flam[idx_cont_lya] if cont_flam[idx_cont_lya] > 0 else np.nan
        ew_lya = flux_lya / cont_at_lya / (1.0 + z) if np.isfinite(cont_at_lya) and cont_at_lya > 0 else np.nan

        line_results["Lya"] = LineResult(
            name="Lya",
            rest_wave_A=REST_LINES_A["Lya"],
            amplitude=flux_lya,
            centroid_A=mu_lya,
            sigma_A=sig_lya,
            flux=flux_lya,
            flux_err=f_err_lya,
            ew0_A=ew_lya,
            ew0_err=float(ew0_errs[nL]) if ew0_errs is not None else None,
            cont_flam=float(cont_at_lya) if np.isfinite(cont_at_lya) else None,
            cont_err_flam=_finite_or_none(cont_err_flam[idx_cont_lya]),
            z=float(z),
            snr_int_err=snr_lya,
            snr_int_cont=snr_lya,
            snr_peak_err=snr_lya,
            snr_peak_cont=snr_lya,
        )
        line_names = ["Lya"] + line_names

        logger.info(
            "Lyα fit: A_peak=%.3e, μ=%.1f Å, σ=%.1f Å, α=%.1f, "
            "flux=%.3e",
            A_peak_lya, mu_lya, sig_lya, alpha_lya, flux_lya,
        )

    # --- Assumed-width continuum-noise limits for non-detections ---
    # Measured once for every line, detected or not, so that
    # LineResult.upper_limit() never has to fall back on the bootstrap
    # error of an unconstrained fit.
    _noises, _sigma_v = flux_noise_for_lines(
        line_results, spec.wave_A, resid_flam, valid, z,
        *resolution_of(spec), err=spec.err_flam,
    )
    for _name, _noise in _noises.items():
        _lr = line_results[_name]
        _lr.flux_err_cont = _noise.sigma_flux
        _lr.sigma_assumed_A = _noise.sigma_A
        _lr.ul_method = _noise.method
    logger.info(
        "Continuum-noise flux limits for %d/%d lines "
        "(assumed σ_v = %.0f km/s).",
        len(_noises), len(line_results), _sigma_v,
    )

    # How much line flux the internal continuum absorbs (read-only).
    _check = None
    if cont_refit is not None and line_results:
        from .continuum_check import continuum_check as _continuum_check

        _check = _continuum_check(
            spec.wave_um, spec.err_ujy, model_ujy, continuum, line_results, _cont_kwargs,
        )
        for _name, _frac in _check["absorbed_frac"].items():
            line_results[_name].absorbed_frac = _frac

    fit_result = FitResult(
        lines=line_results,
        params=p_best,
        model_flux=model_ujy,
        continuum=continuum,
        residuals=resid_ujy,
        chi2=chi2_red,
        spectrum=spec,
        line_names=line_names,
        constraints=constraints,
        success=bool(result.success),
        lya_params=_lya_best,
        multiplet_flux_err=group_errs,
        continuum_check=_check,
    )

    if save_path is not None:
        from .io import export_lines_txt
        export_lines_txt(fit_result, save_path, z=z)

    return fit_result


def fit_lines(
    spectrum: Spectrum,
    z: float,
    *,
    grating: str | None = None,
    R: float | Callable | None = None,
    lines: list[str] | None = None,
    wave_range_A: tuple[float, float] | None = None,
    deg: int = 2,
    n_boot: int = 1000,
    clip_sigma: float = 2.5,
    n_jobs: int = -1,
    save_path: str | Path | None = None,
    sigma_factor: float = 1.0,
    centroid_vmax: float = 500.0,
    centroid_max_sigma: float = 1.0,
    moving_average: bool | int = False,
    tie_balmer_to_oiii: bool = True,
    tie_uv_doublets: bool = True,
    tie_uv_centroids: bool = True,
    tie_uv_widths: bool = False,
    sigma_overrides: dict[str, tuple[float, float]] | None = None,
    centroid_overrides: dict[str, tuple[float, float]] | None = None,
    lya_break: bool = False,
    niv_doublet_ratio: float | None = None,
    ciii_doublet_ratio: float | None = None,
    fix_blended_ratios: bool = False,
    continuum: np.ndarray | None = None,
    optical_multiplets: bool | list[str] = False,
    niii_optical_ratio_mode: str = "lte",
    tie_multiplet_width_to: str | float | dict | None = None,
    mask_kms: float | None = None,
    mask_kms_strong: float | None = None,
    mask_kms_lines: dict[str, float] | None = None,
    max_absorbed_frac: float = 0.01,
    auto_widen: bool = True,
    _label: str = "",
    _p0_hint: dict[str, tuple[float, float, float]] | None = None,
) -> FitResult:
    from .continuum_check import MAX_WIDEN_ITER, WIDEN_FACTOR, flag_absorbed

    kw = dict(locals())
    for k in ("spectrum", "z", "max_absorbed_frac", "auto_widen", "flag_absorbed",
              "MAX_WIDEN_ITER", "WIDEN_FACTOR"):
        kw.pop(k)
    kw["save_path"] = None
    widened: dict[str, int] = {}
    for it in range(MAX_WIDEN_ITER + 1):
        result = _fit_lines_single(spectrum, z, **kw)
        check = result.continuum_check
        if check is None:
            break
        flagged = flag_absorbed(check, result.lines, max_absorbed_frac)
        for name in flagged:
            logger.warning(
                "Continuum absorbs %.1f%% of %s (mask ±%.0f km/s)%s.",
                100 * check["absorbed_frac"][name], name, check["mask_kms"][name],
                "; widening its mask" if auto_widen and it < MAX_WIDEN_ITER else "",
            )
        if not flagged or not auto_widen or it == MAX_WIDEN_ITER:
            break
        new = dict(kw["mask_kms_lines"] or {})
        for name in flagged:
            new[name] = WIDEN_FACTOR * check["mask_kms"][name]
            widened[name] = widened.get(name, 0) + 1
        kw["mask_kms_lines"] = new
        kw["_label"] = kw["_label"] or "continuum re-fit"
    if check is not None:
        check.update(flagged=flagged, widened=widened, iterations=it,
                     max_absorbed_frac=max_absorbed_frac, auto_widen=auto_widen)
    if save_path is not None:
        from .io import export_lines_txt
        export_lines_txt(result, save_path, z=z)
    return result


fit_lines.__doc__ = _fit_lines_single.__doc__


def _analytic_flux_err(
    A: float,
    sigma_A: float,
    err_flam: np.ndarray,
    wave_A: np.ndarray,
    mu_A: float,
    valid: np.ndarray,
) -> float:
    """Estimate flux uncertainty from local noise near the line.

    Parameters
    ----------
    A : float
        Best-fit amplitude.
    sigma_A : float
        Best-fit line width (Å).
    err_flam : np.ndarray
        Flux error array (erg/s/cm²/Å).
    wave_A : np.ndarray
        Wavelength array (Å).
    mu_A : float
        Line centroid (Å).
    valid : np.ndarray
        Validity mask.

    Returns
    -------
    float
        Estimated flux uncertainty.
    """
    near = np.abs(wave_A - mu_A) < 3.0 * sigma_A
    sel = near & valid
    if np.sum(sel) < 2:
        return np.abs(A) * 0.5  # fallback
    # RMS noise in the line region, scaled by effective width.
    dlam = np.median(np.diff(wave_A[sel]))
    n_eff = _SQRT2PI * sigma_A / dlam if dlam > 0 else 1.0
    rms = np.sqrt(np.nanmean(err_flam[sel] ** 2))
    return rms * dlam * sqrt(n_eff)


def _lya_sigma_bounds(sigma_inst: float, sigma_factor: float = 1.0) -> tuple[float, float, float]:
    """``(lo, seed, hi)`` for the Lyα profile's sigma (Angstrom).

    The fitted profile is not convolved with the LSF, so its sigma cannot
    usefully fall below the instrumental width; the floor is half of it,
    allowing for a compact source whose true R exceeds the assumed one.  A
    fixed 3 A cap used to sit below sigma_inst on every grating (~4 A at
    1 um on G140M) and far below a PRISM pixel, biasing Lyα by -47% (G140M)
    and +66% (PRISM).  The red tail comes from the skewness, not sigma.
    """
    lo = 0.5 * sigma_inst
    hi = max(3.0, 3.0 * sigma_inst) * sigma_factor
    seed = float(np.clip(sigma_inst, lo, hi))
    return lo, seed, hi


def _finite_or_none(x: float) -> float | None:
    """``float(x)`` if finite, else None."""
    return float(x) if np.isfinite(x) else None


def _lya_profile(centres: np.ndarray, p_lya: np.ndarray) -> np.ndarray:
    """Asymmetric-Gaussian Lyα at bin centres; ``p_lya = [A_peak, mu, sigma, alpha]``."""
    return asymmetric_gaussian(centres, p_lya[0], p_lya[1], p_lya[2], p_lya[3])


def _run_single_bootstrap(
    noise_vec: np.ndarray,
    flam: np.ndarray,
    flam_err: np.ndarray,
    valid: np.ndarray,
    edges: np.ndarray,
    nL: int,
    constraints: ConstraintSet,
    lb_free: np.ndarray,
    ub_free: np.ndarray,
    p0_free: np.ndarray,
    n_lya: int = 0,
    cont_refit: dict | None = None,
    cont_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Run a single bootstrap iteration.

    Parameters
    ----------
    noise_vec : np.ndarray
        Pre-generated standard-normal noise vector (length ``n_pix``).
    n_lya : int
        Number of trailing Lyα parameters in the free vector (0 or 4).
    cont_refit : dict, optional
        ``{"cont_ujy", "err_ujy", "wave_um", "kwargs"}``: also redraw the
        continuum.  The continuum fit is linear in the data for a fixed
        mask, so the shift a noise draw produces is the continuum fit
        :func:`fit_continuum` ``(**kwargs)`` of the noise itself, with
        clipping off (clipping the sqrt(2)-noisier perturbed data would
        remove ~6x as many pixels as the real fit does, inflating the
        spread).  ``None`` holds the continuum fixed.
    cont_idx : np.ndarray, optional
        Pixel index of each reported line, at which the drawn continuum is
        returned (for the equivalent-width error).

    Returns
    -------
    np.ndarray
        ``[flux_0 .. flux_{n-1}, cont_0 .. cont_{n-1}]`` where the n reported
        lines are the Gaussians followed by Lyα (if fitted); continuum in
        F_λ.  NaN where the refit failed.
    """
    from .io import _ujy_to_flam

    n_out = nL + (1 if n_lya else 0)
    if cont_refit is not None:
        cr = cont_refit
        noise_ujy = noise_vec * cr["err_ujy"]
        d_cont = fit_continuum(
            cr["wave_um"], noise_ujy, cr["err_ujy"], **{**cr["kwargs"], "clip_sigma": np.inf},
        )
        flam_b = flam + _ujy_to_flam(noise_ujy - d_cont, cr["wave_um"])
        cont_flam_b = _ujy_to_flam(cr["cont_ujy"] + d_cont, cr["wave_um"])
    else:
        flam_b = flam + noise_vec * flam_err
        cont_flam_b = None
    centres = 0.5 * (edges[:-1] + edges[1:])
    n_g = len(p0_free) - n_lya

    def residual_b(p: np.ndarray) -> np.ndarray:
        model = build_model(constraints.expand_free_to_full(p[:n_g]), edges, nL)
        if n_lya:
            model = model + _lya_profile(centres, p[n_g:])
        resid = (flam_b - model) / flam_err
        resid[~valid] = 0.0
        return resid

    out = np.full(2 * n_out, np.nan)
    try:
        res_b = least_squares(
            residual_b, p0_free, bounds=(lb_free, ub_free),
            max_nfev=20000, xtol=1e-6, ftol=1e-6,
            x_scale="jac",
        )
    except Exception:
        return out
    out[:nL] = constraints.expand_free_to_full(res_b.x[:n_g])[:nL]
    if n_lya:
        out[nL] = float(np.sum(_lya_profile(centres, res_b.x[n_g:]) * np.diff(edges)))
    if cont_flam_b is not None and cont_idx is not None:
        out[n_out:] = cont_flam_b[cont_idx]
    return out


def _clipped_std(samples: np.ndarray) -> float:
    """3-sigma-clipped standard deviation, falling back to the plain one."""
    from astropy.stats import sigma_clipped_stats

    finite = samples[np.isfinite(samples)]
    if len(finite) < 3:
        return float(np.nanstd(samples)) if len(finite) else np.nan
    _, _, std = sigma_clipped_stats(finite, sigma=3.0)
    return float(std) if std > 0 else float(np.std(finite))


def _bootstrap_uncertainties(
    flam: np.ndarray,
    flam_err: np.ndarray,
    valid: np.ndarray,
    edges: np.ndarray,
    nL: int,
    constraints: ConstraintSet,
    free_mask: np.ndarray,
    lb_free: np.ndarray,
    ub_free: np.ndarray,
    p0_free: np.ndarray,
    n_boot: int,
    label: str = "",
    n_jobs: int = -1,
    n_lya: int = 0,
    cont_refit: dict | None = None,
    cont_idx: np.ndarray | None = None,
    cont_fixed: np.ndarray | None = None,
    z: float = 0.0,
    groups: dict[str, list[int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]] | None:
    """Bootstrap the line fluxes and rest-frame equivalent widths.

    Parameters
    ----------
    n_jobs : int
        Number of parallel jobs for bootstrap. ``-1`` uses all cores,
        ``1`` runs sequentially. Default ``-1``.
    n_lya : int
        Trailing Lyα parameters in the free vector (0 or 4).
    cont_refit : dict, optional
        Refit the continuum in every draw (see :func:`_run_single_bootstrap`).
    cont_idx : np.ndarray, optional
        Pixel index of each reported line (Gaussians, then Lyα).
    cont_fixed : np.ndarray, optional
        Continuum F_λ at those pixels, used when the continuum is held fixed.
    z : float
        Redshift, for the rest-frame equivalent width.
    groups : dict of str to list of int, optional
        Line indices whose summed flux also gets an error (multiplets).

    Returns
    -------
    tuple or None
        ``(flux_err, ew0_err, group_err)``: per reported line the
        3-sigma-clipped standard deviations over the draws, and per group
        that of the summed flux; None if ``n_boot == 0``.
    """
    if n_boot <= 0:
        return None

    # Pre-generate all noise vectors for reproducibility.
    rng = np.random.default_rng(42)
    n_pix = len(flam)
    noise_all = rng.standard_normal((n_boot, n_pix))

    shared_kwargs = dict(
        flam=flam, flam_err=flam_err, valid=valid, edges=edges,
        nL=nL, constraints=constraints, lb_free=lb_free, ub_free=ub_free,
        p0_free=p0_free, n_lya=n_lya, cont_refit=cont_refit, cont_idx=cont_idx,
    )

    desc = f"Bootstrap ({label})" if label else "Bootstrap"
    from tqdm import tqdm

    try:
        from joblib import Parallel, delayed

        logger.info("%s: %d iterations, n_jobs=%d", desc, n_boot, n_jobs)
        gen = Parallel(n_jobs=n_jobs, return_as="generator", prefer="processes")(
            delayed(_run_single_bootstrap)(noise_all[b], **shared_kwargs)
            for b in range(n_boot)
        )
        samples = np.array(list(tqdm(gen, total=n_boot, desc=desc, unit="iter")))
    except ImportError:
        logger.warning("joblib not installed; falling back to sequential bootstrap.")
        samples = np.array([
            _run_single_bootstrap(noise_all[b], **shared_kwargs)
            for b in tqdm(range(n_boot), desc=desc, unit="iter")
        ])

    n_out = nL + (1 if n_lya else 0)
    flux = samples[:, :n_out]
    if cont_refit is not None:
        cont = samples[:, n_out:]
    elif cont_fixed is not None:
        cont = np.broadcast_to(cont_fixed, flux.shape)
    else:
        cont = np.full_like(flux, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ew0 = np.where(cont > 0, flux / cont / (1.0 + z), np.nan)
    # Sigma-clipped spread rejects pathological refits of unconstrained
    # parameters (e.g. UV secondaries) without touching Gaussian scatter.
    flux_err = np.array([_clipped_std(flux[:, i]) for i in range(n_out)])
    ew0_err = np.array([_clipped_std(ew0[:, i]) for i in range(n_out)])
    group_err = {k: _clipped_std(flux[:, ix].sum(axis=1)) for k, ix in (groups or {}).items()}
    return flux_err, ew0_err, group_err
