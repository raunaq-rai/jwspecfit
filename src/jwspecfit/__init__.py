"""jwspecfit — JWST NIRSpec emission-line fitting."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("jwspecfit")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0+unknown"

from pathlib import Path
from typing import Callable

import numpy as np

from .broad import BroadFitResult, fit_with_broad
from .dla import DLAResult, compute_D_Lya, fit_NHI, tau_DLA, tau_IGM_DW
from .fitter import FitResult, LineResult
from .fitter import fit_lines as _fit_lines_narrow
from .io import (
    Spectrum, export_lines_txt, load_result, read_dict, read_extraction_aperture,
    read_fits, read_npz, save_result,
)
from .limits import (
    assumed_sigma_A,
    flux_upper_limit,
    intrinsic_sigma_kms,
    matched_filter_flux_error,
)
from .lines import (
    LEGACY_LINE_NAMES,
    REST_LINES_A,
    canonical_line_name,
    canonical_line_names,
    get_line_list,
    observable_lines,
    show_lines,
)
from .lyman_alpha import igm_transmission, lya_model
from .plotting import (
    plot_2d_1d,
    plot_fit,
    plot_fit_interactive,
    plot_spectrum_interactive,
)
from .redshift import DEFAULT_LINES, Peak, RedshiftResult, fit_redshift
from .resolution import R_from_pixels, R_prism, TabulatedR, resolve_R, sigma_inst_A

__all__ = [
    "BroadFitResult",
    "DEFAULT_LINES",
    "DLAResult",
    "FitResult",
    "LineResult",
    "Peak",
    "LEGACY_LINE_NAMES",
    "REST_LINES_A",
    "canonical_line_name",
    "R_from_pixels",
    "TabulatedR",
    "R_prism",
    "RedshiftResult",
    "Spectrum",
    "assumed_sigma_A",
    "compute_D_Lya",
    "dust_correct",
    "fit_NHI",
    "fit_lines",
    "fit_redshift",
    "flux_upper_limit",
    "intrinsic_sigma_kms",
    "matched_filter_flux_error",
    "tau_DLA",
    "tau_IGM_DW",
    "fit_with_broad",
    "get_line_list",
    "igm_transmission",
    "lya_model",
    "observable_lines",
    "plot_2d_1d",
    "plot_fit",
    "plot_fit_interactive",
    "plot_spectrum_interactive",
    "read_dict",
    "read_extraction_aperture",
    "read_fits",
    "read_npz",
    "resolve_R",
    "save_result",
    "load_result",
    "export_lines_txt",
    "show_lines",
    "sigma_inst_A",
]


def dust_correct(result, **kwargs):
    """Dust-correct fitted line fluxes via the Balmer decrement.

    Thin alias for :func:`jwspecabund.dust_correct` (Case B intrinsic
    ratios, Salim+18 curve by default); see that function for the
    parameters.
    """
    from jwspecabund.dustcorr import dust_correct as _dust_correct

    return _dust_correct(result, **kwargs)


def _merge_window_results(
    spectrum: Spectrum,
    window_results: list[FitResult | BroadFitResult],
    wave_windows_A: list[tuple[float, float]],
) -> FitResult:
    """Merge per-window fit results into a single full-spectrum result.

    Parameters
    ----------
    spectrum : Spectrum
        Original full spectrum.
    window_results : list of FitResult or BroadFitResult
        Fit result for each wavelength window.
    wave_windows_A : list of (float, float)
        Wavelength windows in Angstroms (observed frame).

    Returns
    -------
    FitResult
        Merged result covering all windows.  Pixels outside any window
        have ``NaN`` continuum and residuals, and zero model flux.
    """
    n_pix = spectrum.n_pix
    full_wave_A = spectrum.wave_A

    # Initialize full-spectrum arrays.
    continuum = np.full(n_pix, np.nan)
    model_flux = np.zeros(n_pix)
    residuals = np.full(n_pix, np.nan)

    all_lines: dict[str, LineResult] = {}
    all_line_names: list[str] = []

    for (lo, hi), res in zip(wave_windows_A, window_results):
        # Extract FitResult from BroadFitResult if needed.
        fit = res.best_fit if hasattr(res, "best_fit") else res

        # Map window pixels to full spectrum.
        mask = (full_wave_A >= lo) & (full_wave_A <= hi)

        continuum[mask] = fit.continuum
        model_flux[mask] = fit.model_flux
        residuals[mask] = fit.residuals

        # Collect line measurements (first window wins for duplicates).
        for name in fit.line_names:
            if name not in all_lines:
                all_lines[name] = fit.lines[name]
                all_line_names.append(name)

    # Build a synthetic params vector [amplitudes, centroids, sigmas]
    # from LineResult attributes so plotting functions can decompose
    # individual components.
    nL = len(all_line_names)
    params = np.zeros(3 * nL)
    for i, name in enumerate(all_line_names):
        lr = all_lines[name]
        params[i] = lr.amplitude
        params[nL + i] = lr.centroid_A
        params[2 * nL + i] = lr.sigma_A

    return FitResult(
        lines=all_lines,
        params=params,
        model_flux=model_flux,
        continuum=continuum,
        residuals=residuals,
        chi2=np.nan,
        spectrum=spectrum,
        line_names=all_line_names,
        constraints=None,
        success=all(
            (r.success if not hasattr(r, "best_fit") else r.best_fit.success)
            for r in window_results
        ),
    )


def fit_lines(
    spectrum: Spectrum,
    z: float,
    *,
    grating: str | None = None,
    R: float | Callable | None = None,
    lines: list[str] | None = None,
    wave_range_A: tuple[float, float] | None = None,
    wave_windows_A: list[tuple[float, float]] | None = None,
    deg: int = 2,
    n_boot: int = 1000,
    clip_sigma: float = 2.5,
    n_jobs: int = -1,
    save_path: str | Path | None = None,
    fit_balmer_broad: bool = False,
    balmer_broad_lines: list[str] | None = None,
    fit_oiii_broad: bool = False,
    fit_hei_broad: bool = False,
    broad_selection: str = "per_line",
    n_boot_bic: int = 100,
    snr_threshold: float = 5.0,
    oiii_snr_threshold: float = 5.0,
    hei_snr_threshold: float = 5.0,
    bic_delta: float = 6.0,
    sigma_factor: float = 1.0,
    centroid_vmax: float = 500.0,
    centroid_max_sigma: float = 1.0,
    moving_average: bool | int = False,
    tie_uv_doublets: bool = True,
    tie_uv_centroids: bool = True,
    tie_uv_widths: bool = False,
    sigma_overrides: dict[str, tuple[float, float]] | None = None,
    centroid_overrides: dict[str, tuple[float, float]] | None = None,
    lya_break: bool = False,
    niv_doublet_ratio: float | None = None,
    ciii_doublet_ratio: float | None = None,
    fix_blended_ratios: bool = False,
    optical_multiplets: bool | list[str] = False,
    niii_optical_ratio_mode: str = "lte",
    tie_multiplet_width_to: str | float | dict | None = None,
    mask_kms: float | None = None,
    mask_kms_strong: float | None = None,
    max_absorbed_frac: float = 0.01,
    auto_widen: bool = True,
) -> FitResult | BroadFitResult:
    """Fit emission lines in a spectrum.

    Narrow-only fit by default.  Set any flag to opt in to a
    BIC-based broad component selection (via :func:`fit_with_broad`):

    - ``fit_balmer_broad=True`` — Balmer broad component selection.
    - ``fit_oiii_broad=True`` — independent [OIII] outflow selection.
    - ``fit_hei_broad=True`` — independent He I broad selection
      (kinematics shared across HeI lines within each tier).

    The tests are independent — enable any combination.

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
        Lines to fit.
    wave_range_A : tuple, optional
        Observed wavelength range (Angstrom).  Mutually exclusive with
        *wave_windows_A*.
    wave_windows_A : list of (float, float), optional
        Fit the spectrum in multiple independent wavelength windows,
        each with its own continuum subtraction.  Useful for stacked
        spectra where the continuum shape varies across the full
        wavelength range (e.g. UV-normalised stacks).  Each tuple is
        ``(lo, hi)`` in observed-frame Angstroms.  Results from all
        windows are merged into a single :class:`FitResult`.  Mutually
        exclusive with *wave_range_A*.
    deg : int
        Continuum polynomial degree (default 2).
    n_boot : int
        Bootstrap iterations for flux uncertainties (default 1000).
    clip_sigma : float
        Continuum sigma-clipping threshold (default 2.5).
    n_jobs : int
        Parallel jobs for bootstrap (default ``-1``).
    save_path : str or Path, optional
        Path to save the result.
    fit_balmer_broad : bool
        If ``True``, run BIC selection for Balmer broad components.
        Default ``False`` (narrow-only).
    balmer_broad_lines : list of str, optional
        Balmer lines that get the broad component, chosen from ``"HALPHA"``,
        ``"HBETA"``, ``"HDELTA"``, ``"HGAMMA"``; e.g. ``["HALPHA"]`` tests a
        broad Hα alone.  ``None`` (default) uses all four.
    fit_oiii_broad : bool
        If ``True``, run independent BIC test for [OIII] outflow
        broad components.  Default ``False`` (narrow-only).
    fit_hei_broad : bool
        If ``True``, run independent BIC test for He I broad
        components (shared kinematics across HeI lines).  Default
        ``False`` (narrow-only).
    broad_selection : {"per_line", "grouped"}
        How the Balmer and He I broad tests decide.  ``"per_line"``
        (default) gives every line its own BIC test on its own window, so
        e.g. Hα can take a broad component while Hβ does not;
        ``"grouped"`` applies one BIC-selected variant to every Balmer
        (and every He I) line, the behaviour before this option.  [OIII]
        4959/5007 are always tested together.  See
        :func:`jwspecfit.fit_with_broad`.
    n_boot_bic : int
        Bootstrap iterations for BIC model selection (default 100).
        Only used when at least one broad flag is True.
    snr_threshold : float
        Minimum SNR of the strongest requested Balmer line (Hα > Hβ >
        Hγ > Hδ) to attempt Balmer broad fitting (default 5.0).
    oiii_snr_threshold : float
        Minimum [OIII] 5007/4959 SNR to attempt OIII broad fitting
        (default 5.0).
    bic_delta : float
        ΔBIC threshold for model selection (default 6.0).
    sigma_factor : float
        Multiplicative factor on the upper line-width bound.
        Use values > 1 for stacked spectra (default 1.0).
    centroid_vmax : float
        Maximum centroid offset in km/s (default 500).  Sets the
        velocity-space ceiling on how far any line's centroid can
        wander from systemic.  Increase for stacked spectra with
        larger velocity offsets between lines.
    centroid_max_sigma : float
        Resolution-aware cap on narrow-line centroids: each narrow
        line's centroid can drift at most ``centroid_max_sigma ×
        σ_inst`` from systemic, where σ_inst is the instrumental
        Gaussian σ evaluated at the line.  The effective bound is the
        tighter of this and the velocity cap.  Broad components
        (``_BROAD``/``_BROAD2``) bypass this so real outflow
        blueshifts aren't clipped.  Default 1.0.
    moving_average : bool or int
        If ``False`` (default), use polynomial continuum.  If ``True``,
        use a median filter with a default window of 75 pixels.  If an
        ``int``, use that as the median-filter window size.
    tie_uv_doublets : bool
        Tie UV doublet kinematics and fix resonance-line flux ratios.
        Recommended for stacked spectra where doublets are poorly
        resolved (default ``True``).
    fix_blended_ratios : bool
        If ``True``, a UV doublet closer than 4.71 sigma_inst (2 x FWHM)
        has its flux ratio fixed to the low-density limit.  Default
        ``False``: both amplitudes stay free whatever the resolution
        (kinematics stay tied); fix the ratio only when you judge the
        doublet unresolved.
        Narrow-only fits.
    optical_multiplets : bool or list of str
        Fit the WR-bump multiplets (N III, C III, C IV, N V, [Fe III]; O II
        on request) with one flux, one velocity and one width each.  See
        :func:`jwspecfit.fitter.fit_lines`; results in ``.multiplets``.
    niii_optical_ratio_mode : {"lte", "free"}
        N III 4634/4641 fixed at 5/9 (``"lte"``) or free in [0, 0.56]
        (``"free"``, Bowen fluorescence).
    tie_multiplet_width_to : str, float, dict or None
        Tie the multiplet (and He II) intrinsic width to a line, or fix it
        in km/s; ``None`` leaves it free.
    mask_kms, mask_kms_strong : float, optional
        Velocity half-width (km/s) of the continuum masks around ordinary
        and strong lines (``None``: 600 and 1500; 0 disables).  See
        :func:`jwspecfit.continuum.fit_continuum`.
    max_absorbed_frac, auto_widen
        Check of how much line flux the internal continuum absorbs, and
        automatic widening of the masks of the lines that fail it (with
        broad components, run on the selected model).  See
        :func:`jwspecfit.fitter.fit_lines`.

    Returns
    -------
    BroadFitResult
        When at least one broad flag is True and *wave_windows_A* is
        ``None``.  Delegates all :class:`FitResult` attributes
        (``lines``, ``params``, ``model_flux``, etc.) via properties,
        so it can be used as a drop-in replacement.
    FitResult
        When both broad flags are False, or when *wave_windows_A* is
        specified (merged result).
    """
    lines = canonical_line_names(lines)
    balmer_broad_lines = canonical_line_names(balmer_broad_lines)
    # --- Multi-window fitting ---
    if wave_windows_A is not None:
        if wave_range_A is not None:
            raise ValueError(
                "Cannot specify both wave_range_A and wave_windows_A."
            )
        if len(wave_windows_A) == 0:
            raise ValueError("wave_windows_A must contain at least one window.")

        # Print resolving power once before the window loop.
        _grating = grating or spectrum.grating
        _R = R or spectrum.R
        if _grating is None and _R is None:
            _R = R_from_pixels(spectrum.wave_um)
        _R_arr = resolve_R(spectrum.wave_um, grating=_grating, R=_R)
        _R_med = float(np.median(_R_arr))
        _R_lo = float(np.min(_R_arr))
        _R_hi = float(np.max(_R_arr))
        if abs(_R_hi - _R_lo) < 10:
            print(f"Resolving power: R = {_R_med:.0f}")
        else:
            print(
                f"Resolving power: R \u2248 {_R_med:.0f} "
                f"(range {_R_lo:.0f}\u2013{_R_hi:.0f})"
            )

        window_results: list[FitResult | BroadFitResult] = []
        for i, (lo, hi) in enumerate(wave_windows_A):
            mask_win = (spectrum.wave_A >= lo) & (spectrum.wave_A <= hi)
            if np.sum(mask_win) < 10:
                raise ValueError(
                    f"Window [{lo:.0f}, {hi:.0f}] \u00c5 contains only "
                    f"{np.sum(mask_win)} pixels."
                )
            cropped = Spectrum(
                wave_um=spectrum.wave_um[mask_win],
                flux_ujy=spectrum.flux_ujy[mask_win],
                err_ujy=spectrum.err_ujy[mask_win],
                grating=spectrum.grating,
                z=spectrum.z,
                R=spectrum.R,
                meta=spectrum.meta,
            )
            win_label = f"Window {i + 1}/{len(wave_windows_A)}"
            print(f"--- {win_label}: {lo:.0f}\u2013{hi:.0f} \u00c5 ---")

            if not fit_balmer_broad and not fit_oiii_broad and not fit_hei_broad:
                res = _fit_lines_narrow(
                    cropped, z,
                    grating=grating, R=R, lines=lines, deg=deg,
                    n_boot=n_boot, clip_sigma=clip_sigma,
                    n_jobs=n_jobs, sigma_factor=sigma_factor,
                    centroid_vmax=centroid_vmax,
                    centroid_max_sigma=centroid_max_sigma,
                    moving_average=moving_average,
                    tie_uv_doublets=tie_uv_doublets,
                    tie_uv_centroids=tie_uv_centroids,
                    tie_uv_widths=tie_uv_widths,
                    sigma_overrides=sigma_overrides,
                    centroid_overrides=centroid_overrides,
                    lya_break=lya_break,
                    niv_doublet_ratio=niv_doublet_ratio,
                    ciii_doublet_ratio=ciii_doublet_ratio,
                    optical_multiplets=optical_multiplets,
                    niii_optical_ratio_mode=niii_optical_ratio_mode,
                    tie_multiplet_width_to=tie_multiplet_width_to,
                    mask_kms=mask_kms, mask_kms_strong=mask_kms_strong,
                    fix_blended_ratios=fix_blended_ratios,
                    max_absorbed_frac=max_absorbed_frac, auto_widen=auto_widen,
                    _label=win_label,
                )
            else:
                res = fit_with_broad(
                    cropped, z,
                    grating=grating, R=R, lines=lines,
                    deg=deg,
                    fit_balmer_broad=fit_balmer_broad,
                    balmer_broad_lines=balmer_broad_lines,
                    fit_oiii_broad=fit_oiii_broad,
                    fit_hei_broad=fit_hei_broad,
                    broad_selection=broad_selection,
                    n_boot=n_boot, n_boot_bic=n_boot_bic,
                    n_jobs=n_jobs, snr_threshold=snr_threshold,
                    oiii_snr_threshold=oiii_snr_threshold,
                    hei_snr_threshold=hei_snr_threshold,
                    bic_delta=bic_delta, sigma_factor=sigma_factor,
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
                    optical_multiplets=optical_multiplets,
                    niii_optical_ratio_mode=niii_optical_ratio_mode,
                    tie_multiplet_width_to=tie_multiplet_width_to,
                    mask_kms=mask_kms, mask_kms_strong=mask_kms_strong,
                    max_absorbed_frac=max_absorbed_frac, auto_widen=auto_widen,
                    _print_R=False,
                )
            window_results.append(res)

        merged = _merge_window_results(spectrum, window_results, wave_windows_A)

        if save_path is not None:
            export_lines_txt(merged, save_path, z=z)

        return merged

    # --- Single-window fitting (default) ---
    if not fit_balmer_broad and not fit_oiii_broad and not fit_hei_broad:
        return _fit_lines_narrow(
            spectrum, z,
            grating=grating, R=R, lines=lines,
            wave_range_A=wave_range_A, deg=deg,
            n_boot=n_boot, clip_sigma=clip_sigma,
            n_jobs=n_jobs, save_path=save_path,
            sigma_factor=sigma_factor,
            centroid_vmax=centroid_vmax,
            centroid_max_sigma=centroid_max_sigma,
            moving_average=moving_average,
            tie_uv_doublets=tie_uv_doublets,
            tie_uv_centroids=tie_uv_centroids,
            tie_uv_widths=tie_uv_widths,
            sigma_overrides=sigma_overrides,
            centroid_overrides=centroid_overrides,
            lya_break=lya_break,
            niv_doublet_ratio=niv_doublet_ratio,
            ciii_doublet_ratio=ciii_doublet_ratio,
            optical_multiplets=optical_multiplets,
            niii_optical_ratio_mode=niii_optical_ratio_mode,
            tie_multiplet_width_to=tie_multiplet_width_to,
            mask_kms=mask_kms, mask_kms_strong=mask_kms_strong,
            fix_blended_ratios=fix_blended_ratios,
            max_absorbed_frac=max_absorbed_frac, auto_widen=auto_widen,
        )

    result = fit_with_broad(
        spectrum, z,
        grating=grating, R=R, lines=lines,
        wave_range_A=wave_range_A, deg=deg, clip_sigma=clip_sigma,
        lya_break=lya_break, fix_blended_ratios=fix_blended_ratios,
        fit_balmer_broad=fit_balmer_broad,
        balmer_broad_lines=balmer_broad_lines,
        fit_oiii_broad=fit_oiii_broad,
        fit_hei_broad=fit_hei_broad,
        broad_selection=broad_selection,
        n_boot=n_boot,
        n_boot_bic=n_boot_bic,
        n_jobs=n_jobs,
        snr_threshold=snr_threshold,
        oiii_snr_threshold=oiii_snr_threshold,
        hei_snr_threshold=hei_snr_threshold,
        bic_delta=bic_delta,
        sigma_factor=sigma_factor,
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
        optical_multiplets=optical_multiplets,
        niii_optical_ratio_mode=niii_optical_ratio_mode,
        tie_multiplet_width_to=tie_multiplet_width_to,
        mask_kms=mask_kms, mask_kms_strong=mask_kms_strong,
        max_absorbed_frac=max_absorbed_frac, auto_widen=auto_widen,
    )
    if save_path is not None:
        export_lines_txt(result.best_fit, save_path, z=z)
    return result
