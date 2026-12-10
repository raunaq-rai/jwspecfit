"""Main orchestrator for abundance calculations.

:func:`compute_abundances` accepts a fit result from ``jwspecfit``
or ``jwspecmcmc`` and returns an :class:`AbundanceResult` with
chemical abundances derived via the direct T_e method or strong-line
calibrations.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from tqdm import tqdm

from jwspecfit.fitter import FitResult
from jwspecfit.lines import REST_LINES_A, LineDict, canonical_line_name

from .dust import (
    compute_Av_balmer_pair,
    compute_Av_from_balmer,
    compute_Av_joint_balmer,
    compute_Av_multi_balmer,
    compute_lya_escape_fraction,
    compute_lya_escape_fraction_mc,
    dust_correct_fluxes,
)
from .result import AbundanceResult

logger = logging.getLogger(__name__)

# Rejection resampling: when an MC/posterior draw falls outside the
# Martinez+2025 calibration bounds it is rejected and re-drawn so that the
# number of *valid* draws still reaches n_mc / n_posterior.  This caps the
# total attempts at FACTOR x target to guarantee termination when an object
# is centred outside the bounds (acceptance ~0); the shortfall is then
# filled with NaN and a warning is emitted.
_RESAMPLE_MAX_ATTEMPT_FACTOR = 20


def _log10_or_nan(v: float | None) -> float:
    """Return log10(*v*) for a positive finite *v*, else NaN."""
    return float(np.log10(v)) if (v is not None and np.isfinite(v) and v > 0) else np.nan


# Line name to rest wavelength mapping for dust correction.
_LINE_WAVES: dict[str, float] = {
    name: wave for name, wave in REST_LINES_A.items()
}


# Lines that must never be SNR-filtered (required for Te computation
# and flux normalisation).
# UV doublet members are also protected: their individual SNR may be low,
# but the summed doublet flux is still useful for ionic abundances.
# Ratio diagnostics (logU, density) have their own completeness/SNR
# guards and do not rely on the per-line SNR filter.
_SNR_PROTECTED = {
    "OIII_4363", "OIII_5007", "OIII_4959", "HBETA",
    # Nitrogen lines used for ionic abundances — gated separately
    # by _gate_nitrogen_ions() (applied for every icf_method).
    "NII_6585",
    "NIII_1747", "NIII_1749", "NIII_1750", "NIII_1752", "NIII_1754",
    "NIV_1483", "NIV_1486",
    "NV_1", "NV_2",
    "CIV_1", "CIV_2",
    "CIII]_1907", "CIII]_1909",
    "CII]_2324", "CII]_2326",
}


def _summed_flux_err(
    names: list[str] | tuple[str, ...],
    fluxes: dict[str, float],
    errors: dict[str, float] | None,
) -> tuple[float, float]:
    """Total flux and error of lines summed into one ionic abundance.

    Members of the N III] 1750 quintuplet are fitted with one free flux,
    so their errors are fully correlated and add linearly; the members of
    every other doublet add in quadrature.
    """
    from .direct import NIII_MULTIPLET

    errs = [(errors or {}).get(n, 0.0) for n in names]
    flux = float(sum(fluxes.get(n, 0.0) for n in names))
    if all(n in NIII_MULTIPLET for n in names):
        return flux, float(sum(errs))
    return flux, float(np.sqrt(sum(e**2 for e in errs)))


def _extract_fluxes(result: Any) -> tuple[dict[str, float], dict[str, float], bool]:
    """Extract line fluxes and errors from any result type.

    Only narrow components are used.  Broad Balmer components
    (``*_BROAD``, ``*_BROAD2``) are skipped: a broad-line-region or
    outflow component does not come from the gas whose metal lines are
    measured, so adding it to H-beta would bias every X/H low and mix
    non-nebular emission into the Balmer decrement.

    Parameters
    ----------
    result : FitResult | BroadFitResult | MCMCResult | MCMCBroadFitResult
        A fitting result object.

    Returns
    -------
    tuple
        ``(fluxes, errors, is_mcmc)`` where fluxes and errors are
        dicts keyed by line name.
    """
    fluxes = {}
    errors = {}
    is_mcmc = False
    lines = LineDict(result.lines)  # results pickled before a key was renamed

    # First pass: extract narrow components.
    for name, lr in lines.items():
        if "_BROAD" in name:
            continue
        fluxes[name] = lr.flux
        if isinstance(lr.flux_err, tuple):
            errors[name] = 0.5 * (lr.flux_err[0] + lr.flux_err[1])
            is_mcmc = True
        else:
            errors[name] = lr.flux_err

    return fluxes, errors, is_mcmc


def _extract_posteriors(result: Any) -> dict[str, np.ndarray]:
    """Extract flux posteriors from an MCMC result.

    Only narrow components are used; broad components are skipped (see
    :func:`_extract_fluxes`).

    Parameters
    ----------
    result : MCMCResult | MCMCBroadFitResult
        An MCMC fitting result.

    Returns
    -------
    dict
        ``{line_name: flux_posterior_array}``.
    """
    posteriors = {}
    lines = LineDict(result.lines)  # results pickled before a key was renamed
    for name, lr in lines.items():
        if "_BROAD" in name:
            continue
        if hasattr(lr, "flux_posterior") and lr.flux_posterior is not None:
            posteriors[name] = lr.flux_posterior

    return posteriors


def _filter_low_snr(
    fluxes: dict[str, float],
    errors: dict[str, float],
    snr_thresh: float,
) -> tuple[dict[str, float], dict[str, float], list[str]]:
    """Remove emission lines below an SNR threshold.

    Lines in ``_SNR_PROTECTED`` are never removed (they are gated
    elsewhere by ``snr_auroral`` or are required for normalisation).

    Parameters
    ----------
    fluxes : dict
        ``{line_name: flux}`` (dust-corrected).
    errors : dict
        ``{line_name: flux_err}`` (dust-corrected).
    snr_thresh : float
        Minimum signal-to-noise ratio.  Lines with
        ``flux / error < snr_thresh`` are removed.

    Returns
    -------
    tuple
        ``(filtered_fluxes, filtered_errors, excluded_lines)`` where
        *excluded_lines* lists the names of removed lines.
    """
    filtered_fluxes: dict[str, float] = {}
    filtered_errors: dict[str, float] = {}
    excluded: list[str] = []

    for name in fluxes:
        if name in _SNR_PROTECTED:
            filtered_fluxes[name] = fluxes[name]
            filtered_errors[name] = errors.get(name, 0.0)
            continue

        err = errors.get(name, 0.0)
        snr = fluxes[name] / err if err > 0 else np.inf
        if snr >= snr_thresh:
            filtered_fluxes[name] = fluxes[name]
            filtered_errors[name] = err
        else:
            excluded.append(name)
            logger.info(
                "Excluding %s: SNR=%.1f < %.1f.",
                name, snr, snr_thresh,
            )

    return filtered_fluxes, filtered_errors, excluded


def _compute_continuum_rms_limits(
    result: Any,
    z: float,
    Av: float | None,
    dust_law: str,
    n_sigma: float = 3.0,
    **dust_kwargs,
) -> dict[str, float]:
    """Compute flux upper limits from the local continuum noise.

    Each line is assumed to have the instrumental width at its expected
    position broadened by the galaxy's intrinsic velocity width; that
    profile is slid across the line-free residuals either side of the
    line and the scatter of the fluxes it recovers is the 1σ flux
    uncertainty.  Neither the fitted flux nor the fitted width of an
    undetected line enters, both being unconstrained.

    Limits cached on the fit result by :func:`jwspecfit.fit_lines` or
    :func:`jwspecmcmc.fit_lines` are reused; anything missing is
    measured here.  The limits are returned in dust-corrected units if
    ``Av`` is given, matching the dust-corrected fluxes used downstream.

    Parameters
    ----------
    result : FitResult or MCMCResult
        Fitting result with ``spectrum`` and ``lines``; ``residuals`` (or
        ``to_fit_result()`` for MCMC results) are used only for lines whose
        noise was not cached at fit time.
    z : float
        Source redshift.
    Av : float or None
        V-band attenuation for dust correction.
    dust_law : str
        Dust law name (``"salim"`` or ``"cardelli"``).
    n_sigma : float
        Number of sigma for the upper limit (default 3).

    Returns
    -------
    dict[str, float]
        ``{line_name: flux_upper_limit}`` in dust-corrected f_lam units.

    See Also
    --------
    jwspecfit.limits : How the assumed width and the noise are set.
    """
    from jwspecfit.io import _ujy_to_flam
    from jwspecfit.limits import (
        SIGMA_V_FALLBACK_KMS,
        flux_noise_for_lines,
        intrinsic_sigma_kms,
        resolution_of,
    )
    from jwspecfit.lines import REST_LINES_A

    if not hasattr(result, "spectrum") or result.spectrum is None:
        return {}
    spec = result.spectrum

    lines = getattr(result, "lines", None) or {}

    # Reuse whatever the fit already measured; fill the gaps in one pass.
    sigma_flux: dict[str, float] = {
        name: lr.flux_err_cont
        for name, lr in lines.items()
        if getattr(lr, "flux_err_cont", None)
    }
    missing = [
        n for n in result.line_names
        if n not in sigma_flux and "_BROAD" not in n and n in REST_LINES_A
    ]
    # Only the gaps need residuals.  MCMC results carry none of their own
    # (every line is cached at fit time, so this is rare); take them from
    # the median model rather than giving up, which used to drop an MCMC
    # result onto 3x the posterior error instead of the continuum noise.
    residuals = getattr(result, "residuals", None)
    if missing and residuals is None and hasattr(result, "to_fit_result"):
        residuals = result.to_fit_result().residuals
    if missing and residuals is not None:
        resid_flam = _ujy_to_flam(residuals, spec.wave_um)
        grating, R = resolution_of(spec)
        # Measure the velocity width from *every* line, not just the ones
        # being filled in: those are the undetected ones by construction,
        # and they carry no width information at all.
        sigma_v = intrinsic_sigma_kms(lines, grating=grating, R=R)
        noises, _ = flux_noise_for_lines(
            {n: lines[n] for n in missing if n in lines},
            spec.wave_A, resid_flam, np.isfinite(resid_flam), z,
            grating=grating, R=R,
            sigma_v_kms=SIGMA_V_FALLBACK_KMS if sigma_v is None else sigma_v,
            err=spec.err_flam,
        )
        sigma_flux.update({n: fn.sigma_flux for n, fn in noises.items()})

    limits: dict[str, float] = {}
    for name in result.line_names:
        if "_BROAD" in name:
            continue
        lam_rest = REST_LINES_A.get(name)
        if lam_rest is None or name not in sigma_flux:
            continue

        flux_ul = n_sigma * sigma_flux[name]
        if flux_ul <= 0:
            continue

        # Apply dust correction to match the corrected flux scale.
        if Av is not None and Av > 0:
            from .dust import cardelli_extinction, salim_attenuation

            wave_arr = np.array([lam_rest])
            if dust_law == "salim":
                A_lam = salim_attenuation(wave_arr, Av, **dust_kwargs)[0]
            else:
                A_lam = cardelli_extinction(wave_arr, Av)[0]
            flux_ul *= 10.0 ** (0.4 * A_lam)

        limits[name] = flux_ul

    return limits

def _apply_dust_correction(
    fluxes: dict[str, float],
    errors: dict[str, float],
    Av: float,
    law: str,
    **dust_kwargs,
) -> tuple[dict[str, float], dict[str, float]]:
    """Apply dust correction to fluxes and errors.

    Parameters
    ----------
    fluxes : dict
        ``{line_name: flux}``.
    errors : dict
        ``{line_name: flux_err}``.
    Av : float
        V-band attenuation.
    law : str
        Dust law name.
    **dust_kwargs
        Extra keyword arguments for the dust law.

    Returns
    -------
    tuple
        ``(corrected_fluxes, corrected_errors)``.
    """
    # Build input dict for dust_correct_fluxes: {name: (flux, err, wave)}
    line_data = {}
    for name in fluxes:
        wave = _LINE_WAVES.get(name)
        if wave is None:
            logger.warning("No rest wavelength for %s; skipping dust correction.", name)
            continue
        line_data[name] = (fluxes[name], errors[name], wave)

    corrected = dust_correct_fluxes(line_data, Av, law=law, **dust_kwargs)

    corr_fluxes = {}
    corr_errors = {}
    for name in fluxes:
        if name in corrected:
            corr_fluxes[name] = corrected[name][0]
            corr_errors[name] = corrected[name][1]
        else:
            corr_fluxes[name] = fluxes[name]
            corr_errors[name] = errors[name]

    return corr_fluxes, corr_errors


def _doublet_snr_ok(
    line1: str,
    line2: str,
    fluxes: dict[str, float],
    errors: dict[str, float],
    snr_ne: float,
    *,
    combined: bool = False,
) -> bool:
    """Return True if a doublet passes the SNR gate.

    Parameters
    ----------
    combined : bool
        If ``True``, use the summed doublet flux and quadrature-
        propagated error.  This correctly handles blended doublets
        where individual member SNRs are low due to MCMC amplitude
        degeneracy (e.g. CIII] 1907/1909).  If ``False`` (default),
        require both members individually above *snr_ne*.
    """
    for name in (line1, line2):
        if name not in fluxes or name not in errors:
            return False

    if combined:
        f1, f2 = fluxes[line1], fluxes[line2]
        e1, e2 = errors.get(line1, 0.0), errors.get(line2, 0.0)
        flux_tot = f1 + f2
        err_tot = np.sqrt(e1**2 + e2**2) if (e1 > 0 and e2 > 0) else 0.0
        snr = flux_tot / err_tot if err_tot > 0 else np.inf
        return snr >= snr_ne

    for name in (line1, line2):
        err = errors.get(name, 0.0)
        snr = fluxes[name] / err if err > 0 else np.inf
        if snr < snr_ne:
            return False
    return True


def _compute_ne_arIV(
    fluxes: dict[str, float],
    errors: dict[str, float],
    snr_ne: float,
    te_high: float,
    ne_failures: dict[str, str],
) -> float | None:
    """Solve the high-ionisation density from [Ar IV] 4711/4740.

    Deblends the He I 4714 line out of the fitted ``ArIV_4713`` feature
    using the He I λ4472 anchor and a PyNEB He I emissivity ratio
    (Berg's method).  Requires the He I anchor to be present so the
    contamination can be quantified; otherwise the [Ar IV] density is
    skipped (``None``) and the caller falls back to CIII].

    Returns the [Ar IV] density in cm^-3, or ``None`` if unavailable.
    """
    from .direct import compute_ne_ArIV, heI_4714_over_4472

    if "ArIV_4713" not in fluxes or "ArIV_4741" not in fluxes:
        return None
    if not _doublet_snr_ok("ArIV_4713", "ArIV_4741", fluxes, errors, snr_ne, combined=True):
        logger.warning(
            "n_e(Ar IV) doublet below SNR threshold (%.1f); skipping.", snr_ne,
        )
        return None

    f_hei = fluxes.get("HEI_4472", 0.0)
    if f_hei <= 0:
        # Cannot quantify the He I 4714 contamination without the anchor.
        ne_failures["n_e(Ar IV)"] = (
            "He I 4472 anchor absent; cannot deblend [Ar IV] 4711 — using CIII]"
        )
        return None

    try:
        # He I 4714/4472 ratio is a recombination ratio, only weakly
        # density-dependent; evaluate at a fiducial n_e = 1e4 cm^-3.
        ratio = heI_4714_over_4472(te_high, 1e4)
        f4711 = fluxes["ArIV_4713"] - ratio * f_hei
        if f4711 <= 0:
            ne_failures["n_e(Ar IV)"] = (
                "deblended [Ar IV] 4711 <= 0 (He I-dominated); using CIII]"
            )
            return None
        ne_arIV = compute_ne_ArIV(f4711, fluxes["ArIV_4741"], Te_guess=te_high)
        logger.info(
            "n_e(O++ zone) from [Ar IV] = %.0f cm^-3 "
            "(He I 4714/4472 deblend ratio = %.3f).", ne_arIV, ratio,
        )
        return ne_arIV
    except Exception as exc:
        logger.warning("n_e(Ar IV) failed; using CIII] fallback.")
        ne_failures["n_e(Ar IV)"] = f"PyNEB solve failed: {exc}"
        return None


def _compute_multi_ne(
    fluxes: dict[str, float],
    errors: dict[str, float] | None = None,
    snr_ne: float = 3.0,
    ne_high_max: float = 5e5,
    niv_density_invalid: bool = False,
    z: float = 0.0,
    te_low: float = 1.5e4,
    te_int: float = 1.5e4,
    te_high: float = 1.5e4,
) -> tuple[float, float | None, float, float, dict[str, str]]:
    """Compute multi-zone electron densities (Martinez+2025 / Berg+2025).

    Parameters
    ----------
    fluxes : dict
        Dust-corrected emission-line fluxes.
    errors : dict, optional
        Dust-corrected flux errors.  Required for SNR gating.
    snr_ne : float
        Minimum SNR for both members of a density-sensitive doublet
        (default 3.0).  If either member falls below this, the doublet is
        skipped and the code falls back to the z-dependent default.
    ne_high_max : float
        Maximum allowed high-ionisation electron density in cm^-3.
    niv_density_invalid : bool
        If ``True``, skip the NIV] density solve (ratio out of range).
    z : float
        Source redshift, for the z-dependent density fallbacks
        (:func:`jwspecabund.direct.ne_zone_fallback`).
    te_low, te_int, te_high : float
        Per-zone electron temperatures (K) at which to solve each zone's
        density.  Defaults to the Martinez+2025 fiducial 1.5e4 K; callers
        pass the refined zone temperatures on the second pass.

    Returns
    -------
    tuple
        ``(ne_low, ne_mid, ne_high, ne_Opp, ne_failures)`` in cm^-3.

        - ``ne_low``: from [Si III] 1883/1892, then [SII] 6718/6732, then
          [OII] 3726/3729 (``_NE_LOW_DOUBLETS``); z-fallback ``54*(1+z)^1.2``.  Used for O⁺, N⁺, S⁺, C⁺.
        - ``ne_mid``: from CIII] 1907/1909 (~24 eV); ``None`` if
          unavailable.  Used for C²⁺, N²⁺, S²⁺, Ar²⁺.
        - ``ne_high``: from NIV] 1483/1486 (~47 eV), then [Ar IV];
          z-fallback ``5400*(1+z)^1.62``.  Used for N³⁺, N⁴⁺, C³⁺.
        - ``ne_Opp``: O²⁺/Ne²⁺-zone density — [Ar IV] 4711/4740
          (preferred, He I-deblended) → CIII] → z-fallback
          ``1100*(1+z)^1.93``.
        - ``ne_failures``: dict of density-solve failure reasons.
    """
    from .direct import (
        compute_ne,
        compute_ne_CIII,
        compute_ne_NIV,
        compute_ne_SiIII,
        ne_zone_fallback,
    )

    if errors is None:
        errors = {}

    ne_failures: dict[str, str] = {}

    # Low-ionisation zone, in priority order (_NE_LOW_DOUBLETS): [Si III],
    # then [S II], then [O II].  A doublet that is present but below the
    # SNR gate, or whose solve fails, falls through to the next one; the
    # reason is recorded in ne_failures under its key.
    ne_low = ne_zone_fallback("low", z)
    _fb_low = ne_low
    for key, l1, l2, combined, _ in _NE_LOW_DOUBLETS:
        if l1 not in fluxes or l2 not in fluxes:
            continue
        if not _doublet_snr_ok(l1, l2, fluxes, errors, snr_ne, combined=combined):
            logger.warning(
                "%s doublet below SNR threshold (%.1f); trying the next "
                "low-ionisation doublet.", key, snr_ne,
            )
            ne_failures[key] = f"doublet below SNR threshold ({snr_ne:.1f})"
            continue
        try:
            if l1 == "SiIII_1":
                ne_low = compute_ne_SiIII(fluxes[l1], fluxes[l2], Te_guess=te_low)
            else:
                ne_low = compute_ne(
                    fluxes[l1], fluxes[l2],
                    doublet="SII" if l1 == "SII_6718" else "OII", Te_guess=te_low,
                )
        except Exception as exc:
            logger.warning("%s failed; trying the next low-ionisation doublet.", key)
            ne_failures[key] = f"PyNEB solve failed: {exc}"
            continue
        logger.info("n_e(low) from %s = %.0f cm^-3.", key, ne_low)
        break

    # Mid-ionisation zone: CIII] 1907/1909 (~24 eV).
    ne_mid = None
    if "CIII]_1907" in fluxes and "CIII]_1909" in fluxes:
        if _doublet_snr_ok("CIII]_1907", "CIII]_1909", fluxes, errors, snr_ne, combined=True):
            try:
                ne_mid = compute_ne_CIII(
                    fluxes["CIII]_1907"], fluxes["CIII]_1909"], Te_guess=te_int,
                )
                logger.info("n_e(mid) from CIII] = %.0f cm^-3.", ne_mid)
            except Exception as exc:
                logger.warning("n_e(CIII]) failed.")
                ne_failures["n_e(CIII])"] = f"PyNEB solve failed: {exc}"
        else:
            logger.warning(
                "n_e(CIII]) doublet below SNR threshold (%.1f); skipping.",
                snr_ne,
            )

    # High-ionisation density from [Ar IV] (preferred for the O²⁺ zone).
    ne_arIV = _compute_ne_arIV(fluxes, errors, snr_ne, te_high, ne_failures)

    # High-ionisation zone: NIV] 1483/1486 (~47 eV).
    ne_high_raw = None
    if niv_density_invalid:
        # The NIV] doublet ratio is outside the physical range, so it cannot
        # yield a density — but its summed flux is retained upstream for the
        # N³⁺/H⁺ abundance.  Skip the density solve and fall back.
        ne_failures["n_e(NIV])"] = (
            "NIV] ratio outside physical range; density from fallback zone"
        )
    elif "NIV_1483" in fluxes and "NIV_1486" in fluxes:
        if _doublet_snr_ok("NIV_1483", "NIV_1486", fluxes, errors, snr_ne, combined=True):
            try:
                ne_high_raw = compute_ne_NIV(
                    fluxes["NIV_1483"], fluxes["NIV_1486"], Te_guess=te_high,
                )
                logger.info("n_e(high) from NIV] = %.0f cm^-3.", ne_high_raw)
            except Exception as exc:
                logger.warning("n_e(NIV]) failed.")
                ne_failures["n_e(NIV])"] = f"PyNEB solve failed: {exc}"
        else:
            logger.warning(
                "n_e(NIV]) doublet below SNR threshold (%.1f); skipping.",
                snr_ne,
            )

    # High-zone density: NIV] -> [Ar IV] -> z-fallback("high").
    if ne_high_raw is not None:
        ne_high = ne_high_raw
    elif ne_arIV is not None:
        ne_high = ne_arIV
    else:
        ne_high = ne_zone_fallback("high", z)

    # Clamp ne_high if it exceeds the maximum (noisy doublet ratio).
    if ne_high > ne_high_max:
        _clamp = ne_mid if ne_mid is not None else ne_low
        logger.warning(
            "n_e(high) = %.0f cm^-3 exceeds ne_high_max=%.0f; "
            "falling back to %.0f cm^-3.", ne_high, ne_high_max, _clamp,
        )
        ne_high = _clamp

    # O²⁺/Ne²⁺-zone density: [Ar IV] (preferred) -> CIII] -> z-fallback("mid").
    if ne_arIV is not None:
        ne_Opp = ne_arIV
    elif ne_mid is not None:
        ne_Opp = ne_mid
    else:
        ne_Opp = ne_zone_fallback("mid", z)

    return ne_low, ne_mid, ne_high, ne_Opp, ne_failures


#: O III lines the self-consistent T_e-n_e solve needs, all above
#: *snr_auroral*.  lambda4959 is not required: when it is missing it is
#: inferred from lambda5007 through the fixed branching ratio (see
#: :func:`~jwspecabund.direct.oiii_nebular_flux`), never taken as zero.
_SELF_CONSISTENT_LINES = ("OIII_1666", "OIII_4363", "OIII_5007")


def _self_consistent_oiii_ok(
    fluxes: dict[str, float],
    errors: dict[str, float],
    snr_auroral: float,
) -> bool:
    """Whether both auroral O III lines and lambda5007 are solidly detected.

    The joint solve needs O III] 1666, [OIII] 4363 and [OIII] 5007
    simultaneously; a marginal detection of any one of them makes the curve
    intersection meaningless, so all three are held to *snr_auroral*.
    """
    for name in _SELF_CONSISTENT_LINES:
        flux = fluxes.get(name, 0.0)
        if flux <= 0:
            return False
        err = errors.get(name)
        if err is not None and err > 0 and flux / err < snr_auroral:
            return False
    return True


def _solve_Te_high(
    fluxes: dict[str, float],
    ne: float,
    *,
    self_consistent: bool = False,
    errors: dict[str, float] | None = None,
    snr_auroral: float = 3.0,
    oiii_coll_file: str | None = None,
    adopt_ne_limit: bool = True,
    te_ne_point: str = "intersection",
) -> tuple[float | None, str | None, Any]:
    """Solve T_e(O++), jointly with n_e when the UV auroral line allows it.

    With *self_consistent* set and O III] 1666, [OIII] 4363 and [OIII] 5007
    all detected above *snr_auroral*, T_e and n_e are solved together in the
    O²⁺ zone following Hsiao+2026 (see
    :func:`~jwspecabund.direct.compute_Te_ne_OIII`) — the only route that is
    valid once n_e approaches the [OIII] 5007 critical density.  Otherwise,
    or when that solve leaves n_e as an upper limit, T_e falls back to the
    single-ratio diagnostic evaluated at the supplied *ne*.  With
    *adopt_ne_limit* set (the default) the joint solution is adopted in
    that case too, as Hsiao et al. (2026) and Arellano-Cordova et al.
    (2026) do, and *sc* still records the limit.

    Returns ``(Te_high, diagnostic, sc)`` where *diagnostic* is
    ``"self_consistent"``, ``"4363"`` or ``"1666"``, and *sc* is the
    :class:`~jwspecabund.direct.SelfConsistentOIII` solution (kept for
    reporting even when it is not adopted) or ``None``.  Returns
    ``(None, None, sc)`` when no auroral line is present.  Propagates
    ``ValueError`` from PyNEB if a present single-ratio line pair cannot be
    solved.
    """
    from .direct import (
        OIII_1666_COLL_FILE,
        _complete_oiii_doublet,
        compute_Te_ne_OIII,
        compute_Te_OIII,
        compute_Te_OIII_1666,
    )

    errors = errors or {}
    f4363 = fluxes.get("OIII_4363", 0.0)
    f5007 = fluxes.get("OIII_5007", 0.0)
    f4959 = fluxes.get("OIII_4959", 0.0)
    f1666 = fluxes.get("OIII_1666", 0.0)

    sc = None
    if self_consistent and _self_consistent_oiii_ok(fluxes, errors, snr_auroral):
        try:
            sc = compute_Te_ne_OIII(
                f1666, f4363, f5007, f4959,
                err_1666=errors.get("OIII_1666"),
                err_4363=errors.get("OIII_4363"),
                err_5007=errors.get("OIII_5007"),
                err_4959=errors.get("OIII_4959"),
                coll_file=oiii_coll_file or OIII_1666_COLL_FILE,
                point=te_ne_point,
            )
        except (ValueError, RuntimeError) as exc:
            logger.warning(
                "Self-consistent [OIII] T_e-n_e solve failed (%s); "
                "falling back to the single-ratio diagnostic.", exc,
            )

    if sc is not None and (adopt_ne_limit or not sc.ne_is_upper_limit):
        return sc.Te, "self_consistent", sc

    # Try each single-ratio diagnostic in turn.  An auroral line whose ratio
    # PyNEB cannot invert -- a noisy or over-fit lambda4363 can land above
    # the physical maximum -- must not abort the whole calculation when the
    # other diagnostic is available and fine.
    f5007, f4959 = _complete_oiii_doublet(f5007, f4959)
    for key, solver, args in (
        ("4363", compute_Te_OIII, (f4363, f5007, f4959)),
        ("1666", compute_Te_OIII_1666, (f1666, f5007, f4959)),
    ):
        if args[0] <= 0 or f5007 <= 0:
            continue
        try:
            return solver(*args, ne), key, sc
        except (ValueError, RuntimeError) as exc:
            logger.warning(
                "T_e from lambda%s could not be solved (%s); trying the next "
                "diagnostic.", key, exc,
            )
    return None, None, sc


def _draw_Te_ne_OIII(
    diagnostic: str | None,
    sample: dict[str, float],
    ne_Opp: float,
    *,
    oiii_coll_file: str | None = None,
) -> tuple[float, float]:
    """T_e(O++) and the O²⁺-zone density for a single posterior draw.

    Mirrors the point-estimate diagnostic chosen by :func:`_solve_Te_high`
    so the posterior is never a silent mixture of methods.  Under
    ``"self_consistent"`` the density is re-solved per draw alongside the
    temperature — that is where the density uncertainty enters O++/H+,
    which matters because the lambda5007 emissivity is what the density is
    correcting.

    Returns
    -------
    tuple of float
        ``(T_e(O++), n_e(O++))`` for this draw.

    Raises
    ------
    ValueError
        If the draw cannot be solved (handled by the callers, which skip it).
    """
    from .direct import (
        OIII_1666_COLL_FILE,
        _complete_oiii_doublet,
        _oiii_te_ne_grid,
        _solve_oiii_once,
        compute_Te_OIII,
        compute_Te_OIII_1666,
    )

    # Every diagnostic divides by the doublet sum; a lambda4959 that was never
    # measured is the branching-ratio share of this draw's lambda5007, not 0.
    f5007, f4959 = _complete_oiii_doublet(
        sample.get("OIII_5007", 0.0), sample.get("OIII_4959", 0.0),
    )

    if diagnostic == "self_consistent":
        grid = _oiii_te_ne_grid(oiii_coll_file or OIII_1666_COLL_FILE)
        hit = _solve_oiii_once(
            grid,
            sample.get("OIII_1666", 0.0),
            sample.get("OIII_4363", 0.0),
            f5007 + f4959,
        )
        if hit is None:
            raise ValueError(
                "self-consistent [OIII] T_e-n_e solve found no solution "
                "for this draw"
            )
        return 10.0 ** hit[0], 10.0 ** hit[1]

    if diagnostic == "1666":
        Te = compute_Te_OIII_1666(
            sample.get("OIII_1666", 0.0), f5007, f4959, ne_Opp,
        )
    else:
        Te = compute_Te_OIII(
            sample.get("OIII_4363", 0.0), f5007, f4959, ne_Opp,
        )
    return Te, ne_Opp


#: Deviation (sigma) beyond which the O III] 1661/1666 doublet is flagged
#: as inconsistent with its fixed branching ratio.
_OIII_UV_DOUBLET_NSIGMA: float = 3.0


def _oiii_uv_doublet_check(
    fluxes: dict[str, float], errors: dict[str, float],
) -> dict[str, Any] | None:
    """Check the O III] UV doublet and warn if it fails its own physics.

    O III] 1661 and 1666 decay from the same upper level, so their ratio is
    a fixed branching ratio -- no free parameters, no T_e or n_e
    dependence.  A departure therefore indicts the *measurement*, and
    everything downstream that leans on lambda1666 (the joint T_e-n_e solve
    and the UV C/O) inherits the problem.  Returns ``None`` when the
    doublet is not measurable.
    """
    from .direct import check_oiii_uv_doublet

    f1661 = fluxes.get("OIII_1661", 0.0)
    f1666 = fluxes.get("OIII_1666", 0.0)
    if f1661 <= 0 or f1666 <= 0:
        return None

    chk = check_oiii_uv_doublet(
        f1661, f1666, errors.get("OIII_1661"), errors.get("OIII_1666"),
        n_sigma=_OIII_UV_DOUBLET_NSIGMA,
    )
    if chk["ok"] is False:
        logger.warning(
            "%s. This ratio is fixed atomic physics, so the discrepancy is in "
            "the line measurement -- treat any lambda1666-based quantity "
            "(the self-consistent T_e-n_e solve, the UV C/O) with caution.",
            chk["message"],
        )
    return chk


def _compute_CO_uv(
    fluxes: dict[str, float],
    Te: float,
    ne: float,
    icf: float | None,
    Te_C: float | None = None,
    ne_C: float | None = None,
) -> tuple[float, str] | None:
    """log(C/O) from the UV lines alone, or ``None`` if unavailable.

    See :func:`~jwspecabund.direct.compute_CppOpp_uv`.  *icf* is the
    C2+/O2+ -> C/O correction; pass ``None`` when none is applicable, in
    which case the raw ionic ratio is returned and the note says so.

    *Te_C* and *ne_C* place C2+ in the intermediate zone, exactly as
    :func:`compute_ionic_abundances` does for the adopted C/O.  Without
    them the comparison between the two C/O routes would be dominated by
    the zone choice (0.126 dex on a real stack) rather than by the thing
    being compared, the oxygen tracer (0.031 dex).
    """
    return _apply_co_uv_icf(
        _compute_CppOpp_uv_raw(fluxes, Te, ne, Te_C=Te_C, ne_C=ne_C), icf,
    )


def _compute_CppOpp_uv_raw(
    fluxes: dict[str, float],
    Te: float,
    ne: float,
    Te_C: float | None = None,
    ne_C: float | None = None,
) -> tuple[float, str] | None:
    """Raw C2+/O2+ from the UV lines alone, or ``None`` if unavailable.

    The un-logged, un-ICF-corrected ionic ratio behind
    :func:`_compute_CO_uv`, split out because it is needed twice: once as
    C/O tier 2 (``co_uv_ratio`` in
    :func:`~jwspecabund.direct.compute_total_abundances`) and once for the
    pure-UV C/O reported alongside the adopted value.  Sharing it keeps the
    four PyNEB emissivity evaluations to one per draw.

    Parameters
    ----------
    fluxes : dict
        Dust-corrected fluxes; needs C III] 1907/1909 and O III] 1661/1666.
    Te, ne : float
        Conditions for the O2+ zone.
    Te_C, ne_C : float or None
        Conditions for C2+; ``None`` places it in the O2+ zone.

    Returns
    -------
    tuple or None
        ``(C2+/O2+, note)``, or ``None`` when the lines are missing or the
        emissivities cannot be evaluated.
    """
    from .direct import compute_CppOpp_uv

    try:
        cpp_opp, note = compute_CppOpp_uv(
            fluxes.get("CIII]_1907", 0.0), fluxes.get("CIII]_1909", 0.0), Te, ne,
            flux_1661=fluxes.get("OIII_1661", 0.0),
            flux_1666=fluxes.get("OIII_1666", 0.0),
            Te_C=Te_C, ne_C=ne_C,
        )
    except (ValueError, RuntimeError, KeyError):
        return None
    if cpp_opp <= 0:
        return None
    return float(cpp_opp), note


def _compute_N_Opp_uv_raw(
    fluxes: dict[str, float],
    Te: float,
    ne: float,
    Te_Npp: float | None = None,
    ne_Npp: float | None = None,
    Te_Nppp: float | None = None,
    ne_Nppp: float | None = None,
) -> tuple[dict[str, float], str] | None:
    """Raw N2+/O2+ and N3+/O2+ from the UV lines, or ``None``.

    The nitrogen counterpart of :func:`_compute_CppOpp_uv_raw`.  It supplies
    ``no_uv_ratios`` to
    :func:`~jwspecabund.direct.compute_total_abundances`, letting the
    Martinez+25 ICFs 2, 3 and 5 divide by an O2+ measured from
    O III] 1661,1666 instead of [O III] 5007.

    Parameters
    ----------
    fluxes : dict
        Dust-corrected fluxes; needs O III] 1661/1666 together with
        the NIII] 1750 quintuplet or NIV] 1483/1486.
    Te, ne : float
        Conditions for the O2+ zone.
    Te_Npp, ne_Npp : float or None
        Conditions for N2+; ``None`` places it in the O2+ zone.
    Te_Nppp, ne_Nppp : float or None
        Conditions for N3+; ``None`` places it in the O2+ zone.

    Returns
    -------
    tuple or None
        ``({"N++/O++": ..., "N+++/O++": ...}, note)`` keeping only positive,
        finite ratios, or ``None`` when the lines are missing or the
        emissivities cannot be evaluated.
    """
    from .direct import NIII_MULTIPLET, compute_N_Opp_uv

    try:
        ratios, note = compute_N_Opp_uv(
            Te_O=Te, ne_O=ne,
            flux_1661=fluxes.get("OIII_1661", 0.0),
            flux_1666=fluxes.get("OIII_1666", 0.0),
            niii_fluxes={n: fluxes.get(n, 0.0) for n in NIII_MULTIPLET},
            flux_1483=fluxes.get("NIV_1483", 0.0),
            flux_1486=fluxes.get("NIV_1486", 0.0),
            Te_Npp=Te_Npp, ne_Npp=ne_Npp,
            Te_Nppp=Te_Nppp, ne_Nppp=ne_Nppp,
        )
    except (ValueError, RuntimeError, KeyError):
        return None
    usable = {k: v for k, v in ratios.items() if np.isfinite(v) and v > 0}
    if not usable:
        return None
    return usable, note


def _apply_co_uv_icf(
    raw: tuple[float, str] | None,
    icf: float | None,
) -> tuple[float, str] | None:
    """Turn a raw UV C2+/O2+ into log(C/O), applying *icf* when usable."""
    if raw is None:
        return None
    cpp_opp, note = raw
    if icf is None or not np.isfinite(icf) or icf <= 0:
        return float(np.log10(cpp_opp)), note + "; raw C2+/O2+, no ICF applied"
    return float(np.log10(icf * cpp_opp)), note + f"; ICF = {icf:.4f}"


#: C/O tiers whose ``CO_icf_value`` is the Martinez (in prep.) C2+/O2+
#: correction.  The two differ only in how O2+ is measured -- optical
#: [O III] 5007,4959 or pure-UV O III] 1661,1666 -- and share one ICF, so
#: both supply the correction applied to the reported pure-UV C/O.
_MARTINEZ_CO_TIERS: tuple[str, ...] = ("martinez25", "martinez25_uv")


#: Minimum fraction of posterior draws that must yield a genuine curve
#: crossing before the joint solve's n_e upper limit is allowed to cap a
#: density measured from another ion.  Below this the two O III ratios are
#: not mutually consistent and the "limit" carries no density information.
_NE_CAP_MIN_CONVERGED_FRAC: float = 0.5

#: Density above which the low-ionisation doublets stop carrying
#: information.  [S II] 6718/6732 and [O II] 3726/3729 have critical
#: densities of only ~3e3 and ~4e3 cm^-3, so their ratios sit on the
#: high-density asymptote well before 1e4 and cannot distinguish 1e4 from
#: 1e6 (Arellano-Cordova et al. 2026, arXiv:2602.13007).
_NE_LOW_SATURATION: float = 1.0e4

#: Low-ionisation density doublets in priority order:
#: ``(failure key, line 1, line 2, combined SNR gate, diagnostics label)``.
#: [Si III] 1883/1892 comes first: Si2+ spans 16-34 eV, close to the O+
#: zone (14-35 eV), and the lines are covered at high z when [S II] is not.
#: It is only density-sensitive above ~3e3 cm^-3 (_NE_SIIII_FLOOR), the
#: complement of [S II]/[O II], which saturate above ~1e4.
_NE_LOW_DOUBLETS: tuple[tuple[str, str, str, bool, str], ...] = (
    ("n_e([Si III])", "SiIII_1", "SiIII_2", True,
     "[Si III] 1883/1892 doublet ratio (UV)"),
    ("n_e(SII)", "SII_6718", "SII_6732", False, "[SII] 6718/6732 doublet ratio"),
    ("n_e(OII)", "OII_3726", "OII_3729", False, "[OII] 3726/3729 doublet ratio"),
)

#: Below this density the [Si III] 1883/1892 ratio is within 10% of its
#: low-density limit (1.57 at 1.5e4 K; 1.52 at 1e3 cm^-3), so a value under
#: it is closer to an upper limit than a measurement.
_NE_SIIII_FLOOR: float = 3.0e3


#: Human-readable labels for each T_e(O++) diagnostic.
_TE_DIAG_LABELS = {
    "self_consistent": "self-consistent O III] 1666 + [OIII] 4363 + [OIII] 5007",
    "4363": "[OIII] 4363/(5007+4959)",
    "1666": "O III] 1666/(5007+4959)",
}


def _single_ratio_alternatives(
    fluxes: dict[str, float],
    adopted_diag: str | None,
    ne_Opp_single: float,
    ne_low: float,
    ne_mid: float | None,
    ne_high: float,
    Te_relation: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Evaluate each single-ratio T_e diagnostic that was *not* adopted.

    Gives the traditional [OIII] 4363-only and O III] 1666-only answers
    alongside whichever method was adopted, so the effect of the choice is
    visible rather than implied.  Both are evaluated at *ne_Opp_single* --
    the density a single-ratio diagnostic would have borrowed from [Ar IV]
    or CIII] -- because that, not the jointly-solved density, is what the
    traditional method actually assumes.

    Point estimates only: propagating either through the MC/posterior loop
    would cost as much again as the adopted method, for a cross-check.

    Returns
    -------
    tuple
        ``(alternatives, diagnostics)``.  *alternatives* maps ``"4363"`` /
        ``"1666"`` to a dict of ``Te_high``, ``Te_low``, ``OH``, ``ionic``
        and ``ne_Opp``; *diagnostics* holds the matching summary strings.
    """
    from .direct import (
        Te_int_from_high,
        Te_low_from_high,
        _complete_oiii_doublet,
        compute_ionic_abundances,
        compute_Te_OIII,
        compute_Te_OIII_1666,
    )

    f5007, f4959 = _complete_oiii_doublet(
        fluxes.get("OIII_5007", 0.0), fluxes.get("OIII_4959", 0.0),
    )
    alts: dict[str, dict[str, Any]] = {}
    diag: dict[str, str] = {}
    if f5007 <= 0:
        return alts, diag

    for key, flux, solver in (
        ("4363", fluxes.get("OIII_4363", 0.0), compute_Te_OIII),
        ("1666", fluxes.get("OIII_1666", 0.0), compute_Te_OIII_1666),
    ):
        if key == adopted_diag or flux <= 0:
            continue
        try:
            Te_alt = solver(flux, f5007, f4959, ne_Opp_single)
            Te_alt_low = Te_low_from_high(Te_alt, relation=Te_relation)
            Te_alt_int = Te_int_from_high(Te_alt, relation=Te_relation)
            ionic_alt = compute_ionic_abundances(
                fluxes, Te_alt, Te_alt_low, ne_low, ne_mid=ne_mid,
                ne_high=ne_high, Te_int=Te_alt_int, ne_Opp=ne_Opp_single,
            )
            OH_alt = ionic_alt.get("O+/H+", 0.0) + ionic_alt.get("O++/H+", 0.0)
            OH_alt_12 = 12.0 + np.log10(OH_alt) if OH_alt > 0 else np.nan
        except (ValueError, RuntimeError) as exc:
            logger.info("Alternative T_e from %s failed: %s", key, exc)
            continue

        alts[key] = {
            "Te_high": Te_alt,
            "Te_mid": Te_alt_int,
            "Te_low": Te_alt_low,
            "ne_Opp": ne_Opp_single,
            "OH": OH_alt_12,
            "ionic": ionic_alt,
        }
        diag[f"Te(high) from {key}"] = (
            f"{_TE_DIAG_LABELS[key]} at n_e(O++) = {ne_Opp_single:.0f} cm^-3 "
            f"-> T_e = {Te_alt:.0f} K -> 12+log(O/H) = {OH_alt_12:.3f} "
            f"(point estimate, not adopted)"
        )
    return alts, diag


def _solve_densities_refined(
    fluxes: dict[str, float],
    errors: dict[str, float],
    z: float,
    Te_relation: str,
    snr_ne: float,
    ne_high_max: float,
    niv_rejected: bool,
    ne_low_override: float | None = None,
    ne_mid_override: float | None = None,
    ne_high_override: float | None = None,
    self_consistent_OIII: bool = False,
    self_consistent_ne_limits: bool = True,
    self_consistent_point: str = "intersection",
    snr_auroral: float = 3.0,
    oiii_coll_file: str | None = None,
) -> tuple[
    float, float | None, float, float,
    float | None, float | None, float | None, str | None,
    dict[str, str], Any, float,
]:
    """Solve zone densities and temperatures with one refinement iteration.

    Density depends only weakly on T_e (n_e ∝ T_e^0.5), so the densities
    are first solved at the Martinez+2025 fiducial 1.5e4 K, the zone
    temperatures are derived from T_e(O++), and the densities are then
    re-solved once at those zone temperatures.  T_e(O++) is finally
    recomputed at the refined O²⁺-zone density.

    With *self_consistent_OIII* set and all three O III lines detected,
    T_e(O++) and n_e(O++) instead come from the joint UV+optical solve (see
    :func:`_solve_Te_high`).  That pair is self-contained — it needs no
    density from another ion — so the refinement iteration applies only to
    the remaining zones.

    Returns ``(ne_low, ne_mid, ne_high, ne_Opp, Te_high, Te_int, Te_low,
    Te_diagnostic, ne_failures, sc, ne_Opp_single)``.  The temperatures are
    ``None`` when neither [OIII] 4363 nor O III] 1666 is available; *sc* is
    the :class:`~jwspecabund.direct.SelfConsistentOIII` solution or ``None``;
    *ne_Opp_single* is the O²⁺-zone density the single-ratio diagnostics
    would have used ([Ar IV] -> CIII] -> z-fallback), kept so the
    single-ratio comparisons can be reported on their own terms.
    Propagates ``ValueError`` from PyNEB on a failed (present) line solve.
    """
    from .direct import Te_int_from_high, Te_low_from_high

    def _apply_overrides(nl, nm, nh, nopp):
        if ne_low_override is not None:
            nl = ne_low_override
        if ne_mid_override is not None:
            # The mid override also sets the O²⁺-zone density (the previous
            # behaviour where O²⁺ tracked n_e(mid)).
            nm = ne_mid_override
            nopp = ne_mid_override
        if ne_high_override is not None:
            nh = ne_high_override
        return nl, nm, nh, nopp

    # First pass at the fiducial temperature.
    nl, nm, nh, nopp, fail = _compute_multi_ne(
        fluxes, errors=errors, snr_ne=snr_ne, ne_high_max=ne_high_max,
        niv_density_invalid=niv_rejected, z=z,
    )
    nl, nm, nh, nopp = _apply_overrides(nl, nm, nh, nopp)

    Te_high, diag, sc = _solve_Te_high(
        fluxes, nopp, self_consistent=self_consistent_OIII, errors=errors,
        snr_auroral=snr_auroral, oiii_coll_file=oiii_coll_file,
        adopt_ne_limit=self_consistent_ne_limits,
        te_ne_point=self_consistent_point,
    )
    if Te_high is None:
        return nl, nm, nh, nopp, None, None, None, None, fail, sc, nopp

    if diag == "self_consistent":
        nopp = sc.ne

    Te_int = Te_int_from_high(Te_high, Te_relation)
    Te_low = Te_low_from_high(Te_high, Te_relation)

    # Second pass: re-solve densities at the refined zone temperatures.
    nl, nm, nh, nopp2, fail = _compute_multi_ne(
        fluxes, errors=errors, snr_ne=snr_ne, ne_high_max=ne_high_max,
        niv_density_invalid=niv_rejected, z=z,
        te_low=Te_low, te_int=(Te_int if Te_int is not None else 1.5e4),
        te_high=Te_high,
    )
    nl, nm, nh, nopp2 = _apply_overrides(nl, nm, nh, nopp2)

    if diag == "self_consistent":
        # The joint solve already fixes both T_e(O++) and n_e(O++) from the
        # O III lines alone, so there is nothing here to refine: keep them
        # and let only the other zones' densities move.  This also means an
        # ne_mid_override no longer leaks into n_e(O++), which is now a
        # direct measurement rather than a stand-in borrowed from CIII].
        return nl, nm, nh, nopp, Te_high, Te_int, Te_low, diag, fail, sc, nopp2

    nopp = nopp2

    if (sc is not None and sc.ne_is_upper_limit
            and sc.ne_upper_limit is not None and nopp > sc.ne_upper_limit):
        # The joint solve could not pin n_e(O++) down.  If it nonetheless
        # found a self-consistent solution, the limit is a real bound from
        # the very lines that set O++/H+, and a density borrowed from
        # another ion that violates it would bias T_e and O/H -- so cap it.
        #
        # But only then.  When the curves never cross, no (T_e, n_e) pair
        # reproduces both ratios at any density: the "limit" is just where
        # near-parallel curves come closest, which moves with a fraction of
        # the atomic-data systematic on lambda1666.  Capping on that would
        # let a non-detection of density silently override a measured one.
        if sc.converged and (
            sc.converged_fraction is None
            or sc.converged_fraction >= _NE_CAP_MIN_CONVERGED_FRAC
        ):
            logger.info(
                "n_e(O++) = %.0f cm^-3 exceeds the %.0f cm^-3 1σ upper limit "
                "from the O III lines; capping at the limit.",
                nopp, sc.ne_upper_limit,
            )
            nopp = sc.ne_upper_limit
        else:
            logger.warning(
                "The O III T_e-n_e curves do not cross (%.0f%% of draws do), "
                "so their n_e < %.0f cm^-3 bound carries no density "
                "information and is not applied; keeping n_e(O++) = %.0f "
                "cm^-3. Below the lambda5007 critical density the curves run "
                "near-parallel, so this is expected there and need not mean "
                "the two temperatures disagree -- compare them in "
                "alt_results before reading anything into it.",
                100.0 * (sc.converged_fraction or 0.0), sc.ne_upper_limit, nopp,
            )

    # Recompute T_e(O++) at the refined O²⁺-zone density.
    Te_high2, diag2, _ = _solve_Te_high(fluxes, nopp)
    if Te_high2 is not None:
        Te_high, diag = Te_high2, diag2
        Te_int = Te_int_from_high(Te_high, Te_relation)
        Te_low = Te_low_from_high(Te_high, Te_relation)

    return nl, nm, nh, nopp, Te_high, Te_int, Te_low, diag, fail, sc, nopp


def _ions_from_incomplete_doublets(fluxes: dict[str, float]) -> set[str]:
    """Return ionic species derived from incomplete UV doublets.

    .. note:: Currently unused -- nothing calls this function, so
       incomplete doublets are *not* excluded from the ICFs at present.

    When a UV doublet has only one member present (e.g. after SNR
    filtering removes the other), the single-member ionic abundance
    is still physically valid, but should *not* be fed into ICF
    computations.  The ICF corrections (especially Martinez+25) are
    calibrated assuming reliable doublet measurements; using a
    single-member abundance with logU from a fallback diagnostic
    (O32 instead of N43) can produce severely biased N/O or C/O.

    These ions are kept in the result's ``ionic`` dict for display,
    but excluded from the dict passed to ``compute_total_abundances``.

    Parameters
    ----------
    fluxes : dict
        Emission-line flux dict (dust-corrected).

    Returns
    -------
    set of str
        Ionic species keys to exclude from ICF computation,
        e.g. ``{"N++/H+", "N+++/H+"}``.
    """
    exclude: set[str] = set()

    from .direct import NIII_MULTIPLET

    _uv_doublets = [
        (tuple(NIII_MULTIPLET), "N++/H+"),
        (("NIV_1483", "NIV_1486"), "N+++/H+"),
        (("NV_1", "NV_2"), "N4+/H+"),
        (("CIV_1", "CIV_2"), "C+++/H+"),
        (("CII]_2324", "CII]_2326"), "C+/H+"),
    ]
    for names, ion_key in _uv_doublets:
        n_present = sum(fluxes.get(n, 0.0) > 0 for n in names)
        if 0 < n_present < len(names):  # some but not all
            exclude.add(ion_key)
            logger.info(
                "Incomplete doublet (%s): excluding %s from ICF.",
                "/".join(names), ion_key,
            )

    return exclude


#: Ionisation-parameter diagnostics that ``logU_diagnostic`` may name.
#:
#: ``"N43"`` (N IV] 1486 / N III] 1750) is what Martinez+2025 recommend, as
#: far less density-sensitive than O32 (though their Table 4 fit still
#: moves by 0.4-1.7 dex across n_e = 1e2-1e6 near log N43 = 0, so it is
#: also evaluated at ``ne_high``); ``"O32"`` ([O III] 5007 / [O II] 3727) is
#: evaluated at ``ne_high``, so a poorly-constrained high-zone density
#: propagates straight into log(U) and from there into the N/O and C/O ICFs.
#: ``"O32_ionic"`` uses the same two lines as O32 but goes through the
#: O2+/O+ ionic ratio, so each line is read at the density of its own zone
#: (Martinez+2025 App. C, Table 8); it is opt-in only.
#: Left unset, the automatic tree prefers N43 and falls back to O32.
VALID_LOGU_DIAGNOSTICS: tuple[str, ...] = ("N43", "O32", "O32_ionic")

#: Internal marker for a log(U) handed in via ``logU_override`` rather
#: than derived from a line ratio.  Never a valid ``logU_diagnostic``.
_LOGU_SUPPLIED: str = "supplied"

#: Sentinel for "no log(U) draw was attempted", distinct from a draw
#: that was attempted and came back ``None``.  Only the latter is a
#: rejection.
_NO_DRAW = object()


def _draw_logU(
    rng: np.random.Generator,
    logU: float,
    logU_err: float | tuple[float, float] | None,
) -> float:
    """Draw a single log(U) sample from a supplied value and uncertainty.

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator.
    logU : float
        Central log(U).
    logU_err : float, tuple or None
        Symmetric 1-sigma uncertainty, an asymmetric ``(lower, upper)``
        pair, or ``None`` for no uncertainty.  The tuple is read as
        **percentile half-widths** -- ``(median - 16th, 84th - median)``
        -- which is how SED and photoionisation fits quote an asymmetric
        log(U), and what :class:`~jwspecabund.result.AbundanceResult`
        reports in ``logU_err``, so a value measured by one run can be
        fed to another unchanged.

    Returns
    -------
    float
        A draw from the supplied distribution.  With no uncertainty this
        is *logU* itself, so every draw is identical and the log(U)
        posterior collapses to a point.

    Notes
    -----
    Asymmetric errors use a split normal: each side is chosen with
    probability one half, then a half-normal of that side's width is
    drawn.  Because ``P(|N(0,1)| > 1) = 0.3173``, the equal weighting
    puts the 16th and 84th percentiles at exactly ``logU - sigma_lo`` and
    ``logU + sigma_hi``, and the median at ``logU`` -- so the quoted
    interval is reproduced as given.

    The price is a density discontinuous at the mode, by the ratio of the
    two widths.  Weighting the sides by ``sigma / (sigma_lo + sigma_hi)``
    instead would make it continuous, but then the percentiles no longer
    match what was supplied: for ``-2.45 (+0.18 -0.42)`` that variant
    returns a median of ``-2.60`` with an interval of ``(+0.27 -0.35)``.
    Reproducing the quoted numbers is worth more here than a smooth
    density, because the numbers are what the user measured.
    """
    if logU_err is None:
        return float(logU)

    if isinstance(logU_err, tuple):
        sig_lo, sig_hi = (float(logU_err[0]), float(logU_err[1]))
    else:
        sig_lo = sig_hi = float(logU_err)

    if not (np.isfinite(sig_lo) and np.isfinite(sig_hi)):
        return float(logU)
    sig_lo = max(sig_lo, 0.0)
    sig_hi = max(sig_hi, 0.0)
    if sig_lo <= 0.0 and sig_hi <= 0.0:
        return float(logU)
    if sig_lo <= 0.0:
        return float(logU) + abs(rng.normal(0.0, sig_hi))
    if sig_hi <= 0.0:
        return float(logU) - abs(rng.normal(0.0, sig_lo))

    if rng.random() < 0.5:
        return float(logU) - abs(rng.normal(0.0, sig_lo))
    return float(logU) + abs(rng.normal(0.0, sig_hi))


def _logU_rejection_note(n_rejected: int, n_attempts: int, logU_diag: str | None) -> str:
    """Describe log(U) draws thrown out for falling off the ICF surfaces.

    Parameters
    ----------
    n_rejected : int
        Draws discarded because log(U) fell outside the Martinez+2025
        calibration range.
    n_attempts : int
        Draws attempted in total.
    logU_diag : str or None
        How log(U) was obtained, so the note can name the fix.

    Returns
    -------
    str
        A diagnostics string quoting the rejected fraction and what it
        does to the result.
    """
    from .martinez25_icf import _LOG_U_VALID

    frac = 100.0 * n_rejected / n_attempts
    note = (
        f"{n_rejected} of {n_attempts} draws ({frac:.0f}%) fell outside the "
        f"log(U) calibration range [{_LOG_U_VALID[0]:+.1f}, "
        f"{_LOG_U_VALID[1]:+.1f}] and were re-drawn rather than kept"
    )
    if frac >= 5.0:
        note += (
            ". Re-drawing truncates the log(U) distribution at the edge, so "
            "the ICF-based ratios (N/O, C/O) are biased towards the "
            "in-range side and their error bars are too small"
        )
    if logU_diag == _LOGU_SUPPLIED and frac >= 5.0:
        note += (
            "; the supplied uncertainty straddles a calibration edge. Narrow "
            "it, move the central value inside, or set marginalize_logU=False "
            "to hold log(U) fixed in the ICFs"
        )
    return note


def _compute_logU(
    fluxes: dict[str, float],
    Z_Zsun: float,
    ne_high: float,
    errors: dict[str, float] | None = None,
    snr_logU: float = 3.0,
    lock_diag: str | None = None,
    logU_ne: float | None = None,
    ionic: dict[str, float] | None = None,
) -> tuple[float | None, str | None]:
    """Compute ionisation parameter (Berg+2025 step 5).

    Diagnostic priority and density (Martinez+2025)
    -----------------------------------------------
    N43 (NIV]/NIII]) is the preferred log(U) diagnostic: it is much less
    density-sensitive than O32 (though not density-independent near the
    upper calibration edge) and traces the high-ionisation zone, so it is
    evaluated at *ne_high*.  When the N43 ratio exceeds the upper
    calibration edge the object is more highly ionised than the grid
    (Martinez+2025 report this for their high-z sample, §6.2), so the
    ratio is clipped to the edge and converted at the actual density.
    The result is kept only if it passes the log(U) range check, which
    at the edge happens only for Z/Zsun <~ 0.05 at n_e >~ 1e4 cm^-3
    (Z/Zsun = 0.02 from ~1e3); otherwise the clipped N43 is rejected and
    log(U) falls through to O32 (or ``None`` when locked to N43).  O32
    ([OIII]/[OII]) is only a fallback: it is density-*sensitive* and, per
    Martinez+2025 (recommendation 5), is evaluated with the measured
    high-ionisation-zone density *ne_high*; it is unreliable when that
    density is high or unknown, which is why N43 is preferred.  When the
    measured density is not trustworthy, *logU_ne* pins the density the
    conversion is read off instead.

    Parameters
    ----------
    fluxes : dict
        Dust-corrected emission-line fluxes.
    Z_Zsun : float
        Gas-phase metallicity in solar units.
    ne_high : float
        High-ionisation zone electron density in cm^-3.  Used for both
        the N43 and (fallback) O32 diagnostics, unless *logU_ne*
        overrides it.
    errors : dict, optional
        Flux errors.  When provided, the **total doublet** SNR
        (summed flux / quadrature-summed error; linear for the
        correlated NIII] quintuplet) must be >= *snr_logU* for each
        doublet in N43 to be used.
    snr_logU : float
        Minimum total-doublet SNR for N43 (default 3.0).
    lock_diag : str, optional
        Force a specific diagnostic instead of the N43→O32 priority
        tree.  ``"O32"`` skips N43 entirely; ``"N43"`` uses N43 only and
        returns ``(None, None)`` rather than falling back to O32 when
        N43 is unavailable or out of range.  Used by the Monte-Carlo
        loops to keep every draw on the same diagnostic as the point
        estimate, so the log(U) posterior is not a silent mixture of
        N43- and O32-based draws.  ``"O32_ionic"`` converts the O2+/O+
        ionic ratio from *ionic* instead (O32 with zone-appropriate
        densities; Martinez+2025 App. C); it is never part of the
        automatic tree and likewise has no fallback.  ``None``
        (default) uses the full priority tree.
    logU_ne : float, optional
        Pin the density at which the ratio is converted to log(U),
        overriding *ne_high*.  Martinez+2025 tabulate their calibration
        surfaces on a log n_e = 2..6 grid and
        :func:`~jwspecabund.martinez25_icf._interp_ne` interpolates
        between them, so this chooses which grid the conversion is read
        off, nothing more.  Useful when the measured high-zone density
        is unreliable -- O32 is density-sensitive, so a [O II] or
        [Ar IV] ratio scattered to the high-density limit drags log(U)
        down with it and from there into the ICFs.  It is applied to N43
        too, which moves little at low N43 but by up to ~1.7 dex across
        the grid near log N43 = 0; it has no effect on the ICF surfaces,
        which keep the measured zone densities.
        ``None`` (default) uses *ne_high*.
    ionic : dict, optional
        Ionic abundances (``"O+/H+"``, ``"O++/H+"``) for the
        ``"O32_ionic"`` diagnostic.  Ignored by N43 and O32.  No SNR
        gate is applied here; the ionic abundances are gated upstream.

    Returns
    -------
    tuple
        ``(logU, diagnostic)`` where diagnostic is ``"N43"``,
        ``"O32"`` or ``"O32_ionic"``.  Returns ``(None, None)`` if the (locked or
        priority-selected) diagnostic is not available.
    """
    from .direct import NIII_MULTIPLET
    from .martinez25_icf import (
        LOG_OH_SOLAR, _LOG_N43_VALID, _LOG_U_VALID,
        log_U_from_N43, log_U_from_O32, log_U_from_O32_ionic,
    )

    # The density the ratio -> log(U) conversion is read off.  Pinned by
    # *logU_ne* when given, otherwise the measured high-zone density.
    ne_U = float(logU_ne) if logU_ne is not None else ne_high

    def _doublet_ok(*names: str) -> tuple[bool, float]:
        """Check all members present and total SNR above cut.

        Returns ``(ok, total_flux)``.
        """
        # All members must be detected (positive flux).
        if any(fluxes.get(n, 0.0) <= 0 for n in names):
            return False, 0.0
        total, total_err = _summed_flux_err(names, fluxes, errors)
        if errors is not None and total_err > 0 and total / total_err < snr_logU:
            return False, 0.0
        return True, total

    # N43 = NIV]1483,1486 / NIII]1750 — recommended; weakly density-sensitive
    # except near the upper calibration edge.
    # NIII] 1750 is the whole quintuplet (Martinez+2025 footnote 1).
    # Total SNR must pass the cut for both NIV] and NIII].
    if lock_diag in (None, "N43"):
        niv_ok, niv_flux = _doublet_ok("NIV_1483", "NIV_1486")
        if not niv_ok and (fluxes.get("NIV_1483", 0) > 0 or fluxes.get("NIV_1486", 0) > 0):
            logger.info("N43: NIV] doublet below total SNR threshold (%.1f); skipping.", snr_logU)

        niii_ok, niii_flux = _doublet_ok(*NIII_MULTIPLET)
        if not niii_ok and any(fluxes.get(n, 0) > 0 for n in NIII_MULTIPLET):
            logger.info(
                "N43: NIII] quintuplet incomplete or below total SNR "
                "threshold (%.1f); skipping.", snr_logU,
            )

        if niv_flux > 0 and niii_flux > 0:
            N43 = niv_flux / niii_flux
            log_N43 = np.log10(N43)
            # A ratio past the UPPER calibration edge means the object is more
            # highly ionised than the Martinez+25 grid (their high-z sample
            # shows this too; Martinez+25 §6.2).  Clip to the edge and convert
            # at ne_U.  The clipped value does NOT reliably give log U ~ -1.0:
            # log U(log N43 = 0.5) is -0.22 to +3.0 at n_e = 1e2 for
            # Z/Zsun = 0.02-0.4, and stays above -1.0 at every density for
            # Z/Zsun >~ 0.1.  It is accepted only for Z/Zsun <~ 0.05 at
            # n_e >~ 1e4 (Z/Zsun = 0.02 from ~1e3), where it lands at -0.97
            # to -1.16; otherwise the range check below rejects it and the
            # tree falls through to O32 (or returns None when locked to N43).
            if log_N43 > _LOG_N43_VALID[1]:
                logger.info(
                    "log(N43)=%.2f exceeds calibration ceiling %.1f "
                    "(log U > -1.0); clipping to the high-ionisation edge.",
                    log_N43, _LOG_N43_VALID[1],
                )
                log_N43 = _LOG_N43_VALID[1]
            if _LOG_N43_VALID[0] <= log_N43 <= _LOG_N43_VALID[1]:
                logU = log_U_from_N43(log_N43, Z_Zsun, ne_U)
                if _LOG_U_VALID[0] <= logU <= _LOG_U_VALID[1]:
                    logger.info("log(U) from N43 = %.2f (N43=%.3f).", logU, N43)
                    return logU, "N43"
                else:
                    logger.debug(
                        "N43 gives log(U)=%.2f outside validity [%.1f, %.1f].",
                        logU, *_LOG_U_VALID,
                    )
            else:
                logger.debug(
                    "log(N43)=%.2f below validity [%.1f, %.1f].",
                    log_N43, *_LOG_N43_VALID,
                )

        if lock_diag == "N43":
            # Locked to N43 (matching the point estimate) but it was
            # unavailable or out of range for this draw — do NOT fall back
            # to O32.  The caller records this draw as NaN so the log(U)
            # posterior stays a pure-N43 distribution.
            return None, None

    # O32 = [OIII]5007 / [OII]3727 — density-sensitive fallback.
    if lock_diag in (None, "O32"):
        oiii = fluxes.get("OIII_5007", 0.0)
        oii = 0.0
        if "OII_3726" in fluxes and "OII_3729" in fluxes:
            oii = fluxes["OII_3726"] + fluxes["OII_3729"]
        elif "OII_doublet" in fluxes:
            oii = fluxes["OII_doublet"]

        if oiii > 0 and oii > 0:
            O32 = oiii / oii
            # O32 is density-sensitive; Martinez+25 (recommendation 5)
            # evaluate it with the measured high-ionisation-zone density
            # (ne_high).  It is only a fallback and is unreliable when
            # ne_high is high/unknown.
            logU = log_U_from_O32(np.log10(O32), Z_Zsun, ne_U)
            logger.info(
                "log(U) from O32 = %.2f (O32=%.3f, ne=%.0f cm^-3%s).",
                logU, O32, ne_U,
                " (pinned)" if logU_ne is not None else "",
            )
            return logU, "O32"

    # O32 with zone-appropriate densities via the O2+/O+ ionic ratio
    # (Martinez+2025 App. C).  Opt-in only, and no fallback to O32: a
    # missing O+ or O2+ leaves log(U) unavailable, as a locked N43 does.
    if lock_diag == "O32_ionic":
        opp = (ionic or {}).get("O++/H+", 0.0)
        op = (ionic or {}).get("O+/H+", 0.0)
        if opp > 0 and op > 0:
            log_OppOp = np.log10(opp / op)
            logU = log_U_from_O32_ionic(log_OppOp, Z_Zsun, ne_U)
            logger.info(
                "log(U) from O32_ionic (O2+/O+) = %.2f (log O2+/O+ = %.3f, "
                "ne=%.0f cm^-3%s).",
                logU, log_OppOp, ne_U,
                " (pinned)" if logU_ne is not None else "",
            )
            return logU, "O32_ionic"
        return None, None

    return None, None


# ---------------------------------------------------------------------------
# Nitrogen-ion SNR gating for ``direct_sum``
# ---------------------------------------------------------------------------

# Mapping from ionic-abundance key to the flux line(s) that produce it.
_N_ION_LINES: dict[str, list[str]] = {
    "N+/H+":   ["NII_6585"],
    "N++/H+":  ["NIII_1747", "NIII_1749", "NIII_1750", "NIII_1752", "NIII_1754"],
    "N+++/H+": ["NIV_1483", "NIV_1486"],
    "N4+/H+":  ["NV_1", "NV_2"],
}


def _gate_nitrogen_ions(
    ionic: dict[str, float],
    fluxes: dict[str, float],
    errors: dict[str, float],
    snr_NO: float = 1.5,
) -> dict[str, float]:
    """Remove nitrogen ionic abundances whose source lines are too noisy.

    For **multiplets** (the NIII] quintuplet, NIV], NV): at least one
    member must have positive flux and individual SNR >= 1, otherwise the
    ion is excluded.  A single detected member is enough.  The total SNR
    of the multiplet (summed flux over the errors combined by
    :func:`_summed_flux_err`: linearly for the correlated NIII]
    quintuplet, in quadrature otherwise) must then be >= *snr_NO*; when
    the summed flux or error is not positive the ion is kept unchanged.

    For **single lines** (NII 6585): the line SNR must be >= *snr_NO*.

    Parameters
    ----------
    ionic : dict
        Ionic abundances (modified **in-place** and returned).
    fluxes : dict
        Dust-corrected fluxes.
    errors : dict
        Dust-corrected errors.
    snr_NO : float
        Minimum total-line SNR for each nitrogen ion (default 1.5).

    Returns
    -------
    dict
        The (possibly modified) ionic dict.
    """
    if snr_NO <= 0:
        return ionic

    for ion_key, line_names in _N_ION_LINES.items():
        if ion_key not in ionic or ionic[ion_key] <= 0:
            continue

        is_doublet = len(line_names) > 1

        if is_doublet:
            # At least one member must be genuinely detected: positive
            # flux and individual SNR >= 1 (catches machine-zero fluxes
            # like 1e-46 that are technically positive).
            any_ok = False
            for n in line_names:
                f = fluxes.get(n, 0.0)
                e = errors.get(n, 0.0)
                snr_i = f / e if e > 0 else 0.0
                if f > 0 and snr_i >= 1.0:
                    any_ok = True
                    break
            if not any_ok:
                logger.info(
                    "direct_sum: %s no member above SNR=1 (%s); excluding.",
                    ion_key,
                    ", ".join(
                        f"{n} SNR={fluxes.get(n, 0) / errors.get(n, 1):.1f}"
                        for n in line_names
                    ),
                )
                ionic[ion_key] = 0.0
                continue

        # Total SNR check.
        total_flux, total_err = _summed_flux_err(line_names, fluxes, errors)
        if total_flux <= 0 or total_err <= 0:
            continue
        snr = total_flux / total_err
        if snr < snr_NO:
            logger.info(
                "direct_sum: %s total SNR=%.1f < %.1f; excluding.",
                ion_key, snr, snr_NO,
            )
            ionic[ion_key] = 0.0
    return ionic



def _ne_mid_used(
    ne_mid: float | None, ne_Opp: float | None, ne_low: float,
) -> float:
    """The intermediate-zone density the C2+/N2+/S2+/Ar2+ abundances use.

    CIII] when measured, otherwise the O2+-zone density ([Ar IV], or the
    Martinez+2025 z-fallback), matching
    :func:`~jwspecabund.direct.compute_ionic_abundances`.  The upper limits
    must use the same density as the detections they sit beside.
    """
    if ne_mid is not None:
        return ne_mid
    return ne_Opp if ne_Opp is not None else ne_low


def _compute_ionic_upper_limits(
    ionic: dict[str, float],
    fluxes: dict[str, float],
    errors: dict[str, float],
    Te_high: float,
    Te_low: float,
    ne_low: float,
    ne_mid: float,
    ne_high: float,
    n_sigma: float = 3.0,
    continuum_rms_limits: dict[str, float] | None = None,
    ne_Opp: float | None = None,
    Te_int: float | None = None,
) -> tuple[dict[str, float], dict[str, dict]]:
    """Compute n-sigma upper limits for non-detected ionic abundances.

    Parameters
    ----------
    continuum_rms_limits : dict, optional
        Pre-computed continuum-RMS flux upper limits keyed by line name.
        If provided, these are used instead of the fit errors.

    Returns
    -------
    upper_limits : dict[str, float]
        Ion key -> ionic abundance upper limit.
    details : dict[str, dict]
        Ion key -> metadata dict with keys ``lines``, ``flux_ul``,
        ``n_sigma``, ``method``.
    """
    from .direct import NIII_MULTIPLET, _ionic_abundance

    Hb = fluxes.get("HBETA", 0.0)
    if Hb <= 0:
        return {}, {}

    _ul = continuum_rms_limits or {}

    # O²⁺/Ne²⁺ use the O²⁺-zone density ([Ar IV] preferred); fall back to
    # ne_mid for backward compatibility.
    ne_opp = ne_Opp if ne_Opp is not None else ne_mid
    # Intermediate (S²⁺/C²⁺/N²⁺) temperature; fall back to the midpoint.
    Te_mid = Te_int if Te_int is not None else 0.5 * (Te_high + Te_low)

    # Mapping: ion_key -> (element, ion_stage, line_names, wave_labels, Te, ne)
    # C²⁺/N²⁺ use the intermediate temperature Te_mid (Martinez+2025 §5.4).
    _ION_MAP = [
        # The doublet limit bounds 3726+3729, so both emissivities are summed
        # (wave=3727 alone picks the single 3726 transition: limit 2.2x high).
        ("O+/H+",   "O", 2, ["OII_doublet"], [3726, 3729], Te_low,  ne_low),
        ("O++/H+",  "O", 3, ["OIII_5007"],   [5007],       Te_high, ne_opp),
        ("N+/H+",   "N", 2, ["NII_6585"],    [6584],       Te_low,  ne_low),
        ("N++/H+",  "N", 3, list(NIII_MULTIPLET), list(NIII_MULTIPLET.values()), Te_mid, ne_mid),
        ("N+++/H+", "N", 4, ["NIV_1483", "NIV_1486"],   [1483, 1486], Te_high, ne_high),
        ("C+/H+",   "C", 2, ["CII]_2324", "CII]_2326"], [2323, 2325, 2326, 2327, 2328], Te_low, ne_low),
        ("C++/H+",  "C", 3, ["CIII]_1907", "CIII]_1909"],    [1907, 1909], Te_mid, ne_mid),
        ("C+++/H+", "C", 4, ["CIV_1", "CIV_2"],         [1548, 1551], Te_high, ne_high),
        ("Ne++/H+", "Ne", 3, ["NeIII_3869"], [3869],     Te_high, ne_opp),
        ("S+/H+",   "S", 2, ["SII_6718", "SII_6732"], [6718, 6732], Te_low, ne_low),
    ]

    upper_limits: dict[str, float] = {}
    details: dict[str, dict] = {}
    for ion_key, elem, stage, line_names, waves, Te, ne in _ION_MAP:
        # Only compute upper limit if the ion is not detected.
        if ionic.get(ion_key, 0.0) > 0:
            continue

        # Prefer continuum-RMS flux limits; fall back to fit errors.
        flux_ul = None
        ul_method = "continuum_rms"
        if _ul:
            # Add continuum-RMS limits in quadrature (independent noise
            # in each doublet member: combined 3σ = √(Σ (3σ_i)²)).
            # The N III] quintuplet is one blended feature, not five
            # independent lines: each member's limit already bounds the
            # whole blend, so take the largest rather than adding them.
            member_uls = [_ul[n] for n in line_names if n in _ul]
            if member_uls and ion_key == "N++/H+":
                flux_ul = max(member_uls)
            elif member_uls:
                flux_ul = np.sqrt(sum(u**2 for u in member_uls))

        if flux_ul is None or flux_ul <= 0:
            # Fall back to fit errors (summed error × n_sigma).
            _, total_err = _summed_flux_err(line_names, fluxes, errors)
            if total_err <= 0:
                continue
            flux_ul = n_sigma * total_err
            ul_method = "fit_error"

        wave_arg = waves if len(waves) > 1 else waves[0]
        try:
            abund_ul = _ionic_abundance(elem, stage, flux_ul, Hb, Te, ne, wave_arg)
            if abund_ul > 0 and np.isfinite(abund_ul):
                upper_limits[ion_key] = abund_ul
                details[ion_key] = {
                    "lines": line_names,
                    "flux_ul": flux_ul,
                    "n_sigma": n_sigma,
                    "method": ul_method,
                }
        except Exception:
            pass

    return upper_limits, details


# Human-readable descriptions for Martinez+25 and direct-sum ICF names.
_ICF_DESCRIPTIONS: dict[str, str] = {
    "NppNppp_Opp": "Martinez+25 ICF 5: (N2+ + N3+)/O2+ x ICF — preferred (pure UV, both ions detected)",
    "NpNpp_OpOpp": "Martinez+25 ICF 4: (N+ + N2+)/(O+ + O2+) x ICF — mixed UV+optical",
    "NppOpp": "Martinez+25 ICF 2: N2+/O2+ x ICF — UV only (single N ion)",
    "NpOp": "Martinez+25 ICF 1: N+/O+ x ICF — optical only",
    "NpppOpp": "Martinez+25 ICF 3: N3+/O2+ x ICF — large correction, last resort",
    "Np_Npp_Nppp": "direct sum: (N+ + N2+ + N3+) / (O+ + O2+) — all zones, no ICF needed",
    "Npp_Nppp_Opp": "direct sum: (N2+ + N3+) / O2+ — UV only, no ICF needed",
    "Nppp_Opp": "direct sum: N3+ / O2+ — UV only, no ICF needed",
    "Npp_Opp": "direct sum: N2+ / O2+ — UV only, no ICF needed",
    "izotov06_fallback": "Izotov+06: ICF(O+/O) x N+/(O/H) — optical fallback",
}

_TE_RELATION_LABELS: dict[str, str] = {
    "desi": "DESI DR2",
    "classical": "classical (Garnett 1992)",
    "garnett": "Garnett (1992)",
    "3_tier": "3-tier Garnett (1992)",
}


def _build_diagnostics(
    fluxes: dict[str, float],
    Te_high: float | None,
    Te_relation: str,
    ne_low: float,
    ne_mid: float | None,
    ne_high: float,
    logU: float | None,
    logU_diag: str | None,
    icf_method: str | None,
    NO_icf_name: str | None,
    ne_default: float,
    totals: dict[str, Any] | None = None,
    niv_rejected: bool = False,
    ne_Opp: float | None = None,
    Te_int: float | None = None,
    te_high_diag: str | None = None,
    z: float = 0.0,
    sc: Any = None,
    Z_Zsun: float | None = None,
    logU_diagnostic: str | None = None,
    logU_ne: float | None = None,
    logU_override_err: float | tuple[float, float] | None = None,
    ionic: dict[str, float] | None = None,
    ne_failures: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a diagnostics dict explaining how each quantity was derived.

    Parameters
    ----------
    fluxes : dict
        Dust-corrected emission-line fluxes.
    Te_high : float or None
        High-ionisation electron temperature in K.
    Te_relation : str
        Te-Te relation used (``"desi"`` or ``"classical"``).
    ne_low : float
        Low-ionisation electron density in cm^-3.
    ne_mid : float or None
        Mid-ionisation electron density in cm^-3 (from CIII]).
    ne_high : float
        High-ionisation electron density in cm^-3.
    logU : float or None
        Ionisation parameter log(U).
    logU_diag : str or None
        Diagnostic used for logU (``"N43"`` or ``"O32"``).
    icf_method : str or None
        ICF scheme used.
    NO_icf_name : str or None
        Specific ICF name used for N/O.
    ne_default : float
        Default electron density in cm^-3.
    totals : dict, optional
        Total abundance dict from ``compute_total_abundances()``.
    logU_ne : float, optional
        Density (cm^-3) the log(U) conversion was pinned to, if any.
        Adds a ``"log(U) density"`` entry naming it, the measured
        density it replaced, and the difference between the two log(U)
        values.
    ne_failures : dict, optional
        Density-solve failures from :func:`_compute_multi_ne`; names the
        low-ionisation doublets that fell through, and so which one set
        ``ne_low``.

    Returns
    -------
    dict
        Human-readable explanations keyed by quantity name.
    """
    totals = totals or {}
    diag: dict[str, str] = {}

    from .martinez25_icf import (
        _LOG_U_VALID,
        _Z_ZSUN_PUBLISHED,
        LOG_OH_SOLAR,
        LOG_U_EXTRAP_MARGIN,
        is_logU_extrapolated,
        is_Z_extrapolated,
        logU_extrapolation_report,
    )

    # Te(high) — solved at the O²⁺-zone density ne_Opp.
    _ne_OIII = ne_Opp if ne_Opp is not None else (
        ne_mid if ne_mid is not None else ne_low
    )
    _has_arIV = "ArIV_4713" in fluxes and "ArIV_4741" in fluxes
    _opp_src = (
        "[Ar IV] 4711/4740 (He I-deblended)"
        if (_has_arIV and ne_Opp is not None and ne_mid is not None
            and abs(ne_Opp - ne_mid) > 1e-6)
        or (_has_arIV and ne_mid is None and ne_Opp is not None)
        else "CIII] 1907/1909 -> z-fallback"
    )
    if Te_high is not None and te_high_diag == "self_consistent":
        _ul = sc is not None and sc.ne_is_upper_limit
        _conv = "curves intersect" if (sc is None or sc.converged) else (
            "curves do not intersect; closest approach adopted"
        )
        diag["Te(high) method"] = (
            f"self-consistent O III] 1666 + [OIII] 4363 + [OIII] 5007 -> "
            f"T_e = {Te_high:.0f} K, n_e = {_ne_OIII:.0f} cm^-3 (PyNEB)"
        )
        diag["Te(high)"] = (
            f"T_e and n_e solved together in the O²⁺ zone from the "
            f"T_e(n_e) curves of [OIII] 4363/(5007+4959) and "
            f"O III] 1666/[OIII] 4363 over log n_e = 0-7 in 1,000 steps "
            f"(Hsiao+2026); {_conv}"
        )
        diag["O++/H+ density"] = (
            f"O²⁺-zone n_e = {_ne_OIII:.0f} cm^-3 measured jointly with T_e "
            f"from the same O III lines that set O++/H+, so no density is "
            f"borrowed from another ion"
            + ("; only a 1σ upper limit is constrained" if _ul else "")
        )
        if sc is not None:
            diag["O III atomic data"] = (
                f"{sc.coll_file} (6-level; PyNEB's SSB14 default stops at 5 "
                f"levels and cannot represent λ1666)"
            )
    elif Te_high is not None:
        _te_line = (
            "O III] 1666/(5007+4959)" if te_high_diag == "1666"
            else "[OIII] 4363/(5007+4959)"
        )
        # Compact method label (line + temperature) for table display.
        diag["Te(high) method"] = (
            f"{_te_line} -> T_e = {Te_high:.0f} K (PyNEB)"
        )
        diag["Te(high)"] = (
            f"{_te_line} ratio with n_e(O++ zone) = {_ne_OIII:.0f} cm^-3 (PyNEB)"
        )
        diag["O++/H+ density"] = (
            f"O²⁺-zone n_e = {_ne_OIII:.0f} cm^-3 from {_opp_src}; "
            "[Ar IV] (40-60 eV) is the preferred high-ionisation density "
            "(Martinez+2025 Table 2), CIII] the fallback"
        )

    # Te(int) — intermediate (S²⁺) zone, 3-tier Garnett relation.
    if Te_high is not None and Te_int is not None:
        diag["Te(int)"] = (
            f"Garnett (1992) S III relation 0.83*Te(high)+1700 = {Te_int:.0f} K "
            "(S²⁺/Ar²⁺ intermediate zone)"
        )

    # Te(low)
    if Te_high is not None:
        rel_label = _TE_RELATION_LABELS.get(Te_relation, Te_relation)
        diag["Te(low)"] = (
            f"{rel_label} Te-Te relation from Te(high) = {Te_high:.0f} K"
        )

    # ne(low) — measured from a doublet iff ne_low differs from the
    # z-dependent fallback (on a failed/absent solve ne_low IS the fallback).
    from .direct import ne_zone_fallback
    _fb_low = ne_zone_fallback("low", z)
    # The doublet used is the first one present that did not fall through
    # (see _compute_multi_ne).
    _fails = ne_failures or {}
    _present = [d for d in _NE_LOW_DOUBLETS if d[1] in fluxes and d[2] in fluxes]
    _src = next((d for d in _present if d[0] not in _fails), None)
    _measured_low = abs(ne_low - _fb_low) > 1e-6
    if _measured_low:
        diag["ne(low)"] = (
            f"{_src[4]} -> {ne_low:.0f} cm^-3" if _src is not None
            else f"{ne_low:.0f} cm^-3"
        )
        _skipped = [d for d in _present if d[0] in _fails]
        if _src is not None and _skipped:
            diag["ne(low)"] += " (" + "; ".join(
                f"{d[4].split(' doublet')[0]} skipped: {_fails[d[0]]}"
                for d in _skipped
            ) + ")"
    else:
        _why = (
            "; ".join(
                f"{d[4].split(' doublet')[0]} doublet failed SNR cut or solve"
                for d in _present
            )
            or "no [Si III]/[SII]/[OII] doublet available"
        )
        diag["ne(low)"] = (
            f"z-fallback ({_fb_low:.0f} cm^-3, Abdurro'uf+2024) — {_why}"
        )
    _siiii_low = _measured_low and _src is not None and _src[1] == "SiIII_1"

    # Consistency between the low-ionisation zone and a *measured* dense
    # O++ zone.  [S II]/[O II] saturate below 1e4 cm^-3, so when the joint
    # solve puts O++ above that, ne(low) is not a measurement of anything
    # -- yet O+, N+ and S+ are still evaluated at it.
    _dense_Opp = (
        ne_Opp is not None
        and ne_Opp >= _NE_LOW_SATURATION
        and (sc is None or (sc.converged and not sc.ne_is_upper_limit))
    )
    if _siiii_low:
        # [Si III] stays density-sensitive up to ~1e6 cm^-3, so the
        # saturation caveats below are [S II]/[O II]-only; its own weak
        # regime is the low-density end.
        if ne_low < _NE_SIIII_FLOOR:
            diag["ne(low)"] += (
                f" — NOTE: below {_NE_SIIII_FLOOR:.0g} cm^-3 the [Si III] "
                "ratio is within 10% of its low-density limit, so treat this "
                "as an upper limit"
            )
    elif _dense_Opp and ne_low < _NE_LOW_SATURATION:
        diag["ne(low)"] += (
            f" — NOTE: n_e(O++) = {ne_Opp:.3g} cm^-3, but [S II]/[O II] "
            f"saturate below {_NE_LOW_SATURATION:.0g} cm^-3, so this value "
            "is uninformative at that density; O+, N+ and S+ may be "
            "evaluated in a far denser zone than assumed "
            "(Arellano-Cordova+2026 adopt 1e4 cm^-3 here; set "
            "ne_low_override to follow them)"
        )
        logger.warning(
            "n_e(O++) = %.3g cm^-3 but n_e(low) = %.0f cm^-3: the low-ionisation "
            "doublets saturate below %.0g cm^-3 and cannot constrain a zone "
            "this dense.  O+/N+/S+ are evaluated at %.0f cm^-3; pass "
            "ne_low_override to adopt a denser low-ionisation zone.",
            ne_Opp, ne_low, _NE_LOW_SATURATION, ne_low,
        )
    elif _measured_low and ne_low >= _NE_LOW_SATURATION:
        diag["ne(low)"] += (
            f" — NOTE: above {_NE_LOW_SATURATION:.0g} cm^-3 the doublet "
            "ratio is on its high-density asymptote, so treat this as a "
            "lower limit"
        )

    # ne(mid).  Without a CIII] density the intermediate ions (C2+, N2+,
    # S2+, Ar2+) take the O2+-zone density, as compute_ionic_abundances does:
    # [Ar IV] when measured, otherwise the Martinez+2025 z-fallback.
    _has_ciii = "CIII]_1907" in fluxes and "CIII]_1909" in fluxes
    if ne_mid is not None:
        diag["ne(mid)"] = f"CIII] 1907/1909 doublet ratio -> {ne_mid:.0f} cm^-3"
    else:
        _why = (
            "CIII] failed SNR cut or solve" if _has_ciii
            else "no CIII] doublet available"
        )
        _fb_mid = ne_zone_fallback("mid", z)
        if ne_Opp is None or abs(ne_Opp - _fb_mid) <= 1e-6:
            diag["ne(mid)"] = (
                f"z-fallback ({_fb_mid:.0f} cm^-3, Martinez+2025) — {_why}"
            )
        else:
            diag["ne(mid)"] = (
                f"O2+-zone density ({ne_Opp:.0f} cm^-3, [Ar IV]) — {_why}"
            )

    # ne(high) — NIV] (preferred) -> [Ar IV] -> z-fallback (Martinez+2025).
    _fb_high = ne_zone_fallback("high", z)
    _has_niv = "NIV_1483" in fluxes and "NIV_1486" in fluxes
    _has_arIV = "ArIV_4713" in fluxes and "ArIV_4741" in fluxes
    _is_fb_high = abs(ne_high - _fb_high) <= 1e-6
    if _has_niv and not niv_rejected and not _is_fb_high:
        diag["ne(high)"] = f"NIV] 1483/1486 doublet ratio -> {ne_high:.0f} cm^-3"
    elif _has_arIV and not _is_fb_high and ne_Opp is not None \
            and abs(ne_high - ne_Opp) <= 1e-6:
        diag["ne(high)"] = (
            f"[Ar IV] 4711/4740 (He I-deblended) -> {ne_high:.0f} cm^-3"
        )
    elif _is_fb_high:
        _why = (
            "NIV] rejected (ratio out of range)" if niv_rejected else
            "NIV] failed SNR cut or solve" if _has_niv else
            "no NIV]/[Ar IV] high-ion doublet available"
        )
        diag["ne(high)"] = (
            f"z-fallback ({_fb_high:.0f} cm^-3, Martinez+2025) — {_why}"
        )
    else:
        # Clamped to ne(mid)/ne(low) because the solved value exceeded
        # ne_high_max.
        diag["ne(high)"] = f"clamped to {ne_high:.0f} cm^-3 (exceeded ne_high_max)"

    # log(U)
    _forced = (
        f", forced by logU_diagnostic={logU_diagnostic!r} (no fallback)"
        if logU_diagnostic is not None else ""
    )
    if logU is not None:
        if logU_diag == _LOGU_SUPPLIED:
            _err = ""
            if isinstance(logU_override_err, tuple):
                _err = f" (+{logU_override_err[1]:.2f} -{logU_override_err[0]:.2f})"
            elif logU_override_err is not None:
                _err = f" +/- {logU_override_err:.2f}"
            diag["log(U)"] = (
                f"supplied via logU_override -> log(U) = {logU:.2f}{_err}"
                "; no emission-line ratio was used, and the one value serves "
                "both the N/O (high) and C/O (intermediate) zones"
                + ("" if logU_override_err is not None else
                   "; no uncertainty given, so every draw uses this value and "
                   "the reported log(U) error is zero")
            )
        elif logU_diag == "N43":
            diag["log(U)"] = (
                f"N43 diagnostic (NIV] 1483,1486 / NIII] 1750) -> log(U) = {logU:.2f}"
                + _forced
            )
        elif logU_diag == "O32":
            _where = "the pinned logU_ne" if logU_ne is not None else "ne(high)"
            diag["log(U)"] = (
                f"O32 diagnostic ([OIII] 5007 / [OII] 3727) -> log(U) = {logU:.2f}"
                + _forced
                + (f"; O32 is density-sensitive and was evaluated at {_where}"
                   if logU_diagnostic == "O32" or logU_ne is not None else "")
            )
        elif logU_diag == "O32_ionic":
            diag["log(U)"] = (
                "log U_int from O32 via ionic O2+/O+ (zone densities; "
                f"Martinez+2025 App. C) -> log(U) = {logU:.2f}" + _forced
            )
    elif logU_diagnostic is not None:
        diag["log(U)"] = (
            f"not available ({logU_diagnostic} was forced via logU_diagnostic "
            "and is unavailable or outside its calibration range; no fallback "
            "to the other diagnostic was attempted)"
        )
    else:
        diag["log(U)"] = "not available (N43 and O32 diagnostics both unavailable)"

    # A pinned conversion density silently changes log(U), so say which
    # grid was used, what measured density was set aside, and what that
    # density would have given.  O32 is density-sensitive; the difference
    # is the whole reason for pinning, and is worth seeing.
    if logU_ne is not None:
        _ne_meas = ne_high if ne_high else ne_default
        _txt = (
            f"log(U) read off the n_e = {logU_ne:.0f} cm^-3 calibration grid "
            f"(logU_ne), not the measured ne(high) = {_ne_meas:.0f} cm^-3"
        )
        if logU is not None and logU_diag is not None and Z_Zsun is not None:
            _logU_meas, _ = _compute_logU(
                fluxes, Z_Zsun, _ne_meas, lock_diag=logU_diag, ionic=ionic,
            )
            if _logU_meas is not None and np.isfinite(_logU_meas):
                _txt += (
                    f"; at the measured density {logU_diag} gives "
                    f"{_logU_meas:.2f}, a shift of {logU - _logU_meas:+.2f} dex"
                )
        diag["log(U) density"] = _txt

    # Flag a log(U) that sits just past a calibration edge, and say what
    # the extrapolation actually costs on each ICF surface -- the only
    # thing that decides whether the result is usable.
    if is_logU_extrapolated(logU) and Z_Zsun is not None:
        _rep = logU_extrapolation_report(
            logU, Z_Zsun, ne_high if ne_high else ne_default,
        )
        _per_surface = ", ".join(
            f"{k} {v:+.3f}" for k, v in _rep["surfaces"].items()
            if np.isfinite(v)
        )
        diag["log(U) extrapolation"] = (
            f"log(U) = {_rep['logU']:.3f} is {_rep['overshoot']:.3f} dex past "
            f"the {_rep['edge']:+.1f} calibration edge "
            f"[{_LOG_U_VALID[0]:+.1f}, {_LOG_U_VALID[1]:+.1f}], within the "
            f"{LOG_U_EXTRAP_MARGIN:.2f} dex margin, so the ICF surfaces were "
            f"extrapolated rather than rejected. Cost, ICF(log U) vs "
            f"ICF(edge): {_per_surface} dex. Worst {_rep['worst']:.3f} dex "
            f"on {_rep['worst_surface']}. log(U) is the cubic axis of these "
            f"fits, so this grows fast -- treat anything past ~0.05 dex of "
            f"overshoot as uncalibrated"
        )

    # Flag a metallicity taken from the extrapolated strip below the
    # published Martinez+2025 grid, so the result records the extrapolation
    # rather than implying the object was calibrated.
    if is_Z_extrapolated(Z_Zsun):
        diag["Martinez calibration range"] = (
            f"Z/Zsun = {Z_Zsun:.3f} (12+log(O/H) = "
            f"{LOG_OH_SOLAR + np.log10(Z_Zsun):.3f}) is below the published "
            f"grid floor of {_Z_ZSUN_PUBLISHED[0]:.2f} "
            f"({LOG_OH_SOLAR + np.log10(_Z_ZSUN_PUBLISHED[0]):.3f}), so the "
            "log(U) and ICF surfaces are extrapolated. The surfaces are "
            "polynomials in linear Z/Zsun and flatten towards a constant as "
            "Z -> 0, so the cost is small: <= 0.05 dex on log(U) and "
            "<= 0.01 dex on N/O. Rejecting the object instead would bias it "
            "far harder, by truncating the metallicity posterior"
        )

    # N/O ICF
    if NO_icf_name is not None:
        diag["N/O ICF"] = _ICF_DESCRIPTIONS.get(
            NO_icf_name, f"{icf_method}: {NO_icf_name}"
        )
    elif icf_method is not None:
        diag["N/O ICF"] = "N/O could not be computed (no eligible ions)"

    # Which oxygen tracer served the N/O ICF.  Recorded only when it was
    # the rest-UV one, or when the tracer asked for was not the one used --
    # the default optical route is already implied by "N/O ICF" above.
    _no_tracer = totals.get("NO_oxygen_tracer")
    _no_tracer_reason = totals.get("NO_tracer_reason")
    if NO_icf_name is not None and _no_tracer == "uv":
        diag["N/O oxygen"] = (
            "O²⁺ from O III] 1661,1666 — an 85-180 Å baseline against "
            "NIII] 1750 / NIV] 1483,1486, so the ionic ratio is nearly "
            "reddening-free (-0.01 to +0.17 dex/mag, against +0.6-1.5 for "
            "[OIII] 5007), needs no Hβ, and barely moves with T_e (0.09 dex "
            "over 10,000-25,000 K, against 1.4)"
            + (f". Preferred because {_no_tracer_reason}"
               if _no_tracer_reason else "")
        )
    elif NO_icf_name is not None and _no_tracer_reason:
        diag["N/O oxygen"] = f"O²⁺ from [OIII] 5007 — {_no_tracer_reason}"

    # C/O method
    co_method = totals.get("CO_method")
    _co_reason = totals.get("CO_tracer_reason")
    if co_method == "martinez25":
        icf_val = totals.get("CO_icf_value", 1.0)
        diag["C/O"] = (
            f"Martinez (in prep.) ICF x C²⁺/O²⁺ — ICF = {icf_val:.3f}; "
            "C²⁺ from CIII] 1907,1909 and O²⁺ from [OIII] 5007, so this "
            "ratio spans the UV-to-optical baseline and carries the full "
            "reddening and cross-grating calibration (~0.6-1.3 dex/mag). "
            "See alt_results['CO_uv'] for the pure-UV alternative"
        )
    elif co_method == "martinez25_uv":
        icf_val = totals.get("CO_icf_value", 1.0)
        diag["C/O"] = (
            f"Martinez (in prep.) ICF x C²⁺/O²⁺ — ICF = {icf_val:.3f}; "
            "C²⁺ from CIII] 1907,1909 and O²⁺ from O III] 1661,1666, a "
            "~240 Å baseline, so the ratio is nearly reddening-free "
            "(~0.04 dex/mag) and needs neither Hβ nor the relative flux "
            "calibration between the UV and optical gratings"
            + (f". Preferred over [OIII] 5007 because {_co_reason}"
               if _co_reason else
               " (adopted because the optical O²⁺ route was unavailable)")
        )
    elif co_method == "direct_sum":
        diag["C/O"] = "direct sum (C⁺ + C²⁺ + C³⁺) / (O⁺ + O²⁺) — CII] detected"
    elif co_method == "garnett97_icf":
        icf_val = totals.get("CO_icf_value", 1.0)
        diag["C/O"] = (
            f"Garnett+1997 ICF × (C²⁺ + C³⁺) / O²⁺ — "
            f"ICF = O_total/O²⁺ = {icf_val:.3f}"
        )
    elif "C/O" not in (totals.get("_failures") or {}):
        pass  # C/O not attempted (no carbon lines)
    else:
        diag["C/O"] = totals.get("_failures", {}).get("C/O", "not computed")

    return diag


def _run_direct(
    fluxes: dict[str, float],
    errors: dict[str, float],
    Te_relation: str,
    n_mc: int,
    seed: int = 42,
    progress: bool = True,
    ne_high_max: float = 5e5,
    snr_ne: float = 3.0,
    snr_logU: float = 1.5,
    marginalize_logU: bool = True,
    icf_method: str = "auto",
    co_icf_method: str = "auto",
    snr_NO: float = 1.5,
    icf_tier: str | None = None,
    no_oxygen_tracer: str = "optical",
    logU_diagnostic: str | None = None,
    logU_ne: float | None = None,
    logU_override: float | None = None,
    logU_override_err: float | tuple[float, float] | None = None,
    continuum_rms_limits: dict[str, float] | None = None,
    niv_rejected: bool = False,
    ne_low_override: float | None = None,
    ne_mid_override: float | None = None,
    ne_high_override: float | None = None,
    z: float = 0.0,
    self_consistent_OIII: bool = False,
    self_consistent_ne_limits: bool = True,
    self_consistent_point: str = "intersection",
    snr_auroral: float = 3.0,
    oiii_coll_file: str | None = None,
    Av: float | None = None,
    Av_err: float | None = None,
    Av_prior: str = "gaussian",
    dust_law: str = "salim",
    dust_kwargs: dict | None = None,
) -> dict[str, Any]:
    """Run the direct T_e method following Berg+2025's 6-step procedure.

    With ``Av_err > 0`` (and ``Av`` set) every MC draw is re-corrected to
    its own A_V drawn from *Av_prior*: the input fluxes are corrected at
    ``Av``, so each draw is scaled by the correction for ``A_V,i - Av``.

    Steps: (1) multi-phase ne, (2) zone-appropriate Te, (3) ionic
    abundances, (4) O/H and Z/Zsun, (5) logU from N43 or O32,
    (6) Martinez+25 ICFs for N/O (fallback: Izotov+06).

    Parameters
    ----------
    fluxes : dict
        Dust-corrected fluxes.
    errors : dict
        Dust-corrected errors.
    Te_relation : str
        T_e-T_e relation (``"desi"`` or ``"classical"``).
    n_mc : int
        Number of MC iterations for error propagation.
    seed : int
        Random seed.
    progress : bool
        Show a ``tqdm`` progress bar (default ``True``).
    ne_high_max : float
        Maximum allowed n_e(high) in cm^-3 (default 5e5).
    snr_ne : float
        Minimum SNR for density-sensitive doublet members (default 3.0).
        Doublets failing this cut are skipped and the default density
        is used instead.
    snr_NO : float
        Minimum total-line SNR for each nitrogen ion when using
        ``icf_method="direct_sum"`` (default 1.5).  Ions whose
        contributing lines fall below this are excluded from the sum.
    logU_ne : float or None
        Pin the density (cm^-3) at which log(U) is derived, instead of
        the measured ``ne_high``.  See :func:`compute_abundances`.
    logU_override : float or None
        Supply log(U) directly instead of deriving it from a line ratio.
        See :func:`compute_abundances`.
    logU_override_err : float, tuple or None
        Uncertainty on it; each draw samples from this distribution.

    Returns
    -------
    dict
        Keys: OH, OH_err, NO, NO_err, Te_high, Te_low, ne, ne_low,
        ne_high, logU, icf_method, ionic, posteriors, etc.
    """
    from .direct import (
        NE_DEFAULT,
        Te_int_from_high,
        Te_low_from_high,
        compute_ionic_abundances,
        compute_total_abundances,
    )
    from .direct import NIII_MULTIPLET
    from .martinez25_icf import LOG_OH_SOLAR, _LOG_U_VALID

    # --- Steps 1-2: Multi-phase electron density + zone temperatures ---
    # Densities are solved at the fiducial 1.5e4 K, the zone temperatures
    # are derived from T_e(O++), and the densities are re-solved once at
    # those zone temperatures (n_e depends only weakly on T_e).  T_e(O++)
    # is evaluated at the O²⁺-zone density ne_Opp ([Ar IV] preferred, else
    # CIII] -> z-fallback).
    (
        ne_low, ne_mid, ne_high, ne_Opp,
        Te_high, Te_int, Te_low, _Te_diagnostic, ne_failures, _sc,
        ne_Opp_single,
    ) = _solve_densities_refined(
        fluxes, errors, z, Te_relation, snr_ne, ne_high_max, niv_rejected,
        ne_low_override=ne_low_override,
        ne_mid_override=ne_mid_override,
        ne_high_override=ne_high_override,
        self_consistent_OIII=self_consistent_OIII,
        self_consistent_ne_limits=self_consistent_ne_limits,
        self_consistent_point=self_consistent_point,
        snr_auroral=snr_auroral,
        oiii_coll_file=oiii_coll_file,
    )
    ne_OIII = ne_Opp
    if Te_high is None:
        _present = [
            n for n in ("OIII_4363", "OIII_1666")
            if fluxes.get(n, 0.0) > 0
        ]
        if _present and fluxes.get("OIII_5007", 0.0) > 0:
            raise ValueError(
                f"T_e(O++) could not be solved: {', '.join(_present)} present "
                f"but the ratio against [OIII] 5007 lies outside the physical "
                f"range. Usually a noisy or over-fit auroral line, or a dust "
                f"correction that has over-inflated the UV. Check the line fit."
            )
        raise ValueError(
            "Neither [OIII] 4363 nor O III] 1666 available for T_e computation."
        )
    if _Te_diagnostic == "1666":
        logger.info(
            "[OIII] 4363 not available; using O III] 1666/(5007+4959) "
            "for T_e(high) = %.0f K.", Te_high,
        )
    # --- Step 3: Ionic abundances with zone-appropriate ne and Te ---
    ionic = compute_ionic_abundances(
        fluxes, Te_high, Te_low, ne_low, ne_mid=ne_mid, ne_high=ne_high,
        Te_int=Te_int, ne_Opp=ne_Opp,
    )

    # --- Step 4: O/H and Z/Zsun ---
    OH = (ionic.get("O+/H+", 0.0) + ionic.get("O++/H+", 0.0))
    if OH > 0:
        OH_12 = 12.0 + np.log10(OH)
        Z_Zsun = 10.0 ** (OH_12 - LOG_OH_SOLAR)
    else:
        OH_12 = np.nan
        Z_Zsun = None

    # --- Step 5: Ionisation parameter ---
    logU = None
    logU_diag = None
    logU_co = None
    if logU_override is not None:
        # Supplied from outside (an SED or photoionisation fit): no
        # emission-line ratio is consulted at all, and the one value
        # serves both the high (N/O) and intermediate (C/O) zones.
        logU = float(logU_override)
        logU_co = logU
        logU_diag = _LOGU_SUPPLIED
    elif Z_Zsun is not None:
        logU, logU_diag = _compute_logU(
            fluxes, Z_Zsun, ne_high, errors=errors, snr_logU=snr_logU,
            lock_diag=logU_diagnostic, logU_ne=logU_ne, ionic=ionic,
        )
        # C/O ICF: recompute log U at the intermediate (C2+) zone density.
        # O32 changes most; N43 is re-evaluated at ne_mid too and moves
        # little at low N43 but appreciably near the upper calibration edge
        # (0.4-1.7 dex across 1e2-1e6 at log N43 = 0), and O32_ionic moves
        # by ~0.003 dex (kept for a uniform code path).  A pinned
        # logU_ne makes it a no-op for both, so skip it and let the one
        # log(U) serve both zones.
        logU_co = logU
        if logU_diag is not None and ne_mid is not None and logU_ne is None:
            logU_co, _ = _compute_logU(
                fluxes, Z_Zsun, ne_mid, errors=errors, snr_logU=snr_logU,
                lock_diag=logU_diag, ionic=ionic,
            )

    # --- Step 6: Total abundances with ICFs ---
    # SNR-gate nitrogen ions to avoid noise-dominated N/O.
    _gate_nitrogen_ions(ionic, fluxes, errors, snr_NO=snr_NO)

    # Compute 3σ upper limits for non-detected ions.
    ionic_upper_limits, ionic_ul_details = _compute_ionic_upper_limits(
        ionic, fluxes, errors, Te_high, Te_low, ne_low,
        _ne_mid_used(ne_mid, ne_Opp, ne_low),
        ne_high if ne_high is not None else ne_low,
        continuum_rms_limits=continuum_rms_limits,
        ne_Opp=ne_Opp, Te_int=Te_int,
    )

    # C/O tier 2 needs the pure-UV C2+/O2+, which depends on the fluxes and
    # the zone conditions rather than on the ionic abundances, so it is
    # measured here and handed to compute_total_abundances.
    _co_uv_raw = _compute_CppOpp_uv_raw(
        fluxes, Te_high, ne_Opp,
        Te_C=(Te_int if Te_int is not None else Te_high),
        ne_C=(ne_mid if ne_mid is not None else ne_Opp),
    ) if np.isfinite(Te_high) else None

    # The rest-UV N/O oxygen tracer needs the same inputs, with each nitrogen
    # ion kept in the zone compute_ionic_abundances puts it in.
    _no_uv_raw = _compute_N_Opp_uv_raw(
        fluxes, Te_high, ne_Opp,
        Te_Npp=(Te_int if Te_int is not None else Te_high),
        ne_Npp=(ne_mid if ne_mid is not None else ne_Opp),
        Te_Nppp=Te_high,
        ne_Nppp=(ne_high if ne_high is not None else ne_Opp),
    ) if np.isfinite(Te_high) and no_oxygen_tracer != "optical" else None

    totals = compute_total_abundances(
        ionic, logU=logU, Z_Zsun=Z_Zsun, ne=ne_high,
        icf_method=icf_method,
        co_icf_method=co_icf_method,
        co_logU=logU_co, co_ne=ne_mid,
        co_uv_ratio=_co_uv_raw[0] if _co_uv_raw else None,
        co_uv_note=_co_uv_raw[1] if _co_uv_raw else None,
        no_uv_ratios=_no_uv_raw[0] if _no_uv_raw else None,
        no_uv_note=_no_uv_raw[1] if _no_uv_raw else None,
        no_oxygen_tracer=no_oxygen_tracer,
        Av=Av,
        ionic_upper_limits=ionic_upper_limits,
        _lock_NO_icf=icf_tier,
    )

    NO = totals.get("N/O")
    NO_log = np.log10(NO) if NO is not None and NO > 0 else None

    SO = totals.get("S/O")
    SO_log = np.log10(SO) if SO is not None and SO > 0 else None

    NeO = totals.get("Ne/O")
    NeO_log = np.log10(NeO) if NeO is not None and NeO > 0 else None

    ArO = totals.get("Ar/O")
    ArO_log = np.log10(ArO) if ArO is not None and ArO > 0 else None

    CO = totals.get("C/O")
    CO_log = np.log10(CO) if CO is not None and CO > 0 else None

    icf_method = totals.get("icf_method")
    NO_icf_name = totals.get("NO_icf_name")
    NO_is_upper_limit = totals.pop("NO_is_upper_limit", False)
    failures = totals.pop("_failures", {})
    failures.update(ne_failures)
    NO_tiers = totals.pop("_NO_tiers", None)
    icf_values = totals.pop("_icf_values", None)

    # --- Build diagnostics dict ---
    diagnostics = _build_diagnostics(
        fluxes, Te_high, Te_relation, ne_low, ne_mid, ne_high,
        logU, logU_diag, icf_method, NO_icf_name, NE_DEFAULT,
        totals=totals, niv_rejected=niv_rejected,
        ne_Opp=ne_Opp, Te_int=Te_int, te_high_diag=_Te_diagnostic, z=z,
        sc=_sc, Z_Zsun=Z_Zsun, logU_diagnostic=logU_diagnostic,
        logU_ne=logU_ne, logU_override_err=logU_override_err, ionic=ionic,
        ne_failures=ne_failures,
    )

    # --- MC error propagation (all 6 steps per iteration) ---
    rng = np.random.default_rng(seed)
    # A supplied log(U) is drawn from its own stream so that giving it an
    # uncertainty cannot perturb the flux draws, and hence cannot move O/H
    # or T_e -- neither of which depends on log(U) in the first place.
    rng_logU = np.random.default_rng(seed + 1)
    OH_mc = []
    NO_mc = []
    CO_mc = []
    SO_mc = []
    NeO_mc = []
    ArO_mc = []
    Te_high_mc = []
    Te_low_mc = []
    CO_uv_mc: list[float] = []
    logU_mc_arr = []
    _oiii_uv_chk = _oiii_uv_doublet_check(fluxes, errors)
    _co_tier_pt = totals.get("CO_method")
    _co_icf_pt = (
        totals.get("CO_icf_value") if _co_tier_pt in _MARTINEZ_CO_TIERS else None
    )
    # Every draw uses the oxygen tracer the point estimate settled on, so a
    # resampled A_V cannot make the N/O posterior a mixture of two tracers.
    _no_tracer_pt = totals.get("NO_oxygen_tracer")
    # Collect per-tier N/O posteriors for uncertainty on each method.
    _tier_keys = [k for k in (NO_tiers or {}) if not k.startswith("_")]
    NO_tier_mc: dict[str, list[float]] = {k: [] for k in _tier_keys}

    # Resampling: keep drawing until n_mc in-bounds N/O draws are collected
    # (capped so an out-of-bounds object can't hang).  Only N/O is gated on
    # the Martinez+2025 bounds; O/H, Te and the other X/O ratios do not use
    # the Martinez ICF, so they are recorded for *every* drawn sample and
    # their posteriors therefore hold >= n_mc finite draws.
    # Per-draw A_V (least-squares input): A_lambda/A_V for each line.
    from .dust import _draw_Av, cardelli_extinction, salim_attenuation
    _resample_dust = (Av_err is not None and Av_err > 0 and Av is not None)
    Av_mc: list[float] | None = [] if _resample_dust else None
    _dust_kappa: dict[str, float] = {}
    if _resample_dust:
        for name in fluxes:
            wave = _LINE_WAVES.get(name)
            if wave is None:
                continue
            w = np.array([wave])
            _dust_kappa[name] = float(
                salim_attenuation(w, 1.0, **(dust_kwargs or {}))[0]
                if dust_law == "salim" else cardelli_extinction(w, 1.0)[0]
            )

    max_attempts = n_mc * _RESAMPLE_MAX_ATTEMPT_FACTOR
    attempts = 0
    n_collected = 0  # draws counted toward n_mc (in-bounds N/O or solver fail)
    n_logU_rejected = 0  # draws thrown away for an out-of-range log(U)
    _pbar = tqdm(total=n_mc, desc="Direct Te (MC)", disable=not progress)
    while n_collected < n_mc and attempts < max_attempts:
        attempts += 1
        mc_fluxes = {}
        for name in fluxes:
            if name in NIII_MULTIPLET:
                continue
            mc_fluxes[name] = rng.normal(fluxes[name], errors.get(name, 0.0))
            mc_fluxes[name] = max(mc_fluxes[name], 1e-50)
        # The N III] quintuplet members share one fitted flux (see
        # _summed_flux_err), so their errors are fully correlated: draw the
        # sum once and scale every member by the same factor.  Independent
        # draws shrank the N++ error by ~1.8x.
        _n3 = [n for n in NIII_MULTIPLET if n in fluxes]
        if _n3:
            _n3_sum, _n3_err = _summed_flux_err(_n3, fluxes, errors)
            if _n3_sum > 0:
                _scale = rng.normal(_n3_sum, _n3_err) / _n3_sum
                for name in _n3:
                    mc_fluxes[name] = max(fluxes[name] * _scale, 1e-50)
            else:
                for name in _n3:
                    mc_fluxes[name] = max(rng.normal(fluxes[name], errors.get(name, 0.0)), 1e-50)
        if _resample_dust:
            _Av_i = _draw_Av(rng, Av, Av_err, prior=Av_prior)
            Av_mc.append(_Av_i)
            for name, kap in _dust_kappa.items():
                if name in mc_fluxes:
                    mc_fluxes[name] *= 10.0 ** (0.4 * kap * (_Av_i - Av))

        try:
            # The other zones' densities are held fixed (varying them per
            # MC iteration adds noise without improving accuracy), but under
            # the self-consistent diagnostic n_e(O++) is solved jointly with
            # T_e for each draw.  Use the same Te diagnostic as the point
            # estimate so the posterior is never a mixture.
            Te_h, ne_Opp_i = _draw_Te_ne_OIII(
                _Te_diagnostic, mc_fluxes, ne_OIII,
                oiii_coll_file=oiii_coll_file,
            )
            Te_l = Te_low_from_high(Te_h, relation=Te_relation)
            Te_i = Te_int_from_high(Te_h, relation=Te_relation)
            ionic_mc = compute_ionic_abundances(
                mc_fluxes, Te_h, Te_l, ne_low, ne_mid=ne_mid, ne_high=ne_high,
                Te_int=Te_i, ne_Opp=ne_Opp_i,
            )
            # One evaluation, two uses: C/O tier 2 below, and the pure-UV
            # C/O reported alongside the adopted value.
            _cu_raw = _compute_CppOpp_uv_raw(
                mc_fluxes, Te_h, ne_Opp_i,
                Te_C=(Te_i if Te_i is not None else Te_h),
                ne_C=(ne_mid if ne_mid is not None else ne_Opp_i),
            )
            _cu = _apply_co_uv_icf(_cu_raw, _co_icf_pt)
            CO_uv_mc.append(_cu[0] if _cu is not None else np.nan)

            # Compute Z_Zsun for this MC iteration.
            oh_val = ionic_mc.get("O+/H+", 0.0) + ionic_mc.get("O++/H+", 0.0)
            if oh_val > 0:
                z_zsun_mc = 10.0 ** (12.0 + np.log10(oh_val) - LOG_OH_SOLAR)
            else:
                z_zsun_mc = Z_Zsun  # fallback to point estimate

            # Compute logU for this MC iteration.  If the O32/N43/Z inputs
            # or the resulting logU fall outside the Martinez+2025 bounds,
            # logU is set to NaN so the Martinez N/O ICF returns NaN for
            # this draw (it does not count toward n_mc).  O/H, Te and the
            # other ratios do not use logU and are still recorded below.
            # Pass original errors so the same SNR gating applies as
            # for the point estimate, and lock the diagnostic to the one
            # the point estimate selected so every draw uses N43 (or every
            # draw uses O32) — the posterior is never a silent mixture.
            # Resample log(U) for this draw so the reported logU posterior
            # carries its measurement uncertainty.  marginalize_logU sets
            # whether that scatter propagates into the ICF-based ratios: when
            # False the ICFs use the fixed point-estimate logU (the analogue
            # of a fixed A_V applied to every draw), so logU does not inflate
            # N/O — but logU still gets a reported error bar.
            logU_sample = logU
            no_in_bounds = True
            if logU_override is not None:
                logU_mc_val = _draw_logU(rng_logU, logU_override, logU_override_err)
            elif z_zsun_mc is not None and logU_diag is not None:
                logU_mc_val, _ = _compute_logU(
                    mc_fluxes, z_zsun_mc, ne_high, errors=errors,
                    snr_logU=snr_logU, lock_diag=logU_diag, logU_ne=logU_ne,
                    ionic=ionic_mc,
                )
            else:
                logU_mc_val = _NO_DRAW
            if logU_mc_val is not _NO_DRAW:
                if (logU_mc_val is not None and np.isfinite(logU_mc_val)
                        and _LOG_U_VALID[0] <= logU_mc_val <= _LOG_U_VALID[1]):
                    logU_sample = float(logU_mc_val)
                elif marginalize_logU:
                    # logU drives the ICF when marginalising: reject N/O for
                    # this out-of-range draw (O/H etc. still kept).
                    logU_sample = np.nan
                    no_in_bounds = False
                    n_logU_rejected += 1
            logU_icf = logU_sample if marginalize_logU else logU

            # C/O log U at the intermediate (C2+) zone density.
            logU_co_sample = logU_co
            if logU_override is not None:
                # One supplied value serves both zones, draw included.
                logU_co_sample = logU_sample
            elif (marginalize_logU and z_zsun_mc is not None
                    and logU_diag is not None and ne_mid is not None
                    and logU_ne is None):
                logU_co_mc, _ = _compute_logU(
                    mc_fluxes, z_zsun_mc, ne_mid, errors=errors,
                    snr_logU=snr_logU, lock_diag=logU_diag, ionic=ionic_mc,
                )
                if logU_co_mc is not None and np.isfinite(logU_co_mc):
                    logU_co_sample = float(logU_co_mc)
            elif (marginalize_logU and logU_mc_val is not _NO_DRAW
                    and (ne_mid is None or logU_ne is not None)):
                # No C2+-zone density (or a pinned one): the point estimate
                # uses the one log(U) for both zones, so this draw's log(U)
                # must serve C/O too, or C/O would ignore its scatter.
                if logU_mc_val is not None and np.isfinite(logU_mc_val):
                    logU_co_sample = float(logU_mc_val)
            logU_co_icf = logU_co_sample if marginalize_logU else logU_co

            Te_high_mc.append(Te_h)
            Te_low_mc.append(Te_l)
            logU_mc_arr.append(logU_sample if logU_sample is not None else np.nan)

            # Gate nitrogen ions using the *original* errors so the
            # same ions are included/excluded as in the point estimate.
            _gate_nitrogen_ions(ionic_mc, mc_fluxes, errors, snr_NO=snr_NO)

            # Only needed when the point estimate adopted the UV tracer, so
            # the default optical run costs no extra PyNEB evaluations.
            _nu_raw = _compute_N_Opp_uv_raw(
                mc_fluxes, Te_h, ne_Opp_i,
                Te_Npp=(Te_i if Te_i is not None else Te_h),
                ne_Npp=(ne_mid if ne_mid is not None else ne_Opp_i),
                Te_Nppp=Te_h,
                ne_Nppp=(ne_high if ne_high is not None else ne_Opp_i),
            ) if _no_tracer_pt == "uv" else None

            totals_mc = compute_total_abundances(
                ionic_mc, logU=logU_icf, Z_Zsun=z_zsun_mc, ne=ne_high,
                icf_method=icf_method,
                co_icf_method=co_icf_method,
                co_logU=logU_co_icf, co_ne=ne_mid,
                co_uv_ratio=_cu_raw[0] if _cu_raw else None,
                no_uv_ratios=_nu_raw[0] if _nu_raw else None,
                no_oxygen_tracer=no_oxygen_tracer,
                Av=Av,
                _lock_NO_icf=NO_icf_name,
                _lock_CO_tier=_co_tier_pt,
                _lock_NO_tracer=_no_tracer_pt,
            )

            oh_mc = totals_mc.get("O/H", np.nan)
            if np.isfinite(oh_mc) and oh_mc > 0:
                OH_mc.append(12.0 + np.log10(oh_mc))
            else:
                OH_mc.append(np.nan)

            no_mc = totals_mc.get("N/O", np.nan)
            if no_mc is not None and np.isfinite(no_mc) and no_mc > 0:
                NO_mc.append(np.log10(no_mc))
            else:
                NO_mc.append(np.nan)

            co_mc = totals_mc.get("C/O", np.nan)
            if co_mc is not None and np.isfinite(co_mc) and co_mc > 0:
                CO_mc.append(np.log10(co_mc))
            else:
                CO_mc.append(np.nan)

            so_mc = totals_mc.get("S/O", np.nan)
            if so_mc is not None and np.isfinite(so_mc) and so_mc > 0:
                SO_mc.append(np.log10(so_mc))
            else:
                SO_mc.append(np.nan)

            neo_mc = totals_mc.get("Ne/O", np.nan)
            if neo_mc is not None and np.isfinite(neo_mc) and neo_mc > 0:
                NeO_mc.append(np.log10(neo_mc))
            else:
                NeO_mc.append(np.nan)

            aro_mc = totals_mc.get("Ar/O", np.nan)
            if aro_mc is not None and np.isfinite(aro_mc) and aro_mc > 0:
                ArO_mc.append(np.log10(aro_mc))
            else:
                ArO_mc.append(np.nan)

            # Collect per-tier N/O values.
            mc_tiers = totals_mc.get("_NO_tiers", {})
            for k in _tier_keys:
                val = mc_tiers.get(k, np.nan)
                NO_tier_mc[k].append(val if np.isfinite(val) else np.nan)
            # Only in-bounds draws count toward the N/O target; out-of-bounds
            # draws keep their (finite) O/H etc. but trigger another draw.
            if no_in_bounds:
                n_collected += 1
                _pbar.update(1)
        except (ValueError, RuntimeError):
            # Non-rejection failure (e.g. Te could not be solved): record
            # NaN for this draw.  It counts toward n_mc (re-drawing can't fix
            # it) and is excluded by nanmedian/nanstd.
            OH_mc.append(np.nan)
            NO_mc.append(np.nan)
            CO_mc.append(np.nan)
            SO_mc.append(np.nan)
            NeO_mc.append(np.nan)
            ArO_mc.append(np.nan)
            Te_high_mc.append(np.nan)
            Te_low_mc.append(np.nan)
            logU_mc_arr.append(np.nan)
            for k in _tier_keys:
                NO_tier_mc[k].append(np.nan)
            n_collected += 1
            _pbar.update(1)
    _pbar.close()

    # Warn if the attempt cap was hit before n_mc in-bounds N/O draws were
    # collected (object centred outside the Martinez+2025 bounds).  O/H and
    # the other non-Martinez ratios are unaffected and remain fully sampled.
    if n_collected < n_mc:
        logger.warning(
            "Direct Te MC: collected only %d/%d in-bounds N/O draws after "
            "%d attempts; N/O inputs repeatedly outside Martinez+2025 "
            "bounds. N/O is under-sampled (O/H and other ratios unaffected).",
            n_collected, n_mc, attempts,
        )

    OH_mc = np.array(OH_mc)
    NO_mc = np.array(NO_mc)
    CO_mc = np.array(CO_mc)
    SO_mc = np.array(SO_mc)
    NeO_mc = np.array(NeO_mc)
    ArO_mc = np.array(ArO_mc)

    OH_med_mc = float(np.nanmedian(OH_mc)) if np.any(np.isfinite(OH_mc)) else OH_12
    OH_err = float(np.nanstd(OH_mc)) if np.any(np.isfinite(OH_mc)) else np.nan
    NO_med_mc = float(np.nanmedian(NO_mc)) if np.any(np.isfinite(NO_mc)) else NO_log
    NO_err = float(np.nanstd(NO_mc)) if np.any(np.isfinite(NO_mc)) else None
    CO_med_mc = float(np.nanmedian(CO_mc)) if np.any(np.isfinite(CO_mc)) else CO_log
    CO_err = float(np.nanstd(CO_mc)) if np.any(np.isfinite(CO_mc)) else None
    SO_med_mc = float(np.nanmedian(SO_mc)) if np.any(np.isfinite(SO_mc)) else SO_log
    SO_err = float(np.nanstd(SO_mc)) if np.any(np.isfinite(SO_mc)) else None
    NeO_med_mc = float(np.nanmedian(NeO_mc)) if np.any(np.isfinite(NeO_mc)) else NeO_log
    NeO_err = float(np.nanstd(NeO_mc)) if np.any(np.isfinite(NeO_mc)) else None
    ArO_med_mc = float(np.nanmedian(ArO_mc)) if np.any(np.isfinite(ArO_mc)) else ArO_log
    ArO_err = float(np.nanstd(ArO_mc)) if np.any(np.isfinite(ArO_mc)) else None
    Te_high_mc = np.array(Te_high_mc)
    Te_low_mc = np.array(Te_low_mc)
    logU_mc_arr = np.array(logU_mc_arr)
    Te_high_err = float(np.nanstd(Te_high_mc)) if np.any(np.isfinite(Te_high_mc)) else None
    Te_low_err = float(np.nanstd(Te_low_mc)) if np.any(np.isfinite(Te_low_mc)) else None
    logU_err = float(np.nanstd(logU_mc_arr)) if np.any(np.isfinite(logU_mc_arr)) else None

    # Replace per-tier point estimates with MC medians and attach errors.
    if NO_tiers:
        for k in _tier_keys:
            arr = np.array(NO_tier_mc[k])
            if np.any(np.isfinite(arr)):
                med = float(np.nanmedian(arr))
                NO_tiers[k] = med
                NO_tiers[f"_err_{k}"] = float(np.nanstd(arr))

    # Out-of-range draws are silently *re-drawn*, which truncates the log(U)
    # distribution and biases every ICF ratio that depends on it.  With a
    # supplied error bar straddling a calibration edge that can be most of
    # the posterior, so say how much was thrown away.
    if n_logU_rejected > 0 and attempts > 0:
        diagnostics["log(U) draws rejected"] = _logU_rejection_note(
            n_logU_rejected, attempts, logU_diag,
        )

    # --- Single-ratio T_e diagnostics, reported alongside the adopted one ---
    _alt_single, _alt_diag = _single_ratio_alternatives(
        fluxes, _Te_diagnostic, ne_Opp_single, ne_low, ne_mid, ne_high,
        Te_relation,
    )
    diagnostics.update(_alt_diag)

    # --- Pure-UV C/O, reported alongside the adopted C/O ---
    _co_icf = (
        totals.get("CO_icf_value")
        if totals.get("CO_method") in _MARTINEZ_CO_TIERS else None
    )
    _co_uv = _compute_CO_uv(fluxes, Te_high, ne_Opp, _co_icf,
                            Te_C=(Te_int if Te_int is not None else Te_high),
                            ne_C=(ne_mid if ne_mid is not None else ne_Opp))
    _co_uv_err = None
    if _co_uv is not None:
        arr = np.array(CO_uv_mc, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size > 10:
            q = np.percentile(arr, [16, 50, 84])
            _co_uv = (float(q[1]), _co_uv[1])
            _co_uv_err = (float(q[1] - q[0]), float(q[2] - q[1]))
        diagnostics["C/O (UV only)"] = (
            f"C III] 1907+1909 / O III] 1661+1666 at T_e = {Te_high:.0f} K, "
            f"n_e = {ne_Opp:.0f} cm^-3 -> log(C/O) = {_co_uv[0]:+.3f} "
            f"({_co_uv[1]}). Reddening leverage ~0.04 dex/mag against ~0.6-1.3 "
            f"for the C III]-vs-[OIII] 5007 pairing, and no Hbeta needed"
        )
    if _oiii_uv_chk is not None:
        diagnostics["O III] 1661/1666"] = _oiii_uv_chk["message"] + (
            " — fixed branching ratio, so a departure is a measurement problem"
        )

    return {
        "OH": OH_med_mc,
        "OH_err": OH_err,
        "NO": NO_med_mc,
        "NO_err": NO_err,
        "CO": CO_med_mc,
        "CO_err": CO_err,
        "Te_high": Te_high,
        "Te_high_err": Te_high_err,
        "Te_mid": Te_int,
        "Te_mid_err": (
            0.83 * Te_high_err
            if (Te_int is not None and Te_high_err is not None) else None
        ),
        "Te_low": Te_low,
        "Te_low_err": Te_low_err,
        "ne": ne_low,
        "ne_low": ne_low,
        "ne_mid": ne_mid,
        "ne_high": ne_high,
        "ne_Opp": ne_Opp,
        "ne_Opp_single": ne_Opp_single,
        "ne_Opp_err": (
            _sc.ne_err if (_sc is not None and _Te_diagnostic == "self_consistent")
            else None
        ),
        "ne_Opp_is_upper_limit": bool(_sc is not None and _sc.ne_is_upper_limit),
        "Te_diagnostic": _Te_diagnostic,
        "selfconsistent_OIII": _sc,
        "alt_single_ratio": _alt_single or None,
        "CO_uv": _co_uv[0] if _co_uv is not None else None,
        "CO_uv_err": _co_uv_err,
        "CO_uv_note": _co_uv[1] if _co_uv is not None else None,
        "oiii_uv_doublet": _oiii_uv_chk,
        "logU": logU,
        "logU_err": logU_err,
        "icf_method": icf_method,
        "NO_icf_name": NO_icf_name,
        "NO_oxygen_tracer": _no_tracer_pt,
        "ionic": ionic,
        "ionic_upper_limits": ionic_upper_limits if ionic_upper_limits else None,
        "ionic_ul_details": ionic_ul_details if ionic_ul_details else None,
        "OH_posterior": OH_mc,
        "NO_posterior": NO_mc,
        "CO_posterior": CO_mc,
        "SO": SO_med_mc,
        "SO_err": SO_err,
        "NeO": NeO_med_mc,
        "NeO_err": NeO_err,
        "ArO": ArO_med_mc,
        "ArO_err": ArO_err,
        "diagnostics": diagnostics,
        "failures": failures if failures else None,
        "NO_tiers": NO_tiers,
        "icf_values": icf_values,
        "NO_is_upper_limit": NO_is_upper_limit,
        "Av_posterior": np.array(Av_mc) if Av_mc is not None else None,
    }


def _dust_correct_sample(
    sample: dict[str, float],
    Av: float,
    dust_law: str,
    dust_kwargs: dict,
) -> dict[str, float]:
    """Dust-correct a single flux sample in-place.

    Parameters
    ----------
    sample : dict
        ``{line_name: flux}`` — modified in place and returned.
    Av : float
        V-band attenuation for this draw.
    dust_law : str
        ``"salim"`` or ``"cardelli"``.
    dust_kwargs : dict
        Extra keyword arguments for the dust law.

    Returns
    -------
    dict
        The same dict with fluxes multiplied by dust correction factors.
    """
    from .dust import salim_attenuation, cardelli_extinction

    if Av <= 0:
        return sample
    for name in list(sample.keys()):
        wave = _LINE_WAVES.get(name)
        if wave is None:
            continue
        wave_arr = np.array([wave])
        if dust_law == "salim":
            A_lam = salim_attenuation(wave_arr, Av, **dust_kwargs)[0]
        else:
            A_lam = cardelli_extinction(wave_arr, Av)[0]
        sample[name] = sample[name] * 10.0 ** (0.4 * A_lam)
    return sample


def _run_direct_mcmc(
    posteriors: dict[str, np.ndarray],
    Te_relation: str,
    n_posterior: int = 1000,
    progress: bool = True,
    seed: int = 42,
    ne_high_max: float = 5e5,
    snr_ne: float = 3.0,
    snr_logU: float = 1.5,
    marginalize_logU: bool = True,
    icf_method: str = "auto",
    co_icf_method: str = "auto",
    snr_NO: float = 1.5,
    icf_tier: str | None = None,
    no_oxygen_tracer: str = "optical",
    logU_diagnostic: str | None = None,
    logU_ne: float | None = None,
    logU_override: float | None = None,
    logU_override_err: float | tuple[float, float] | None = None,
    continuum_rms_limits: dict[str, float] | None = None,
    niv_rejected: bool = False,
    ne_low_override: float | None = None,
    ne_mid_override: float | None = None,
    ne_high_override: float | None = None,
    z: float = 0.0,
    self_consistent_OIII: bool = False,
    self_consistent_ne_limits: bool = True,
    self_consistent_point: str = "intersection",
    snr_auroral: float = 3.0,
    oiii_coll_file: str | None = None,
    # Per-draw dust resampling (when Av_err is set).
    Av: float | None = None,
    Av_err: float | None = None,
    Av_prior: str = "gaussian",
    dust_law: str = "salim",
    dust_kwargs: dict | None = None,
) -> dict[str, Any]:
    """Run the direct T_e method on MCMC posterior samples.

    Follows Berg+2025's 6-step procedure for each posterior sample.

    Parameters
    ----------
    posteriors : dict
        ``{line_name: flux_posterior_array}``.  When *Av_err* is set
        these must be **observed** (un-dust-corrected) fluxes; the
        function draws A_V per iteration and applies dust correction
        internally.  When *Av_err* is ``None``, posteriors are assumed
        to be already dust-corrected (legacy behaviour).
    Te_relation : str
        T_e-T_e relation.
    n_posterior : int
        Maximum number of posterior samples to use (default 1000).
        If the posterior is longer, a random subsample is drawn.
    progress : bool
        Show a ``tqdm`` progress bar (default ``True``).
    seed : int
        Random seed for subsampling (default 42).
    ne_high_max : float
        Maximum allowed n_e(high) in cm^-3 (default 5e5).
    snr_ne : float
        Minimum SNR for density-sensitive doublet members (default 3.0).
        SNR is computed from the median/std of the posterior for each
        doublet member.
    icf_method : str
        ICF scheme: ``"auto"``, ``"izotov06"``, ``"martinez25"``, or
        ``"direct_sum"`` (sum detected N ions; Topping+2024).
    snr_NO : float
        Minimum total-line SNR for each nitrogen ion when using
        ``icf_method="direct_sum"`` (default 2.0).
    logU_ne : float or None
        Pin the density (cm^-3) at which log(U) is derived, instead of
        the measured ``ne_high``.  See :func:`compute_abundances`.
    logU_override : float or None
        Supply log(U) directly instead of deriving it from a line ratio.
        See :func:`compute_abundances`.
    logU_override_err : float, tuple or None
        Uncertainty on it; each draw samples from this distribution.
    Av : float or None
        Central A_V value for per-draw resampling.
    Av_err : float or None
        A_V uncertainty; triggers per-draw dust resampling when set.
    Av_prior : str
        ``"gaussian"`` or ``"uniform"``.
    dust_law : str
        ``"salim"`` or ``"cardelli"``.
    dust_kwargs : dict or None
        Extra keyword arguments for the dust law.

    Returns
    -------
    dict
        Same keys as :func:`_run_direct`.
    """
    from .direct import (
        NE_DEFAULT,
        Te_int_from_high,
        Te_low_from_high,
        compute_ionic_abundances,
        compute_total_abundances,
    )
    from .martinez25_icf import LOG_OH_SOLAR, _LOG_U_VALID

    from .dust import _draw_Av

    _resample_dust = (Av_err is not None and Av_err > 0 and Av is not None)
    _dk = dust_kwargs or {}

    # Resampling over the full posterior pool: scan members in a shuffled
    # order until `n_samples` in-bounds N/O draws are collected (or the pool
    # is exhausted).  Only N/O is gated on the Martinez+2025 bounds; O/H, Te
    # and the other X/O ratios do not use the Martinez ICF, so they are
    # recorded for *every* scanned sample.  Their posteriors therefore hold
    # >= n_samples finite draws while N/O holds n_samples in-bounds draws.
    n_total = min(len(v) for v in posteriors.values())
    rng = np.random.default_rng(seed)
    # Own stream, so a supplied log(U) uncertainty cannot shift the
    # posterior scan order or the per-draw dust resampling.
    rng_logU = np.random.default_rng(seed + 1)
    n_samples = n_posterior if (n_posterior > 0 and n_total > n_posterior) else n_total
    scan_order = rng.permutation(n_total)
    max_scan = n_samples * _RESAMPLE_MAX_ATTEMPT_FACTOR

    OH_post = []
    NO_post = []
    CO_post = []
    SO_post = []
    NeO_post = []
    ArO_post = []
    Te_high_post = []
    Te_low_post = []
    CO_uv_post: list[float] = []
    logU_post = []
    Av_post = [] if _resample_dust else None

    # Compute medians and errors for the point estimate and multi-phase ne.
    # When resampling dust, posteriors are raw (observed); dust-correct
    # the medians with the central A_V for the point estimate.
    med_fluxes = {name: float(np.median(post)) for name, post in posteriors.items()}
    med_errors = {name: float(np.std(post)) for name, post in posteriors.items()}
    if _resample_dust:
        med_fluxes = _dust_correct_sample(dict(med_fluxes), Av, dust_law, _dk)

    # Steps 1-2: zone densities + temperatures with one refinement pass.
    # T_e(O++) is solved at the O²⁺-zone density ne_Opp ([Ar IV] preferred,
    # else CIII] -> z-fallback).
    try:
        (
            ne_low, ne_mid, ne_high, ne_Opp,
            Te_high_pt, Te_int_pt, Te_low_pt, _Te_diagnostic, ne_failures, _sc,
            ne_Opp_single,
        ) = _solve_densities_refined(
            med_fluxes, med_errors, z, Te_relation, snr_ne, ne_high_max,
            niv_rejected,
            ne_low_override=ne_low_override,
            ne_mid_override=ne_mid_override,
            ne_high_override=ne_high_override,
            self_consistent_OIII=self_consistent_OIII,
            self_consistent_ne_limits=self_consistent_ne_limits,
            self_consistent_point=self_consistent_point,
            snr_auroral=snr_auroral,
            oiii_coll_file=oiii_coll_file,
        )
        if Te_high_pt is None:
            Te_high_pt = np.nan
            Te_low_pt = np.nan
            Te_int_pt = None
        elif _Te_diagnostic == "1666":
            logger.info(
                "[OIII] 4363 not available; using O III] 1666 for T_e(high) = %.0f K.",
                Te_high_pt,
            )
    except ValueError:
        # PyNEB could not solve the (present) auroral ratio at the medians.
        _sc = None
        ne_low, ne_mid, ne_high, ne_Opp, ne_failures = _compute_multi_ne(
            med_fluxes, errors=med_errors, snr_ne=snr_ne,
            ne_high_max=ne_high_max, niv_density_invalid=niv_rejected, z=z,
        )
        if ne_low_override is not None:
            ne_low = ne_low_override
        if ne_mid_override is not None:
            ne_mid = ne_mid_override
            ne_Opp = ne_mid_override
        if ne_high_override is not None:
            ne_high = ne_high_override
        Te_high_pt = np.nan
        Te_low_pt = np.nan
        Te_int_pt = None
        _Te_diagnostic = None
        ne_Opp_single = ne_Opp

    ne_OIII = ne_Opp

    ionic_pt = compute_ionic_abundances(
        med_fluxes, Te_high_pt, Te_low_pt, ne_low, ne_mid=ne_mid,
        ne_high=ne_high, Te_int=Te_int_pt, ne_Opp=ne_Opp,
    ) if np.isfinite(Te_high_pt) else {}

    OH_pt = ionic_pt.get("O+/H+", 0.0) + ionic_pt.get("O++/H+", 0.0)
    Z_Zsun_pt = 10.0 ** (12.0 + np.log10(OH_pt) - LOG_OH_SOLAR) if OH_pt > 0 else None
    logU_pt = None
    logU_diag = None
    logU_co_pt = None
    if logU_override is not None:
        logU_pt = float(logU_override)
        logU_co_pt = logU_pt
        logU_diag = _LOGU_SUPPLIED
    elif Z_Zsun_pt is not None:
        logU_pt, logU_diag = _compute_logU(
            med_fluxes, Z_Zsun_pt, ne_high, errors=med_errors,
            snr_logU=snr_logU, lock_diag=logU_diagnostic, logU_ne=logU_ne,
            ionic=ionic_pt,
        )
        # C/O ICF: log U at the intermediate (C2+) zone density.  A
        # pinned logU_ne makes this a no-op, so skip it.
        logU_co_pt = logU_pt
        if logU_diag is not None and ne_mid is not None and logU_ne is None:
            logU_co_pt, _ = _compute_logU(
                med_fluxes, Z_Zsun_pt, ne_mid, errors=med_errors,
                snr_logU=snr_logU, lock_diag=logU_diag, ionic=ionic_pt,
            )

    if ionic_pt:
        _gate_nitrogen_ions(ionic_pt, med_fluxes, med_errors, snr_NO=snr_NO)

    # Compute 3σ upper limits for non-detected ions.
    ionic_upper_limits, ionic_ul_details = {}, {}
    if ionic_pt and np.isfinite(Te_high_pt) and np.isfinite(Te_low_pt):
        ionic_upper_limits, ionic_ul_details = _compute_ionic_upper_limits(
            ionic_pt, med_fluxes, med_errors, Te_high_pt, Te_low_pt, ne_low,
            _ne_mid_used(ne_mid, ne_Opp, ne_low),
            ne_high if ne_high is not None else ne_low,
            continuum_rms_limits=continuum_rms_limits,
            ne_Opp=ne_Opp, Te_int=Te_int_pt,
        )

    # C/O tier 2 needs the pure-UV C2+/O2+, which depends on the fluxes and
    # the zone conditions rather than on the ionic abundances, so it is
    # measured here and handed to compute_total_abundances.
    _co_uv_raw_pt = _compute_CppOpp_uv_raw(
        med_fluxes, Te_high_pt, ne_Opp,
        Te_C=(Te_int_pt if Te_int_pt is not None else Te_high_pt),
        ne_C=(ne_mid if ne_mid is not None else ne_Opp),
    ) if np.isfinite(Te_high_pt) else None

    # The rest-UV N/O oxygen tracer, each nitrogen ion in its own zone.
    _no_uv_raw_pt = _compute_N_Opp_uv_raw(
        med_fluxes, Te_high_pt, ne_Opp,
        Te_Npp=(Te_int_pt if Te_int_pt is not None else Te_high_pt),
        ne_Npp=(ne_mid if ne_mid is not None else ne_Opp),
        Te_Nppp=Te_high_pt,
        ne_Nppp=(ne_high if ne_high is not None else ne_Opp),
    ) if np.isfinite(Te_high_pt) and no_oxygen_tracer != "optical" else None

    totals_pt = compute_total_abundances(
        ionic_pt, logU=logU_pt, Z_Zsun=Z_Zsun_pt, ne=ne_high,
        icf_method=icf_method,
        co_icf_method=co_icf_method,
        co_logU=logU_co_pt, co_ne=ne_mid,
        co_uv_ratio=_co_uv_raw_pt[0] if _co_uv_raw_pt else None,
        co_uv_note=_co_uv_raw_pt[1] if _co_uv_raw_pt else None,
        no_uv_ratios=_no_uv_raw_pt[0] if _no_uv_raw_pt else None,
        no_uv_note=_no_uv_raw_pt[1] if _no_uv_raw_pt else None,
        no_oxygen_tracer=no_oxygen_tracer,
        Av=Av,
        ionic_upper_limits=ionic_upper_limits,
        _lock_NO_icf=icf_tier,
    ) if ionic_pt else {}
    icf_method = totals_pt.get("icf_method")
    NO_icf_name = totals_pt.get("NO_icf_name")
    NO_is_upper_limit = totals_pt.pop("NO_is_upper_limit", False)
    failures = totals_pt.pop("_failures", {})
    failures.update(ne_failures)
    NO_tiers = totals_pt.pop("_NO_tiers", None)
    icf_values = totals_pt.pop("_icf_values", None)
    # Collect per-tier N/O posteriors for uncertainty on each method.
    _tier_keys = [k for k in (NO_tiers or {}) if not k.startswith("_")]
    NO_tier_post: dict[str, list[float]] = {k: [] for k in _tier_keys}

    _oiii_uv_chk = _oiii_uv_doublet_check(med_fluxes, med_errors)
    _co_tier_pt = totals_pt.get("CO_method")
    _co_icf_pt = (
        totals_pt.get("CO_icf_value")
        if _co_tier_pt in _MARTINEZ_CO_TIERS else None
    )
    # Every draw uses the oxygen tracer the point estimate settled on.
    _no_tracer_pt = totals_pt.get("NO_oxygen_tracer")

    n_collected = 0  # scanned draws counted toward n_samples (in-bounds N/O
    #                  or solver failure); out-of-bounds draws keep O/H etc.
    n_logU_rejected = 0  # draws thrown away for an out-of-range log(U)
    scanned = 0
    _pbar = tqdm(total=n_samples, desc="Direct Te (posterior)", disable=not progress)
    for src_i in scan_order:
        if n_collected >= n_samples or scanned >= max_scan:
            break
        scanned += 1
        sample = {name: max(float(post[src_i]), 1e-50) for name, post in posteriors.items()}

        # Per-draw dust correction: draw A_V and correct this sample.
        if _resample_dust:
            Av_draw = _draw_Av(rng, Av, Av_err, prior=Av_prior)
            Av_post.append(Av_draw)
            sample = _dust_correct_sample(sample, Av_draw, dust_law, _dk)

        try:
            Te_h, ne_Opp_i = _draw_Te_ne_OIII(
                _Te_diagnostic, sample, ne_OIII,
                oiii_coll_file=oiii_coll_file,
            )
            Te_l = Te_low_from_high(Te_h, relation=Te_relation)
            Te_i = Te_int_from_high(Te_h, relation=Te_relation)
            ionic_i = compute_ionic_abundances(
                sample, Te_h, Te_l, ne_low, ne_mid=ne_mid, ne_high=ne_high,
                Te_int=Te_i, ne_Opp=ne_Opp_i,
            )
            # One evaluation, two uses: C/O tier 2 below, and the pure-UV
            # C/O reported alongside the adopted value.
            _cu_raw = _compute_CppOpp_uv_raw(
                sample, Te_h, ne_Opp_i,
                Te_C=(Te_i if Te_i is not None else Te_h),
                ne_C=(ne_mid if ne_mid is not None else ne_Opp_i),
            )
            _cu = _apply_co_uv_icf(_cu_raw, _co_icf_pt)
            CO_uv_post.append(_cu[0] if _cu is not None else np.nan)

            # Only needed when the point estimate adopted the UV tracer.
            _nu_raw = _compute_N_Opp_uv_raw(
                sample, Te_h, ne_Opp_i,
                Te_Npp=(Te_i if Te_i is not None else Te_h),
                ne_Npp=(ne_mid if ne_mid is not None else ne_Opp_i),
                Te_Nppp=Te_h,
                ne_Nppp=(ne_high if ne_high is not None else ne_Opp_i),
            ) if _no_tracer_pt == "uv" else None

            # Z_Zsun for this sample.
            oh_val = ionic_i.get("O+/H+", 0.0) + ionic_i.get("O++/H+", 0.0)
            z_zsun_i = 10.0 ** (12.0 + np.log10(oh_val) - LOG_OH_SOLAR) if oh_val > 0 else Z_Zsun_pt

            # logU for this sample.  If the O32/N43/Z inputs or the resulting
            # logU fall outside the Martinez+2025 bounds, logU is set to NaN
            # so the Martinez N/O ICF returns NaN (this draw does not count
            # toward n_posterior); O/H, Te and the other ratios do not use
            # logU and are still recorded.
            # Pass med_errors so the same SNR gating applies as for the
            # point estimate, and lock the diagnostic to the one the point
            # estimate selected so every draw stays on N43 (or every draw
            # on O32) — the log(U) posterior is never a silent mixture.
            # Resample log(U) so the reported logU posterior carries its
            # measurement uncertainty.  marginalize_logU controls whether
            # that scatter propagates into the ICF ratios: when False the
            # ICFs use the fixed point-estimate logU (the analogue of a fixed
            # A_V applied to every draw), so logU does not inflate N/O — but
            # logU still gets a reported error bar.
            logU_sample = logU_pt
            no_in_bounds = True
            if logU_override is not None:
                logU_val = _draw_logU(rng_logU, logU_override, logU_override_err)
            elif z_zsun_i is not None and logU_diag is not None:
                logU_val, _ = _compute_logU(
                    sample, z_zsun_i, ne_high, errors=med_errors,
                    snr_logU=snr_logU, lock_diag=logU_diag, logU_ne=logU_ne,
                    ionic=ionic_i,
                )
            else:
                logU_val = _NO_DRAW
            if logU_val is not _NO_DRAW:
                if (logU_val is not None and np.isfinite(logU_val)
                        and _LOG_U_VALID[0] <= logU_val <= _LOG_U_VALID[1]):
                    logU_sample = float(logU_val)
                elif marginalize_logU:
                    logU_sample = np.nan
                    no_in_bounds = False
                    n_logU_rejected += 1
            logU_icf = logU_sample if marginalize_logU else logU_pt

            # C/O log U at the intermediate (C2+) zone density.
            logU_co_sample = logU_co_pt
            if logU_override is not None:
                logU_co_sample = logU_sample
            elif (marginalize_logU and z_zsun_i is not None
                    and logU_diag is not None and ne_mid is not None
                    and logU_ne is None):
                logU_co_val, _ = _compute_logU(
                    sample, z_zsun_i, ne_mid, errors=med_errors,
                    snr_logU=snr_logU, lock_diag=logU_diag, ionic=ionic_i,
                )
                if logU_co_val is not None and np.isfinite(logU_co_val):
                    logU_co_sample = float(logU_co_val)
            elif (marginalize_logU and logU_val is not _NO_DRAW
                    and (ne_mid is None or logU_ne is not None)):
                # No C2+-zone density (or a pinned one): the point estimate
                # uses the one log(U) for both zones, so this draw's log(U)
                # must serve C/O too, or C/O would ignore its scatter.
                if logU_val is not None and np.isfinite(logU_val):
                    logU_co_sample = float(logU_val)
            logU_co_icf = logU_co_sample if marginalize_logU else logU_co_pt

            Te_high_post.append(Te_h)
            Te_low_post.append(Te_l)
            logU_post.append(logU_sample if logU_sample is not None else np.nan)

            # Gate nitrogen ions using median errors (same ions as
            # point estimate to prevent tier-switching across samples).
            _gate_nitrogen_ions(ionic_i, sample, med_errors, snr_NO=snr_NO)

            totals_i = compute_total_abundances(
                ionic_i, logU=logU_icf, Z_Zsun=z_zsun_i, ne=ne_high,
                icf_method=icf_method,
                co_icf_method=co_icf_method,
                co_logU=logU_co_icf, co_ne=ne_mid,
                co_uv_ratio=_cu_raw[0] if _cu_raw else None,
                no_uv_ratios=_nu_raw[0] if _nu_raw else None,
                no_oxygen_tracer=no_oxygen_tracer,
                # The point estimate's A_V, not this draw's: the tier is
                # locked below, so a resampled A_V must not re-order tiers.
                Av=Av,
                _lock_NO_icf=NO_icf_name,
                _lock_CO_tier=_co_tier_pt,
                _lock_NO_tracer=_no_tracer_pt,
            )

            oh = totals_i.get("O/H", np.nan)
            OH_post.append(12.0 + _log10_or_nan(oh))
            NO_post.append(_log10_or_nan(totals_i.get("N/O", np.nan)))
            CO_post.append(_log10_or_nan(totals_i.get("C/O", np.nan)))
            SO_post.append(_log10_or_nan(totals_i.get("S/O", np.nan)))
            NeO_post.append(_log10_or_nan(totals_i.get("Ne/O", np.nan)))
            ArO_post.append(_log10_or_nan(totals_i.get("Ar/O", np.nan)))

            # Collect per-tier N/O values.
            mc_tiers = totals_i.get("_NO_tiers", {})
            for k in _tier_keys:
                val = mc_tiers.get(k, np.nan)
                NO_tier_post[k].append(val if np.isfinite(val) else np.nan)

            # Only in-bounds draws count toward the N/O target; out-of-bounds
            # draws keep their (finite) O/H etc. but trigger another scan.
            if no_in_bounds:
                n_collected += 1
                _pbar.update(1)
        except (ValueError, RuntimeError):
            # Non-rejection failure: record NaN for this draw.  It counts
            # toward n_posterior (re-drawing can't fix it).
            OH_post.append(np.nan)
            NO_post.append(np.nan)
            CO_post.append(np.nan)
            SO_post.append(np.nan)
            NeO_post.append(np.nan)
            ArO_post.append(np.nan)
            Te_high_post.append(np.nan)
            Te_low_post.append(np.nan)
            logU_post.append(np.nan)
            for k in _tier_keys:
                NO_tier_post[k].append(np.nan)
            n_collected += 1
            _pbar.update(1)
    _pbar.close()

    # Convert per-quantity posteriors to arrays.  O/H, Te and the other
    # non-Martinez ratios hold one entry per scanned draw; N/O has the same
    # length with NaN on the out-of-bounds draws (n_collected are in-bounds).
    OH_post = np.array(OH_post)
    NO_post = np.array(NO_post)
    CO_post = np.array(CO_post)
    SO_post = np.array(SO_post)
    NeO_post = np.array(NeO_post)
    ArO_post = np.array(ArO_post)
    Te_high_post = np.array(Te_high_post)
    Te_low_post = np.array(Te_low_post)
    logU_post = np.array(logU_post)
    if Av_post is not None:
        Av_post = np.array(Av_post)

    # Warn if the scan ended before n_samples in-bounds N/O draws were
    # collected (object centred outside the Martinez+2025 bounds).  O/H and
    # the other non-Martinez ratios are unaffected and remain fully sampled.
    if n_collected < n_samples:
        logger.warning(
            "Direct Te posterior: collected only %d/%d in-bounds N/O draws "
            "from a pool of %d; N/O inputs outside Martinez+2025 bounds. "
            "N/O is under-sampled (O/H and other ratios unaffected).",
            n_collected, n_samples, n_total,
        )

    # Point estimates from posteriors.
    OH_med = float(np.nanmedian(OH_post))
    OH_lo = float(OH_med - np.nanpercentile(OH_post, 16))
    OH_hi = float(np.nanpercentile(OH_post, 84) - OH_med)
    NO_med = float(np.nanmedian(NO_post)) if np.any(np.isfinite(NO_post)) else None
    NO_lo = NO_hi = None
    if NO_med is not None:
        NO_lo = float(NO_med - np.nanpercentile(NO_post, 16))
        NO_hi = float(np.nanpercentile(NO_post, 84) - NO_med)
    CO_med = float(np.nanmedian(CO_post)) if np.any(np.isfinite(CO_post)) else None
    CO_lo = CO_hi = None
    if CO_med is not None:
        CO_lo = float(CO_med - np.nanpercentile(CO_post, 16))
        CO_hi = float(np.nanpercentile(CO_post, 84) - CO_med)
    SO_med = float(np.nanmedian(SO_post)) if np.any(np.isfinite(SO_post)) else None
    SO_lo = SO_hi = None
    if SO_med is not None:
        SO_lo = float(SO_med - np.nanpercentile(SO_post, 16))
        SO_hi = float(np.nanpercentile(SO_post, 84) - SO_med)
    NeO_med = float(np.nanmedian(NeO_post)) if np.any(np.isfinite(NeO_post)) else None
    NeO_lo = NeO_hi = None
    if NeO_med is not None:
        NeO_lo = float(NeO_med - np.nanpercentile(NeO_post, 16))
        NeO_hi = float(np.nanpercentile(NeO_post, 84) - NeO_med)
    ArO_med = float(np.nanmedian(ArO_post)) if np.any(np.isfinite(ArO_post)) else None
    ArO_lo = ArO_hi = None
    if ArO_med is not None:
        ArO_lo = float(ArO_med - np.nanpercentile(ArO_post, 16))
        ArO_hi = float(np.nanpercentile(ArO_post, 84) - ArO_med)
    Te_high_med = float(np.nanmedian(Te_high_post)) if np.any(np.isfinite(Te_high_post)) else None
    Te_high_lo = Te_high_hi = None
    if Te_high_med is not None:
        Te_high_lo = float(Te_high_med - np.nanpercentile(Te_high_post, 16))
        Te_high_hi = float(np.nanpercentile(Te_high_post, 84) - Te_high_med)
    Te_low_med = float(np.nanmedian(Te_low_post)) if np.any(np.isfinite(Te_low_post)) else None
    Te_low_lo = Te_low_hi = None
    if Te_low_med is not None:
        Te_low_lo = float(Te_low_med - np.nanpercentile(Te_low_post, 16))
        Te_low_hi = float(np.nanpercentile(Te_low_post, 84) - Te_low_med)
    logU_med = float(np.nanmedian(logU_post)) if np.any(np.isfinite(logU_post)) else None
    logU_lo = logU_hi = None
    if logU_med is not None:
        logU_lo = float(logU_med - np.nanpercentile(logU_post, 16))
        logU_hi = float(np.nanpercentile(logU_post, 84) - logU_med)

    # Replace per-tier point estimates with posterior medians and attach errors.
    if NO_tiers:
        for k in _tier_keys:
            arr = np.array(NO_tier_post[k])
            if np.any(np.isfinite(arr)):
                med = float(np.nanmedian(arr))
                lo = float(med - np.nanpercentile(arr, 16))
                hi = float(np.nanpercentile(arr, 84) - med)
                NO_tiers[k] = med
                NO_tiers[f"_err_{k}"] = (lo, hi)

    # --- Single-ratio T_e diagnostics, reported alongside the adopted one ---
    _alt_single, _diag_extra = _single_ratio_alternatives(
        med_fluxes, _Te_diagnostic, ne_Opp_single, ne_low, ne_mid, ne_high,
        Te_relation,
    )

    # --- Pure-UV C/O, reported alongside the adopted C/O ---
    _co_uv = (
        _compute_CO_uv(med_fluxes, Te_high_pt, ne_Opp, _co_icf_pt,
                       Te_C=(Te_int_pt if Te_int_pt is not None else Te_high_pt),
                       ne_C=(ne_mid if ne_mid is not None else ne_Opp))
        if np.isfinite(Te_high_pt) else None
    )
    _co_uv_err = None
    if _co_uv is not None:
        arr = np.array(CO_uv_post, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size > 10:
            q = np.percentile(arr, [16, 50, 84])
            _co_uv = (float(q[1]), _co_uv[1])
            _co_uv_err = (float(q[1] - q[0]), float(q[2] - q[1]))
        _diag_extra["C/O (UV only)"] = (
            f"C III] 1907+1909 / O III] 1661+1666 at T_e = {Te_high_pt:.0f} K, "
            f"n_e = {ne_Opp:.0f} cm^-3 -> log(C/O) = {_co_uv[0]:+.3f} "
            f"({_co_uv[1]}). Reddening leverage ~0.04 dex/mag against ~0.6-1.3 "
            f"for the C III]-vs-[OIII] 5007 pairing, and no Hbeta needed"
        )
    if _oiii_uv_chk is not None:
        _diag_extra["O III] 1661/1666"] = _oiii_uv_chk["message"] + (
            " — fixed branching ratio, so a departure is a measurement problem"
        )
    if n_logU_rejected > 0 and scanned > 0:
        _diag_extra["log(U) draws rejected"] = _logU_rejection_note(
            n_logU_rejected, scanned, logU_diag,
        )

    # Intermediate-zone temperature (deterministic function of T_e(high)).
    _Te_high_final = (
        Te_high_med if Te_high_med is not None
        else (Te_high_pt if np.isfinite(Te_high_pt) else None)
    )
    _Te_mid_final = (
        Te_int_from_high(_Te_high_final, Te_relation)
        if _Te_high_final is not None else None
    )
    _Te_mid_err = None
    if _Te_mid_final is not None and Te_high_lo is not None:
        _Te_mid_err = (0.83 * Te_high_lo, 0.83 * Te_high_hi)

    return {
        "OH": OH_med,
        "OH_err": (OH_lo, OH_hi),
        "NO": NO_med,
        "NO_err": (NO_lo, NO_hi) if NO_lo is not None else None,
        "CO": CO_med,
        "CO_err": (CO_lo, CO_hi) if CO_lo is not None else None,
        "Te_high": _Te_high_final,
        "Te_high_err": (Te_high_lo, Te_high_hi) if Te_high_lo is not None else None,
        "Te_mid": _Te_mid_final,
        "Te_mid_err": _Te_mid_err,
        "Te_low": Te_low_med if Te_low_med is not None else (Te_low_pt if np.isfinite(Te_low_pt) else None),
        "Te_low_err": (Te_low_lo, Te_low_hi) if Te_low_lo is not None else None,
        "ne": ne_low,
        "ne_low": ne_low,
        "ne_mid": ne_mid,
        "ne_high": ne_high,
        "ne_Opp": ne_Opp,
        "ne_Opp_single": ne_Opp_single,
        "ne_Opp_err": (
            _sc.ne_err if (_sc is not None and _Te_diagnostic == "self_consistent")
            else None
        ),
        "ne_Opp_is_upper_limit": bool(_sc is not None and _sc.ne_is_upper_limit),
        "Te_diagnostic": _Te_diagnostic,
        "selfconsistent_OIII": _sc,
        "alt_single_ratio": _alt_single or None,
        "CO_uv": _co_uv[0] if _co_uv is not None else None,
        "CO_uv_err": _co_uv_err,
        "CO_uv_note": _co_uv[1] if _co_uv is not None else None,
        "oiii_uv_doublet": _oiii_uv_chk,
        "logU": logU_med if logU_med is not None else logU_pt,
        "logU_err": (logU_lo, logU_hi) if logU_lo is not None else None,
        "icf_method": icf_method,
        "NO_icf_name": NO_icf_name,
        "NO_oxygen_tracer": _no_tracer_pt,
        "ionic": ionic_pt if ionic_pt else None,
        "ionic_upper_limits": ionic_upper_limits if ionic_upper_limits else None,
        "ionic_ul_details": ionic_ul_details if ionic_ul_details else None,
        "OH_posterior": OH_post,
        "NO_posterior": NO_post if np.any(np.isfinite(NO_post)) else None,
        "CO_posterior": CO_post if np.any(np.isfinite(CO_post)) else None,
        "SO": SO_med if SO_med is not None else (np.log10(totals_pt["S/O"]) if "S/O" in totals_pt and totals_pt["S/O"] > 0 else None),
        "SO_err": (SO_lo, SO_hi) if SO_lo is not None else None,
        "NeO": NeO_med if NeO_med is not None else (np.log10(totals_pt["Ne/O"]) if "Ne/O" in totals_pt and totals_pt["Ne/O"] > 0 else None),
        "NeO_err": (NeO_lo, NeO_hi) if NeO_lo is not None else None,
        "ArO": ArO_med if ArO_med is not None else (np.log10(totals_pt["Ar/O"]) if "Ar/O" in totals_pt and totals_pt["Ar/O"] > 0 else None),
        "ArO_err": (ArO_lo, ArO_hi) if ArO_lo is not None else None,
        "diagnostics": {
            **_build_diagnostics(
                med_fluxes, Te_high_pt if np.isfinite(Te_high_pt) else None,
                Te_relation, ne_low, ne_mid, ne_high, logU_pt, logU_diag,
                icf_method, NO_icf_name, NE_DEFAULT,
                totals=totals_pt, niv_rejected=niv_rejected,
                ne_Opp=ne_Opp, Te_int=_Te_mid_final,
                te_high_diag=_Te_diagnostic, z=z, sc=_sc,
                Z_Zsun=Z_Zsun_pt, logU_diagnostic=logU_diagnostic,
                logU_ne=logU_ne, logU_override_err=logU_override_err,
                ionic=ionic_pt, ne_failures=ne_failures,
            ),
            **_diag_extra,
        },
        "failures": failures if failures else None,
        "NO_tiers": NO_tiers,
        "icf_values": icf_values,
        "NO_is_upper_limit": NO_is_upper_limit,
        "Av_posterior": Av_post,
    }


def _run_strong_line(
    fluxes: dict[str, float],
    errors: dict[str, float],
    is_mcmc: bool,
    posteriors: dict[str, np.ndarray],
    n_mc: int,
    n_posterior: int,
    progress: bool,
    Av_derived: float | None,
    Av_err_derived: float | None,
    excluded_lines: list[str],
    dust_kappa: dict[str, float] | None = None,
) -> AbundanceResult:
    """Run the strong-line method and return an AbundanceResult.

    ``dust_kappa`` maps line name -> A_lambda/A_V.  It is given only when
    the MCMC posteriors were left uncorrected (``Av_err > 0``, so the direct
    path can resample A_V); each posterior draw is then corrected with its
    own A_V ~ N(Av_derived, Av_err_derived), clipped at 0.
    """
    from .strong_line import sanders25_metallicity

    if is_mcmc and posteriors:
        from .strong_line import (
            CALIBRATIONS,
            _require_single_valued,
            compute_line_ratios,
            solve_metallicity,
        )

        # The ratio set is fixed once, from the posterior medians at the
        # module's SNR cut, so an undetected line cannot enter individual
        # draws (its ~0 draws would give log ratios of ~-50).
        med_fluxes = {name: float(np.median(arr)) for name, arr in posteriors.items()}
        med_errors = {name: float(np.std(arr)) for name, arr in posteriors.items()}
        ratios = compute_line_ratios(med_fluxes, med_errors)
        if not ratios:
            raise ValueError("No valid strong-line ratios in the posterior medians.")
        _require_single_valued(ratios)

        n_total = min(len(v) for v in posteriors.values())
        if n_posterior > 0 and n_total > n_posterior:
            rng = np.random.default_rng(42)
            idx = rng.choice(n_total, size=n_posterior, replace=False)
            idx.sort()
            thinned = {name: posteriors[name][idx] for name in posteriors}
            n_samples = n_posterior
        else:
            thinned = posteriors
            n_samples = n_total
            rng = np.random.default_rng(42)

        OH_post = np.full(n_samples, np.nan)
        sample_fluxes = {name: thinned[name] for name in thinned}
        dummy_errors = {name: 0.0 for name in posteriors}

        for i in tqdm(range(n_samples), desc="Strong-line (posterior)", disable=not progress):
            samp = {name: max(float(arr[i]), 1e-50) for name, arr in sample_fluxes.items()}
            if dust_kappa:
                Av_i = max(float(rng.normal(Av_derived or 0.0, Av_err_derived)), 0.0)
                for name, kap in dust_kappa.items():
                    if name in samp:
                        samp[name] *= 10.0 ** (0.4 * kap * Av_i)
            try:
                ratios_i = compute_line_ratios(samp, dummy_errors, snr_thresh=-np.inf)
                ratios_i = {m: v for m, v in ratios_i.items() if m in ratios}
                if set(ratios_i) != set(ratios):
                    continue
                perturbed = {}
                for m, dat in ratios_i.items():
                    sig_cal = CALIBRATIONS[m]["sigma_cal"]
                    perturbed[m] = {
                        "val": rng.normal(dat["val"], sig_cal),
                        "err": dat["err"],
                    }
                OH_post[i] = solve_metallicity(perturbed)
            except (ValueError, RuntimeError):
                continue

        OH_med = float(np.nanmedian(OH_post))
        OH_lo = float(OH_med - np.nanpercentile(OH_post, 16))
        OH_hi = float(np.nanpercentile(OH_post, 84) - OH_med)

        return AbundanceResult(
            method="strong_line",
            OH=OH_med,
            OH_err=(OH_lo, OH_hi),
            Av=Av_derived,
            Av_err=Av_err_derived,
            OH_posterior=OH_post,
            ratios_used=list(ratios.keys()),
            excluded_lines=excluded_lines if excluded_lines else None,
        )

    Z_best, Z_lo, Z_hi, chi2, ratios_used, Z_mc = sanders25_metallicity(
        fluxes, errors, n_mc=n_mc, progress=progress,
    )

    return AbundanceResult(
        method="strong_line",
        OH=Z_best,
        OH_err=(Z_best - Z_lo, Z_hi - Z_best),
        Av=Av_derived,
        Av_err=Av_err_derived,
        chi2=chi2,
        ratios_used=ratios_used,
        OH_posterior=Z_mc,
        excluded_lines=excluded_lines if excluded_lines else None,
    )


def _hplus_zone_conditions(
    res: AbundanceResult, zone: str = "hplus",
) -> tuple[float, float] | None:
    """T_e and n_e for the intrinsic Balmer ratios, from an abundance result.

    With ``zone="hplus"``, the O⁺/H⁺- and O²⁺/H⁺-weighted means of the
    low-ionisation (T_low, n_e,low) and O²⁺ (T_high, n_e(O²⁺)) zone
    conditions, falling back to the O²⁺ zone when O⁺ (or its conditions)
    is unavailable.  With ``zone="Opp"``, the O²⁺ zone alone.

    Parameters
    ----------
    res : AbundanceResult
        Output of a direct-method :func:`compute_abundances` call.
    zone : {"hplus", "Opp"}
        Which conditions to return (default ``"hplus"``).

    Returns
    -------
    tuple of float or None
        ``(Te, ne)``, or ``None`` if no O²⁺-zone temperature was measured.
    """
    def _ok(v):
        return v is not None and np.isfinite(v) and v > 0

    Te_hi = res.Te_high
    ne_hi = res.ne_Opp if _ok(res.ne_Opp) else res.ne
    if not (_ok(Te_hi) and _ok(ne_hi)):
        return None
    if zone == "Opp":
        return float(Te_hi), float(ne_hi)
    ionic = res.ionic or {}
    x_lo, x_hi = ionic.get("O+/H+"), ionic.get("O++/H+")
    if _ok(x_lo) and _ok(x_hi) and _ok(res.Te_low) and _ok(res.ne_low):
        w = x_hi / (x_lo + x_hi)
        return (w * Te_hi + (1 - w) * res.Te_low,
                w * ne_hi + (1 - w) * res.ne_low)
    return float(Te_hi), float(ne_hi)


def _compute_abundances_balmer_Te_ne(call_args: dict[str, Any]) -> AbundanceResult:
    """Iterate A_V with Balmer ratios at the measured T_e, n_e.

    Implements ``compute_abundances(..., balmer_Te_ne=True)``; see that
    docstring.

    Parameters
    ----------
    call_args : dict
        The arguments of the outer :func:`compute_abundances` call.

    Returns
    -------
    AbundanceResult
        The run at the converged intrinsic ratios, with ``balmer_Te``,
        ``balmer_ne`` and ``balmer_iterations`` set.
    """
    from .dust import balmer_intrinsic_ratios

    zone = "Opp" if call_args["balmer_Te_ne"] == "Opp" else "hplus"
    kw = {**call_args, "balmer_Te_ne": False}
    max_iter = int(kw["balmer_max_iter"])
    tol = float(kw["balmer_tol"])
    history: list[dict[str, float]] = []
    intrinsic: dict[str, float] | None = None   # start at Case B 10^4 K
    conditions: tuple[float, float] = (1.0e4, 1.0e2)
    res = None
    converged = False
    for it in range(max_iter):
        res = compute_abundances(**{**kw, "balmer_intrinsic": intrinsic})
        history.append({"iteration": it, "Te": conditions[0],
                        "ne": conditions[1], "Av": res.Av})
        logger.info(
            "balmer_Te_ne iteration %d: ratios at T_e = %.0f K, "
            "n_e = %.3g cm^-3 -> A_V = %.4f", it, *conditions, res.Av,
        )
        if it > 0 and abs(res.Av - history[-2]["Av"]) < tol:
            converged = True
            break
        new = _hplus_zone_conditions(res, zone)
        if new is None:
            logger.warning(
                "balmer_Te_ne: no T_e measured (method=%r); keeping the "
                "Balmer ratios at T_e = %.0f K, n_e = %.3g cm^-3.",
                res.method, *conditions,
            )
            break
        conditions = (float(new[0]), float(new[1]))
        intrinsic = balmer_intrinsic_ratios(*conditions)
    else:
        logger.warning(
            "balmer_Te_ne did not converge to %.3g mag in %d iterations "
            "(last change %.4f mag); returning the last iteration.",
            tol, max_iter, abs(history[-1]["Av"] - history[-2]["Av"])
            if len(history) > 1 else np.nan,
        )
    res.balmer_Te, res.balmer_ne = history[-1]["Te"], history[-1]["ne"]
    res.balmer_iterations = history
    res.balmer_converged = converged
    return res


def compute_abundances(
    result: Any,
    z: float,
    *,
    dust_correct: bool = True,
    dust_law: str = "salim",
    Av: float | None = None,
    Av_err: float | None = None,
    Av_prior: str = "gaussian",
    method: str = "auto",
    self_consistent_OIII: bool | str = "auto",
    self_consistent_ne_limits: bool = True,
    self_consistent_point: str = "intersection",
    oiii_coll_file: str | None = None,
    snr_auroral: float = 3.0,
    snr_line: float = 2.0,
    ne_high_max: float = 5e5,
    snr_ne: float = 3.0,
    snr_logU: float = 1.5,
    marginalize_logU: bool = True,
    n_mc: int = 1000,
    Te_relation: str = "3_tier",
    Rv: float | None = None,
    delta: float = -0.45,
    B_bump: float = 2.27,
    icf_method: str = "auto",
    co_icf_method: str = "auto",
    snr_NO: float = 1.5,
    icf_tier: str | None = None,
    no_oxygen_tracer: str = "optical",
    logU_diagnostic: str | None = None,
    logU_ne: float | None = None,
    logU_override: float | None = None,
    logU_override_err: float | tuple[float, float] | None = None,
    # Electron density overrides (bypass diagnostic computation)
    ne_low_override: float | None = None,
    ne_mid_override: float | None = None,
    ne_high_override: float | None = None,
    # Physical redshift for the z-dependent n_e fallbacks (decoupled from
    # the geometric *z*; set for rest-frame stacks fit at z=0).
    z_ne: float | None = None,
    # Balmer decrement SNR floor for A_V derivation
    snr_balmer: float = 3.0,
    # Balmer decrement anchor line for A_V derivation
    balmer_anchor: str = "HBETA",
    balmer_method: str = "anchored",
    balmer_pair: tuple[str, str] | None = None,
    # Intrinsic Balmer ratios: fixed Case B (default), user-supplied, or
    # iterated to the measured T_e / n_e (opt-in).
    balmer_intrinsic: dict[str, float] | None = None,
    balmer_Te_ne: bool | str = False,
    balmer_max_iter: int = 10,
    balmer_tol: float = 0.005,
    # Forward model kwargs (method="forward")
    forward_sampler: str = "emcee",
    forward_n_walkers: int = 32,
    forward_n_steps: int = 5000,
    forward_n_burn: int = 1000,
    forward_n_live: int = 500,
    forward_seed: int = 42,
    forward_progress: bool = True,
    progress: bool = True,
    n_posterior: int = 1000,
) -> AbundanceResult:
    """Compute chemical abundances from a fitting result.

    Dust handling (default)
    -----------------------
    By default ``A_V`` is computed **once** from the weighted-mean
    Balmer decrement of the *median* posterior fluxes and applied as a
    deterministic correction to every posterior draw — i.e. ``A_V`` is
    held *constant* across draws.  The Balmer-propagated uncertainty
    on ``A_V`` is reported on the returned :class:`AbundanceResult`
    (``Av``, ``Av_err``) but is **not** marginalised into the
    abundance posteriors.

    To marginalise over ``A_V`` instead (each draw dust-corrected with
    its own ``A_V`` sample), opt in by passing ``Av_err > 0``
    explicitly — see *Av_err* below.

    Parameters
    ----------
    result : FitResult | BroadFitResult | MCMCResult | MCMCBroadFitResult
        Emission-line fitting result from ``jwspecfit`` or ``jwspecmcmc``.
    z : float
        Source redshift.
    dust_correct : bool
        Whether to apply dust correction (default ``True``).
    dust_law : str
        ``"salim"`` (default) or ``"cardelli"``.
    Av : float or None
        V-band attenuation. If ``None``, derived from Balmer decrement
        (see *balmer_anchor*).
    balmer_anchor : str
        Denominator line for the multi-Balmer A_V derivation.  Only
        Balmer lines **bluer than** the anchor (and above *snr_balmer*)
        are ratioed against it.  ``"HBETA"`` (default) therefore uses
        Hγ/Hβ, Hδ/Hβ, H9/Hβ, H10/Hβ — **Hα is excluded**.  ``"HALPHA"`` uses
        every other Balmer line (Hβ/Hα, Hγ/Hα, Hδ/Hα, H9/Hα, H10/Hα).
        So anchor on Hα when you want Hα included, on Hβ when you don't.
        Ignored when *Av* is supplied directly, when *balmer_pair* is
        set, or when ``balmer_method="joint"``.
    balmer_method : str
        How to combine the Balmer lines into one ``A_V``.

        ``"anchored"`` (default) ratios every line above *snr_balmer*
        against *balmer_anchor* and takes the weighted mean of the
        resulting decrements.

        ``"joint"`` instead fits all the detected Balmer lines at once
        with two free parameters — ``A_V`` and an overall normalisation —
        so no line is privileged as an anchor and each *flux* is used
        exactly once.  This is the statistically correct way to use more
        than two lines: decrements are exactly additive in magnitudes
        (``D(Hγ/Hα) = D(Hγ/Hβ) + D(Hβ/Hα)``), so forming extra pairs adds
        no information, and averaging them as if independent understates
        the error.  The joint fit is also unbiased near ``A_V = 0``,
        where clipping individual decrements at zero pushes the mean up,
        and it reports a ``χ²/dof`` that flags a ladder no single ``A_V``
        can reconcile (stellar Balmer absorption, or a flux-calibration
        step between gratings).  Needs at least two Balmer lines.

        Ignored when *Av* is supplied directly or when *balmer_pair* is set.
    balmer_pair : tuple of str or None
        Force the A_V derivation onto a single Balmer decrement instead
        of the multi-line fit, given as ``(numerator, denominator)`` line
        names from the ladder (``"HALPHA"``, ``"HBETA"``, ``"HGAMMA"``,
        ``"HDELTA"``, ``"H9"``, ``"H10"``).  For example
        ``balmer_pair=("HALPHA", "HBETA")`` uses only Hα/Hβ — useful to avoid
        low-SNR Balmer lines.  Overrides *balmer_anchor* / *snr_balmer*
        for the A_V step.  Ignored when *Av* is supplied directly.
        ``None`` (default) keeps the multi-Balmer fit.
    balmer_intrinsic : dict or None
        Intrinsic Balmer ratios to Hβ (``{"HALPHA": 2.75, "HGAMMA": 0.475,
        ...}``) used for the A_V derivation; lines not given keep their
        default.  ``None`` (default) uses Case B at T_e = 10^4 K,
        n_e = 100 cm^-3 (Osterbrock & Ferland 2006).  See
        :func:`jwspecabund.dust.balmer_intrinsic_ratios`.
    balmer_Te_ne : bool or {"hplus", "Opp"}
        Opt-in (default ``False``).  Solve for the reddening, T_e and n_e
        together: start from the Case B 10^4 K ratios, run the full
        abundance calculation, recompute the intrinsic Balmer ratios to
        Hβ at the measured H⁺-zone conditions (PyNeb, Storey & Hummer
        1995), re-derive A_V from the *observed* fluxes, and repeat until
        A_V changes by less than *balmer_tol*.  The H⁺-zone T_e and n_e
        are the O⁺/O²⁺-abundance-weighted means of (T_low, n_e,low) and
        (T_high, n_e(O²⁺)), falling back to the O²⁺ zone alone when O⁺ is
        unavailable (``True`` or ``"hplus"``).  ``"Opp"`` uses the O²⁺ zone
        alone, (T_high, n_e(O²⁺)), which avoids the T_low scaling relation
        and is appropriate where O²⁺ dominates the H⁺ emission.  The final
        call uses the converged ratios, so its uncertainties are those of
        a normal run at those ratios (the T_e uncertainty is not
        propagated into the intrinsic ratios).  The
        conditions used are stored on the result as ``balmer_Te``,
        ``balmer_ne`` and the history as ``balmer_iterations``.  Ignored
        (with a warning) when *Av* is supplied, *dust_correct* is off,
        *balmer_intrinsic* is given, or no T_e is measured
        (strong-line or forward method).
    balmer_max_iter : int
        Maximum number of iterations for *balmer_Te_ne* (default 10).
    balmer_tol : float
        Convergence tolerance on A_V in magnitudes for *balmer_Te_ne*
        (default 0.005).
    Av_err : float or None
        Controls whether A_V is marginalised over.  ``None`` (default)
        keeps A_V fixed at its central value — derived once from the
        median Balmer decrement, or taken from *Av* if supplied — and
        applies a single deterministic dust correction to all draws.
        Passing a positive value here switches on per-draw resampling:
        each posterior draw (MCMC input) or Monte Carlo draw
        (least-squares input) is dust-corrected with an A_V drawn from
        the chosen *Av_prior* (centred on *Av*, or on the Balmer-derived
        value when *Av* is ``None``).  The Balmer-derived error is
        *always* reported on the result; it is used for resampling
        only when you pass it back in explicitly here.
    Av_prior : str
        Prior shape for A_V sampling: ``"gaussian"`` (default) draws
        from N(*Av*, *Av_err*) clipped at 0; ``"uniform"`` draws from
        U(max(*Av* − *Av_err*, 0), *Av* + *Av_err*).  Only matters
        when *Av_err* is set.
    method : str
        ``"auto"`` (default), ``"direct"``, ``"forward"``, or
        ``"strong_line"``.  ``"auto"`` uses direct if [OIII] 4363
        SNR >= *snr_auroral*.  ``"forward"`` runs the Bayesian
        forward model (Cullen+25) — see :func:`forward_model`.
    self_consistent_OIII : bool or str
        Whether to solve T_e(O++) and n_e(O++) *together* from O III] 1666,
        [OIII] 4363 and [OIII] 5007 (Hsiao et al. 2026, arXiv:2608.20339)
        instead of solving T_e from one ratio at a density borrowed from
        another ion.  ``"auto"`` (default) uses it whenever all three lines
        are detected above *snr_auroral*; ``True`` forces it; ``False``
        restores the single-ratio behaviour.

        This matters once n_e approaches the [OIII] 5007 critical density
        (~7e5 cm^-3): above ~1e5 cm^-3 lambda5007 is collisionally
        de-excited, so the classical lambda4363/lambda5007 ratio depends on
        both T_e and n_e and solving it at an assumed low density
        overestimates T_e and underestimates O/H — by up to 1.1 dex in the
        Hsiao et al. sample.  When the solve leaves n_e as an upper limit
        (the density-insensitive regime), the joint T_e is still adopted and
        the density is reported as a limit, unless
        *self_consistent_ne_limits* is ``False``.
    self_consistent_ne_limits : bool
        Adopt the joint T_e-n_e solution even when it bounds n_e(O++) only
        from above (default ``True``).  This follows Hsiao et al. (2026,
        Table 2) and Arellano-Cordova et al. (2026, Table 1), who keep the
        joint temperature for such objects and quote the density as a
        limit, so the density uncertainty is carried by the per-draw
        solutions rather than fixed at a value borrowed from another ion.
        Where the curves do not cross at all, the point of closest approach
        is taken, as Hsiao et al. do.  ``False`` falls back to the
        single-ratio T_e at the supplied density in that case.
    self_consistent_point : str
        Which (T_e, n_e) the joint solve reports.  ``"intersection"``
        (default) takes the crossing of the curves built from the measured
        ratios, or their closest approach where they do not cross, as Hsiao
        et al. (2026, Sec. IV.3) and Arellano-Cordova et al. (2026, Sec. 3)
        do, so the point lies on the curves.  ``"median"`` takes the
        posterior medians of T_e and n_e separately instead; the two agree
        for a clean crossing, but where the draws spread along the curves
        (an n_e upper limit) the separate medians fall off the curves.
        The errors and the O/H, N/O and C/O posteriors come from the
        per-draw solutions either way.

        The single-ratio answers are always reported alongside, in
        ``alt_results["direct_4363"]`` / ``alt_results["direct_1666"]``.
    oiii_coll_file : str or None
        O III collision-strength file for the joint solve.  ``None``
        (default) uses the package's TZ17 dataset, matching the existing
        O III] 1666 temperature path.  ``"o_iii_coll_AK99.dat"`` reproduces
        Hsiao et al. exactly (1-2 % in T_e, ~0.02 dex in O++/H+).  PyNEB's
        SSB14 default has only 5 levels and cannot be used here.
    snr_auroral : float
        Minimum SNR for [OIII] 4363 to use the direct method (default 3.0).
        Also the per-line threshold all three O III lines must clear for
        *self_consistent_OIII* ``"auto"`` to engage.
    snr_line : float
        Minimum per-line SNR for inclusion in the abundance calculation
        (default 2.0).  Lines below this threshold are removed from
        the flux dict after dust correction.  Does not affect the
        auroral-line SNR check (controlled by *snr_auroral*) or lines
        essential for T_e computation (OIII 4363/5007/4959, Hbeta).
        Set to 0 to disable filtering.
    ne_high_max : float
        Maximum allowed high-ionisation electron density in cm^-3
        (default 5e5).  If n_e(high) from a UV doublet exceeds this,
        the code falls back to n_e(low).  Prevents unphysical density
        estimates from noisy doublet ratios.
    snr_ne : float
        Minimum SNR for both members of a density-sensitive doublet
        (default 3.0).  Doublets where either member has
        ``flux / error < snr_ne`` are skipped, and the default
        density (300 cm^-3) is used.  Set to 0 to disable.
    snr_logU : float
        Minimum **total-doublet** SNR for NIV] and NIII] when
        computing log(U) from N43 (default 1.5).  The summed doublet
        flux is divided by the quadrature-summed error (linearly summed
        for the NIII] quintuplet, whose members share one fitted flux);
        if this is below the threshold, N43 is skipped and O32 is used instead.
    marginalize_logU : bool
        Whether to **marginalise over** log(U) — i.e. let it vary per draw
        and propagate its uncertainty into the ICF-based ratios (default
        ``True``).  Note ``True`` means log(U) *varies* (it is integrated
        out), **not** that it is held constant.  When ``True`` the per-draw
        log(U) feeds each draw's ICFs, so its scatter inflates N/O (and the
        other ICF ratios).  When ``False`` the ICFs instead use the fixed
        point-estimate log(U) from the median fluxes — the analogue of
        applying a fixed ``A_V`` to every draw — so log(U) scatter does not
        inflate N/O.  In **both** cases log(U) is still resampled for
        reporting, so ``logU`` and ``logU_err`` always carry the
        measurement uncertainty (it is not forced to zero when fixed).
    n_mc : int
        Monte Carlo iterations for error propagation (default 1000).
    Te_relation : str
        T_e-T_e relation used to derive the intermediate- and low-zone
        electron temperatures from T_e(O++).  ``"3_tier"`` (default)
        follows Martinez+2025 (arXiv:2510.21960) with Garnett (1992)
        throughout: T_int = 0.83*T_high + 1700 (S²⁺ zone) and
        T_low = 0.70*T_high + 3000 (O⁺/N⁺ zone), giving monotone zones
        (T_high >= T_int >= T_low for T_high >~ 1e4 K).  ``"classical"`` /
        ``"garnett"`` are aliases.  ``"desi"`` uses the DESI DR2 low
        relation (T_low = 0.648*T_high + 3270) with no intermediate zone
        (S²⁺/Ar²⁺ then fall back to the T_high/T_low midpoint).
    Rv : float or None
        R_V for the Salim law.  Default ``None`` derives it from *delta*
        via Salim+18 Eq. 4 (2.64 for the default delta).
    delta : float
        Slope deviation for the Salim law (default -0.45, Salim+18
        high-z analogues).
    B_bump : float
        UV bump amplitude for the Salim law, in A_bump / E(B-V)
        (default 2.27, Salim+18 high-z analogues).
    icf_method : str
        ICF scheme for the direct method.
        ``"auto"`` (default): use Martinez+25 when logU is available,
        fall back to Izotov+06 otherwise.
        ``"izotov06"``: always use Izotov+06 ICFs (N/O = ICF × N⁺/O⁺,
        independent of logU).
        ``"martinez25"``: force Martinez+25 ICFs (requires logU).
        ``"direct_sum"``: sum all detected nitrogen ions directly
        (Topping+2024, Yanagisawa+2025, Cameron+2023).  No ICF or logU
        needed; falls back to Izotov+06 if only N⁺ is available.

        This controls **N/O only**; use ``co_icf_method`` for C/O.
    co_icf_method : str
        ICF scheme for C/O in the direct method (independent of
        ``icf_method``).
        ``"auto"`` (default) and ``"martinez25"``: apply the Martinez
        (in prep.) C/O ICF to C²⁺/O²⁺ (from C III] and [O III]) when
        logU and Z are available — a Cloudy-calibrated correction that
        uses **only C²⁺** (no C III/λ1548 dependence).
        ``"garnett97"``: the legacy tiered approach — direct sum
        (C⁺ + C²⁺ + C³⁺)/(O⁺ + O²⁺) when C⁺ is detected, else the
        Garnett+1997 ICF applied to (C²⁺ + C³⁺)/O²⁺.
        ``"martinez25"`` falls back to ``"garnett97"`` (with a warning)
        when logU/Z or C²⁺/O²⁺ are unavailable.
    snr_NO : float
        Minimum total-line SNR for each nitrogen ion when using
        ``icf_method="direct_sum"`` (default 2.0).  For doublets
        (NIII], NIV], NV), the summed flux is divided by the
        quadrature-summed error (linear for the NIII] quintuplet).  Ions below this threshold are
        excluded from the direct sum, causing the code to fall
        through to a lower tier (or Izotov+06).
    icf_tier : str or None
        Lock the Martinez+25 N/O ICF to a specific tier instead of
        the automatic cascade.  One of ``"NpOp"`` (ICF 1: N⁺/O⁺),
        ``"NppOpp"`` (ICF 2: N²⁺/O²⁺), ``"NpppOpp"`` (ICF 3:
        N³⁺/O²⁺), ``"NpNpp_OpOpp"`` (ICF 4: (N⁺+N²⁺)/(O⁺+O²⁺)) or
        ``"NppNppp_Opp"`` (ICF 5: (N²⁺+N³⁺)/O²⁺).  When locked, no
        fallback to other tiers occurs; if the required ions are
        missing, N/O is reported as failed.  Any other string raises
        ``ValueError``.  Default ``None`` (automatic cascade).
    no_oxygen_tracer : str
        Which oxygen tracer the Martinez+25 N/O ICFs divide by.
        ``"optical"`` (default) uses O²⁺ from [O III] 5007, exactly as
        before this option existed.  ``"uv"`` uses O²⁺ from
        O III] 1661,1666 — an 85-180 Å baseline against NIII] 1750
        and NIV] 1483,1486, so the ionic ratio is nearly reddening-free
        (-0.01 to +0.17 dex of log(N/O) per magnitude of A_V, against
        +0.6 to +1.5 for [O III] 5007), needs no Hβ and hence no relative
        flux calibration between the UV and optical gratings, and barely
        moves with T_e (0.09 dex over 10,000-25,000 K, against 1.4),
        because λ1666 sits at nearly the same excitation energy as the UV
        nitrogen lines.  ``"auto"`` prefers the UV tracer only above
        :data:`~jwspecabund.direct.NO_UV_AV_THRESHOLD` magnitudes of A_V,
        mirroring the C/O tier order.
        Only ICFs 2, 3 and 5 can use it; ICFs 1 and 4 need O⁺, whose only
        tracer is the optical [O II] 3727.  ``"uv"`` falls back to the
        optical tracer when λ1661/1666 or both UV nitrogen lines are
        missing, recording why in ``diagnostics["N/O oxygen"]``; the
        tracer actually used is ``AbundanceResult.NO_oxygen_tracer``.
        Note that Z/Z_sun still comes from O/H, so the UV tracer removes
        the optical oxygen from the *ionic ratio*, not from the ICF's
        metallicity argument.  Default ``"optical"``.
    logU_diagnostic : str or None
        Force the ionisation-parameter diagnostic instead of the
        automatic N43 -> O32 priority tree.  ``"N43"`` (N IV] 1486 /
        N III] 1750), ``"O32"`` ([O III] 5007 / [O II] 3727) or
        ``"O32_ionic"``; any other string raises ``ValueError``.
        Default ``None`` (automatic).

        ``"O32_ionic"`` is O32 with zone-appropriate densities via the
        O2+/O+ ionic ratio (Martinez+2025 App. C, Table 8): the same two
        lines, but [O II] is read at ne_low and [O III] at the O2+ zone
        density before the ratio is converted, so the conversion itself
        is nearly flat in density.  It is *not* density-free -- O+/H+
        still assumes ne_low, and [O II] from denser gas biases log(U)
        high, the opposite way to O32 at ne_high.  Opt-in only; the
        automatic tree never selects it.

        When forced, there is no fallback: if the named diagnostic
        cannot be formed from the available lines, log(U) is reported as
        unavailable rather than quietly switching to the other one, and
        Monte-Carlo draws that cannot form it drop out -- so the log(U)
        posterior stays a single-diagnostic distribution rather than a
        silent mixture.

        The two branches differ on *out-of-range* values, and forcing
        does not change that.  N43 is discarded when the resulting
        log(U) falls outside ``_LOG_U_VALID`` (-3.5 to -1.0); O32
        returns its value regardless, and the ICF surfaces reject it
        downstream.  So a forced ``"O32"`` on a low-ionisation object
        can report a log(U) of, say, -3.51 while N/O and C/O come back
        unavailable.  Check the reported log(U) against that range
        before reading anything into a missing ICF.

        Prefer the default unless you have a reason.  Martinez+2025
        recommend N43 because it is far less density-sensitive, whereas
        O32 depends strongly on ``ne_high``, so forcing ``"O32"`` pushes any
        error in the high-zone density straight into log(U) and from
        there into the N/O and C/O ICFs.  The usual legitimate reason to
        force it is sample homogeneity -- keeping every object on one
        diagnostic when most of them lack N IV] and N III].
    logU_ne : float or None
        Pin the electron density (cm^-3) at which log(U) is derived,
        instead of the measured high-ionisation-zone density.
        Martinez+2025 give their O32 and N43 calibrations on a
        log n_e = 2..6 grid, interpolated in between, so this only
        chooses which grid the ratio-to-log(U) conversion is read off.

        It does **not** touch anything else: the ionic abundances, the
        zone temperatures and the ICF surfaces all keep the measured
        densities.  Nor does it change which diagnostic is used -- that
        is ``logU_diagnostic``.

        The reason to set it is that O32 is density-sensitive.  A [O II]
        or [Ar IV] ratio scattered to the high-density limit inflates
        ``ne_high``, which drags log(U) down and from there into the
        N/O and C/O ICFs, and none of that is visible in the O/H you
        trust.  Pinning to a defensible density (10^2-10^3 cm^-3 for
        most H II regions) puts the conversion on a grid you can
        justify.  N43 is converted at the pinned density too; it barely
        moves at low N43, but near the upper calibration edge (log N43
        ~ 0) the conversion shifts by 0.4-1.7 dex across 10^2-10^6 cm^-3.

        When set, the C/O log(U) is no longer re-derived at the
        intermediate-zone density -- one pinned density gives one
        log(U), used for both the N/O and C/O ICFs.  The
        ``"log(U) density"`` diagnostics entry records what was pinned,
        what measured density was set aside, and how far apart the two
        log(U) values are.

        Must be positive and finite; anything else raises ``ValueError``.
        Values outside the tabulated 10^2-10^6 cm^-3 grid are clipped to
        the nearest edge, with a warning.  Default ``None`` (use
        ``ne_high``).
    logU_override : float or None
        Supply log(U) directly instead of deriving it from a line ratio
        -- from an SED or photoionisation fit, say.  No emission-line
        diagnostic is consulted, and the one value serves both the N/O
        (high) and C/O (intermediate) zones.

        Because it replaces the derivation entirely, passing
        ``logU_diagnostic`` or ``logU_ne`` alongside it raises
        ``ValueError``: those steer a derivation that no longer happens.
        Everything downstream is unchanged -- the value goes into the
        Martinez+2025 ICF surfaces exactly as a derived one would, and
        O/H, T_e and n_e never depend on log(U) at all.

        A value outside the ICF calibration range (-3.5 to -1.0, plus the
        :data:`~jwspecabund.martinez25_icf.LOG_U_EXTRAP_MARGIN` dex
        margin) warns: the surfaces will reject it and N/O and C/O come
        back unavailable, while O/H is unaffected.  Default ``None``
        (derive it).
    logU_override_err : float, tuple or None
        Uncertainty on *logU_override*: a symmetric 1-sigma float, or an
        asymmetric ``(lower, upper)`` pair, read as percentile
        half-widths -- ``(median - 16th, 84th - median)``, the way SED
        fits quote them and the way ``AbundanceResult.logU_err`` reports
        them, so a value from one run can be fed to another unchanged.
        Asymmetric errors are drawn from a split normal that reproduces
        the quoted median and interval exactly.

        Each Monte-Carlo draw samples log(U) from this distribution in
        place of re-deriving it, so ``marginalize_logU`` keeps its usual
        meaning: ``True`` propagates the scatter into N/O and C/O,
        ``False`` holds the central value in the ICFs while still
        reporting the error bar.

        Watch the ``"log(U) draws rejected"`` diagnostics entry.  Draws
        landing outside the calibration range are **re-drawn**, so an
        uncertainty straddling an edge truncates the distribution and
        biases N/O and C/O towards the in-range side.  The entry appears
        whenever that happens and quotes the fraction.

        Without it every draw uses the same log(U) and the reported
        log(U) error is zero.  Requires *logU_override*.  Default
        ``None``.
    ne_low_override : float or None
        If set, use this value (cm^-3) for the low-ionisation zone
        density instead of deriving it from [SII] or [OII].
    ne_mid_override : float or None
        If set, use this value (cm^-3) for the mid-ionisation zone
        density instead of deriving it from CIII].
    ne_high_override : float or None
        If set, use this value (cm^-3) for the high-ionisation zone
        density instead of deriving it from NIV] (or the fallback
        chain).  Useful when the CIII]-derived fallback is suspect.
    z_ne : float or None
        Physical redshift used **only** for the z-dependent electron-
        density fallbacks (:func:`jwspecabund.direct.ne_zone_fallback`),
        decoupled from the geometric *z*.  Defaults to *z* when ``None``.
        Set this for rest-frame stacks fit at ``z=0``: pass ``z=0`` (so
        the continuum-RMS line windows stay rest-frame) and
        ``z_ne=<sample median redshift>`` so a zone whose doublet is
        missing/failed still falls back to the correct high-z density.
        Only matters when a density zone has no usable doublet.
    forward_sampler : str
        Sampler for forward model: ``"emcee"`` or ``"dynesty"`` (default ``"emcee"``).
    forward_n_walkers : int
        Number of walkers for emcee forward model (default 32).
    forward_n_steps : int
        MCMC steps for emcee forward model (default 5000).
    forward_n_burn : int
        Burn-in steps for emcee forward model (default 1000).
    forward_n_live : int
        Live points for dynesty forward model (default 500).
    forward_seed : int
        Random seed for the forward model (default 42).
    forward_progress : bool
        Show progress bar for the forward model (default ``True``).
        Deprecated — use *progress* instead.
    progress : bool
        Show progress bars for MC / posterior loops (default ``True``).
    n_posterior : int
        Maximum number of posterior samples to propagate through
        PyNEB / strong-line calculations (default 1000).  If the
        MCMC posterior has more samples, a random subsample is drawn.

    Returns
    -------
    AbundanceResult
        Chemical abundance measurement.
    """
    _call_args = dict(locals())  # before anything is rebound (balmer_Te_ne)
    balmer_anchor = canonical_line_name(balmer_anchor)
    if balmer_pair is not None:
        balmer_pair = tuple(canonical_line_name(n) for n in balmer_pair)

    # --- Fail-fast validation of string-choice inputs ---
    # Every choice parameter raises here with the valid options rather
    # than falling back silently or failing deep inside the pipeline.
    from .dust import _BALMER_LADDER, _VALID_BALMER_ANCHORS
    from .martinez25_icf import VALID_NO_ICF_TIERS

    _choices = {
        "method": (method, ("auto", "direct", "forward", "strong_line")),
        "dust_law": (dust_law, ("salim", "cardelli")),
        "Av_prior": (Av_prior, ("gaussian", "uniform")),
        "Te_relation": (Te_relation, ("3_tier", "classical", "garnett", "desi")),
        "icf_method": (icf_method, ("auto", "martinez25", "izotov06", "direct_sum")),
        "no_oxygen_tracer": (no_oxygen_tracer, ("optical", "uv", "auto")),
        "co_icf_method": (co_icf_method, ("auto", "martinez25", "garnett97")),
        "forward_sampler": (forward_sampler, ("emcee", "dynesty")),
        "balmer_anchor": (balmer_anchor, _VALID_BALMER_ANCHORS),
        "balmer_method": (balmer_method, ("anchored", "joint")),
    }
    if icf_tier is not None:
        _choices["icf_tier"] = (icf_tier, VALID_NO_ICF_TIERS)
    if logU_diagnostic is not None:
        _choices["logU_diagnostic"] = (logU_diagnostic, VALID_LOGU_DIAGNOSTICS)
    if logU_ne is not None:
        if not (np.isfinite(logU_ne) and logU_ne > 0):
            raise ValueError(
                f"logU_ne must be a positive, finite electron density in cm^-3, "
                f"got {logU_ne!r}."
            )
        # Outside the tabulated grid _interp_ne clips silently, so the
        # log(U) would not be the one that was asked for.  Say so here
        # rather than per Monte-Carlo draw.
        if not 1.0e2 <= logU_ne <= 1.0e6:
            logger.warning(
                "logU_ne = %.3g cm^-3 is outside the Martinez+2025 grid "
                "(10^2 to 10^6 cm^-3); log(U) will be read off the nearest "
                "edge (%.0g cm^-3), not the density requested.",
                logU_ne, 1.0e2 if logU_ne < 1.0e2 else 1.0e6,
            )
    if logU_override is not None:
        if not np.isfinite(logU_override):
            raise ValueError(
                f"logU_override must be a finite log10 ionisation parameter, "
                f"got {logU_override!r}."
            )
        # Supplying log(U) bypasses the line-ratio derivation entirely, so
        # arguments that steer that derivation can only mislead.
        _dead = [
            _n for _n, _v in (("logU_diagnostic", logU_diagnostic),
                              ("logU_ne", logU_ne)) if _v is not None
        ]
        if _dead:
            raise ValueError(
                f"logU_override supplies log(U) directly, so "
                f"{' and '.join(_dead)} would have no effect; pass "
                f"logU_override alone."
            )
        from .martinez25_icf import _LOG_U_VALID, LOG_U_EXTRAP_MARGIN

        if not (_LOG_U_VALID[0] - LOG_U_EXTRAP_MARGIN
                <= logU_override
                <= _LOG_U_VALID[1] + LOG_U_EXTRAP_MARGIN):
            logger.warning(
                "logU_override = %.2f is outside the Martinez+2025 ICF range "
                "[%.1f, %.1f] (plus the %.2f dex extrapolation margin); the "
                "ICF surfaces will reject it and N/O and C/O will be "
                "unavailable. O/H and T_e are unaffected.",
                logU_override, *_LOG_U_VALID, LOG_U_EXTRAP_MARGIN,
            )
    if logU_override_err is not None:
        if logU_override is None:
            raise ValueError(
                "logU_override_err was given without logU_override; there is "
                "no value for it to be the uncertainty on."
            )
        _errs = (logU_override_err if isinstance(logU_override_err, tuple)
                 else (logU_override_err,))
        if len(_errs) not in (1, 2) or not all(
            np.isfinite(_e) and _e >= 0 for _e in _errs
        ):
            raise ValueError(
                f"logU_override_err must be a non-negative finite float or a "
                f"(lower, upper) pair of them, got {logU_override_err!r}."
            )
    for _name, (_value, _valid) in _choices.items():
        if _value not in _valid:
            raise ValueError(
                f"Invalid {_name} {_value!r}; "
                f"valid options are {', '.join(_valid)}."
            )
    if balmer_pair is not None:
        if len(balmer_pair) != 2:
            raise ValueError(
                f"balmer_pair must be a (numerator, denominator) pair of "
                f"Balmer line names, got {balmer_pair!r}."
            )
        for _nm in balmer_pair:
            if _nm not in _BALMER_LADDER:
                raise ValueError(
                    f"Invalid balmer_pair line {_nm!r}; "
                    f"valid options are {', '.join(_BALMER_LADDER)}."
                )

    if balmer_Te_ne not in (False, True, "hplus", "Opp"):
        raise ValueError(
            f"Invalid balmer_Te_ne {balmer_Te_ne!r}; use False, True, "
            "'hplus' or 'Opp'."
        )
    if balmer_Te_ne:
        _skip = [
            _why for _cond, _why in (
                (not dust_correct, "dust_correct=False"),
                (Av is not None, "Av is supplied"),
                (balmer_intrinsic is not None, "balmer_intrinsic is supplied"),
                (method in ("forward", "strong_line"), f"method={method!r}"),
            ) if _cond
        ]
        if _skip:
            logger.warning(
                "balmer_Te_ne ignored because %s; using the fixed intrinsic "
                "Balmer ratios.", " and ".join(_skip),
            )
        else:
            return _compute_abundances_balmer_Te_ne(_call_args)

    # Physical redshift for the z-dependent n_e fallbacks (decoupled from
    # the geometric z used for continuum-RMS line windows).
    _z_ne = z_ne if z_ne is not None else z

    # --- Extract fluxes ---
    fluxes, errors, is_mcmc = _extract_fluxes(result)
    posteriors = _extract_posteriors(result) if is_mcmc else {}

    # --- Save observed Lyα flux before dust correction ---
    # f_esc(Lyα) uses the observed flux (not dust-corrected).
    _lya_obs_flux = fluxes.get("Lya", 0.0)
    _lya_obs_err = errors.get("Lya", 0.0)

    # --- Dust correction ---
    _sl_dust_kappa: dict[str, float] | None = None
    dust_kwargs = {}
    if dust_law == "salim":
        dust_kwargs = {"Rv": Rv, "delta": delta, "B": B_bump}

    Av_derived = None
    Av_err_derived = None
    _balmer_info: dict | None = None
    if dust_correct:
        if Av is None:
            if balmer_pair is not None:
                # Force A_V onto a single chosen decrement (e.g. Hα/Hβ),
                # ignoring lower-SNR Balmer lines.
                balmer_out = compute_Av_balmer_pair(
                    fluxes, errors, balmer_pair, law=dust_law,
                    intrinsic=balmer_intrinsic, **dust_kwargs,
                )
            elif balmer_method == "joint":
                # Fit the whole ladder at once: two free parameters (A_V and
                # a normalisation), every detected line used exactly once.
                balmer_out = compute_Av_joint_balmer(
                    fluxes, errors, law=dust_law, snr_min=snr_balmer,
                    intrinsic=balmer_intrinsic, **dust_kwargs,
                )
            else:
                # Derive A_V from all available Balmer decrements anchored
                # on either Hβ (default) or Hα via `balmer_anchor`.
                balmer_out = compute_Av_multi_balmer(
                    fluxes, errors, law=dust_law, snr_min=snr_balmer,
                    anchor=balmer_anchor, intrinsic=balmer_intrinsic,
                    **dust_kwargs,
                )
            _ANCHOR_LABELS = {
                "HALPHA": "Hα", "HBETA": "Hβ", "HGAMMA": "Hγ",
                "HDELTA": "Hδ", "H9": "H9", "H10": "H10",
            }
            anchor_label = _ANCHOR_LABELS.get(
                balmer_out["anchor"], balmer_out["anchor"]
            )
            if balmer_out["n_lines"] > 0:
                Av_derived = balmer_out["Av"]
                Av_err_derived = balmer_out["Av_err"]
                _balmer_info = balmer_out
                if balmer_out.get("method") == "joint":
                    for r in balmer_out["individual"]:
                        logger.info(
                            "A_V joint fit: %s observed = %.4e, model = %.4e "
                            "(%.1f sigma)",
                            r["line"], r["flux"], r["model"],
                            (r["flux"] - r["model"]) / r["flux_err"]
                            if r["flux_err"] > 0 else np.nan,
                        )
                    logger.info(
                        "A_V joint Balmer fit = %.3f +/- %.3f "
                        "(%d lines, chi2 = %.2f / %d dof).",
                        balmer_out["Av"], balmer_out["Av_err"],
                        balmer_out["n_lines"], balmer_out["chi2"],
                        balmer_out["dof"],
                    )
                    if balmer_out["dof"] > 0 and (
                        balmer_out["chi2"] / balmer_out["dof"] > 5.0
                    ):
                        logger.warning(
                            "Balmer ladder is not consistent with a single "
                            "A_V (chi2/dof = %.1f); check for stellar "
                            "absorption or a flux-calibration step between "
                            "gratings.",
                            balmer_out["chi2"] / balmer_out["dof"],
                        )
                else:
                    for r in balmer_out["individual"]:
                        logger.info(
                            "A_V from %s/%s = %.3f +/- %.3f  (obs ratio = %.4f, "
                            "intrinsic = %.4f)",
                            r["line"], anchor_label,
                            r["Av"], r["Av_err"],
                            r["observed_ratio"], r["intrinsic_ratio"],
                        )
                    logger.info(
                        "A_V weighted mean (anchor=%s) = %.3f +/- %.3f (%d lines).",
                        anchor_label,
                        balmer_out["Av"], balmer_out["Av_err"],
                        balmer_out["n_lines"],
                    )
            else:
                Av_derived = 0.0
                logger.info(
                    "No Balmer pair available for A_V (anchor=%s); assuming A_V=0.",
                    anchor_label,
                )
        else:
            Av_derived = Av
            if Av_err is not None:
                Av_err_derived = Av_err

        if Av_derived > 0:
            fluxes, errors = _apply_dust_correction(
                fluxes, errors, Av_derived, dust_law, **dust_kwargs
            )
            # Also correct posteriors if available.
            # When Av_err is set, posteriors are kept raw (observed) so
            # that _run_direct_mcmc can resample A_V per draw.
            if posteriors and not (Av_err is not None and Av_err > 0):
                for name in list(posteriors.keys()):
                    wave = _LINE_WAVES.get(name)
                    if wave is None:
                        continue
                    from .dust import salim_attenuation, cardelli_extinction
                    wave_arr = np.array([wave])
                    if dust_law == "salim":
                        A_lam = salim_attenuation(wave_arr, Av_derived, **dust_kwargs)[0]
                    else:
                        A_lam = cardelli_extinction(wave_arr, Av_derived)[0]
                    posteriors[name] = posteriors[name] * 10.0 ** (0.4 * A_lam)
        # Raw posteriors: the strong-line path must correct each draw itself.
        if posteriors and Av_err is not None and Av_err > 0:
            from .dust import salim_attenuation, cardelli_extinction
            _sl_dust_kappa = {}
            for name in posteriors:
                wave = _LINE_WAVES.get(name)
                if wave is None:
                    continue
                wave_arr = np.array([wave])
                if dust_law == "salim":
                    _sl_dust_kappa[name] = float(salim_attenuation(wave_arr, 1.0, **dust_kwargs)[0])
                else:
                    _sl_dust_kappa[name] = float(cardelli_extinction(wave_arr, 1.0)[0])
    else:
        Av_derived = Av  # store for the result even if not applied

    # --- SNR gating on individual lines ---
    excluded_lines: list[str] = []
    if snr_line > 0:
        fluxes, errors, excluded_lines = _filter_low_snr(
            fluxes, errors, snr_line,
        )
        if excluded_lines:
            logger.info(
                "Excluded %d lines below SNR=%.1f: %s",
                len(excluded_lines), snr_line, excluded_lines,
            )
        # Also filter posteriors to match.
        if posteriors:
            for name in excluded_lines:
                posteriors.pop(name, None)

    # --- NIV] doublet ratio validity check ---
    # NIV] 1483 (³P₂→¹S₀, M2) and 1486 (³P₁→¹S₀, E1 intercombination).
    # The ratio F(1483)/F(1486) is density-sensitive:
    #   - Low density (ne < 1e4):  ratio ≈ 1.50 (1483 brighter, g=5 vs 3)
    #   - High density (ne > 5e4): ratio < 1.0 (1483 collisionally de-excited)
    # Physical range: ~0 to ~1.53.  Reject if outside this with margin.
    _niv_rejected = False
    _niv1483 = fluxes.get("NIV_1483", 0.0)
    _niv1486 = fluxes.get("NIV_1486", 0.0)
    if _niv1483 > 0 and _niv1486 > 0:
        niv_ratio = _niv1483 / _niv1486
        if niv_ratio > 1.7:
            logger.warning(
                "NIV] ratio F(1483)/F(1486) = %.2f > 1.7 — exceeds physical "
                "low-density limit (~1.5); rejecting NIV] as a density "
                "diagnostic but KEEPING the summed flux for N³⁺/H⁺ "
                "(evaluated at the fallback intermediate/low density, to "
                "which N³⁺/H⁺ is only weakly sensitive).",
                niv_ratio,
            )
            # Only the *ratio* (density) is unphysical — usually noise in the
            # individual members.  The summed flux F(1483)+F(1486) is still a
            # valid measurement of the N³⁺ emission, so we keep both lines and
            # let the N³⁺/H⁺ abundance be computed with a fallback density
            # rather than throwing the ion (and ICF 5) away entirely.
            _niv_rejected = True
        else:
            logger.info(
                "NIV] ratio F(1483)/F(1486) = %.2f (physical range 0–1.5).",
                niv_ratio,
            )

    # --- Continuum-RMS flux limits for upper limits ---
    continuum_rms_limits = _compute_continuum_rms_limits(
        result, z, Av_derived, dust_law, **dust_kwargs,
    )

    # --- Method selection ---
    use_direct = False
    use_forward = False
    if method == "direct":
        use_direct = True
    elif method == "forward":
        use_forward = True
    elif method == "auto":
        # Check if [OIII] 4363 or O III] 1666 has sufficient SNR for direct method.
        has_auroral = False
        if "OIII_4363" in fluxes and "OIII_4363" in errors:
            snr_4363 = fluxes["OIII_4363"] / errors["OIII_4363"] if errors["OIII_4363"] > 0 else 0.0
            if snr_4363 >= snr_auroral:
                has_auroral = True
                logger.info("[OIII] 4363 SNR=%.1f >= %.1f; using direct method.", snr_4363, snr_auroral)
            else:
                logger.info("[OIII] 4363 SNR=%.1f < %.1f.", snr_4363, snr_auroral)
        if not has_auroral and "OIII_1666" in fluxes and "OIII_1666" in errors:
            snr_1666 = fluxes["OIII_1666"] / errors["OIII_1666"] if errors["OIII_1666"] > 0 else 0.0
            if snr_1666 >= snr_auroral:
                has_auroral = True
                logger.info("O III] 1666 SNR=%.1f >= %.1f; using direct method (UV auroral).", snr_1666, snr_auroral)
            else:
                logger.info("O III] 1666 SNR=%.1f < %.1f.", snr_1666, snr_auroral)
        if has_auroral:
            use_direct = True
        else:
            logger.info("No auroral line available; using strong-line method.")
    elif method != "strong_line":
        raise ValueError(
            f"Unknown method: {method!r}. "
            "Use 'auto', 'direct', 'forward', or 'strong_line'."
        )

    # --- Forward model ---
    if use_forward:
        from .forward import forward_model

        fwd_out = forward_model(
            fluxes, errors,
            sampler=forward_sampler,
            n_walkers=forward_n_walkers,
            n_steps=forward_n_steps,
            n_burn=forward_n_burn,
            n_live=forward_n_live,
            seed=forward_seed,
            progress=progress and forward_progress,
        )

        return AbundanceResult(
            method="forward",
            OH=fwd_out["OH"],
            OH_err=fwd_out.get("OH_err", np.nan),
            NO=fwd_out.get("NO"),
            NO_err=fwd_out.get("NO_err"),
            CO=fwd_out.get("CO"),
            CO_err=fwd_out.get("CO_err"),
            Te_high=fwd_out.get("Te"),
            Te_low=None,
            ne=fwd_out.get("ne"),
            Av=Av_derived,
            Av_err=Av_err_derived,
            ionic=fwd_out.get("ionic"),
            OH_posterior=fwd_out.get("OH_posterior"),
            NO_posterior=fwd_out.get("NO_posterior"),
            CO_posterior=fwd_out.get("CO_posterior"),
            NeO=fwd_out.get("NeO"),
            excluded_lines=excluded_lines if excluded_lines else None,
            _forward_result=fwd_out,
        )

    # --- Direct method ---
    primary_result = None
    _direct_failure: str | None = None

    # "auto" defers to _solve_Te_high, which engages the joint solve only
    # when all three O III lines clear snr_auroral; True forces the attempt
    # (it still falls back if a line is missing or the solve fails).
    if isinstance(self_consistent_OIII, str):
        if self_consistent_OIII != "auto":
            raise ValueError(
                f"self_consistent_OIII must be True, False or 'auto', "
                f"got {self_consistent_OIII!r}."
            )
        _self_consistent = True
    else:
        _self_consistent = bool(self_consistent_OIII)
    if self_consistent_point not in ("median", "intersection"):
        raise ValueError(
            f"self_consistent_point must be 'median' or 'intersection', "
            f"got {self_consistent_point!r}."
        )

    if use_direct:
        try:
            if is_mcmc and posteriors and "OIII_4363" in posteriors:
                direct_out = _run_direct_mcmc(
                    posteriors, Te_relation, n_posterior=n_posterior,
                    progress=progress, ne_high_max=ne_high_max,
                    snr_ne=snr_ne, snr_logU=snr_logU, marginalize_logU=marginalize_logU,
                    icf_method=icf_method, co_icf_method=co_icf_method, snr_NO=snr_NO, icf_tier=icf_tier, no_oxygen_tracer=no_oxygen_tracer,
                    logU_diagnostic=logU_diagnostic,
                    logU_ne=logU_ne,
                    logU_override=logU_override,
                    logU_override_err=logU_override_err,
                    continuum_rms_limits=continuum_rms_limits,
                    niv_rejected=_niv_rejected,
                    ne_low_override=ne_low_override,
                    ne_mid_override=ne_mid_override,
                    ne_high_override=ne_high_override,
                    z=_z_ne,
                    self_consistent_OIII=_self_consistent,
                    self_consistent_ne_limits=self_consistent_ne_limits,
                    self_consistent_point=self_consistent_point,
                    snr_auroral=snr_auroral,
                    oiii_coll_file=oiii_coll_file,
                    Av=Av_derived,
                    # dust_correct=False: the caller's fluxes are final, so
                    # no per-draw correction (it used to be applied anyway).
                    Av_err=Av_err if dust_correct else None,
                    Av_prior=Av_prior, dust_law=dust_law,
                    dust_kwargs=dust_kwargs,
                )
            else:
                direct_out = _run_direct(
                    fluxes, errors, Te_relation, n_mc,
                    progress=progress, ne_high_max=ne_high_max,
                    snr_ne=snr_ne, snr_logU=snr_logU, marginalize_logU=marginalize_logU,
                    icf_method=icf_method, co_icf_method=co_icf_method, snr_NO=snr_NO, icf_tier=icf_tier, no_oxygen_tracer=no_oxygen_tracer,
                    logU_diagnostic=logU_diagnostic,
                    logU_ne=logU_ne,
                    logU_override=logU_override,
                    logU_override_err=logU_override_err,
                    continuum_rms_limits=continuum_rms_limits,
                    niv_rejected=_niv_rejected,
                    ne_low_override=ne_low_override,
                    ne_mid_override=ne_mid_override,
                    ne_high_override=ne_high_override,
                    z=_z_ne,
                    self_consistent_OIII=_self_consistent,
                    self_consistent_ne_limits=self_consistent_ne_limits,
                    self_consistent_point=self_consistent_point,
                    snr_auroral=snr_auroral,
                    oiii_coll_file=oiii_coll_file,
                    Av=Av_derived,
                    # Resample A_V only when this call applied the correction.
                    Av_err=Av_err if dust_correct else None,
                    Av_prior=Av_prior, dust_law=dust_law,
                    dust_kwargs=dust_kwargs,
                )

            primary_result = AbundanceResult(
                method="direct",
                OH=direct_out["OH"],
                OH_err=direct_out["OH_err"],
                NO=direct_out.get("NO"),
                NO_err=direct_out.get("NO_err"),
                CO=direct_out.get("CO"),
                CO_err=direct_out.get("CO_err"),
                Te_high=direct_out.get("Te_high"),
                Te_high_err=direct_out.get("Te_high_err"),
                Te_mid=direct_out.get("Te_mid"),
                Te_mid_err=direct_out.get("Te_mid_err"),
                Te_low=direct_out.get("Te_low"),
                Te_low_err=direct_out.get("Te_low_err"),
                ne=direct_out.get("ne"),
                Av=Av_derived,
                Av_err=Av_err_derived,
                Av_posterior=direct_out.get("Av_posterior"),
                ionic=direct_out.get("ionic"),
                ionic_upper_limits=direct_out.get("ionic_upper_limits"),
                ionic_ul_details=direct_out.get("ionic_ul_details"),
                OH_posterior=direct_out.get("OH_posterior"),
                NO_posterior=direct_out.get("NO_posterior"),
                CO_posterior=direct_out.get("CO_posterior"),
                SO=direct_out.get("SO"),
                SO_err=direct_out.get("SO_err"),
                NeO=direct_out.get("NeO"),
                NeO_err=direct_out.get("NeO_err"),
                ArO=direct_out.get("ArO"),
                ArO_err=direct_out.get("ArO_err"),
                logU=direct_out.get("logU"),
                logU_err=direct_out.get("logU_err"),
                ne_low=direct_out.get("ne_low"),
                ne_mid=direct_out.get("ne_mid"),
                ne_high=direct_out.get("ne_high"),
                ne_Opp=direct_out.get("ne_Opp"),
                icf_method=direct_out.get("icf_method"),
                NO_icf_name=direct_out.get("NO_icf_name"),
                NO_oxygen_tracer=direct_out.get("NO_oxygen_tracer"),
                excluded_lines=excluded_lines if excluded_lines else None,
                NO_tiers=direct_out.get("NO_tiers"),
                icf_values=direct_out.get("icf_values"),
                failures=direct_out.get("failures"),
                diagnostics=direct_out.get("diagnostics"),
                Te_diagnostic=direct_out.get("Te_diagnostic"),
                ne_Opp_err=direct_out.get("ne_Opp_err"),
                ne_Opp_is_upper_limit=direct_out.get("ne_Opp_is_upper_limit", False),
                Te_ne_selfconsistent=direct_out.get("selfconsistent_OIII"),
            )

            # Report what each single ratio would have given on its own, so the
            # effect of the adopted diagnostic is visible rather than implied.
            # Point estimates: a second MC/posterior pass per alternative would
            # roughly double the runtime for a cross-check.
            _alts = direct_out.get("alt_single_ratio") or {}
            _alt_map: dict[str, AbundanceResult] = {}
            if _alts:
                _alt_map = {
                    f"direct_{key}": AbundanceResult(
                        method=f"direct ({_TE_DIAG_LABELS[key]}, point estimate)",
                        OH=val["OH"],
                        OH_err=np.nan,
                        Te_high=val["Te_high"],
                        Te_low=val["Te_low"],
                        Te_mid=val["Te_mid"],
                        ne_Opp=val["ne_Opp"],
                        Te_diagnostic=key,
                        Av=Av_derived,
                        Av_err=Av_err_derived,
                        ionic=val["ionic"],
                    )
                    for key, val in _alts.items()
                }

            # The pure-UV C/O: C III] 1907,1909 against O III] 1661,1666 instead
            # of the optical [OIII] 5007.  Both lines sit ~240 A apart, so it is
            # nearly reddening-free and needs no Hbeta -- a genuinely different
            # systematic from the adopted value, worth seeing side by side.
            if direct_out.get("CO_uv") is not None:
                _alt_map["CO_uv"] = AbundanceResult(
                    method="C/O (UV only: CIII] / O III] 1661,1666)",
                    OH=np.nan,
                    OH_err=np.nan,
                    CO=direct_out["CO_uv"],
                    CO_err=direct_out.get("CO_uv_err"),
                    Te_high=direct_out.get("Te_high"),
                    ne_Opp=direct_out.get("ne_Opp"),
                    Av=Av_derived,
                    Av_err=Av_err_derived,
                )
            if _alt_map:
                primary_result.alt_results = _alt_map
            primary_result.oiii_uv_doublet = direct_out.get("oiii_uv_doublet")
        except ValueError as exc:
            # The direct method needs an invertible auroral ratio.  When the
            # line fit does not provide one, "auto" should degrade to the
            # strong-line method rather than take the whole call down with it;
            # an explicit method="direct" still raises, because there the
            # caller asked for this specific measurement.
            if method != "auto":
                raise
            logger.warning(
                "Direct method failed (%s); falling back to strong-line.", exc,
            )
            primary_result = None
            _direct_failure = str(exc)

    # Inject per-line Balmer decrement details into diagnostics.
    if _balmer_info and primary_result is not None and primary_result.diagnostics is not None:
        if _balmer_info.get("method") == "joint":
            parts = []
            for r in _balmer_info["individual"]:
                pull = (
                    (r["flux"] - r["model"]) / r["flux_err"]
                    if r["flux_err"] > 0 else float("nan")
                )
                parts.append(f"{r['line']} {pull:+.1f}σ")
            dof = _balmer_info["dof"]
            primary_result.diagnostics["A_V"] = (
                f"joint fit to {_balmer_info['n_lines']} Balmer lines "
                f"(χ²={_balmer_info['chi2']:.2f}/{dof} dof); residuals: "
                + ", ".join(parts)
            )
        else:
            anchor_label = "Hα" if _balmer_info.get("anchor") == "HALPHA" else "Hβ"
            parts = []
            for r in _balmer_info["individual"]:
                parts.append(
                    f"{r['line']}/{anchor_label} → A_V={r['Av']:.3f}±{r['Av_err']:.3f}"
                )
            primary_result.diagnostics["A_V"] = (
                f"weighted mean of {_balmer_info['n_lines']} decrements "
                f"(anchor={anchor_label}): " + "; ".join(parts)
            )

    if primary_result is None:
        # --- Strong-line method ---
        try:
            primary_result = _run_strong_line(
                fluxes, errors, is_mcmc, posteriors, n_mc, n_posterior,
                progress, Av_derived, Av_err_derived, excluded_lines,
                dust_kappa=_sl_dust_kappa,
            )
        except ValueError as exc:
            # No usable (single-valued) ratio set: report O/H as unavailable
            # rather than inventing one, and keep the dust/Lya results.
            logger.warning("Strong-line O/H unavailable: %s", exc)
            primary_result = AbundanceResult(
                method="strong_line", OH=np.nan, OH_err=np.nan,
                Av=Av_derived, Av_err=Av_err_derived,
                excluded_lines=excluded_lines if excluded_lines else None,
            )
            primary_result.failures = {"strong_line": str(exc)}
        if _direct_failure is not None:
            primary_result.failures = dict(primary_result.failures or {})
            primary_result.failures["direct method"] = _direct_failure

    # --- Auto mode: run the alternative method for comparison ---
    if method == "auto":
        # Keep the single-ratio comparisons already attached above.
        alt = dict(primary_result.alt_results or {})
        if primary_result.method == "direct":
            # Also run strong-line for comparison.
            try:
                alt["strong_line"] = _run_strong_line(
                    fluxes, errors, is_mcmc, posteriors, n_mc, n_posterior,
                    progress, Av_derived, Av_err_derived, excluded_lines,
                    dust_kappa=_sl_dust_kappa,
                )
            except Exception:
                logger.info("Alternative strong-line method failed; skipping.")
            # The single-ratio T_e comparisons (direct_4363 / direct_1666)
            # are attached to primary_result above, from the densities the
            # direct run actually used.
        elif primary_result.method == "strong_line":
            # Also try direct if 4363 is present (even if SNR was below threshold).
            has_auroral_alt = (
                ("OIII_4363" in fluxes and fluxes.get("OIII_4363", 0) > 0)
                or ("OIII_1666" in fluxes and fluxes.get("OIII_1666", 0) > 0)
            )
            if has_auroral_alt:
                try:
                    if is_mcmc and posteriors and ("OIII_4363" in posteriors or "OIII_1666" in posteriors):
                        d_out = _run_direct_mcmc(
                            posteriors, Te_relation, n_posterior=n_posterior,
                            progress=progress, ne_high_max=ne_high_max,
                            snr_ne=snr_ne, snr_logU=snr_logU, marginalize_logU=marginalize_logU,
                            icf_method=icf_method, co_icf_method=co_icf_method, snr_NO=snr_NO, icf_tier=icf_tier, no_oxygen_tracer=no_oxygen_tracer,
                            logU_diagnostic=logU_diagnostic,
                            logU_ne=logU_ne,
                    logU_override=logU_override,
                    logU_override_err=logU_override_err,
                            niv_rejected=_niv_rejected,
                            ne_low_override=ne_low_override,
                            ne_mid_override=ne_mid_override,
                            ne_high_override=ne_high_override,
                            z=_z_ne,
                            self_consistent_OIII=_self_consistent,
                            self_consistent_ne_limits=self_consistent_ne_limits,
                            self_consistent_point=self_consistent_point,
                            snr_auroral=snr_auroral,
                            oiii_coll_file=oiii_coll_file,
                            Av=Av_derived,
                            Av_err=Av_err if dust_correct else None,
                            Av_prior=Av_prior, dust_law=dust_law,
                            dust_kwargs=dust_kwargs,
                        )
                    else:
                        d_out = _run_direct(
                            fluxes, errors, Te_relation, n_mc,
                            progress=progress, ne_high_max=ne_high_max,
                            snr_ne=snr_ne, snr_logU=snr_logU, marginalize_logU=marginalize_logU,
                            icf_method=icf_method, co_icf_method=co_icf_method, snr_NO=snr_NO, icf_tier=icf_tier, no_oxygen_tracer=no_oxygen_tracer,
                            logU_diagnostic=logU_diagnostic,
                            logU_ne=logU_ne,
                    logU_override=logU_override,
                    logU_override_err=logU_override_err,
                            niv_rejected=_niv_rejected,
                            ne_low_override=ne_low_override,
                            ne_mid_override=ne_mid_override,
                            ne_high_override=ne_high_override,
                            z=_z_ne,
                            self_consistent_OIII=_self_consistent,
                            self_consistent_ne_limits=self_consistent_ne_limits,
                            self_consistent_point=self_consistent_point,
                            snr_auroral=snr_auroral,
                            oiii_coll_file=oiii_coll_file,
                            Av=Av_derived,
                            Av_err=Av_err if dust_correct else None,
                            Av_prior=Av_prior, dust_law=dust_law,
                            dust_kwargs=dust_kwargs,
                        )
                    alt["direct"] = AbundanceResult(
                        method="direct",
                        OH=d_out["OH"],
                        OH_err=d_out["OH_err"],
                        NO=d_out.get("NO"),
                        NO_err=d_out.get("NO_err"),
                        CO=d_out.get("CO"),
                        CO_err=d_out.get("CO_err"),
                        Te_high=d_out.get("Te_high"),
                        Te_low=d_out.get("Te_low"),
                        ne=d_out.get("ne"),
                        Av=Av_derived,
                        Av_err=Av_err_derived,
                        ionic=d_out.get("ionic"),
                        failures=d_out.get("failures"),
                    )
                except Exception:
                    logger.info("Alternative direct method failed; skipping.")
        if alt:
            primary_result.alt_results = alt

    # --- Lyα escape fraction ---
    if _lya_obs_flux > 0 and _lya_obs_err > 0:
        _Av_for_esc = Av_derived if Av_derived is not None else 0.0
        _Av_err_for_esc = Av_err_derived if Av_err_derived is not None and np.isfinite(Av_err_derived) else 0.0

        # The MC path draws Lya and A_V once per draw, so it carries the A_V
        # uncertainty; the analytic one cannot, so use it only when A_V is
        # exact.
        if is_mcmc or _Av_err_for_esc > 0:
            lya_esc_out = compute_lya_escape_fraction_mc(
                _lya_obs_flux, _lya_obs_err,
                fluxes, errors,
                Av=_Av_for_esc, Av_err=_Av_err_for_esc,
                Av_prior=Av_prior,
                dust_law=dust_law, n_mc=n_mc,
                **dust_kwargs,
            )
            if lya_esc_out["n_lines"] > 0:
                primary_result.lya_f_esc = lya_esc_out["f_esc"]
                primary_result.lya_f_esc_err = lya_esc_out["f_esc_err"]
                primary_result.lya_f_esc_posterior = lya_esc_out["f_esc_posterior"]
                primary_result.lya_f_esc_details = lya_esc_out
                logger.info(
                    "Lyα f_esc = %.3f (+%.3f/-%.3f) from %d Balmer lines (MC).",
                    lya_esc_out["f_esc"],
                    lya_esc_out["f_esc_err"][1],
                    lya_esc_out["f_esc_err"][0],
                    lya_esc_out["n_lines"],
                )
        else:
            lya_esc_out = compute_lya_escape_fraction(
                _lya_obs_flux, _lya_obs_err,
                fluxes, errors,
            )
            if lya_esc_out["n_lines"] > 0:
                primary_result.lya_f_esc = lya_esc_out["f_esc"]
                primary_result.lya_f_esc_err = lya_esc_out["f_esc_err"]
                primary_result.lya_f_esc_details = lya_esc_out
                logger.info(
                    "Lyα f_esc = %.3f +/- %.3f from %d Balmer lines.",
                    lya_esc_out["f_esc"],
                    lya_esc_out["f_esc_err"],
                    lya_esc_out["n_lines"],
                )

    return primary_result
