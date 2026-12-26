"""Continuum fitting via iterative σ-clipped polynomial or median filter."""

from __future__ import annotations

import logging

import numpy as np

from .lines import REST_LINES_A, canonical_line_keys, canonical_line_names
from .resolution import sigma_inst_A

logger = logging.getLogger(__name__)

_DEFAULT_MOVING_AVERAGE_WINDOW = 75
_MA_CLIP_NSIGMA = 3.0  # σ_inst radius around each line where clipping is applied

_C_KMS = 299792.458
# Velocity half-widths of the line masks.  A line is masked over
# max(mask_kms, n σ_inst) whatever its S/N: its wings sit below any
# significance cut in a noisy spectrum but still bias a median filter.
DEFAULT_MASK_KMS = 600.0
DEFAULT_MASK_KMS_STRONG = 1500.0
_MASK_NSIGMA_STRONG = 8.0
# Lines strong enough that their wings need the wider window (the same set
# as the line-free stellar-continuum fits of the stacking project).
STRONG_LINES = frozenset({
    "HALPHA", "HBETA", "HGAMMA", "OIII_4959", "OIII_5007", "NII_6549", "NII_6585",
    "OII_3726", "OII_3729", "OII_doublet", "NeIII_3869", "CIII]_1907", "CIII]_1909",
})


def line_mask_half_widths(
    line_names: list[str],
    z: float,
    wave_um: np.ndarray,
    *,
    grating: str | None = None,
    R: float | None = None,
    mask_kms: float | None = None,
    mask_kms_strong: float | None = None,
    line_mask_nsigma: float = 5.0,
    mask_kms_lines: dict[str, float] | None = None,
) -> dict[str, float]:
    """Observed-frame half-width of the continuum mask around each line.

    Parameters
    ----------
    line_names : list of str
        Lines to mask (keys of ``REST_LINES_A``; unknown keys are skipped).
    z : float
        Source redshift.
    wave_um : np.ndarray
        Observed wavelength grid in microns (for the instrumental width).
    grating, R : optional
        Resolution model, as in :func:`jwspecfit.resolution.sigma_inst_A`.
    mask_kms, mask_kms_strong : float, optional
        Velocity half-width for ordinary and for :data:`STRONG_LINES`
        (default :data:`DEFAULT_MASK_KMS` and
        :data:`DEFAULT_MASK_KMS_STRONG`).  Zero (or negative) switches the
        mask off for that class.
    line_mask_nsigma : float
        Floor of an ordinary line's window in instrumental σ (default 5);
        strong lines use 8.
    mask_kms_lines : dict of str to float, optional
        Per-line velocity half-width replacing the class value (used to
        widen the mask around one line).

    Returns
    -------
    dict of str to float
        ``{line: half-width in Å}``; a disabled line maps to 0.  A broad
        component (``_BROAD`` / ``_BROAD2``) takes its base line's class.
    """
    kms_weak = DEFAULT_MASK_KMS if mask_kms is None else float(mask_kms)
    kms_strong = DEFAULT_MASK_KMS_STRONG if mask_kms_strong is None else float(mask_kms_strong)
    overrides = dict(canonical_line_keys(mask_kms_lines or {}, warn=False))
    names = [n for n in canonical_line_names(list(line_names)) if n in REST_LINES_A]
    if not names:
        return {}
    lam_obs = np.array([REST_LINES_A[n] * (1.0 + z) for n in names])
    wave_A = wave_um * 1e4
    sig_grid = sigma_inst_A(wave_um, grating=grating, R=R)
    sig = sig_grid[np.argmin(np.abs(wave_A[:, None] - lam_obs[None, :]), axis=0)]
    halves = {}
    for name, lam, s in zip(names, lam_obs, sig):
        strong = name.replace("_BROAD2", "").replace("_BROAD", "") in STRONG_LINES
        kms = overrides.get(name, kms_strong if strong else kms_weak)
        nsig = _MASK_NSIGMA_STRONG if strong else line_mask_nsigma
        halves[name] = max(lam * kms / _C_KMS, nsig * s) if kms > 0 else 0.0
    return halves


def _window_mask(wave_A: np.ndarray, z: float, halves: dict[str, float]) -> np.ndarray:
    """Union of the line windows (overlapping windows merge into one run)."""
    mask = np.zeros(len(wave_A), dtype=bool)
    for name, half in halves.items():
        if half > 0:
            mask |= np.abs(wave_A - REST_LINES_A[name] * (1.0 + z)) < half
    return mask


def _fill_gaps(x: np.ndarray, y: np.ndarray, use: np.ndarray, k: int) -> np.ndarray:
    """Fill every run of unused pixels by a line between local medians.

    Each run is bridged linearly from the median (in *x* and *y*) of up to
    *k* used pixels on its left to that of up to *k* used pixels on its
    right; a run at either end of the array takes the one-sided median.
    Anchoring on medians rather than on the single adjacent pixels keeps a
    low-S/N spectrum from setting the whole fill with two noisy pixels.

    Parameters
    ----------
    x, y : np.ndarray
        Coordinates and values.
    use : np.ndarray of bool
        Pixels to keep; at least one must be ``True``.
    k : int
        Number of anchor pixels per side (at least 1).

    Returns
    -------
    np.ndarray
        Copy of *y* with the unused pixels filled.
    """
    out = np.array(y, dtype=float)
    good = np.flatnonzero(use)
    bad = ~use
    edges = np.flatnonzero(np.diff(np.concatenate(([0], bad.astype(np.int8), [0]))))
    for start, stop in zip(edges[::2], edges[1::2]):
        n_left = np.searchsorted(good, start)
        left, right = good[max(n_left - k, 0):n_left], good[n_left:n_left + k]
        if left.size and right.size:
            xl, yl = np.median(x[left]), np.median(y[left])
            xr, yr = np.median(x[right]), np.median(y[right])
            out[start:stop] = yl + (yr - yl) * (x[start:stop] - xl) / (xr - xl)
        else:
            out[start:stop] = np.median(y[left if left.size else right])
    return out


def fit_continuum(
    wave_um: np.ndarray,
    flux_ujy: np.ndarray,
    err_ujy: np.ndarray,
    z: float,
    line_names: list[str],
    *,
    grating: str | None = None,
    R: float | None = None,
    deg: int = 2,
    clip_sigma: float = 2.5,
    n_iter: int = 5,
    line_mask_nsigma: float = 5.0,
    moving_average: bool | int = False,
    lya_break: bool = False,
    return_err: bool = False,
    mask_kms: float | None = None,
    mask_kms_strong: float | None = None,
    mask_kms_lines: dict[str, float] | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Fit a continuum with emission-line masking.

    Two modes are available:

    - **Polynomial** (default): fit a polynomial of degree *deg* to unmasked
      pixels with iterative σ-clipping.
    - **Median filter** (``moving_average``): a
      ``scipy.ndimage.median_filter`` followed by a boxcar of the same
      width, run on the full pixel grid after the masked pixels have been
      filled in.  Useful for stacked spectra where the continuum shape
      varies across the wavelength range.

    Both modes mask a fixed velocity window around every line in
    *line_names*, whatever its S/N: ``max(mask_kms, line_mask_nsigma σ_inst)``
    for ordinary lines and ``max(mask_kms_strong, 8 σ_inst)`` for
    :data:`STRONG_LINES` (Hα, Hβ, Hγ, [O III], [N II], [O II], [Ne III]
    3869, C III]).  Overlapping windows merge.  The windows replace the
    old masks of ``max(3 σ_inst, 20 Å)`` (median filter, clipping only
    pixels > *clip_sigma* above the continuum) and
    ``max(6 σ_inst, 20 Å)`` (polynomial): in a noisy spectrum a strong
    line's wings sit below any significance cut, survive, and were smeared
    into the continuum as a hump under the line.

    Parameters
    ----------
    wave_um : np.ndarray
        Observed wavelength in microns.
    flux_ujy : np.ndarray
        Flux density in µJy.
    err_ujy : np.ndarray
        Uncertainty in µJy.
    z : float
        Source redshift.
    line_names : list of str
        Emission lines to mask (keys of ``REST_LINES_A``).
    grating : str, optional
        Grating name for resolution model.
    R : float, optional
        Resolving power (overrides *grating*).
    deg : int
        Polynomial degree (default 2).  Ignored when *moving_average* is
        active.
    clip_sigma : float
        Sigma-clipping threshold (default 2.5).
    n_iter : int
        Number of clipping iterations (default 5).
    line_mask_nsigma : float
        Floor of an ordinary line's mask half-width, in instrumental σ
        (default 5; strong lines use 8).
    moving_average : bool or int
        If ``False`` (default), use the polynomial continuum.  If ``True``,
        use a median filter with a default window of
        {default_win} pixels.  If an ``int``, use that as the window size.
    return_err : bool
        If ``True``, also return the 1σ uncertainty on the continuum.
        Needed for an equivalent-width error, where the continuum term
        is often larger than the line-flux term.  Default ``False``, so
        existing callers are unaffected.
    mask_kms : float, optional
        Velocity half-width (km/s) of an ordinary line's mask; ``None``
        means 600.  Zero switches these masks off.
    mask_kms_strong : float, optional
        Velocity half-width (km/s) of a strong line's mask; ``None`` means
        1500.  Zero switches these masks off.
    mask_kms_lines : dict of str to float, optional
        Per-line half-width (km/s) replacing the class value, e.g. after
        :func:`jwspecfit.fit_lines` widened one line's mask.

    Returns
    -------
    np.ndarray or tuple of np.ndarray
        Continuum evaluated at each pixel (µJy).  With *return_err*, the
        pair ``(continuum, continuum_err)``.

    Notes
    -----
    The uncertainty comes from the polynomial coefficient covariance,
    propagated as ``sigma(lambda)^2 = v C v.T`` with *v* the Vandermonde
    row.  It uses numpy's **scaled** covariance, which multiplies by the
    reduced chi-square: a low-order polynomial is an approximation to a
    real continuum rather than the truth, and the scaling lets a poor fit
    widen the error instead of hiding behind the formal one.

    In the median-filter path each masked run (lines, invalid pixels and
    clipped outliers) is filled by a straight line between the medians of
    up to half a filter window of unmasked pixels on either side, so the
    filters see a uniform grid and their window is a fixed width in
    wavelength.  The positive outliers within ``max(3 σ_inst, 20 Å)`` of a
    line are still clipped iteratively on top of the velocity mask.

    The median-filter path (*moving_average*) has no parametric
    covariance, so its uncertainty is returned as NaN -- "unavailable",
    not zero.  The same applies when there are too few unmasked pixels to
    estimate a covariance at all (numpy needs more than ``deg + 2``).
    """.format(default_win=_DEFAULT_MOVING_AVERAGE_WINDOW)
    line_names = canonical_line_names(line_names)
    wave_A = wave_um * 1e4
    valid = np.isfinite(flux_ujy) & np.isfinite(err_ujy) & (err_ujy > 0)

    # Exclude everything blueward of Lyman-alpha (1215.67 Å rest-frame)
    # from the fit.  The IGM absorbs flux shortward of Ly-α, so those pixels
    # are not continuum: with lya_break the output is zeroed there anyway,
    # and fitting them used to drag the red-side continuum down (to 0.3x
    # on a G140M test).
    _LYA_REST_A = 1215.670
    lya_obs_A = _LYA_REST_A * (1.0 + z)
    valid &= wave_A >= lya_obs_A

    # Resolve moving_average window size.
    if moving_average is True:
        _ma_window = _DEFAULT_MOVING_AVERAGE_WINDOW
    elif moving_average:
        _ma_window = int(moving_average)
    else:
        _ma_window = 0

    # ---- Moving-average (median filter + boxcar) path ----
    if _ma_window > 0:
        from scipy.ndimage import median_filter, uniform_filter1d

        sig_inst = sigma_inst_A(wave_um, grating=grating, R=R)
        line_mask = _window_mask(wave_A, z, line_mask_half_widths(
            line_names, z, wave_um, grating=grating, R=R, mask_kms=mask_kms,
            mask_kms_strong=mask_kms_strong, line_mask_nsigma=line_mask_nsigma,
            mask_kms_lines=mask_kms_lines,
        ))

        # Build a narrow "near-line" mask: pixels within ±_MA_CLIP_NSIGMA
        # of any known line.  Sigma-clipping is restricted to these pixels;
        # pixels far from lines are never removed.
        near_line = np.zeros(len(wave_A), dtype=bool)
        for name in line_names:
            if name not in REST_LINES_A:
                continue
            lam_obs_A = REST_LINES_A[name] * (1.0 + z)
            idx_near = np.argmin(np.abs(wave_A - lam_obs_A))
            clip_half = max(_MA_CLIP_NSIGMA * sig_inst[idx_near], 20.0)
            near_line |= np.abs(wave_A - lam_obs_A) < clip_half

        good = valid & ~line_mask
        n_good = int(np.sum(good))
        if n_good < 3:
            logger.warning(
                "Too few unmasked valid pixels (%d) for median filter; returning zeros.",
                n_good,
            )
            zeros = np.zeros_like(flux_ujy)
            return (zeros, np.full_like(flux_ujy, np.nan)) if return_err else zeros

        # Odd window, no longer than the grid.
        win = min(_ma_window, len(wave_um))
        if win % 2 == 0:
            win += 1
        win = min(win, len(wave_um))

        def _smooth(use: np.ndarray) -> np.ndarray:
            # Filters run on the full grid with the gaps filled, so the
            # window is a fixed width in wavelength.  A boxcar pass smooths
            # out the median filter's staircase.
            filled = _fill_gaps(wave_um, flux_ujy, use, k=max(win // 2, 1))
            return uniform_filter1d(median_filter(filled, size=win), size=win)

        mask = good
        cont = _smooth(mask)
        for _ in range(n_iter):
            resid = flux_ujy - cont
            # Only clip positive outliers near known line positions.
            norm_resid = np.where(err_ujy > 0, resid / err_ujy, 0.0)
            clip_out = near_line & (norm_resid >= clip_sigma)
            new_mask = good & ~clip_out
            if np.sum(new_mask) < 3 or np.array_equal(new_mask, mask):
                break
            mask = new_mask
            cont = _smooth(mask)
        continuum = cont

        if lya_break:
            continuum = _apply_lya_break(wave_A, continuum, lya_obs_A)
        if return_err:
            # A median filter has no parametric covariance, so there is no
            # honest uncertainty to hand back.  NaN says "unavailable"
            # rather than implying zero error.
            return continuum, np.full_like(continuum, np.nan)
        return continuum

    # ---- Polynomial path (default) ----
    # Build line mask.
    line_mask = _window_mask(wave_A, z, line_mask_half_widths(
        line_names, z, wave_um, grating=grating, R=R, mask_kms=mask_kms,
        mask_kms_strong=mask_kms_strong, line_mask_nsigma=line_mask_nsigma,
        mask_kms_lines=mask_kms_lines,
    ))

    use = valid & ~line_mask
    if np.sum(use) < deg + 1:
        logger.warning("Too few continuum pixels (%d); returning zeros.", np.sum(use))
        zeros = np.zeros_like(flux_ujy)
        return (zeros, np.full_like(flux_ujy, np.nan)) if return_err else zeros

    # Normalise wavelength for numerical stability.
    w_norm = (wave_um - wave_um[use].mean()) / wave_um[use].std()

    weights = np.where(use, 1.0 / err_ujy, 0.0)
    mask = use.copy()

    for _ in range(n_iter):
        if np.sum(mask) < deg + 1:
            break
        coeffs = np.polyfit(w_norm[mask], flux_ujy[mask], deg, w=weights[mask])
        cont = np.polyval(coeffs, w_norm)
        resid = flux_ujy - cont
        # Clip in error-normalised space so that noisy pixels (large err)
        # are not preferentially removed.  Only clip positive outliers
        # (emission above continuum).
        norm_resid = np.where(err_ujy > 0, resid / err_ujy, 0.0)
        mask = use & (norm_resid < clip_sigma)

    # Final fit on clipped pixels.  ``cov=True`` also returns the
    # coefficient covariance, which is the only route to a continuum
    # uncertainty -- and hence to an equivalent-width uncertainty that
    # is not just the line-flux term.  numpy needs more than deg + 2
    # points to estimate it.
    cov = None
    if np.sum(mask) >= deg + 1:
        if return_err and np.sum(mask) > deg + 2:
            coeffs, cov = np.polyfit(
                w_norm[mask], flux_ujy[mask], deg, w=weights[mask], cov=True,
            )
        else:
            coeffs = np.polyfit(w_norm[mask], flux_ujy[mask], deg, w=weights[mask])

    continuum = np.polyval(coeffs, w_norm)
    if lya_break:
        continuum = _apply_lya_break(wave_A, continuum, lya_obs_A)
    if not return_err:
        return continuum

    if cov is None:
        logger.warning(
            "Continuum covariance needs more than deg + 2 = %d points, have "
            "%d; continuum uncertainty unavailable.", deg + 2, int(np.sum(mask)),
        )
        return continuum, np.full_like(continuum, np.nan)

    # sigma(lambda)^2 = v(lambda) C v(lambda)^T, with v the Vandermonde row
    # in the same descending-power order np.polyval expects.
    vander = np.vander(w_norm, deg + 1)
    var = np.einsum("ij,jk,ik->i", vander, cov, vander)
    cont_err = np.sqrt(np.clip(var, 0.0, None))
    if lya_break:
        # The continuum is forced to zero blueward of the break, so its
        # uncertainty goes with it.
        cont_err = np.where(wave_A < lya_obs_A, 0.0, cont_err)
    return continuum, cont_err


def _apply_lya_break(
    wave_A: np.ndarray,
    continuum: np.ndarray,
    lya_obs_A: float,
) -> np.ndarray:
    """Set continuum blueward of Lyα to zero.

    At z > 5, the mean IGM transmission blueward of Lyα is < 5%,
    so the intrinsic continuum is effectively extinguished.  For
    de-redshifted stacks of high-z galaxies, the blue-side flux is
    consistent with zero.

    Parameters
    ----------
    wave_A : np.ndarray
        Observed wavelength in Angstroms.
    continuum : np.ndarray
        Continuum array to modify.
    lya_obs_A : float
        Observed Lyα wavelength (Å).

    Returns
    -------
    np.ndarray
        Continuum with blue side set to zero.
    """
    out = continuum.copy()
    out[wave_A < lya_obs_A] = 0.0

    # Linear ramp from zero at Lyα to the moving-average value at
    # Lyα + ramp_width.  The moving average overestimates the continuum
    # near the break because it smooths over the Lyα emission; the ramp
    # corrects this by forcing the continuum to rise linearly from the
    # break rather than following the biased moving average.
    _ramp_width_A = 5.0  # Å — ramp from 1216 to 1221
    ramp_hi = lya_obs_A + _ramp_width_A
    ramp_mask = (wave_A >= lya_obs_A) & (wave_A < ramp_hi)
    if np.any(ramp_mask):
        # Value the continuum should reach at the end of the ramp.
        idx_ramp_end = np.argmin(np.abs(wave_A - ramp_hi))
        cont_at_ramp_end = continuum[idx_ramp_end]
        # Linear interpolation from 0 at lya_obs to cont_at_ramp_end.
        frac = (wave_A[ramp_mask] - lya_obs_A) / _ramp_width_A
        out[ramp_mask] = cont_at_ramp_end * frac

    return out
