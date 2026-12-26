"""How much of each line's flux does the internal continuum absorb?

The continuum estimator (:func:`jwspecfit.continuum.fit_continuum`) is run on
a test spectrum built from what the fit found: a flat continuum plus the
best-fit line model, with the data's error spectrum.  Whatever the estimator
returns above the flat level, integrated over a line's window and divided by
the line's flux, is the fraction of that line it would fold into the
continuum.
"""

from __future__ import annotations

import logging

import numpy as np

from .continuum import _C_KMS, fit_continuum, line_mask_half_widths
from .io import _ujy_to_flam
from .lines import REST_LINES_A

logger = logging.getLogger(__name__)

DEFAULT_MAX_ABSORBED_FRAC = 0.01
WIDEN_FACTOR = 1.5
MAX_WIDEN_ITER = 3
_SNR_MIN = 3.0
_WINDOW_NSIGMA = 3.0


def absorbed_fractions(
    wave_um: np.ndarray,
    err_ujy: np.ndarray,
    model_ujy: np.ndarray,
    continuum_ujy: np.ndarray,
    lines: dict,
    cont_kwargs: dict,
) -> dict[str, float]:
    """Fraction of each line's flux the continuum estimator absorbs.

    Parameters
    ----------
    wave_um : np.ndarray
        Observed wavelength grid (µm).
    err_ujy : np.ndarray
        The data's error spectrum (µJy).
    model_ujy : np.ndarray
        Best-fit emission-line model (µJy, continuum-subtracted).
    continuum_ujy : np.ndarray
        The fitted continuum; its median sets the flat test level.
    lines : dict
        ``{name: result}`` with ``centroid_A``, ``sigma_A`` and ``flux``
        (``LineResult`` or ``MCMCLineResult``).
    cont_kwargs : dict
        Keyword arguments of :func:`fit_continuum` used for the fit (``z``,
        ``line_names``, ``moving_average``, the mask settings, ...).

    Returns
    -------
    dict of str to float
        ``{name: absorbed fraction}``; NaN for a non-positive flux or width.

    Notes
    -----
    The window is ±3 σ of the fitted line, so the fraction is a mild
    overestimate of the flux a Gaussian fit loses to a smooth excess
    (that loss weights the excess over about ±1.8 σ).  The estimator is
    unchanged by adding a constant (median filter, boxcar, gap fill and a
    weighted polynomial all commute with it, and clipping uses residuals),
    so one flat level stands for the local level at every line.  The Lyα
    break is left off in the test: it is a fixed edge, not absorption.
    """
    wave_A = wave_um * 1e4
    level = float(np.nanmedian(continuum_ujy[np.isfinite(continuum_ujy)])) if np.any(
        np.isfinite(continuum_ujy)) else 0.0
    test = level + np.nan_to_num(model_ujy)
    kw = {k: v for k, v in cont_kwargs.items() if k not in ("return_err",)}
    kw["lya_break"] = False
    est = fit_continuum(wave_um, test, err_ujy, **kw)
    excess = _ujy_to_flam(est - level, wave_um)
    dlam = np.gradient(wave_A)
    out = {}
    for name, lr in lines.items():
        sig, flux = float(lr.sigma_A), float(lr.flux)
        if not (np.isfinite(sig) and sig > 0 and np.isfinite(flux) and flux > 0):
            out[name] = float("nan")
            continue
        m = np.abs(wave_A - float(lr.centroid_A)) <= _WINDOW_NSIGMA * sig
        out[name] = float(np.sum(excess[m] * dlam[m]) / flux)
    return out


def continuum_check(
    wave_um: np.ndarray,
    err_ujy: np.ndarray,
    model_ujy: np.ndarray,
    continuum_ujy: np.ndarray,
    lines: dict,
    cont_kwargs: dict,
) -> dict:
    """Absorbed fractions plus the mask half-width (km/s) used for each line.

    Parameters
    ----------
    wave_um, err_ujy, model_ujy, continuum_ujy, lines, cont_kwargs
        As in :func:`absorbed_fractions`.

    Returns
    -------
    dict
        ``{"absorbed_frac": {line: f}, "mask_kms": {line: km/s},
        "estimator": str}``.
    """
    z = cont_kwargs["z"]
    halves = line_mask_half_widths(
        cont_kwargs["line_names"], z, wave_um,
        grating=cont_kwargs.get("grating"), R=cont_kwargs.get("R"),
        mask_kms=cont_kwargs.get("mask_kms"), mask_kms_strong=cont_kwargs.get("mask_kms_strong"),
        line_mask_nsigma=cont_kwargs.get("line_mask_nsigma", 5.0),
        mask_kms_lines=cont_kwargs.get("mask_kms_lines"),
    )
    mask_kms = {n: float(h / (REST_LINES_A[n] * (1.0 + z)) * _C_KMS) for n, h in halves.items()}
    ma = cont_kwargs.get("moving_average")
    estimator = (f"moving_average={int(ma) if ma is not True else 'default'}" if ma
                 else f"polynomial deg={cont_kwargs.get('deg', 2)}")
    return {
        "absorbed_frac": absorbed_fractions(wave_um, err_ujy, model_ujy, continuum_ujy,
                                            lines, cont_kwargs),
        "mask_kms": mask_kms,
        "estimator": estimator,
    }


def flag_absorbed(check: dict, lines: dict, max_absorbed_frac: float) -> list[str]:
    """Lines with S/N > 3 whose absorbed fraction exceeds the threshold.

    Parameters
    ----------
    check : dict
        Output of :func:`continuum_check`.
    lines : dict
        ``{name: result}``; S/N is ``flux / flux_err`` (upper error for an
        asymmetric MCMC error).
    max_absorbed_frac : float
        Threshold.

    Returns
    -------
    list of str
        Flagged lines that have a mask to widen.
    """
    out = []
    for name, frac in check["absorbed_frac"].items():
        lr = lines.get(name)
        if lr is None or not np.isfinite(frac) or frac <= max_absorbed_frac:
            continue
        err = lr.flux_err[1] if isinstance(lr.flux_err, (tuple, list)) else lr.flux_err
        snr = lr.flux / err if err and np.isfinite(err) and err > 0 else 0.0
        if snr > _SNR_MIN and check["mask_kms"].get(name, 0.0) > 0:
            out.append(name)
    return out


def npz_fields(check: dict | None) -> dict[str, np.ndarray]:
    """Arrays to add to a saved ``.npz``: one ``absorbed_frac_<line>`` each and the JSON.

    Parameters
    ----------
    check : dict or None
        A result's ``continuum_check`` (nothing is saved for ``None``).

    Returns
    -------
    dict of str to np.ndarray
    """
    import json

    if check is None:
        return {}
    out = {f"absorbed_frac_{n}": np.array([f]) for n, f in check["absorbed_frac"].items()}
    clean = json.loads(json.dumps(check, default=float).replace("NaN", "null"))
    out["continuum_check_json"] = np.array([json.dumps(clean)])
    return out


def read_npz_check(data) -> dict | None:
    """The ``continuum_check`` stored by :func:`npz_fields`, or ``None`` for older files.

    Parameters
    ----------
    data : NpzFile
        Opened ``.npz``.

    Returns
    -------
    dict or None
    """
    import json

    if "continuum_check_json" not in data:
        return None
    check = json.loads(str(data["continuum_check_json"][0]))
    check["absorbed_frac"] = {n: float("nan") if f is None else f
                              for n, f in check["absorbed_frac"].items()}
    return check
