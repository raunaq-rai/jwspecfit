"""Spectrum I/O: FITS and NPZ readers, Spectrum container."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from astropy.io import fits

logger = logging.getLogger(__name__)

# Physical constants for unit conversion.
_C_CGS = 2.99792458e10  # cm/s


@dataclass
class Spectrum:
    """Container for a 1-D spectrum.

    Attributes
    ----------
    wave_um : np.ndarray
        Observed wavelength in microns.
    flux_ujy : np.ndarray
        Flux density in micro-Jansky.
    err_ujy : np.ndarray
        1-sigma uncertainty in micro-Jansky.
    grating : str or None
        Grating name (e.g. ``"PRISM"``, ``"G395M"``).  ``None`` for stacked spectra.
    z : float or None
        Source redshift (set by user, not from header).
    R : float or callable or None
        Spectral resolving power.  Overrides ``grating`` when set (useful for stacks).
    meta : dict
        Arbitrary metadata from the FITS header or user.
    sci_2d : np.ndarray or None
        Optional 2-D rectified spectrum image with shape
        ``(n_spatial, n_pix)`` where ``n_pix == len(wave_um)``.  Populated
        by :func:`read_fits` when an ``SCI`` ImageHDU is present and its
        wavelength axis matches the 1-D extraction; otherwise ``None``.
        Read by :func:`~jwspecfit.plotting.plot_spectrum_interactive` to
        render a 2-D + 1-D stacked view; ignored by every other code
        path.
    """

    wave_um: np.ndarray
    flux_ujy: np.ndarray
    err_ujy: np.ndarray
    grating: str | None = None
    z: float | None = None
    R: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    sci_2d: np.ndarray | None = None
    wht_2d: np.ndarray | None = None

    # --- Derived properties ---------------------------------------------------

    @property
    def wave_A(self) -> np.ndarray:
        """Wavelength in Angstroms."""
        return self.wave_um * 1e4

    @property
    def n_pix(self) -> int:
        return len(self.wave_um)

    @property
    def wave_edges_A(self) -> np.ndarray:
        """Pixel-edge wavelengths in Angstroms (length n_pix + 1)."""
        w = self.wave_A
        mid = 0.5 * (w[:-1] + w[1:])
        left = 2.0 * w[0] - mid[0]
        right = 2.0 * w[-1] - mid[-1]
        return np.concatenate([[left], mid, [right]])

    @property
    def dlam_A(self) -> np.ndarray:
        """Pixel widths in Angstroms."""
        edges = self.wave_edges_A
        return edges[1:] - edges[:-1]

    @property
    def flux_flam(self) -> np.ndarray:
        """Flux density in erg/s/cm²/Å."""
        return _ujy_to_flam(self.flux_ujy, self.wave_um)

    @property
    def err_flam(self) -> np.ndarray:
        """Error in erg/s/cm²/Å."""
        return _ujy_to_flam(self.err_ujy, self.wave_um)

    def mask_valid(self) -> np.ndarray:
        """Boolean mask: True where flux and error are finite and err > 0."""
        return np.isfinite(self.flux_ujy) & np.isfinite(self.err_ujy) & (self.err_ujy > 0)

    def copy(self) -> "Spectrum":
        """Return a shallow copy with copied arrays."""
        return Spectrum(
            wave_um=self.wave_um.copy(),
            flux_ujy=self.flux_ujy.copy(),
            err_ujy=self.err_ujy.copy(),
            grating=self.grating,
            z=self.z,
            R=self.R,
            meta=dict(self.meta),
            sci_2d=None if self.sci_2d is None else self.sci_2d.copy(),
            wht_2d=None if self.wht_2d is None else self.wht_2d.copy(),
        )


# --- Unit aliases for FITS auto-detection ---------------------------------

_WAVE_TO_UM = {
    "um": 1.0, "micron": 1.0, "microns": 1.0, "micrometer": 1.0,
    "micrometre": 1.0, "micrometers": 1.0, "micrometres": 1.0,
    "a": 1e-4, "ang": 1e-4, "angstrom": 1e-4, "angstroms": 1e-4,
    "nm": 1e-3, "nanometer": 1e-3, "nanometre": 1e-3,
    "m": 1e6, "meter": 1e6, "metre": 1e6,
}

_FNU_TO_UJY = {
    "ujy": 1.0, "microjansky": 1.0, "microjy": 1.0,
    "njy": 1e-3, "nanojansky": 1e-3,
    "mjy": 1e3, "millijansky": 1e3,
    "jy": 1e6, "jansky": 1e6,
}

_FLAM_UNITS = {
    "erg/s/cm2/a", "erg/s/cm^2/a", "erg/s/cm**2/a",
    "erg s-1 cm-2 angstrom-1", "erg s^-1 cm^-2 angstrom^-1",
    "erg/(s cm2 a)", "flam",
}


def _normalise_unit(u: str | None) -> str:
    """Lowercase, strip, and remove common ornamentation from a unit string."""
    if u is None:
        return ""
    s = str(u).strip().lower()
    # Replace fancy characters and squash whitespace.
    return (
        s.replace("μ", "u").replace("µ", "u")
         .replace("å", "a").replace("Å", "a")
         .replace(" ", "")
    )


def _convert_wave_to_um(wave: np.ndarray, unit: str | None) -> np.ndarray:
    """Convert wavelength array in *unit* to microns.  Defaults to µm."""
    u = _normalise_unit(unit)
    if u == "" or u in _WAVE_TO_UM:
        return wave * _WAVE_TO_UM.get(u, 1.0)
    raise ValueError(f"Unrecognised wavelength unit: {unit!r}")


def _convert_flux_to_ujy(
    flux: np.ndarray, unit: str | None, wave_um: np.ndarray,
) -> np.ndarray:
    """Convert flux array in *unit* to µJy.  Defaults to µJy."""
    u = _normalise_unit(unit)
    if u == "" or u in _FNU_TO_UJY:
        return flux * _FNU_TO_UJY.get(u, 1.0)
    if u in _FLAM_UNITS:
        return _flam_to_ujy(flux, wave_um)
    raise ValueError(f"Unrecognised flux unit: {unit!r}")


# --- Column-name aliases for auto-detection -------------------------------

_WAVE_NAMES = {"wave", "wavelength", "lam", "lambda", "loglam", "wavelen"}
_FLUX_NAMES = {"flux", "flux_density", "fnu", "flam", "f_lambda", "f_nu", "spec"}
_ERR_NAMES = {
    "err", "error", "flux_err", "flux_error", "fluxerr", "sigma", "noise",
    "uncertainty", "stddev", "std",
}
_IVAR_NAMES = {"ivar", "inv_var", "inverse_variance", "weight", "wht"}
# Matched exactly (case-insensitive), never as a substring: "r" is too short.
_R_NAMES = ("resolution", "resolving_power", "r")


def _find_column(table_names: list[str], aliases: set[str]) -> str | None:
    """Return the first column name in *table_names* matching one of *aliases*.

    Comparison is case-insensitive.  Exact matches are preferred over
    substring matches.
    """
    lower_map = {name.lower(): name for name in table_names}
    for alias in aliases:
        if alias in lower_map:
            return lower_map[alias]
    # Fallback: substring match.
    for alias in aliases:
        for lname, orig in lower_map.items():
            if alias in lname:
                return orig
    return None


def _read_bintable_spectrum(
    hdu, wave_col: str | None, flux_col: str | None, err_col: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Extract (wave_um, flux_ujy, err_ujy, meta) from a BinTable HDU."""
    data = hdu.data
    columns = hdu.columns
    names = [c.name for c in columns]
    units = {c.name: c.unit for c in columns}

    wcol = wave_col or _find_column(names, _WAVE_NAMES)
    fcol = flux_col or _find_column(names, _FLUX_NAMES)
    if wcol is None or fcol is None:
        raise ValueError(
            f"Could not auto-detect wave/flux columns in HDU "
            f"{hdu.name!r}: available columns = {names}"
        )

    wave_raw = np.asarray(data[wcol], dtype=float)
    flux_raw = np.asarray(data[fcol], dtype=float)

    # Handle SDSS-style log10(λ/Å) column.
    if wcol.lower() == "loglam":
        wave_um = (10.0 ** wave_raw) * 1e-4
    else:
        wave_um = _convert_wave_to_um(wave_raw, units.get(wcol))

    flux_ujy = _convert_flux_to_ujy(flux_raw, units.get(fcol), wave_um)

    # Error column: explicit name, then aliases, then derive from ivar.
    ecol = err_col or _find_column(names, _ERR_NAMES)
    if ecol is not None:
        err_raw = np.asarray(data[ecol], dtype=float)
        err_unit = units.get(ecol) or units.get(fcol)  # err often missing TUNIT
        err_ujy = _convert_flux_to_ujy(err_raw, err_unit, wave_um)
    else:
        ivar_col = _find_column(names, _IVAR_NAMES)
        if ivar_col is not None:
            ivar = np.asarray(data[ivar_col], dtype=float)
            err_raw = np.where(ivar > 0, 1.0 / np.sqrt(np.where(ivar > 0, ivar, 1.0)), np.inf)
            err_ujy = _convert_flux_to_ujy(err_raw, units.get(fcol), wave_um)
        else:
            logger.warning(
                "No error/uncertainty column found in HDU %r; setting err=0.",
                hdu.name,
            )
            err_ujy = np.zeros_like(flux_ujy)

    meta = {"hdu": hdu.name, "columns": names, "wave_col": wcol, "flux_col": fcol}

    # Per-pixel resolving power (msaexp-style combined and single-grating
    # files carry one for the source).  Kept so fits need no R= argument.
    lower = {n.lower(): n for n in names}
    rcol = next((lower[a] for a in _R_NAMES if a in lower), None)
    if rcol is not None:
        from .resolution import TabulatedR

        try:
            meta["_R"] = TabulatedR(wave_um, np.asarray(data[rcol], dtype=float))
            meta["resolution_col"] = rcol
        except ValueError:
            logger.warning("Resolution column %r has no usable values; ignored.", rcol)
    return wave_um, flux_ujy, err_ujy, meta


def _read_image_spectrum(hdu) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Extract a 1-D spectrum from an Image HDU using WCS keywords.

    Reads ``CRVAL1``, ``CDELT1`` (or ``CD1_1``), ``CRPIX1``, ``CTYPE1``,
    ``CUNIT1`` to build the wavelength axis.  Flux units come from
    ``BUNIT``.  No error array is available from a single image — the
    error is set to zero.
    """
    header = hdu.header
    data = np.asarray(hdu.data, dtype=float)
    if data.ndim != 1:
        raise ValueError(
            f"Image HDU has shape {data.shape}; need 1-D for spectrum reading."
        )

    n = data.size
    crval = float(header.get("CRVAL1", 0.0))
    crpix = float(header.get("CRPIX1", 1.0))
    cdelt = float(header.get("CDELT1", header.get("CD1_1", 1.0)))
    ctype = str(header.get("CTYPE1", "")).upper()
    cunit = header.get("CUNIT1", None)
    bunit = header.get("BUNIT", None)

    pix = np.arange(n, dtype=float) + 1.0
    wave_raw = crval + (pix - crpix) * cdelt
    if "LOG" in ctype or "AWAV-LOG" in ctype:
        wave_raw = 10.0 ** wave_raw

    wave_um = _convert_wave_to_um(wave_raw, cunit)
    flux_ujy = _convert_flux_to_ujy(data, bunit, wave_um)
    err_ujy = np.zeros_like(flux_ujy)

    meta = {"hdu": hdu.name, "ctype1": ctype, "cunit1": cunit, "bunit": bunit}
    return wave_um, flux_ujy, err_ujy, meta


def read_fits(
    path: str | Path,
    z: float | None = None,
    *,
    hdu: str | int | None = None,
    wave_col: str | None = None,
    flux_col: str | None = None,
    err_col: str | None = None,
    R: float | Callable[[np.ndarray], np.ndarray] | None = None,
) -> Spectrum:
    """Read a 1-D spectrum from a FITS file.

    By default tries the JWST/NIRSpec ``SPEC1D`` BinTable convention with
    columns ``wave`` (µm), ``flux`` (µJy), ``err`` (µJy).  Falls through
    to auto-detection across all extensions when SPEC1D is absent or
    when *hdu* is given:

    1. **BinTable HDUs** — the first table containing wavelength- and
       flux-like columns wins.  Recognised column-name aliases include
       ``wave/wavelength/lam/lambda/loglam`` and ``flux/fnu/flam`` and
       ``err/error/sigma/noise`` (or ``ivar``).  Units are read from
       ``TUNITn`` keywords; common aliases (µm/Å/nm, µJy/mJy/Jy,
       erg/s/cm²/Å) are converted automatically.

    2. **Image HDUs** — a 1-D image is read with the WCS keywords
       ``CRVAL1``, ``CDELT1``/``CD1_1``, ``CRPIX1``, ``CTYPE1``,
       ``CUNIT1``; flux unit is ``BUNIT``.  Errors are not available
       from an image and are set to zero.

    Parameters
    ----------
    path : str or Path
        Path to the FITS file.
    z : float, optional
        Source redshift to attach to the returned :class:`Spectrum`.
    hdu : str or int, optional
        Force a specific HDU to read (name or index).  When ``None``
        (default), tries SPEC1D first, then auto-detects.
    wave_col, flux_col, err_col : str, optional
        Force specific column names instead of auto-detecting.  Only
        used for BinTable HDUs.
    R : float or callable, optional
        Resolving power to attach.  By default it is read from the
        table's ``resolution`` (or ``resolving_power`` / ``R``) column
        when there is one, as a :class:`~jwspecfit.resolution.TabulatedR`
        curve for this source.  That is the right R for a combined
        multi-grating spectrum, and each single-grating extension (e.g.
        ``hdu="SPEC1D_G395M"``) carries its own.  Without either, the fit
        falls back to the nominal R of the ``GRATING`` header.

    Returns
    -------
    Spectrum
    """
    path = Path(path)
    with fits.open(path) as hdul:
        # 1. Explicit HDU request.
        if hdu is not None:
            target = hdul[hdu]
            wave_um, flux_ujy, err_ujy, meta = _read_one(
                target, wave_col, flux_col, err_col,
            )
        # 2. Default fast path: SPEC1D, optionally with explicit columns.
        elif "SPEC1D" in [h.name for h in hdul]:
            wave_um, flux_ujy, err_ujy, meta = _read_one(
                hdul["SPEC1D"], wave_col, flux_col, err_col,
            )
        # 3. Auto-detect across all extensions.
        else:
            wave_um, flux_ujy, err_ujy, meta = _autodetect_spectrum(
                hdul, wave_col, flux_col, err_col,
            )

        # Header metadata: prefer the spectrum HDU, fall back to primary.
        primary_header = hdul[0].header
        try:
            spec_header = hdul[meta["hdu"]].header if meta.get("hdu") else primary_header
        except KeyError:
            spec_header = primary_header
        grating = spec_header.get("GRATING", primary_header.get("GRATING", None))
        filt = spec_header.get("FILTER", primary_header.get("FILTER", None))

        # Opportunistic 2-D pickup: many JWST/NIRSpec pipelines (msaexp
        # in particular) ship a rectified 2-D image in the ``SCI``
        # ImageHDU sharing the SPEC1D wavelength grid.  We attach it to
        # the Spectrum when shape[1] matches the 1-D length so that
        # plot_spectrum_interactive can render a 2-D + 1-D preview.  All
        # other code paths (fitting, abundances, dust correction)
        # ignore this field entirely.
        sci_2d: np.ndarray | None = None
        ext_names = [h.name for h in hdul]
        if "SCI" in ext_names:
            try:
                cand = hdul["SCI"].data
                if (
                    cand is not None
                    and getattr(cand, "ndim", 0) == 2
                    and cand.shape[1] == len(wave_um)
                ):
                    sci_2d = np.asarray(cand, dtype=float)
            except Exception:  # pragma: no cover — never block the 1-D read
                sci_2d = None
        # msaexp's inverse-variance image, used for a per-column S/N view.
        wht_2d: np.ndarray | None = None
        if sci_2d is not None and "WHT" in ext_names:
            cand = hdul["WHT"].data
            if cand is not None and cand.shape == sci_2d.shape:
                wht_2d = np.asarray(cand, dtype=float)
        if sci_2d is not None:
            aperture = read_extraction_aperture(hdul)
            if aperture is not None:
                meta["extract_y0"], meta["extract_hw"] = aperture

    meta.update({"filename": path.name, "filter": filt})
    file_R = meta.pop("_R", None)
    if R is None:
        R = file_R
    logger.info(
        "Read %s [%s]: %d pixels, grating=%s, R=%s",
        path.name, meta.get("hdu", "?"), len(wave_um), grating, R,
    )

    return Spectrum(
        wave_um=wave_um,
        flux_ujy=flux_ujy,
        err_ujy=err_ujy,
        grating=grating,
        z=z,
        R=R,
        meta=meta,
        sci_2d=sci_2d,
        wht_2d=wht_2d,
    )


def read_extraction_aperture(
    hdul, grating: str | None = None,
) -> tuple[float, float] | None:
    """Spatial centre and half-width (pixels) of an msaexp 1-D extraction.

    The centre is ``YTRACE + PROFCEN`` (as msaexp's own 2-D plot uses).
    The half-width is half the FWHM of the fitted extraction profile
    (``PROF1D['pfit']``).  ``PROFSIG`` is not used because it is only the
    extra width added in quadrature to the PSF, not the total width.  If
    there is no usable profile, the fixed-aperture keys
    ``APER_Y0 ± APER_DY`` are used instead.

    Parameters
    ----------
    hdul : astropy.io.fits.HDUList
        Open msaexp ``.spec.fits`` file.
    grating : str, optional
        For a combined multi-grating file, the grating whose extraction
        to read: its ``SPEC1D_<grating>`` header and ``PROF1D_<grating>``
        table (e.g. ``"G395M"``).  ``None`` (default) reads ``SPEC1D`` /
        ``PROF1D``.

    Returns
    -------
    (float, float) or None
        ``(y0, half_width)`` in rows of the matching ``SCI`` image (to
        set ``spec.meta["extract_y0"]`` / ``["extract_hw"]`` for the 2-D
        panel's aperture lines), or ``None`` when the file carries no
        extraction information.

    Examples
    --------
    >>> with fits.open("target.spec.fits") as hdul:  # doctest: +SKIP
    ...     y0, hw = read_extraction_aperture(hdul, grating="G395M")
    """
    sfx = f"_{grating.upper()}" if grating else ""
    spec1d, prof1d = f"SPEC1D{sfx}", f"PROF1D{sfx}"
    names = [h.name for h in hdul]
    if spec1d not in names:
        return None
    hdr = hdul[spec1d].header

    if "YTRACE" in hdr and prof1d in names:
        y0 = float(hdr["YTRACE"]) + float(hdr.get("PROFCEN", 0.0))
        try:
            tab = hdul[prof1d].data
            pix = np.asarray(tab["pix"], dtype=float)
            pfit = np.asarray(tab["pfit"], dtype=float)
        except (KeyError, TypeError):
            pix = pfit = None
        if pfit is not None and np.any(np.isfinite(pfit)):
            # Gaussian width from a parabola in ln(pfit) through the peak
            # and its two neighbours: exact for a Gaussian, whereas linear
            # interpolation of a ~1 px-sampled profile overestimates the
            # FWHM by ~6 %.  Only the core is used, so msaexp's negative
            # nod wings do not matter.
            ipk = int(np.nanargmax(pfit))
            if 0 < ipk < len(pfit) - 1:
                core = pfit[ipk - 1:ipk + 2]
                if np.all(np.isfinite(core)) and np.all(core > 0):
                    c = np.polyfit(pix[ipk - 1:ipk + 2], np.log(core), 2)[0]
                    if c < 0:
                        fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * np.sqrt(-0.5 / c)
                        return y0, 0.5 * float(fwhm)

    if "APER_Y0" in hdr and "APER_DY" in hdr:
        return float(hdr["APER_Y0"]), float(hdr["APER_DY"])
    return None


def _read_one(
    hdu, wave_col: str | None, flux_col: str | None, err_col: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Dispatch a single HDU to BinTable or Image reader."""
    if hasattr(hdu, "columns") and hdu.columns is not None:
        return _read_bintable_spectrum(hdu, wave_col, flux_col, err_col)
    if hdu.data is not None and hdu.data.ndim == 1:
        return _read_image_spectrum(hdu)
    raise ValueError(
        f"HDU {hdu.name!r} is neither a BinTable nor a 1-D image."
    )


def _autodetect_spectrum(
    hdul, wave_col: str | None, flux_col: str | None, err_col: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Try every extension until one yields a valid (wave, flux) pair."""
    last_err: Exception | None = None
    for hdu in hdul:
        # Skip primary HDUs with no data.
        if hdu.data is None:
            continue
        try:
            return _read_one(hdu, wave_col, flux_col, err_col)
        except (ValueError, KeyError) as exc:
            last_err = exc
            continue
    raise ValueError(
        f"No HDU in file contained a recognisable 1-D spectrum.  "
        f"Last error: {last_err}"
    )


def read_npz(
    path: str | Path,
    z: float | None = None,
    R: float | None = None,
) -> Spectrum:
    """Read a stacked spectrum from a NumPy .npz file.

    Expected keys: ``wave_angstrom``, ``flux``, ``err``.
    Optionally ``n_stacked``.

    Parameters
    ----------
    path : str or Path
        Path to the .npz file.
    z : float, optional
        Source redshift.
    R : float, optional
        Effective spectral resolving power of the stack.

    Returns
    -------
    Spectrum
    """
    path = Path(path)
    npz = np.load(path, allow_pickle=False)

    wave_A = np.asarray(npz["wave_angstrom"], dtype=float)
    flux = np.asarray(npz["flux"], dtype=float)
    err = np.asarray(npz["err"], dtype=float)

    meta = {"filename": path.name}
    if "n_stacked" in npz:
        meta["n_stacked"] = int(npz["n_stacked"])

    logger.info("Read %s: %d pixels, R=%s", path.name, len(wave_A), R)

    return Spectrum(
        wave_um=wave_A * 1e-4,
        flux_ujy=flux,
        err_ujy=err,
        grating=None,
        z=z,
        R=R,
        meta=meta,
    )


def read_dict(
    data: dict[str, np.ndarray],
    z: float | None = None,
    grating: str | None = None,
    R: float | None = None,
) -> Spectrum:
    """Create a Spectrum from a dict with keys ``wave``/``lam``, ``flux``, ``err``.

    Wavelength assumed in microns.

    Parameters
    ----------
    data : dict
        Must contain ``"wave"`` or ``"lam"`` (µm), ``"flux"`` (µJy), ``"err"`` (µJy).
    z : float, optional
        Source redshift.
    grating : str, optional
        Grating name.
    R : float, optional
        Resolving power.

    Returns
    -------
    Spectrum
    """
    wave = np.asarray(data.get("wave", data.get("lam")), dtype=float)
    flux = np.asarray(data["flux"], dtype=float)
    err = np.asarray(data["err"], dtype=float)

    return Spectrum(wave_um=wave, flux_ujy=flux, err_ujy=err, grating=grating, z=z, R=R)


# ---------------------------------------------------------------------------
# Save / load FitResult
# ---------------------------------------------------------------------------

def save_result(result: "FitResult", path: str | Path) -> None:
    """Save a FitResult to a .npz file for later replotting.

    Parameters
    ----------
    result : FitResult
        Fit result to save.
    path : str or Path
        Output file path (should end in ``.npz``).
    """
    from .fitter import FitResult, LineResult
    import json

    path = Path(path)

    # Serialise line results as JSON-compatible dict.
    lines_data = {}
    for name, lr in result.lines.items():
        lines_data[name] = {
            "rest_wave_A": lr.rest_wave_A,
            "amplitude": lr.amplitude,
            "centroid_A": lr.centroid_A,
            "sigma_A": lr.sigma_A,
            "flux": lr.flux,
            "flux_err": lr.flux_err,
            "ew0_A": lr.ew0_A,
            "ew0_err": getattr(lr, "ew0_err", None),
            "cont_flam": lr.cont_flam,
            "cont_err_flam": lr.cont_err_flam,
            "z": lr.z,
            "snr_int_err": lr.snr_int_err,
            "snr_int_cont": lr.snr_int_cont,
            "snr_peak_err": lr.snr_peak_err,
            "snr_peak_cont": lr.snr_peak_cont,
            "flux_err_cont": lr.flux_err_cont,
            "sigma_assumed_A": lr.sigma_assumed_A,
            "ul_method": lr.ul_method,
        }

    from .continuum_check import npz_fields

    np.savez_compressed(
        path,
        **npz_fields(getattr(result, "continuum_check", None)),
        # Arrays
        params=result.params,
        model_flux=result.model_flux,
        continuum=result.continuum,
        residuals=result.residuals,
        wave_um=result.spectrum.wave_um,
        flux_ujy=result.spectrum.flux_ujy,
        err_ujy=result.spectrum.err_ujy,
        # Scalars / metadata
        chi2=np.array([result.chi2]),
        success=np.array([result.success]),
        line_names=np.array(result.line_names),
        lines_json=np.array([json.dumps(lines_data)]),
        grating=np.array([result.spectrum.grating or ""]),
        z=np.array([result.spectrum.z or 0.0]),
    )
    logger.info("Saved FitResult to %s", path)


def load_result(path: str | Path) -> "FitResult":
    """Load a FitResult from a .npz file saved by :func:`save_result`.

    Parameters
    ----------
    path : str or Path
        Path to the ``.npz`` file.

    Returns
    -------
    FitResult
    """
    from .fitter import FitResult, LineResult
    import json

    path = Path(path)
    data = np.load(path, allow_pickle=False)

    grating_str = str(data["grating"][0])
    grating = grating_str if grating_str else None
    z_val = float(data["z"][0])

    spec = Spectrum(
        wave_um=data["wave_um"],
        flux_ujy=data["flux_ujy"],
        err_ujy=data["err_ujy"],
        grating=grating,
        z=z_val if z_val != 0.0 else None,
    )

    lines_data = json.loads(str(data["lines_json"][0]))
    lines = {}
    for name, ld in lines_data.items():
        # Backward compatibility: old files have a single "snr" key.
        old_snr = ld.get("snr", 0.0)
        lines[name] = LineResult(
            name=name,
            rest_wave_A=ld["rest_wave_A"],
            amplitude=ld["amplitude"],
            centroid_A=ld["centroid_A"],
            sigma_A=ld["sigma_A"],
            flux=ld["flux"],
            flux_err=ld["flux_err"],
            ew0_A=ld.get("ew0_A", ld.get("ew_A")),
            ew0_err=ld.get("ew0_err"),
            cont_flam=ld.get("cont_flam"),
            cont_err_flam=ld.get("cont_err_flam"),
            z=ld.get("z"),
            snr_int_err=ld.get("snr_int_err", old_snr),
            snr_int_cont=ld.get("snr_int_cont", 0.0),
            snr_peak_err=ld.get("snr_peak_err", 0.0),
            snr_peak_cont=ld.get("snr_peak_cont", 0.0),
            flux_err_cont=ld.get("flux_err_cont"),
            sigma_assumed_A=ld.get("sigma_assumed_A"),
            ul_method=ld.get("ul_method"),
        )

    line_names = list(data["line_names"])

    result = FitResult(
        lines=lines,
        params=data["params"],
        model_flux=data["model_flux"],
        continuum=data["continuum"],
        residuals=data["residuals"],
        chi2=float(data["chi2"][0]),
        spectrum=spec,
        line_names=line_names,
        success=bool(data["success"][0]),
    )
    from .continuum_check import read_npz_check

    result.continuum_check = read_npz_check(data)
    if result.continuum_check is not None:
        for name, frac in result.continuum_check["absorbed_frac"].items():
            if name in result.lines:
                result.lines[name].absorbed_frac = frac

    # Results saved before continuum-noise limits existed carry none, and
    # upper_limit() would quietly fall back to the bootstrap flux error.
    # The residuals are in the file, so measure them properly instead.
    from .limits import backfill_flux_limits

    backfill_flux_limits(result)
    backfill_ew_continuum(result)
    return result


def backfill_ew_continuum(result: Any) -> int:
    """Fill ``cont_flam`` and ``z`` on lines saved before they existed.

    The continuum the EW was measured against is the saved continuum at
    the pixel nearest the fitted centroid, which is how the fitters set it,
    so :meth:`ew0_upper_limit` works on older results without a refit.
    Lines whose continuum there is not positive are left at ``None`` (the
    fitter would have fallen back to a local median, which a saved result
    cannot reproduce).

    Parameters
    ----------
    result : FitResult or MCMCResult
        A loaded result, modified in place.

    Returns
    -------
    int
        Number of lines filled in.
    """
    spec = getattr(result, "spectrum", None)
    cont = getattr(result, "continuum", None)
    if spec is None or cont is None:
        return 0
    cont_flam = _ujy_to_flam(np.asarray(cont, dtype=float), spec.wave_um)
    n = 0
    for lr in result.lines.values():
        if lr.z is None and spec.z is not None:
            lr.z = float(spec.z)
        if lr.cont_flam is None:
            c = float(cont_flam[np.argmin(np.abs(spec.wave_A - lr.centroid_A))])
            if np.isfinite(c) and c > 0:
                lr.cont_flam = c
                n += 1
    return n


def export_lines_txt(result: "FitResult", path: str | Path, z: float | None = None) -> None:
    """Export per-line measurements to a text file.

    Columns: name, rest_wave_A, centroid_A, flux, flux_err, ew0_A,
    sigma_v_kms, snr_integrated, snr_peak.

    Parameters
    ----------
    result : FitResult
        Fit result.
    path : str or Path
        Output text file path.
    z : float, optional
        Redshift (for velocity calculation).  If ``None``, uses ``result.spectrum.z``.
    """
    path = Path(path)
    z = z if z is not None else (result.spectrum.z or 0.0)
    c_kms = 299792.458

    with open(path, "w") as f:
        f.write(
            f"# jwspecfit line measurements  z={z:.6f}\n"
            f"# flux units: erg/s/cm2  |  EW units: rest-frame Angstrom\n"
            f"# {'name':<18s} {'rest_A':>10s} {'centroid_A':>12s} "
            f"{'flux':>14s} {'flux_err':>14s} {'EW0_A':>10s} "
            f"{'sigma_v':>12s} {'SNR_i_err':>10s} {'SNR_i_cont':>10s} "
            f"{'SNR_p_err':>10s} {'SNR_p_cont':>10s}\n"
        )
        for name, lr in result.lines.items():
            sigma_v = c_kms * lr.sigma_A / lr.centroid_A if lr.centroid_A > 0 else 0.0

            f.write(
                f"  {name:<18s} {lr.rest_wave_A:10.3f} {lr.centroid_A:12.3f} "
                f"{lr.flux:14.6e} {lr.flux_err:14.6e} {lr.ew0_A:10.3f} "
                f"{sigma_v:12.2f} {lr.snr_int_err:10.2f} {lr.snr_int_cont:10.2f} "
                f"{lr.snr_peak_err:10.2f} {lr.snr_peak_cont:10.2f}\n"
            )

    logger.info("Exported %d lines to %s", len(result.lines), path)


# ---------------------------------------------------------------------------
# Unit conversion helpers
# ---------------------------------------------------------------------------

def _ujy_to_flam(flux_ujy: np.ndarray, wave_um: np.ndarray) -> np.ndarray:
    """Convert µJy → erg/s/cm²/Å."""
    lam_cm = wave_um * 1e-4
    fnu_cgs = flux_ujy * 1e-29  # µJy → erg/s/cm²/Hz
    # F_λ = F_ν · c / λ² (in CGS), then /1e8 to get per-Å instead of per-cm
    return fnu_cgs * _C_CGS / (lam_cm**2) / 1e8


def _flam_to_ujy(flux_flam: np.ndarray, wave_um: np.ndarray) -> np.ndarray:
    """Convert erg/s/cm²/Å → µJy."""
    lam_cm = wave_um * 1e-4
    fnu_cgs = flux_flam * 1e8 * lam_cm**2 / _C_CGS
    return fnu_cgs / 1e-29
