"""Tests for the 2-D panel of ``plot_spectrum_interactive``.

Covers the extraction-aperture metadata read from msaexp headers, the
aperture lines, the asinh stretch and the contrast buttons.
"""

import warnings

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from jwspecfit.io import read_fits
from jwspecfit.plotting import plot_spectrum_interactive

NY, NPIX, YTRACE, PROFCEN = 51, 300, 25.0, 0.4
SIG_PROF = 1.0  # Gaussian profile sigma [pix] -> FWHM 2.3548


def _write_msaexp_like(path, with_prof1d=True, line_amp=0.0, with_wht=True):
    """Write a minimal msaexp-style ``.spec.fits`` file.

    The noise is 10x higher in the right half of the image, and ``WHT``
    holds the matching inverse variance.
    """
    rng = np.random.default_rng(1)
    wave = np.linspace(3.0, 5.0, NPIX)
    flux = np.ones(NPIX)
    spec = Table({"wave": wave, "flux": flux, "err": 0.1 * flux})
    hdr = fits.Header()
    hdr["YTRACE"] = YTRACE
    hdr["PROFCEN"] = PROFCEN
    hdr["APER_Y0"] = 20
    hdr["APER_DY"] = 3
    spec_hdu = fits.BinTableHDU(spec, header=hdr, name="SPEC1D")

    noise = np.where(np.arange(NPIX) < NPIX // 2, 1.0, 10.0)
    sci = rng.normal(0.0, 1.0, (NY, NPIX)) * noise
    sci[:, :20] = 0.0  # msaexp-style padding
    sci[int(YTRACE), NPIX // 4] += line_amp
    hdus = [fits.PrimaryHDU(), spec_hdu, fits.ImageHDU(sci, name="SCI")]
    if with_wht:
        wht = np.broadcast_to(1.0 / noise**2, (NY, NPIX)).copy()
        hdus.append(fits.ImageHDU(wht, name="WHT"))

    if with_prof1d:
        pix = np.arange(NY) - YTRACE
        pfit = np.exp(-0.5 * (pix / SIG_PROF) ** 2)
        pfit[np.abs(pix) > 4] -= 0.2  # negative nod wings
        prof = Table({"pix": pix, "profile": pfit, "pfit": pfit})
        hdus.append(fits.BinTableHDU(prof, name="PROF1D"))
    fits.HDUList(hdus).writeto(path)
    return path


def _heatmap(fig):
    return next(t for t in fig.data if t.type == "heatmap")


def test_aperture_from_fitted_profile(tmp_path):
    spec = read_fits(_write_msaexp_like(tmp_path / "a.spec.fits"))
    assert spec.meta["extract_y0"] == pytest.approx(YTRACE + PROFCEN)
    # Half-width = FWHM/2 of the fitted profile, unaffected by the wings.
    assert spec.meta["extract_hw"] == pytest.approx(np.sqrt(2 * np.log(2)) * SIG_PROF, rel=1e-6)


def test_aperture_falls_back_to_fixed_box(tmp_path):
    spec = read_fits(
        _write_msaexp_like(tmp_path / "b.spec.fits", with_prof1d=False),
    )
    assert spec.meta["extract_y0"] == 20.0
    assert spec.meta["extract_hw"] == 3.0


def test_aperture_lines_drawn_and_optional(tmp_path):
    spec = read_fits(_write_msaexp_like(tmp_path / "c.spec.fits"))

    def ap_lines(fig):
        return sorted(
            sh.y0 for sh in fig.layout.shapes
            if sh.line.color == "orange" and sh.y0 == sh.y1
        )

    y0, hw = spec.meta["extract_y0"], spec.meta["extract_hw"]
    assert ap_lines(plot_spectrum_interactive(spec, lines=False)) == (
        pytest.approx([y0 - hw, y0 + hw])
    )
    assert ap_lines(
        plot_spectrum_interactive(spec, lines=False, show_aperture=False),
    ) == []


def test_asinh_stretch_and_contrast_buttons(tmp_path):
    spec = read_fits(
        _write_msaexp_like(tmp_path / "d.spec.fits", line_amp=500.0),
    )
    fig = plot_spectrum_interactive(
        spec, lines=False, stretch_2d="asinh", normalise_2d=None,
    )
    hm = _heatmap(fig)
    # Bright line is shown as asinh((f - sky) / sigma), sigma = MAD noise
    # of the real pixels in the displayed rows.
    crop = spec.sci_2d[np.asarray(hm.y)]
    vals = crop[crop != 0]
    sky = np.median(vals)
    sigma = 1.4826 * np.median(np.abs(vals - sky))
    peak = spec.sci_2d[int(YTRACE), NPIX // 4]
    assert np.nanmax(hm.z) == pytest.approx(np.arcsinh((peak - sky) / sigma))

    (slider,) = fig.layout.sliders
    labels = [st.label for st in slider.steps]
    assert labels[slider.active] == "20σ"
    # Every step moves zmin AND zmax: a real contrast change.
    for st in slider.steps:
        assert set(st.args[0]) == {"zmin", "zmax"}
    # Dragging right narrows the window: higher contrast.
    zmax = [st.args[0]["zmax"][0] for st in slider.steps]
    assert zmax == sorted(zmax, reverse=True)


def test_linear_stretch_and_no_controls(tmp_path):
    spec = read_fits(_write_msaexp_like(tmp_path / "e.spec.fits"))
    fig = plot_spectrum_interactive(
        spec, lines=False, stretch_2d="linear", contrast_control=False,
    )
    hm = _heatmap(fig)
    assert not fig.layout.sliders
    assert hm.showscale is False
    # Percentiles ignore the zero padding.
    finite = np.asarray(hm.z)[:, 20:].ravel()
    assert hm.zmin == pytest.approx(np.percentile(finite, 5), rel=1e-6)


def test_invalid_stretch_raises(tmp_path):
    spec = read_fits(_write_msaexp_like(tmp_path / "f.spec.fits"))
    with pytest.raises(ValueError, match="stretch_2d"):
        plot_spectrum_interactive(spec, stretch_2d="log")


def _half_spread(z):
    """Robust spread of the left and right (10x noisier) halves."""
    z = np.asarray(z, dtype=float)
    left, right = z[:, 20:NPIX // 2], z[:, NPIX // 2:]
    return [np.nanmedian(np.abs(h - np.nanmedian(h))) for h in (left, right)]


def test_column_normalisation_gives_uniform_snr(tmp_path):
    spec = read_fits(_write_msaexp_like(tmp_path / "h.spec.fits"))
    assert spec.wht_2d is not None
    kw = dict(lines=False, stretch_2d="linear", contrast_control=False)
    flux_l, flux_r = _half_spread(
        _heatmap(plot_spectrum_interactive(spec, normalise_2d=None, **kw)).z,
    )
    assert flux_r / flux_l == pytest.approx(10.0, rel=0.15)
    hm = _heatmap(plot_spectrum_interactive(spec, normalise_2d="column", **kw))
    snr_l, snr_r = _half_spread(hm.z)
    assert snr_r / snr_l == pytest.approx(1.0, rel=0.15)
    assert np.all(np.isnan(np.asarray(hm.z, dtype=float)[:, :20]))  # padding blank


def test_column_normalisation_without_wht_warns(tmp_path):
    spec = read_fits(_write_msaexp_like(tmp_path / "i.spec.fits", with_wht=False))
    assert spec.wht_2d is None
    with pytest.warns(UserWarning, match="WHT"):
        plot_spectrum_interactive(spec, lines=False, normalise_2d="column")


def test_invalid_normalisation_raises(tmp_path):
    spec = read_fits(_write_msaexp_like(tmp_path / "j.spec.fits"))
    with pytest.raises(ValueError, match="normalise_2d"):
        plot_spectrum_interactive(spec, normalise_2d="row")


def test_continuum_subtraction_keeps_lines_and_drops_trace(tmp_path):
    path = _write_msaexp_like(tmp_path / "k.spec.fits", line_amp=50.0)
    spec = read_fits(path)
    # Add a bright continuum trace along the whole spectrum.
    spec.sci_2d[int(YTRACE), 20:] += 30.0
    kw = dict(
        lines=False, contrast_control=False, stretch_2d="linear",
        normalise_2d=None,
    )
    plain_hm = _heatmap(plot_spectrum_interactive(spec, **kw))
    row = list(plain_hm.y).index(int(YTRACE))
    plain = np.asarray(plain_hm.z)
    sub = np.asarray(_heatmap(
        plot_spectrum_interactive(spec, continuum_window_2d=21, **kw),
    ).z)
    cont_cols = slice(NPIX // 2 + 30, NPIX - 30)
    assert np.nanmedian(plain[row, cont_cols]) == pytest.approx(30.0, abs=2.0)
    assert abs(np.nanmedian(sub[row, cont_cols])) < 2.0  # trace removed
    assert sub[row, NPIX // 4] == pytest.approx(50.0, abs=5.0)  # line kept


def test_zero_floor_after_continuum_subtraction(tmp_path):
    spec = read_fits(_write_msaexp_like(tmp_path / "l.spec.fits", line_amp=50.0))
    fig = plot_spectrum_interactive(spec, lines=False, continuum_window_2d=21)
    hm = _heatmap(fig)
    (slider,) = fig.layout.sliders
    assert [st.label for st in slider.steps][slider.active] == "10σ"
    # Linear (untransformed) values, and every window starts at the sky.
    assert np.nanmax(hm.z) > 40.0
    sky = np.nanmedian(np.asarray(hm.z, dtype=float))
    for st in slider.steps:
        assert st.args[0]["zmin"][0] == pytest.approx(sky, abs=1e-9)


def test_invalid_continuum_window_raises(tmp_path):
    spec = read_fits(_write_msaexp_like(tmp_path / "m.spec.fits"))
    with pytest.raises(ValueError, match="continuum_window_2d"):
        plot_spectrum_interactive(spec, continuum_window_2d=1)


def test_default_linear_window_keeps_continuum_below_lines(tmp_path):
    """Default view: continuum mid-colour, lines saturate first."""
    spec = read_fits(_write_msaexp_like(tmp_path / "n.spec.fits", line_amp=50.0))
    spec.sci_2d[int(YTRACE), 20:] += 3.0  # ~3 sigma continuum, left half
    fig = plot_spectrum_interactive(spec, lines=False)
    hm = _heatmap(fig)
    (slider,) = fig.layout.sliders
    assert [st.label for st in slider.steps][slider.active] == "7σ"
    lo, hi = hm.zmin, hm.zmax
    row = list(hm.y).index(int(YTRACE))
    cont = np.nanmedian(np.asarray(hm.z)[row, 40:NPIX // 2 - 10])
    line = np.asarray(hm.z)[row, NPIX // 4]
    assert 0.2 < (cont - lo) / (hi - lo) < 0.8  # continuum visible
    assert line > hi  # line saturates


def test_default_uses_snr_only_when_wht_present(tmp_path):
    kw = dict(lines=False, stretch_2d="linear", contrast_control=False)
    with_wht = read_fits(_write_msaexp_like(tmp_path / "o.spec.fits"))
    auto = _heatmap(plot_spectrum_interactive(with_wht, **kw)).z
    snr = _heatmap(plot_spectrum_interactive(with_wht, normalise_2d="column", **kw)).z
    np.testing.assert_array_equal(np.asarray(auto), np.asarray(snr))

    no_wht = read_fits(
        _write_msaexp_like(tmp_path / "p.spec.fits", with_wht=False),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # auto must not warn without WHT
        auto = _heatmap(plot_spectrum_interactive(no_wht, **kw)).z
    flux = _heatmap(plot_spectrum_interactive(no_wht, normalise_2d=None, **kw)).z
    np.testing.assert_array_equal(np.asarray(auto), np.asarray(flux))


def test_panel_shows_the_whole_slit_around_the_trace(tmp_path):
    """Rows away from the trace stay visible, for spotting contamination.

    The old default cropped to the middle 50 % of rows, hiding a
    neighbour's trace ~15 rows off; only empty padding rows are trimmed.
    """
    path = _write_msaexp_like(tmp_path / "w.spec.fits")
    with fits.open(path, mode="update") as hdul:
        hdul["SCI"].data[:3] = 0.0  # msaexp padding rows at the bottom
    spec = read_fits(path)
    rows = np.asarray(_heatmap(plot_spectrum_interactive(spec, lines=False)).y)
    assert rows[0] == 3 and rows[-1] == NY - 1
    old = np.asarray(_heatmap(
        plot_spectrum_interactive(spec, lines=False, y_crop=(0.25, 0.75)),
    ).y)
    assert (rows[0], rows[-1]) != (old[0], old[-1])
    assert old[-1] < YTRACE + 15 < rows[-1]


def test_aperture_read_per_grating_in_combined_files(tmp_path):
    """Combined msaexp files keep each grating's extraction under a suffix."""
    from jwspecfit import read_extraction_aperture

    path = _write_msaexp_like(tmp_path / "g.spec.fits")
    with fits.open(path) as hdul:
        renamed = fits.HDUList([h.copy() for h in hdul])
    for h in renamed[1:]:
        h.name = f"{h.name}_G395M"
    renamed.writeto(tmp_path / "combined.spec.fits")
    with fits.open(tmp_path / "combined.spec.fits") as hdul:
        assert read_extraction_aperture(hdul) is None
        y0, hw = read_extraction_aperture(hdul, grating="g395m")
    assert y0 == pytest.approx(YTRACE + PROFCEN)
    assert hw == pytest.approx(np.sqrt(2 * np.log(2)) * SIG_PROF, rel=1e-6)
