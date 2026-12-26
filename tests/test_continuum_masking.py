"""Velocity line masks in the continuum, and the absorbed-flux check.

The moving-average continuum used to clip a line only within
``max(3 sigma_inst, 20 A)`` and only where it was > 2.5 sigma above the
continuum.  Line light beyond that (stacking wings, outflows) survived and
was smeared into the continuum as a hump under the line.  A narrow core at
the instrumental width never reaches 20 A, so the synthetic line here is a
narrow core plus a broad wing, fitted with ``HALPHA`` + ``HALPHA_BROAD``.

Covers:
    1. S/N 5, 20% wing at 700 km/s: total flux within 2% (old code: -2.1%).
    2. A narrow line at S/N 50 is unchanged from the old code to 0.5%.
    3. Absorbed fraction < 0.01 with the masks, > 0.05 with them off.
    4. Mask geometry, gap fill, polynomial path, the check is read-only,
       save/load round trip.
"""

from __future__ import annotations

import numpy as np
import pytest

from jwspecfit.broad import _add_broad_lines
from jwspecfit.continuum import (
    STRONG_LINES,
    _fill_gaps,
    fit_continuum,
    line_mask_half_widths,
)
from jwspecfit.fitter import fit_lines
from jwspecfit.io import Spectrum, _flam_to_ujy, _ujy_to_flam
from jwspecfit.lines import REST_LINES_A
from jwspecfit.models import gaussian_binned

LAM = REST_LINES_A["HALPHA"]
KW = dict(R=1000, moving_average=200, n_boot=0, _label="test")
BOTH = ["HALPHA", "HALPHA_BROAD"]

# fit_lines(HALPHA) on _synth(50, wing_frac=0, seed=0) before the change (25502ca).
OLD_NARROW_SN50 = 0.9999200457418363


@pytest.fixture(autouse=True, scope="module")
def _broad_keys():
    _add_broad_lines(["HALPHA"], "broad1")


def _synth(snr, wing_frac=0.2, wing_kms=700.0, ew=600.0, seed=0):
    """Flat f_nu continuum, Halpha core at sigma_inst (R = 1000) plus a wing; EW in f_lambda."""
    wave = np.arange(5600.0, 7500.0, 0.5)
    wum = wave * 1e-4
    e = Spectrum(wave_um=wum, flux_ujy=np.ones_like(wum), err_ujy=np.ones_like(wum)).wave_edges_A
    sig_n = LAM / (1000 * 2.3548)
    sig_w = np.hypot(sig_n, wing_kms / 2.998e5 * LAM)
    F = ew * _ujy_to_flam(np.array([1.0]), np.array([LAM * 1e-4]))[0]
    prof = (1 - wing_frac) * gaussian_binned(e[:-1], e[1:], LAM, sig_n)
    if wing_frac:
        prof = prof + wing_frac * gaussian_binned(e[:-1], e[1:], LAM, sig_w)
    err = np.full_like(wum, 1.0 / snr)
    noise = np.random.default_rng(seed).normal(0, 1, wum.size) * err
    flux = 1.0 + _flam_to_ujy(F * prof, wum) + noise
    return Spectrum(wave_um=wum, flux_ujy=flux, err_ujy=err), F


def _total(res):
    return sum(res.lines[n].flux for n in BOTH)


# --- 1-3: the regression tests -----------------------------------------------

def test_low_snr_wing_flux_recovered():
    spec, F = _synth(5)
    res = fit_lines(spec, 0.0, lines=BOTH, **KW)
    assert _total(res) / F == pytest.approx(1.0, abs=0.02)        # old code: 0.979


def test_high_snr_narrow_line_unchanged():
    spec, F = _synth(50, wing_frac=0.0)
    res = fit_lines(spec, 0.0, lines=["HALPHA"], **KW)
    assert res.lines["HALPHA"].flux / F == pytest.approx(OLD_NARROW_SN50, rel=5e-3)


def test_absorbed_fraction_small_with_masks_large_without():
    spec, _ = _synth(5, wing_frac=0.3, wing_kms=900.0)
    new = fit_lines(spec, 0.0, lines=BOTH, **KW)
    old = fit_lines(spec, 0.0, lines=BOTH, mask_kms=0, mask_kms_strong=0, auto_widen=False, **KW)
    assert max(new.continuum_check["absorbed_frac"].values()) < 0.01
    assert max(old.continuum_check["absorbed_frac"].values()) > 0.05
    # 1500 km/s is ~1.6 sigma of this wing: the check widened it once.
    assert new.continuum_check["widened"] == {"HALPHA_BROAD": 1}
    assert new.continuum_check["mask_kms"]["HALPHA_BROAD"] == pytest.approx(2250.0)
    assert new.lines["HALPHA_BROAD"].absorbed_frac < 0.01


# --- 4: pieces -----------------------------------------------------------------

def test_half_widths_follow_velocity_and_class():
    wum = np.arange(0.4, 0.7, 0.0001)
    h = line_mask_half_widths(["HALPHA", "HEI_5877", "HALPHA_BROAD"], 0.0, wum, R=1000)
    lam_he = REST_LINES_A["HEI_5877"]
    assert "HALPHA" in STRONG_LINES and "HEI_5877" not in STRONG_LINES
    assert h["HALPHA"] == pytest.approx(LAM * 1500 / 299792.458)      # > 8 sigma_inst
    assert h["HEI_5877"] == pytest.approx(5 * lam_he / 2354.82, rel=0.02)  # 5 sigma > 600 km/s
    assert h["HALPHA_BROAD"] == h["HALPHA"]                           # base line's class
    off = line_mask_half_widths(["HALPHA"], 0.0, wum, R=1000, mask_kms_strong=0)
    assert off["HALPHA"] == 0.0
    wide = line_mask_half_widths(["HALPHA"], 0.0, wum, R=1000, mask_kms_lines={"HALPHA": 3000})
    assert wide["HALPHA"] == pytest.approx(2 * h["HALPHA"])


def test_gap_fill_uses_medians_not_edge_pixels():
    x = np.arange(100.0)
    y = np.ones(100)
    y[39], y[60] = 50.0, -50.0            # one outlier at each gap edge
    use = np.ones(100, bool)
    use[40:60] = False
    out = _fill_gaps(x, y, use, k=10)
    np.testing.assert_allclose(out[40:60], 1.0)


def test_flat_continuum_returned_exactly_by_both_paths():
    spec, _ = _synth(50, wing_frac=0.0)
    flat = np.full_like(spec.flux_ujy, 1.0)
    for ma in (200, False):
        cont = fit_continuum(spec.wave_um, flat, spec.err_ujy, 0.0, ["HALPHA"], R=1000,
                             moving_average=ma)
        np.testing.assert_allclose(cont, 1.0, atol=1e-9)


def test_polynomial_path_masks_the_same_window():
    """With clipping off, only the velocity mask keeps excess flux at Halpha out."""
    spec, _ = _synth(50, wing_frac=0.0)
    flux = np.ones_like(spec.flux_ujy)
    flux[np.abs(spec.wave_A - LAM) < LAM * 1400 / 299792.458] += 5.0   # inside +-1500 km/s
    kw = dict(R=1000, moving_average=False, clip_sigma=np.inf, deg=1)
    new = fit_continuum(spec.wave_um, flux, spec.err_ujy, 0.0, ["HALPHA"], **kw)
    off = fit_continuum(spec.wave_um, flux, spec.err_ujy, 0.0, ["HALPHA"],
                        mask_kms=0, mask_kms_strong=0, **kw)
    np.testing.assert_allclose(new, 1.0, atol=1e-9)
    assert off.max() > 1.05


def test_check_is_read_only_when_nothing_is_absorbed():
    spec, _ = _synth(50, wing_frac=0.0)
    a = fit_lines(spec, 0.0, lines=["HALPHA"], **KW)
    b = fit_lines(spec, 0.0, lines=["HALPHA"], auto_widen=False, **KW)
    assert a.lines["HALPHA"].flux == b.lines["HALPHA"].flux
    np.testing.assert_array_equal(a.continuum, b.continuum)
    assert a.continuum_check["widened"] == {} and a.continuum_check["iterations"] == 0
    assert a.continuum_check["flagged"] == []


def test_external_continuum_skips_the_check():
    spec, _ = _synth(50, wing_frac=0.0)
    res = fit_lines(spec, 0.0, lines=["HALPHA"], continuum=np.ones_like(spec.flux_ujy), **KW)
    assert res.continuum_check is None and res.lines["HALPHA"].absorbed_frac is None


def test_save_load_round_trip(tmp_path):
    from jwspecfit.io import load_result, save_result

    spec, _ = _synth(5, wing_frac=0.3, wing_kms=900.0)
    res = fit_lines(spec, 0.0, lines=BOTH, **KW)
    path = tmp_path / "fit.npz"
    save_result(res, path)
    with np.load(path) as d:
        assert float(d["absorbed_frac_HALPHA_BROAD"][0]) == res.lines["HALPHA_BROAD"].absorbed_frac
    back = load_result(path)
    assert back.continuum_check["widened"] == {"HALPHA_BROAD": 1}
    assert back.lines["HALPHA"].absorbed_frac == pytest.approx(res.lines["HALPHA"].absorbed_frac)


# --- 5: broad-component path and the widening loop -----------------------------

BROAD_KW = dict(lines=["HALPHA"], fit_balmer_broad=True, balmer_broad_lines=["HALPHA"],
                R=1000, moving_average=200, n_boot=0, n_boot_bic=0)


def test_broad_path_checks_and_widens(tmp_path):
    from jwspecfit.broad import fit_with_broad
    from jwspecfit.io import load_result, save_result

    spec, F = _synth(5, wing_frac=0.3, wing_kms=900.0)
    new = fit_with_broad(spec, 0.0, **BROAD_KW)
    old = fit_with_broad(spec, 0.0, mask_kms=0, mask_kms_strong=0, auto_widen=False, **BROAD_KW)
    chk = new.continuum_check
    assert chk is new.best_fit.continuum_check
    assert max(chk["absorbed_frac"].values()) < 0.01
    assert max(old.continuum_check["absorbed_frac"].values()) > 0.05
    # The selected broad component was flagged at 1500 km/s and widened once.
    (name, times), = chk["widened"].items()
    assert name.startswith("HALPHA_BROAD") and times == 1
    assert chk["mask_kms"][name] == pytest.approx(2250.0)
    assert new.lines[name].absorbed_frac == chk["absorbed_frac"][name]
    assert sum(lr.flux for lr in new.lines.values()) / F > 0.98
    save_result(new, tmp_path / "broad.npz")
    assert load_result(tmp_path / "broad.npz").continuum_check["widened"] == chk["widened"]


def test_broad_check_tests_the_continuum_that_was_fitted():
    from jwspecfit.broad import fit_with_broad

    spec, _ = _synth(50, wing_frac=0.0)
    res = fit_with_broad(spec, 0.0, **BROAD_KW)
    assert res.continuum_check["widened"] == {}
    best = res.best_fit
    again = fit_continuum(spec.wave_um, spec.flux_ujy, spec.err_ujy, 0.0, best.line_names,
                          R=1000, moving_average=200)
    np.testing.assert_array_equal(again, best.continuum)


def test_widen_until_clean_stops_after_max_iterations():
    from types import SimpleNamespace

    from jwspecfit.continuum_check import MAX_WIDEN_ITER, WIDEN_FACTOR, widen_until_clean

    seen = []

    def fit_once(overrides, it):
        seen.append(dict(overrides or {}))
        kms = (overrides or {}).get("X", 600.0)
        check = {"absorbed_frac": {"X": 0.5}, "mask_kms": {"X": kms}}
        return "result", check, {"X": SimpleNamespace(flux=10.0, flux_err=1.0)}

    assert widen_until_clean(fit_once, None, 0.01, True) == "result"
    assert len(seen) == MAX_WIDEN_ITER + 1
    assert seen[-1]["X"] == pytest.approx(600.0 * WIDEN_FACTOR**MAX_WIDEN_ITER)
    seen.clear()
    widen_until_clean(fit_once, {"Y": 900.0}, 0.01, False)
    assert seen == [{"Y": 900.0}]
