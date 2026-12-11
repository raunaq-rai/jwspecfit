"""WR blue/red-bump optical multiplets (``optical_multiplets=``).

A single Gaussian on N III 4634/4641/4642 (7.7 A, ~500 km/s) either
absorbs the outlying members into its width (blended) or loses their flux
(resolved).  Fitted as a multiplet -- one flux, one velocity, one width,
shares fixed at their LS values -- the total flux and the intrinsic width
come back.

Covers:
    1. Templates: wavelengths, LS shares, [Fe III] shares against PyNeb.
    2. ConstraintSet: free parameters, shares, width ties, JAX = NumPy.
    3. Least squares: N III, C III, C IV recovery at R = 1000 and 2700,
       the single-Gaussian bias, Bowen mode, width ties.
    4. jwspecmcmc: fixed shares and shared kinematics hold in the chains.
    5. Plumbing: line lists, orphans, validation, fit_with_broad, I/O.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
from scipy.special import erf

from jwspecfit.constraints import ConstraintSet
from jwspecfit.fitter import fit_lines
from jwspecfit.io import Spectrum
from jwspecfit.lines import REST_LINES_A
from jwspecfit.multiplets import (
    ALL_MULTIPLETS,
    C_KMS,
    MEMBER_LABELS,
    OPTICAL_MULTIPLETS,
    add_multiplet_lines,
    display_name,
    drop_orphans,
    resolve_optical_multiplets,
    resolve_width_ties,
)

Z = 3.0
NIII = OPTICAL_MULTIPLETS["NIII"]
CIII = OPTICAL_MULTIPLETS["CIII"]
CIV = OPTICAL_MULTIPLETS["CIV"]


def _air_to_vac(lam: float) -> float:
    """Morton (2000) air-to-vacuum conversion (A)."""
    s2 = (1e4 / lam) ** 2
    n = 1 + 8.336624212083e-5 + 2.408926869968e-2 / (130.1065924522 - s2) \
        + 1.599740894897e-4 / (38.92568793293 - s2)
    return lam * n


def make_spectrum(
    inject: dict[str, float], *, R: float, z: float = Z, sigma_v: float = 0.0,
    noise: float = 0.002, seed: int = 1, pad_A: float = 300.0,
) -> Spectrum:
    """Bin-integrated Gaussians at resolution R on a flat 0.5 uJy continuum.

    Parameters
    ----------
    inject : dict
        Line key to flux (erg/s/cm^2).
    sigma_v : float
        Intrinsic sigma (km/s) of every line, added in quadrature to R.
    """
    lam = [REST_LINES_A[n] * (1 + z) for n in inject]
    dl = float(np.mean(lam)) / R / 2.2               # ~2.2 pixels per FWHM
    w = np.arange(min(lam) - pad_A, max(lam) + pad_A, dl)
    edges = np.concatenate([[w[0] - dl / 2], 0.5 * (w[1:] + w[:-1]), [w[-1] + dl / 2]])
    flam = np.zeros_like(w)
    for n, f in inject.items():
        mu = REST_LINES_A[n] * (1 + z)
        s = np.hypot(mu / R / 2.355, sigma_v / C_KMS * mu)
        cdf = 0.5 * (1 + erf((edges - mu) / (np.sqrt(2) * s)))
        flam += f * np.diff(cdf) / np.diff(edges)
    wave_um = w * 1e-4
    fnu_ujy = flam * 1e8 * (wave_um * 1e-4) ** 2 / 2.99792458e10 * 1e29
    rng = np.random.default_rng(seed)
    return Spectrum(
        wave_um=wave_um, flux_ujy=0.5 + fnu_ujy + rng.normal(0, noise, w.size),
        err_ujy=np.full_like(w, noise), grating=None, R=R,
    )


def inject_multiplet(m, total: float, shares: dict[str, float] | None = None):
    """Split *total* over the members of *m* by its (or the given) shares."""
    w = {m.anchor: 1.0, **(shares or m.shares)}
    norm = sum(w.values())
    return {n: total * v / norm for n, v in w.items()}


def sigma_int_kms(lr, R: float) -> float:
    """Intrinsic sigma of a fitted single line at constant R."""
    s_inst = lr.centroid_A / R / 2.355
    return C_KMS * np.sqrt(max(lr.sigma_A**2 - s_inst**2, 0.0)) / lr.centroid_A


# ===================================================================
#  1. Templates
# ===================================================================

class TestTemplates:

    @pytest.mark.parametrize(("key", "air"), [
        ("NV_4605", 4603.73), ("NV_4621", 4619.98),
        ("NIII_4635", 4634.14), ("NIII_4642", 4640.64), ("NIII_4643", 4641.85),
        ("CIII_4649", 4647.42), ("CIII_4650", 4650.25), ("CIII_4653", 4651.47),
        ("FeIII_4660", 4658.11), ("FeIII_4702", 4701.56), ("FeIII_4735", 4733.93),
        ("FeIII_4756", 4754.75), ("FeIII_4771", 4769.45), ("HeII_5413", 5411.52),
        ("CIII_5698", 5695.92), ("CIV_5803", 5801.31), ("CIV_5814", 5811.97),
    ])
    def test_vacuum_wavelengths(self, key, air):
        """NIST ASD air wavelengths, converted to vacuum (Morton 2000)."""
        assert REST_LINES_A[key] == pytest.approx(_air_to_vac(air), abs=0.015)

    @pytest.mark.parametrize(("key", "vac"), [
        ("OIII]_2321", 2321.664), ("OIII]_2331", 2332.113),
        ("OII]_2471", 2471.063), ("FeII*_2396", 2396.355),
        ("CIV_1", 1548.204), ("CIV_2", 1550.784),
    ])
    def test_uv_vacuum_wavelengths(self, key, vac):
        """NIST ASD vacuum Ritz wavelengths.  Guards against the old
        air-to-vacuum conversion applied twice (+0.7 A) to 2321/2471/2396."""
        assert REST_LINES_A[key] == pytest.approx(vac, abs=0.005)

    def test_ls_shares(self):
        assert NIII.shares == pytest.approx({"NIII_4635": 5 / 9, "NIII_4643": 1 / 9})
        assert CIII.shares == pytest.approx({"CIII_4649": 5 / 3, "CIII_4653": 1 / 3})
        assert CIV.shares == {"CIV_5814": 0.5}
        assert OPTICAL_MULTIPLETS["NV"].shares == {"NV_4621": 0.5}

    def test_feiii_shares_match_pyneb(self):
        """Shares are PyNeb's at Te = 1.5e4 K, ne = 1e3, within 5%."""
        pn = pytest.importorskip("pyneb")
        fe = pn.Atom("Fe", 3)
        lev = {"FeIII_4660": (12, 1), "FeIII_4702": (13, 2), "FeIII_4735": (14, 3),
               "FeIII_4756": (12, 2), "FeIII_4771": (13, 3)}
        eps = {n: fe.getEmissivity(1.5e4, 1e3, lev_i=i, lev_j=j) for n, (i, j) in lev.items()}
        for n, share in OPTICAL_MULTIPLETS["FeIII"].shares.items():
            assert share == pytest.approx(eps[n] / eps["FeIII_4660"], rel=0.05)

    def test_every_member_has_a_label(self):
        for m in ALL_MULTIPLETS.values():
            for n in m.members:
                assert n in REST_LINES_A
                assert n in MEMBER_LABELS
        assert display_name("NIII_4635") == "N III 4634"
        assert display_name("NIII_4642") == "N III 4641"
        assert display_name("NIII_4643") == "N III 4642"
        assert display_name("OIII_5007") == "OIII 5007"


# ===================================================================
#  2. ConstraintSet
# ===================================================================

def _cs(names, keys, **kw):
    return ConstraintSet(names, tie_nii=False, tie_balmer_to_oiii=False,
                         optical_multiplets=keys, **kw)


class TestConstraints:

    def test_lte_one_flux_velocity_width(self):
        names = NIII.members
        cs = _cs(names, ["NIII"])
        free = cs.free_mask()
        nL = len(names)
        assert free.sum() == 3
        assert free[0] and free[nL] and free[2 * nL]
        p = np.zeros(3 * nL)
        p[0], p[nL], p[2 * nL] = 2.0, 18560.0, 4.0
        out = cs.apply(p)
        for i, n in enumerate(names[1:], start=1):
            r = REST_LINES_A[n] / REST_LINES_A[NIII.anchor]
            assert out[i] == pytest.approx(2.0 * NIII.shares[n])
            assert out[nL + i] == pytest.approx(18560.0 * r)
            assert out[2 * nL + i] == pytest.approx(4.0 * r)

    def test_bowen_frees_4635_share_only(self):
        names = NIII.members
        cs = _cs(names, ["NIII"], niii_optical_ratio_mode="free")
        assert cs.free_mask().sum() == 4
        i35 = names.index("NIII_4635")
        assert cs.share_params() == {i35: (0.0, 0.56, pytest.approx(0.504))}
        nL = len(names)
        p = np.zeros(3 * nL)
        p[0], p[i35], p[nL], p[2 * nL] = 2.0, 0.2, 18560.0, 4.0
        out = cs.apply(p)
        assert out[i35] == pytest.approx(0.4)                     # 0.2 x 2.0
        assert out[names.index("NIII_4643")] == pytest.approx(2.0 / 9)

    def test_resolvable_member_free_unless_blended(self):
        names = CIV.members
        assert _cs(names, ["CIV"]).free_mask().sum() == 4
        cs = _cs(names, ["CIV"], blended_doublets={"CIV_5814"})
        assert cs.free_mask().sum() == 3
        assert cs.share_params() == {}

    def test_width_tied_to_reference_line(self):
        names = ["OIII_5007", *NIII.members]
        si = {n: 1e-4 * REST_LINES_A[n] for n in names}       # sigma_inst ~ R=10^4
        cs = _cs(names, ["NIII"], multiplet_width_ties={"NIII": "OIII_5007"},
                 sigma_inst_A=si)
        nL = len(names)
        assert cs.free_mask().sum() == 3 + 2                     # OIII 3, NIII A+mu
        p = np.zeros(3 * nL)
        p[0], p[1] = 1.0, 1.0
        p[nL], p[nL + 1] = REST_LINES_A["OIII_5007"], REST_LINES_A["NIII_4642"]
        p[2 * nL] = 3.0 * si["OIII_5007"]                        # resolved
        out = cs.apply(p)
        v_int = [np.sqrt(out[2 * nL + i] ** 2 - si[n] ** 2) / REST_LINES_A[n]
                 for i, n in enumerate(names)]
        assert v_int == pytest.approx([v_int[0]] * nL, rel=1e-12)

    def test_width_fixed_in_km_s(self):
        names = NIII.members
        si = {n: 2.0 for n in names}
        cs = _cs(names, ["NIII"], multiplet_width_ties={"NIII": 150.0}, sigma_inst_A=si)
        nL = len(names)
        assert cs.free_mask().sum() == 2
        p = np.zeros(3 * nL)
        p[0], p[nL] = 1.0, 18560.0
        out = cs.apply(p)
        s_int = np.sqrt(out[2 * nL] ** 2 - 4.0) / 18560.0 * C_KMS
        assert s_int == pytest.approx(150.0)

    def test_heii_single_width_tie(self):
        names = ["HeII_4687", "HeII_5413", *NIII.members]
        cs = _cs(names, ["NIII"],
                 multiplet_width_ties={"HeII": "NIII_4642"})
        nL = len(names)
        free = cs.free_mask()
        assert not free[2 * nL] and not free[2 * nL + 1]          # both He II tied
        assert free[2 * nL + 2]                                    # N III free

    def test_width_tie_cycle_raises(self):
        names = [*NIII.members, *CIII.members]
        cs = _cs(names, ["NIII", "CIII"],
                 multiplet_width_ties={"NIII": "CIII_4650", "CIII": "NIII_4642"})
        with pytest.raises(ValueError, match="cycle"):
            cs.free_mask()

    def test_jax_likelihood_matches_numpy(self):
        """pre_ops and tying ops agree between NumPy and JAX."""
        pytest.importorskip("jax")
        from jwspecmcmc.jax_likelihood import make_jax_log_likelihood
        from jwspecmcmc.likelihood import LikelihoodSpec, log_likelihood

        names = ["OIII_5007", "HeII_4687", *NIII.members, *CIV.members]
        si = {n: 2.0 for n in names}
        cs = _cs(names, ["NIII", "CIV"], niii_optical_ratio_mode="free",
                 multiplet_width_ties={"NIII": "OIII_5007", "HeII": 80.0},
                 sigma_inst_A=si)
        rng = np.random.default_rng(3)
        n_pix = 400
        edges = np.linspace(18000, 24000, n_pix + 1)
        spec = LikelihoodSpec(
            flam=rng.normal(0, 1, n_pix), flam_err=np.ones(n_pix),
            valid=np.ones(n_pix, bool), edges=edges, n_lines=len(names),
            constraints=cs,
        )
        nL = len(names)
        full = np.concatenate([
            rng.uniform(0.5, 2.0, nL),
            [REST_LINES_A[n] * (1 + Z) for n in names],
            rng.uniform(2.5, 5.0, nL),
        ])
        p_free = full[cs.free_mask()]
        f_jax, _ = make_jax_log_likelihood(spec)
        assert float(f_jax(p_free)) == pytest.approx(log_likelihood(p_free, spec), rel=1e-10)

    def test_json_round_trip(self):
        """ConstraintSet survives the jwspecmcmc JSON serialisation."""
        names = ["OIII_5007", *NIII.members]
        cs = _cs(names, ["NIII"], niii_optical_ratio_mode="free",
                 multiplet_width_ties={"NIII": 120.0}, sigma_inst_A={n: 2.0 for n in names})
        cs2 = ConstraintSet(**json.loads(json.dumps(dataclasses.asdict(cs))))
        assert cs2.tying_ops() == cs.tying_ops()
        assert cs2.pre_ops() == cs.pre_ops()


# ===================================================================
#  3. Least squares
# ===================================================================

TOTAL = 1.0e-17


@pytest.mark.parametrize("R", [1000.0, 2700.0])
@pytest.mark.parametrize("m", [NIII, CIII, CIV], ids=lambda m: m.key)
def test_unresolved_multiplet_recovers_flux_and_zero_width(m, R):
    spec = make_spectrum(inject_multiplet(m, TOTAL), R=R)
    res = fit_lines(spec, z=Z, R=R, lines=[m.anchor], n_boot=0,
                    optical_multiplets=[m.key], _label="t")
    assert res.success
    assert set(res.line_names) == set(m.members)
    mr = res.multiplets[m.key]
    assert mr.flux / TOTAL == pytest.approx(1.0, abs=0.02)
    assert mr.sigma_intrinsic_kms < 20.0
    assert abs(mr.velocity_kms) < 10.0
    for n, share in m.shares.items():
        assert mr.shares[n] == pytest.approx(share, rel=0.15)


def test_single_gaussian_bias_documented():
    """One Gaussian on the N III blend: width inflated when blended, flux
    lost when resolved.  The multiplet fit removes both."""
    inj = inject_multiplet(NIII, TOTAL)
    blended = fit_lines(make_spectrum(inj, R=1000.0), z=Z, R=1000.0,
                        lines=["NIII_4642"], n_boot=0, _label="t")
    lr = blended.lines["NIII_4642"]
    assert sigma_int_kms(lr, 1000.0) > 150.0             # true value: 0
    assert lr.flux / TOTAL == pytest.approx(1.0, abs=0.05)

    resolved = fit_lines(make_spectrum(inj, R=2700.0), z=Z, R=2700.0,
                         lines=["NIII_4642"], n_boot=0, _label="t")
    assert resolved.lines["NIII_4642"].flux / TOTAL < 0.75   # 4634 missed


def test_single_gaussian_bias_ciii_and_civ():
    """C III 4647-51 (290 km/s) inflates the width; C IV 5801/5812
    (550 km/s) is partly resolved at R = 1000 and loses 5812's flux."""
    def single(m):
        res = fit_lines(make_spectrum(inject_multiplet(m, TOTAL), R=1000.0), z=Z,
                        R=1000.0, lines=[m.anchor], n_boot=0, _label="t")
        return res.lines[m.anchor]

    assert sigma_int_kms(single(CIII), 1000.0) > 100.0
    assert single(CIV).flux / TOTAL < 0.8


def test_bootstrap_total_error_and_members():
    spec = make_spectrum(inject_multiplet(NIII, TOTAL), R=1000.0, noise=0.02)
    res = fit_lines(spec, z=Z, R=1000.0, lines=["NIII_4642"], n_boot=40, n_jobs=1,
                    optical_multiplets=["NIII"], _label="t")
    mr = res.multiplets["NIII"]
    # Fixed shares: the total error is the anchor's scaled by the share sum.
    norm = 1 + sum(NIII.shares.values())
    assert mr.flux_err == pytest.approx(res.lines["NIII_4642"].flux_err * norm, rel=0.05)
    assert mr.member_fluxes["NIII_4635"] == pytest.approx(
        mr.member_fluxes["NIII_4642"] * 5 / 9)
    assert abs(mr.flux - TOTAL) < 3 * mr.flux_err


def test_bowen_mode_recovers_suppressed_4634():
    shares = {"NIII_4635": 0.2, "NIII_4643": 1 / 9}
    spec = make_spectrum(inject_multiplet(NIII, TOTAL, shares), R=2700.0, noise=0.01)
    res = fit_lines(spec, z=Z, R=2700.0, lines=["NIII_4642"], n_boot=60, n_jobs=1,
                    optical_multiplets=["NIII"], niii_optical_ratio_mode="free",
                    _label="t")
    mr = res.multiplets["NIII"]
    f35, f42 = mr.member_fluxes["NIII_4635"], mr.member_fluxes["NIII_4642"]
    err = res.lines["NIII_4635"].flux_err / f42
    assert abs(f35 / f42 - 0.2) < 3 * err
    assert err < 0.05
    assert mr.shares["NIII_4643"] == pytest.approx(1 / 9)
    assert mr.flux / TOTAL == pytest.approx(1.0, abs=0.03)

    # LTE mode on the same data misfits the total.
    lte = fit_lines(spec, z=Z, R=2700.0, lines=["NIII_4642"], n_boot=0,
                    optical_multiplets=["NIII"], _label="t")
    assert lte.multiplets["NIII"].shares["NIII_4635"] == pytest.approx(5 / 9)


def test_width_tie_to_nebular_line():
    """Tied to [O III] 5007, the multiplet takes its intrinsic sigma_v."""
    inj = {"OIII_5007": 3e-17, **inject_multiplet(NIII, TOTAL)}
    spec = make_spectrum(inj, R=2700.0, sigma_v=60.0, pad_A=200.0)
    res = fit_lines(spec, z=Z, R=2700.0, lines=["OIII_5007", "NIII_4642"], n_boot=0,
                    optical_multiplets=["NIII"], tie_multiplet_width_to="OIII_5007",
                    _label="t")
    mr = res.multiplets["NIII"]
    lo = res.lines["OIII_5007"]
    s_inst = res.constraints.sigma_inst_A["OIII_5007"]
    s_oiii = C_KMS * np.sqrt(lo.sigma_A**2 - s_inst**2) / lo.centroid_A
    assert mr.sigma_intrinsic_kms == pytest.approx(s_oiii, rel=1e-3)
    assert mr.width_tied_to == "OIII_5007"
    assert mr.sigma_intrinsic_kms == pytest.approx(60.0, abs=15.0)


def test_width_fixed_in_km_s_end_to_end():
    spec = make_spectrum(inject_multiplet(CIII, TOTAL), R=2700.0, sigma_v=100.0)
    res = fit_lines(spec, z=Z, R=2700.0, lines=["CIII_4650"], n_boot=0,
                    optical_multiplets=["CIII"], tie_multiplet_width_to={"CIII": 100.0},
                    _label="t")
    mr = res.multiplets["CIII"]
    assert mr.sigma_intrinsic_kms == pytest.approx(100.0, rel=1e-6)
    assert mr.flux / TOTAL == pytest.approx(1.0, abs=0.02)


# ===================================================================
#  4. jwspecmcmc
# ===================================================================

def test_mcmc_chains_hold_fixed_shares_and_shared_kinematics():
    pytest.importorskip("numpyro")
    import jwspecmcmc

    spec = make_spectrum(
        {"HeII_4687": 4e-18, **inject_multiplet(NIII, TOTAL, {"NIII_4635": 0.3, "NIII_4643": 1 / 9}),
         **inject_multiplet(CIII, 0.6 * TOTAL)},
        R=2700.0, noise=0.01,
    )
    res = jwspecmcmc.fit_lines(
        spec, z=Z, R=2700.0, lines=["NIII_4642", "CIII_4650", "HeII_4687"],
        sampler="nuts", n_warmup=200, n_samples_nuts=300, n_chains=1, progress=False,
        optical_multiplets=["NIII", "CIII"], niii_optical_ratio_mode="free",
    )
    ch, names = res.flat_chains, res.line_names
    nL = len(names)

    def col(n, k):
        return ch[:, k * nL + names.index(n)]

    for m in (NIII, CIII):
        for n in m.shares:
            r = REST_LINES_A[n] / REST_LINES_A[m.anchor]
            np.testing.assert_allclose(col(n, 1), col(m.anchor, 1) * r, rtol=1e-12)
            # Shared intrinsic sigma: each member keeps its own sigma_inst.
            si = res.constraints.sigma_inst_A
            v_m = (col(n, 2) ** 2 - si[n] ** 2) / REST_LINES_A[n] ** 2
            v_a = (col(m.anchor, 2) ** 2 - si[m.anchor] ** 2) / REST_LINES_A[m.anchor] ** 2
            resolved = col(m.anchor, 2) ** 2 > si[m.anchor] ** 2
            np.testing.assert_allclose(v_m[resolved], v_a[resolved], rtol=1e-9, atol=1e-30)
    for n, share in CIII.shares.items():
        np.testing.assert_allclose(col(n, 0), col("CIII_4650", 0) * share, rtol=1e-12)
    np.testing.assert_allclose(col("NIII_4643", 0), col("NIII_4642", 0) / 9, rtol=1e-12)
    bowen = col("NIII_4635", 0) / col("NIII_4642", 0)
    assert bowen.min() >= 0.0 and bowen.max() <= 0.56
    assert np.median(bowen) == pytest.approx(0.3, abs=0.1)

    mr = res.multiplets["NIII"]
    assert mr.flux_posterior is not None and len(mr.flux_posterior) == len(ch)
    assert mr.flux / TOTAL == pytest.approx(1.0, abs=0.05)
    assert mr.velocity_err is not None and mr.sigma_intrinsic_err is not None


# ===================================================================
#  5. Plumbing
# ===================================================================

class TestPlumbing:

    def test_resolve_keys(self):
        assert resolve_optical_multiplets(False) == []
        assert resolve_optical_multiplets(True) == list(OPTICAL_MULTIPLETS)
        assert "OII" not in resolve_optical_multiplets(True)
        assert resolve_optical_multiplets(["OII", "NIII"]) == ["OII", "NIII"]
        with pytest.raises(ValueError, match="Unknown optical multiplet"):
            resolve_optical_multiplets(["HeII"])

    def test_resolve_width_ties(self):
        assert resolve_width_ties(None, ["NIII"]) == {}
        assert resolve_width_ties("ArIV_4741", ["NIII", "CIII"]) == {
            "NIII": "ArIV_4741", "CIII": "ArIV_4741", "HeII": "ArIV_4741"}
        assert resolve_width_ties({"NIII": "ArIV_4741", "HeII": None}, ["NIII"]) == {
            "NIII": "ArIV_4741"}
        assert resolve_width_ties(50, ["NIII"]) == {"NIII": 50.0, "HeII": 50.0}
        with pytest.raises(ValueError):
            resolve_width_ties({"CIV": 10.0}, ["NIII"])
        with pytest.raises(ValueError):
            resolve_width_ties("NOT_A_LINE", ["NIII"])
        with pytest.raises(ValueError):
            resolve_width_ties(-1.0, ["NIII"])

    def test_add_lines_replaces_feii_4732_and_is_idempotent(self):
        lo, hi = 1.8, 1.95
        names = add_multiplet_lines(["NIII_4642", "FeII_4732", "FeIII_4660"],
                                    ["NIII", "FeIII"], Z, lo, hi)
        assert names[:3] == ["NIII_4642", "NIII_4635", "NIII_4643"]
        assert "FeII_4732" not in names and "FeIII_4735" in names
        assert add_multiplet_lines(names, ["NIII", "FeIII"], Z, lo, hi) == names

    def test_anchor_outside_coverage_adds_nothing(self):
        assert add_multiplet_lines(["HBETA"], ["NIII"], Z, 1.9, 2.0) == ["HBETA"]

    def test_orphans_dropped(self):
        assert drop_orphans(["NIII_4635", "HBETA"], ["NIII"]) == ["HBETA"]
        assert drop_orphans(["NIII_4635", "HBETA"], []) == ["NIII_4635", "HBETA"]

    def test_bad_mode_raises(self):
        spec = make_spectrum(inject_multiplet(NIII, TOTAL), R=1000.0)
        with pytest.raises(ValueError, match="niii_optical_ratio_mode"):
            fit_lines(spec, z=Z, R=1000.0, lines=["NIII_4642"], n_boot=0,
                      optical_multiplets=True, niii_optical_ratio_mode="bowen")

    def test_off_by_default(self):
        spec = make_spectrum(inject_multiplet(NIII, TOTAL), R=1000.0)
        res = fit_lines(spec, z=Z, R=1000.0, lines=["NIII_4642"], n_boot=0, _label="t")
        assert res.line_names == ["NIII_4642"]
        assert res.multiplets == {}
        assert res.constraints.optical_multiplets is None

    def test_fit_with_broad_passes_multiplets_through(self):
        from jwspecfit import fit_with_broad

        inj = {"HBETA": 2e-17, "OIII_5007": 6e-17, "OIII_4959": 2e-17,
               **inject_multiplet(NIII, TOTAL)}
        spec = make_spectrum(inj, R=1000.0, pad_A=200.0)
        res = fit_with_broad(spec, Z, R=1000.0, lines=["NIII_4642", "HBETA",
                             "OIII_4959", "OIII_5007"], n_boot=0, n_boot_bic=0,
                             fit_balmer_broad=True, optical_multiplets=["NIII"])
        assert "NIII_4635" in res.best_fit.line_names
        assert res.multiplets["NIII"].flux / TOTAL == pytest.approx(1.0, abs=0.03)


def test_explicit_list_expands_only_named_multiplets():
    spec = make_spectrum(inject_multiplet(NIII, TOTAL), R=1000.0)
    res = fit_lines(spec, z=Z, R=1000.0, lines=["NIII_4642"], n_boot=0,
                    optical_multiplets=True, _label="t")
    assert set(res.line_names) == set(NIII.members)
    assert set(add_multiplet_lines(["HBETA"], ["NIII"], Z, 1.8, 2.0)) == {
        "HBETA", *NIII.members}
    assert add_multiplet_lines(["HBETA"], ["NIII"], Z, 1.8, 2.0, only_listed=True) == ["HBETA"]


@pytest.mark.parametrize("z", [0.0, 6.0])
def test_rest_frame_spectrum_keeps_every_member(z):
    """Regression: a fixed 0.015 um edge margin (150 A at z = 0) dropped
    NIII_4635 and CIII_4653 from a 4485-4802 A rest-frame stack."""
    spec = make_spectrum({**inject_multiplet(NIII, TOTAL), **inject_multiplet(CIII, 0.5 * TOTAL)},
                         R=2700.0, z=z, pad_A=150.0 * (1 + z))
    res = fit_lines(spec, z=z, R=2700.0, lines=["NIII_4642", "CIII_4650"], n_boot=0,
                    optical_multiplets=["NIII", "CIII"], _label="t")
    assert set(res.line_names) == {*NIII.members, *CIII.members}
    assert res.multiplets["NIII"].flux / TOTAL == pytest.approx(1.0, abs=0.02)
    assert res.multiplets["CIII"].flux / TOTAL == pytest.approx(0.5, abs=0.02)
