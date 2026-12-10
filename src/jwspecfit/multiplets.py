"""Optical multiplets of the Wolf-Rayet blue and red bumps.

A multiplet is fitted with one free flux (its anchor), one shared velocity
offset (the laboratory spacing of the members is fixed), one shared
intrinsic velocity dispersion (each member keeps its own instrumental
width, see :func:`jwspecfit.constraints.tied_width`), and flux shares
relative to the anchor that are either fixed or free within bounds.

Fitting a multiplet as one Gaussian absorbs the outlying members into
its width: N III 4634/4641/4642 spans 7.7 A (~500 km/s), so a single
Gaussian on an unresolved blend reports an intrinsic width of a few
hundred km/s for lines that have none.

Share sources
-------------
* N III 3p 2P - 3d 2D, C III 3s 3S - 3p 3P, C IV and N V 3s 2S - 3p 2P:
  LS-coupling line strengths, optically thin (5:9:1, 5:3:1, 2:1, 2:1).
* [Fe III]: PyNeb (Fe3 default atomic data) at Te = 1.5e4 K,
  ne <= 1e3 cm^-3; free within +-30%.  At ne = 1e4 the 4734/4658 share
  rises to 0.15, outside that range.
* O II V1 (optional contaminant): shares free, because they depend on
  density (Storey et al.); the seeds are approximate.

Selection is opt-in: ``optical_multiplets=`` in
:func:`jwspecfit.fit_lines`, :func:`jwspecfit.fit_with_broad` and
:func:`jwspecmcmc.fit_lines`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from math import sqrt

import numpy as np

from .lines import REST_LINES_A, canonical_line_name

logger = logging.getLogger(__name__)

C_KMS = 299792.458

#: Blend threshold for a two-line resonance multiplet: separation below
#: 2 FWHM (4.71 sigma_inst) fixes the share at its optically thin value, as
#: for the UV doublets.
BLEND_THRESHOLD_SIGMA = 4.71


@dataclass(frozen=True)
class Multiplet:
    """Definition of one optical multiplet.

    Attributes
    ----------
    key : str
        Selection key (``"NIII"``, ``"CIII"``, ...).
    label : str
        Ion label used in plots (``"N III"``).
    anchor : str
        Line key carrying the free flux; shares are relative to it.
    shares : dict of str to float
        Nominal ``F(member) / F(anchor)`` for every other member.
    share_bounds : dict of str to (float, float)
        Members whose share is free within ``(lo, hi)``; the rest are
        fixed at :attr:`shares`.
    resolvable : tuple of str
        Members whose share is fixed only when blended with the anchor
        (separation < :data:`BLEND_THRESHOLD_SIGMA` sigma_inst) and free
        within :attr:`resolved_bounds` otherwise.
    resolved_bounds : (float, float)
        Share bounds of a resolved :attr:`resolvable` member.
    replaces : tuple of str
        Line keys dropped from the fit when the multiplet is on, because
        a member describes the same feature.
    """

    key: str
    label: str
    anchor: str
    shares: dict[str, float]
    share_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    resolvable: tuple[str, ...] = ()
    resolved_bounds: tuple[float, float] = (0.0, 1.5)
    replaces: tuple[str, ...] = ()

    @property
    def members(self) -> list[str]:
        """Anchor first, then the other members."""
        return [self.anchor, *self.shares]


def _pm30(r: float) -> tuple[float, float]:
    return (0.7 * r, 1.3 * r)


_FEIII_SHARES = {
    "FeIII_4702": 0.30,
    "FeIII_4735": 0.10,
    "FeIII_4756": 0.19,
    "FeIII_4771": 0.10,
}

#: The multiplets ``optical_multiplets=True`` turns on.
OPTICAL_MULTIPLETS: dict[str, Multiplet] = {
    "NIII": Multiplet(
        "NIII", "N III", "NIII_4642",
        {"NIII_4635": 5.0 / 9.0, "NIII_4643": 1.0 / 9.0},
    ),
    "CIII": Multiplet(
        "CIII", "C III", "CIII_4650",
        {"CIII_4649": 5.0 / 3.0, "CIII_4653": 1.0 / 3.0},
    ),
    "CIV": Multiplet(
        "CIV", "C IV", "CIV_5803", {"CIV_5814": 0.5},
        resolvable=("CIV_5814",),
    ),
    "NV": Multiplet(
        "NV", "N V", "NV_4605", {"NV_4621": 0.5},
        resolvable=("NV_4621",),
    ),
    "FeIII": Multiplet(
        "FeIII", "[Fe III]", "FeIII_4660", dict(_FEIII_SHARES),
        share_bounds={k: _pm30(v) for k, v in _FEIII_SHARES.items()},
        # FeII_4732 sits 2.5 A from [Fe III] 4733.9 (air) and is most
        # likely that line, misidentified.
        replaces=("FeII_4732",),
    ),
}

_OII_SEEDS = {
    "OII_4640": 0.20, "OII_4643": 0.50, "OII_4652": 0.20, "OII_4663": 0.25,
    "OII_4675": 0.05, "OII_4678": 0.20, "OII_4698": 0.05,
}

#: Contaminant groups that must be asked for by name.
OPTIONAL_MULTIPLETS: dict[str, Multiplet] = {
    "OII": Multiplet(
        "OII", "O II", "OII_4650", dict(_OII_SEEDS),
        share_bounds={k: (0.0, 2.0) for k in _OII_SEEDS},
    ),
}

ALL_MULTIPLETS: dict[str, Multiplet] = {**OPTICAL_MULTIPLETS, **OPTIONAL_MULTIPLETS}

#: Single lines that ``tie_multiplet_width_to`` can also tie, by group key.
WIDTH_TIE_SINGLES: dict[str, tuple[str, ...]] = {"HeII": ("HeII_4687", "HeII_5413")}

#: N III share bounds in Bowen-fluorescence mode (``niii_optical_ratio_mode=
#: "free"``).  Bowen pumping populates 3d 2D5/2, the upper level of 4641, so
#: 4634/4641 falls below its LS value 5/9; 4642 stays fixed at 1/9.
NIII_BOWEN_BOUNDS: dict[str, tuple[float, float]] = {"NIII_4635": (0.0, 0.56)}

NIII_RATIO_MODES = ("lte", "free")

#: Air-wavelength labels of the members, for plots.
MEMBER_LABELS: dict[str, str] = {
    "NIII_4635": "N III 4634", "NIII_4642": "N III 4641", "NIII_4643": "N III 4642",
    "CIII_4649": "C III 4647", "CIII_4650": "C III 4650", "CIII_4653": "C III 4651",
    "CIV_5803": "C IV 5801", "CIV_5814": "C IV 5812",
    "NV_4605": "N V 4604", "NV_4621": "N V 4620",
    "FeIII_4660": "[Fe III] 4658", "FeIII_4702": "[Fe III] 4702",
    "FeIII_4735": "[Fe III] 4734", "FeIII_4756": "[Fe III] 4755",
    "FeIII_4771": "[Fe III] 4769",
    "OII_4640": "O II 4639", "OII_4643": "O II 4642", "OII_4650": "O II 4649",
    "OII_4652": "O II 4651", "OII_4663": "O II 4662", "OII_4675": "O II 4674",
    "OII_4678": "O II 4676", "OII_4698": "O II 4696",
}


def display_name(name: str) -> str:
    """Plot label of a line: the member label, else the key without ``_``."""
    return MEMBER_LABELS.get(name, name.replace("abs_", "").replace("_", " "))


# ---------------------------------------------------------------------------
# Argument handling
# ---------------------------------------------------------------------------

def resolve_optical_multiplets(optical_multiplets) -> list[str]:
    """Normalise the ``optical_multiplets`` argument to a list of keys.

    Parameters
    ----------
    optical_multiplets : bool or list of str
        ``False`` (none), ``True`` (every key of :data:`OPTICAL_MULTIPLETS`)
        or a list of keys of :data:`ALL_MULTIPLETS`.

    Returns
    -------
    list of str
    """
    if optical_multiplets is None or optical_multiplets is False:
        return []
    if optical_multiplets is True:
        return list(OPTICAL_MULTIPLETS)
    if isinstance(optical_multiplets, str):
        optical_multiplets = [optical_multiplets]
    keys = list(dict.fromkeys(optical_multiplets))
    bad = [k for k in keys if k not in ALL_MULTIPLETS]
    if bad:
        raise ValueError(
            f"Unknown optical multiplet(s) {bad}; choose from {list(ALL_MULTIPLETS)}."
        )
    return keys


def resolve_width_ties(tie_multiplet_width_to, keys: list[str]) -> dict[str, str | float]:
    """Normalise ``tie_multiplet_width_to`` to ``{group key: reference}``.

    Parameters
    ----------
    tie_multiplet_width_to : str, float, dict or None
        A line key (share that line's intrinsic sigma_v), a float (sigma_v
        in km/s) or None (free).  A str or float applies to every enabled
        multiplet and to He II (:data:`WIDTH_TIE_SINGLES`); a dict sets
        each group on its own, e.g. ``{"NIII": "ArIV_4741", "HeII": None}``.
    keys : list of str
        Enabled multiplet keys.

    Returns
    -------
    dict
        Group key to a canonical line key or a float; free groups omitted.
    """
    if tie_multiplet_width_to is None:
        return {}
    groups = [*keys, *WIDTH_TIE_SINGLES]
    if isinstance(tie_multiplet_width_to, dict):
        bad = [k for k in tie_multiplet_width_to if k not in groups]
        if bad:
            raise ValueError(
                f"tie_multiplet_width_to names {bad}, which are neither enabled "
                f"multiplets nor {list(WIDTH_TIE_SINGLES)}; enabled: {keys}."
            )
        items = tie_multiplet_width_to.items()
    else:
        items = [(k, tie_multiplet_width_to) for k in groups]
    out: dict[str, str | float] = {}
    for k, ref in items:
        if ref is None:
            continue
        if isinstance(ref, str):
            ref = canonical_line_name(ref)
            if ref not in REST_LINES_A:
                raise ValueError(f"tie_multiplet_width_to: unknown line {ref!r}.")
            out[k] = ref
        else:
            ref = float(ref)
            if not np.isfinite(ref) or ref < 0:
                raise ValueError(
                    f"tie_multiplet_width_to: sigma_v must be >= 0 km/s, got {ref}."
                )
            out[k] = ref
    return out


def validate_niii_mode(mode: str) -> str:
    """Check ``niii_optical_ratio_mode``."""
    if mode not in NIII_RATIO_MODES:
        raise ValueError(
            f"niii_optical_ratio_mode must be one of {NIII_RATIO_MODES}, got {mode!r}."
        )
    return mode


# ---------------------------------------------------------------------------
# Line lists
# ---------------------------------------------------------------------------

def add_multiplet_lines(
    line_names: list[str], keys: list[str], z: float,
    wave_min_um: float, wave_max_um: float, *, only_listed: bool = False,
) -> list[str]:
    """Add the members of each enabled multiplet whose anchor is observable.

    Members go right after the anchor (or at the end if the anchor was not
    in the list); lines in :attr:`Multiplet.replaces` are removed.
    Idempotent.

    Parameters
    ----------
    only_listed : bool
        Expand only multiplets with a member already in *line_names* (an
        explicit ``lines=`` list); otherwise every observable one.
    """
    # Plain coverage, not observable_lines(): its edge margin is fixed in
    # microns (150 A rest-frame at z = 0), which dropped members of a
    # multiplet sitting well inside a rest-frame spectrum.  Lines too close
    # to an edge or in a gap are removed by fit_lines' pixel-coverage filter,
    # and drop_orphans() then removes members whose anchor went.
    def covered(n: str) -> bool:
        return wave_min_um <= REST_LINES_A[n] * (1.0 + z) * 1e-4 <= wave_max_um

    out = list(line_names)
    for k in keys:
        m = ALL_MULTIPLETS[k]
        if only_listed and not any(n in out for n in m.members):
            continue
        if not covered(m.anchor):
            continue
        out = [n for n in out if n not in m.replaces]
        new = [n for n in m.members if covered(n) and n not in out]
        if not new:
            continue
        if m.anchor in out:
            i = out.index(m.anchor) + 1
            new = [n for n in new if n != m.anchor]
            out[i:i] = new
        else:
            out.extend(new)
    return out


def drop_orphans(line_names: list[str], keys: list[str]) -> list[str]:
    """Remove members of an enabled multiplet whose anchor is not fitted."""
    drop: set[str] = set()
    for k in keys:
        m = ALL_MULTIPLETS[k]
        if m.anchor not in line_names:
            orphans = [n for n in m.shares if n in line_names]
            if orphans:
                logger.info("Dropping %s: their anchor %s is not fitted.", orphans, m.anchor)
            drop.update(orphans)
    return [n for n in line_names if n not in drop]


def partners(name: str, keys: list[str]) -> set[str]:
    """Other members of the enabled multiplet *name* belongs to."""
    for k in keys:
        mem = ALL_MULTIPLETS[k].members
        if name in mem:
            return set(mem) - {name}
    return set()


def blended_members(
    line_names: list[str], keys: list[str], z: float,
    wave_A: np.ndarray, sig_inst_A: np.ndarray,
) -> set[str]:
    """Resolvable members (C IV, N V) blended with their anchor."""
    out: set[str] = set()
    for k in keys:
        m = ALL_MULTIPLETS[k]
        if m.anchor not in line_names:
            continue
        lam_a = REST_LINES_A[m.anchor] * (1.0 + z)
        sig = float(sig_inst_A[np.argmin(np.abs(wave_A - lam_a))])
        for n in m.resolvable:
            if n in line_names:
                sep = abs(REST_LINES_A[n] * (1.0 + z) - lam_a)
                if sep < BLEND_THRESHOLD_SIGMA * sig:
                    out.add(n)
    return out


def warn_missing_width_refs(
    ties: dict[str, str | float], line_names: list[str], keys: list[str],
) -> None:
    """Log groups whose width reference line is not in the fit."""
    for g, ref in ties.items():
        if isinstance(ref, str) and ref not in line_names:
            present = (ALL_MULTIPLETS[g].anchor in line_names if g in ALL_MULTIPLETS
                       else any(n in line_names for n in WIDTH_TIE_SINGLES.get(g, ())))
            if present:
                logger.warning(
                    "tie_multiplet_width_to: %s is not fitted, so the %s width "
                    "stays free.", ref, g,
                )


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class MultipletResult:
    """Fitted multiplet: total and member fluxes, shared kinematics.

    Attributes
    ----------
    key, label, anchor : str
        Multiplet key, ion label and anchor line.
    members : list of str
        Fitted members, anchor first.
    flux : float
        Total flux of the fitted members (erg/s/cm^2).
    flux_err : float or (float, float)
        Its error: bootstrap standard deviation (jwspecfit) or the
        (lower, upper) 68% half-widths (jwspecmcmc).
    member_fluxes : dict of str to float
        Flux of each member.
    shares : dict of str to float
        ``F(member) / F(anchor)``.
    velocity_kms : float
        Velocity offset of the multiplet from the redshift (km/s).
    sigma_obs_kms : float
        Observed Gaussian sigma of the anchor (km/s).
    sigma_inst_kms : float
        Instrumental sigma at the anchor (km/s).
    sigma_intrinsic_kms : float
        Shared intrinsic sigma, ``sqrt(max(sigma_obs^2 - sigma_inst^2, 0))``.
    width_tied_to : str, float or None
        The ``tie_multiplet_width_to`` reference in force, if any.
    flux_posterior : np.ndarray or None
        Posterior samples of the total flux (jwspecmcmc only).
    sigma_intrinsic_err : (float, float) or None
        68% half-widths of the intrinsic sigma (jwspecmcmc only).
    velocity_err : (float, float) or None
        68% half-widths of the velocity (jwspecmcmc only).
    """

    key: str
    label: str
    anchor: str
    members: list[str]
    flux: float
    flux_err: float | tuple[float, float]
    member_fluxes: dict[str, float]
    shares: dict[str, float]
    velocity_kms: float
    sigma_obs_kms: float
    sigma_inst_kms: float
    sigma_intrinsic_kms: float
    width_tied_to: str | float | None = None
    flux_posterior: np.ndarray | None = None
    sigma_intrinsic_err: tuple[float, float] | None = None
    velocity_err: tuple[float, float] | None = None

    @property
    def snr(self) -> float:
        """Total flux over its (mean) error."""
        e = self.flux_err
        e = 0.5 * (e[0] + e[1]) if isinstance(e, tuple) else e
        return self.flux / e if e and e > 0 else float("nan")


def _kinematics(mu_A, sig_A, rest_A: float, z: float, sig_inst_A: float):
    """Velocity, observed, instrumental and intrinsic sigma in km/s."""
    mu_A = np.asarray(mu_A, dtype=float)
    sig_A = np.asarray(sig_A, dtype=float)
    v = C_KMS * (mu_A / (rest_A * (1.0 + z)) - 1.0)
    s_obs = C_KMS * sig_A / mu_A
    s_inst = C_KMS * sig_inst_A / mu_A
    s_int = np.sqrt(np.maximum(s_obs**2 - s_inst**2, 0.0))
    return v, s_obs, s_inst, s_int


def summarise_multiplets(result, *, flux_errs: dict[str, float] | None = None) -> dict:
    """Build :class:`MultipletResult` for every multiplet fitted in *result*.

    Parameters
    ----------
    result : FitResult or MCMCResult
        Its ``constraints`` say which multiplets were on.  MCMC results
        (whose lines carry ``flux_posterior``) give posterior summaries.
    flux_errs : dict, optional
        Bootstrap error of each multiplet's total flux; without it the
        member errors are summed linearly (exact for fixed shares).

    Returns
    -------
    dict of str to MultipletResult
    """
    cs = getattr(result, "constraints", None)
    keys = list(getattr(cs, "optical_multiplets", None) or [])
    if not keys:
        return {}
    ties = getattr(cs, "multiplet_width_ties", None) or {}
    si = getattr(cs, "sigma_inst_A", None) or {}
    out = {}
    for k in keys:
        m = ALL_MULTIPLETS[k]
        if m.anchor not in result.lines:
            continue
        mem = [n for n in m.members if n in result.lines]
        la = result.lines[m.anchor]
        z = la.z if la.z is not None else 0.0
        fluxes = {n: float(result.lines[n].flux) for n in mem}
        total = sum(fluxes.values())
        shares = {n: (fluxes[n] / fluxes[m.anchor] if fluxes[m.anchor] else float("nan"))
                  for n in mem if n != m.anchor}
        s_inst_A = float(si.get(m.anchor, 0.0))
        post = getattr(la, "flux_posterior", None)
        extra = {}
        if post is not None:
            tot_post = np.sum([np.asarray(result.lines[n].flux_posterior) for n in mem], axis=0)
            med = float(np.median(tot_post))
            lo, hi = np.percentile(tot_post, [16, 84])
            flux, flux_err = med, (med - float(lo), float(hi) - med)
            extra["flux_posterior"] = tot_post
            i = result.line_names.index(m.anchor) if m.anchor in result.line_names else None
            chains = getattr(result, "flat_chains", None)
            if i is not None and chains is not None and chains.ndim == 2:
                nL = chains.shape[1] // 3
                v_s, _, _, sint_s = _kinematics(
                    chains[:, nL + i], chains[:, 2 * nL + i],
                    REST_LINES_A[m.anchor], z, s_inst_A,
                )
                for name, arr in (("velocity_err", v_s), ("sigma_intrinsic_err", sint_s)):
                    q16, q50, q84 = np.percentile(arr, [16, 50, 84])
                    extra[name] = (float(q50 - q16), float(q84 - q50))
        else:
            flux = total
            if flux_errs and k in flux_errs:
                flux_err = float(flux_errs[k])
            else:
                flux_err = float(sum(result.lines[n].flux_err for n in mem))
        v, s_obs, s_inst, s_int = _kinematics(
            la.centroid_A, la.sigma_A, REST_LINES_A[m.anchor], z, s_inst_A,
        )
        out[k] = MultipletResult(
            key=k, label=m.label, anchor=m.anchor, members=mem,
            flux=flux, flux_err=flux_err, member_fluxes=fluxes, shares=shares,
            velocity_kms=float(v), sigma_obs_kms=float(s_obs),
            sigma_inst_kms=float(s_inst), sigma_intrinsic_kms=float(s_int),
            width_tied_to=ties.get(k), **extra,
        )
    return out


def sigma_from_sigma_v(sigma_v_kms: float, mu_A: float, sigma_inst_A: float) -> float:
    """Observed sigma (A) of a line with intrinsic sigma_v at centroid mu."""
    s = sigma_v_kms / C_KMS * mu_A
    return sqrt(s * s + sigma_inst_A * sigma_inst_A)
