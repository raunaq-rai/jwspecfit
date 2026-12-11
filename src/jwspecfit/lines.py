"""Emission-line database and line-list helpers."""

from __future__ import annotations

import warnings

import numpy as np

# Rest-frame vacuum wavelengths in Angstroms.
# Sources: NIST ASD, Morton (2003), Storey & Zeippen (2000).
REST_LINES_A: dict[str, float] = {
    # UV lines
    "Lya": 1215.670,
    "NV_1": 1238.821,
    "NV_2": 1242.804,
    "NV_doublet": 1240.81,
    "NIV_1483": 1483.321,
    "NIV_1486": 1486.496,
    "NIV_doublet": 1484.91,
    # N III] 1750 quintuplet (4P -> 2P°).  The 1744.35 (5->1) member has
    # zero emissivity in PyNEB and is omitted.
    "NIII_1747": 1746.823,
    "NIII_1749": 1748.646,
    "NIII_1750": 1749.674,
    "NIII_1752": 1752.160,
    "NIII_1754": 1753.995,
    "NIII_doublet": 1750.56,   # emissivity-weighted quintuplet centre, ne = 1e4
    "CIV_1": 1548.204,         # NIST ASD
    "CIV_2": 1550.784,
    "CIV_doublet": 1549.49,
    "HEII_1640": 1640.42,
    "OIII_1661": 1660.809,
    "OIII_1663": 1663.48,
    "OIII_1666": 1666.15,
    "SiIII_1": 1882.71,
    "SiIII_2": 1892.03,
    "CIII]_1907": 1906.683,
    "CIII]_1909": 1908.734,
    "CII]_2324": 2324.21346335,
    "CII]_2326": 2325.40372661,
    # UV absorption lines (low- and high-ionisation interstellar; Morton 2003)
    "abs_SiII1260":   1260.422,
    "abs_OISiII1303": 1303.269,   # O I 1302.168 + Si II 1304.370 blend (single feature)
    "abs_CII1334":    1334.532,
    "abs_SiIV1394":   1393.755,
    "abs_SiIV1403":   1402.770,
    "abs_SiII1526":   1526.707,
    "abs_CIV1548":    1548.204,   # coincides with CIV_1 emission (P-Cygni) — not in default lists
    "abs_CIV1550":    1550.784,   # coincides with CIV_2 emission (P-Cygni) — not in default lists
    "abs_FeII1608":   1608.451,
    "abs_AlII1672":   1670.787,
    "abs_AlIII1854":  1854.716,
    "abs_AlIII1862":  1862.790,
    # Semi-forbidden / weak
    # Vacuum, NIST ASD Ritz.  The old values for 2321, 2471 and 2396 were
    # vacuum wavelengths converted air->vacuum a second time (+0.7 A).
    "OIII]_2321": 2321.664,      # [O III] 3P1-1S0 (M1); air 2320.95
    "OIII]_2331": 2332.113,      # [O III] 3P2-1S0 (E2), ~340x weaker than 2321; air 2331.40
    "OII]_2471": 2471.063,       # [O II] 4S-2P doublet (2470.966 + 2471.088), emissivity-weighted, flat in ne
    "FeII*_2396": 2396.355,      # Fe II* a6D7/2-z6F9/2 fluorescence; air 2395.63
    # Optical doublets
    "OII_3726": 3727.0917000220848,
    "OII_3729": 3729.8754212488416,
    "OII_doublet": 3728.4800597199715,
    # Higher Balmer series + blue lines
    "H10": 3798.98234713,
    "H9": 3836.47908996,
    "NeIII_3869": 3869.85677179,
    "HEI_3889": 3889.74894995,
    "H8": 3890.16605856,
    "HEPSILON": 3971.20218326,
    "NeIII_3968": 3968.593,       # [Ne III] 3967.47 air; 1.4 A from Hepsilon, tied to 3869
    "HEI_4027": 4027.327,
    # Balmer series
    "HDELTA": 4102.8996,
    "HEI_4145": 4144.928,
    # He II Pickering 11->4: 4199.83 Å (air, NIST) -> 4201.013 Å (vacuum)
    "HEII_4200": 4201.013,
    "HGAMMA": 4341.6913,
    "HBETA": 4862.6910,
    # Oxygen / Helium
    "OIII_4363": 4364.436278914932,
    "HEI_4472": 4472.73381586,
    "OIII_4959": 4960.2949,
    "OIII_5007": 5008.2396,
    # Nitrogen, Helium
    "NII_5756": 5756.1861,
    # CIV optical doublet (Wolf-Rayet / AGN feature):
    # 2p²P° → 3s²S transition, vacuum wavelengths.
    "CIV_5803": 5802.92,         # NIST Ritz; air 5801.31
    "CIV_5814": 5813.58,         # NIST Ritz; air 5811.97
    "HEI_5877": 5877.2525,
    "OI_6302": 6302.046,
    "OI_6366": 6365.533,         # [O I] 6363.78 air; tied to 6302
    "NII_6549": 6549.8589,
    "HALPHA": 6564.6319,
    "NII_6585": 6585.2784,
    "HEI_6680": 6680.000,
    # Sulphur
    "SIII_6314": 6313.81,        # [S III] auroral (Te diagnostic); air 6312.06
    "SII_6718": 6718.2942,
    "SII_6732": 6732.6681,
    "HEI_7067": 7067.138,
    "ArIII_7138": 7137.770,
    "SIII_9071": 9071.1,         # [S III] nebular; air 9068.6
    "SIII_9533": 9533.2,         # [S III] nebular (strongest); air 9530.6
    # Blue diagnostic lines (4500–4750 Å region)
    "FeII_4584": 4584.11922116,   
    "NIII_4642": 4641.93950581,    # N III 4640 multiplet (WR blue bump, WN); air 4640.64
    "CIII_4650": 4651.5521,        # C III 4647-51 multiplet (WR blue bump, WC); air 4650.25
    "FeIII_4660": 4659.42,         # [Fe III] 5D4-3F4 (NIST Ritz = PyNeb); air 4658.11
    "HeII_4687": 4687.02143223,    # He II 4686 (WR blue bump / nebular); air 4685.71
    "FeIII_4702": 4702.87,         # [Fe III] 5D3-3F3 (NIST Ritz = PyNeb); air 4701.56
    "ArIV_4713": 4712.57819671,   
    "FeII_4732": 4732.76354118,   
    "ArIV_4741": 4741.44584045,   
    # WR-bump multiplet members and companions (optical_multiplets).  Vacuum
    # wavelengths (NIST ASD); the anchors
    # NIII_4642, CIII_4650 and FeIII_4660 are the existing keys above.
    "NV_4605": 4605.02,            # N V 3s 2S - 3p 2P3/2; air 4603.73
    "NV_4621": 4621.27,            # N V 3s 2S - 3p 2P1/2; air 4619.98
    "NIII_4635": 4635.44,          # N III 3p 2P1/2 - 3d 2D3/2; air 4634.14
    "NIII_4643": 4643.15,          # N III 3p 2P3/2 - 3d 2D3/2; air 4641.85
    "CIII_4649": 4648.72,          # C III 3s 3S - 3p 3P2; air 4647.42
    "CIII_4653": 4652.77,          # C III 3s 3S - 3p 3P0; air 4651.47
    "FeIII_4735": 4735.25,         # [Fe III] 5D2-3F2; air 4733.93
    "FeIII_4756": 4756.08,         # [Fe III] 5D3-3F4; air 4754.75
    "FeIII_4771": 4770.78,         # [Fe III] 5D2-3F3; air 4769.45
    "HeII_5413": 5413.02,          # He II 10-4; air 5411.52
    "CIII_5698": 5697.50,          # C III (WC stars); air 5695.92
    # O II V1 recombination multiplet (optional contaminant group "OII").
    "OII_4640": 4640.16,           # air 4638.86
    "OII_4643": 4643.11,           # air 4641.81
    "OII_4650": 4650.43,           # air 4649.13 (strongest)
    "OII_4652": 4652.14,           # air 4650.84
    "OII_4663": 4662.94,           # air 4661.63
    "OII_4675": 4675.04,           # air 4673.73
    "OII_4678": 4677.55,           # air 4676.24
    "OII_4698": 4697.66,           # air 4696.35
}

# ---------------------------------------------------------------------------
# Pre-defined line groups for different spectral resolutions.
#
# Merged entries: one Gaussian standing for a blend of these components.
MERGED_COMPONENTS: dict[str, tuple[str, ...]] = {
    "NV_doublet": ("NV_1", "NV_2"),
    "NIV_doublet": ("NIV_1483", "NIV_1486"),
    "CIV_doublet": ("CIV_1", "CIV_2"),
    "NIII_doublet": ("NIII_1747", "NIII_1749", "NIII_1750", "NIII_1752", "NIII_1754"),
    "OII_doublet": ("OII_3726", "OII_3729"),
}


def merged_sigma_A(name: str) -> float:
    """Rest-frame RMS spread (Å) of a merged entry's components; 0 otherwise.

    Equal weights are assumed.  A blend is wider than one line by this
    amount in quadrature, so width bounds built from the instrumental
    width alone would clip it once the components are partly resolved.
    """
    comps = MERGED_COMPONENTS.get(name)
    if not comps:
        return 0.0
    lam = np.array([REST_LINES_A[c] for c in comps])
    return float(np.std(lam))


# Prism (R ~ 30–300):  merged doublet entries for unresolvable pairs.
# Grating (R ~ 1000+): individual doublet components resolved.
#
# These are the *default* line lists used when the user does not supply
# their own ``lines=`` argument.  The ``observable_lines()`` filter then
# removes anything outside the observed wavelength range.
# ---------------------------------------------------------------------------

_PRISM_LINES = [
    # UV (merged doublets at prism resolution)
    "Lya",
    "NV_doublet",
    "NIV_doublet",
    "CIV_doublet",
    "HEII_1640",
    # UV absorption lines (abs_CIV* omitted: coincide with CIV emission)
    "abs_SiII1260",
    "abs_OISiII1303",
    "abs_CII1334",
    "abs_SiIV1394",
    "abs_SiIV1403",
    "abs_SiII1526",
    "abs_FeII1608",
    "abs_AlII1672",
    "abs_AlIII1854",
    "abs_AlIII1862",
    "NIII_doublet",
    "CIII]_1909",
    # Semi-forbidden / weak UV
    "OIII]_2331",       # OIII]_2321/2331 blended at prism R; keep brighter 2331
    "OII]_2471",
    "FeII*_2396",
    # Optical (merged [OII] doublet)
    "OII_doublet",
    "H10",
    "H9",
    "NeIII_3869",
    "H8",               # HeI 3889 blended with H8 (Δ=0.4 Å); keep H8
    "HEPSILON",
    "HDELTA",
    "HGAMMA",
    "OIII_4363",
    "HEI_4472",
    "HBETA",
    "OIII_4959",
    "OIII_5007",
    "NII_5756",
    "HEI_5877",
    "NII_6549",
    "HALPHA",
    "NII_6585",
    "SII_6718",
    "SII_6732",
]

_GRATING_LINES = [
    # UV (individual doublet components)
    "Lya",
    "NV_1",
    "NV_2",
    "NIV_1483",
    "NIV_1486",
    "CIV_1",
    "CIV_2",
    "HEII_1640",
    # UV absorption lines (abs_CIV* omitted: coincide with CIV_1/CIV_2 emission)
    "abs_SiII1260",
    "abs_OISiII1303",
    "abs_CII1334",
    "abs_SiIV1394",
    "abs_SiIV1403",
    "abs_SiII1526",
    "abs_FeII1608",
    "abs_AlII1672",
    "abs_AlIII1854",
    "abs_AlIII1862",
    "OIII_1661",
    "OIII_1666",
    "NIII_1747",
    "NIII_1749",
    "NIII_1750",
    "NIII_1752",
    "NIII_1754",
    "SiIII_1",
    "SiIII_2",
    "CIII]_1907",
    "CIII]_1909",
    # CII] intercombination doublet
    "CII]_2324",
    "CII]_2326",
    # Semi-forbidden / weak UV
    "OIII]_2321",
    "OIII]_2331",
    "OII]_2471",
    "FeII*_2396",
    # Optical (resolved [OII] doublet)
    "OII_3726",
    "OII_3729",
    "H10",
    "H9",
    "NeIII_3869",
    "H8",               # HeI 3889 blended with H8 (Δ=0.4 Å); unresolvable at any NIRSpec R
    "HEPSILON",
    "NeIII_3968",       # 1.4 Å from Hε; tied to NeIII_3869, otherwise Hε absorbs it
    "HEI_4027",
    "HDELTA",
    "HEI_4145",
    "HEII_4200",
    "HGAMMA",
    "OIII_4363",
    "HEI_4472",
    # Blue diagnostic lines (4500–4750 Å)
    "FeII_4584",
    "NIII_4642",
    "CIII_4650",        # WR blue-bump carbon (C III 4647-51)
    "FeIII_4660",
    "HeII_4687",
    "FeIII_4702",
    "ArIV_4713",        # blended with HeI 4713
    "FeII_4732",
    "ArIV_4741",
    "HBETA",
    "OIII_4959",
    "OIII_5007",
    "NII_5756",
    "CIV_5803",
    "CIV_5814",
    "HEI_5877",
    "OI_6302",
    "OI_6366",
    "NII_6549",
    "HALPHA",
    "NII_6585",
    "HEI_6680",
    "SII_6718",
    "SII_6732",
    "HEI_7067",
    "ArIII_7138",
]


#: Renamed line keys, mapped to their current names.  Hα follows the other
#: Balmer keys (HBETA, HGAMMA, ...), and the C III] 1908.73 component is named
#: by its wavelength like its 1906.68 partner (both v1.1.11).  The [S III],
#: [Ar III] and [N II] keys below are the air-wavelength names jwspecabund
#: used to look for; the fitter has always produced the vacuum-wavelength
#: keys, so accepting the old names keeps hand-built flux dicts working.
LEGACY_LINE_NAMES: dict[str, str] = {
    "Ha": "HALPHA",
    "Ha_BROAD": "HALPHA_BROAD",
    "Ha_BROAD2": "HALPHA_BROAD2",
    "CIII]": "CIII]_1909",
    "SIII_9069": "SIII_9071",
    "ArIII_7136": "ArIII_7138",
    "NII_6550": "NII_6549",
}


def _warn_renamed(old: str, new: str, stacklevel: int) -> None:
    warnings.warn(
        f"Line name {old!r} was renamed to {new!r}; "
        f"the old name will stop working in a future release.",
        FutureWarning,
        stacklevel=stacklevel + 1,
    )


def canonical_line_name(name: str, *, warn: bool = True) -> str:
    """Return the current key for a line name, mapping renamed ones.

    Parameters
    ----------
    name : str
        A line name, possibly one listed in :data:`LEGACY_LINE_NAMES`.
    warn : bool
        Issue a :class:`FutureWarning` when *name* is a renamed key.

    Returns
    -------
    str
        *name* itself, or its replacement.
    """
    new = LEGACY_LINE_NAMES.get(name)
    if new is None:
        return name
    if warn:
        _warn_renamed(name, new, stacklevel=2)
    return new


def canonical_line_names(names, *, warn: bool = True):
    """Map every renamed key in a collection of line names.

    Parameters
    ----------
    names : iterable of str, str or None
        Line names.  A single string is mapped on its own; ``None`` is
        returned unchanged.
    warn : bool
        Issue a :class:`FutureWarning` for each renamed key.

    Returns
    -------
    Same container type as *names* (list for other iterables).
    """
    if names is None:
        return None
    if isinstance(names, str):
        return canonical_line_name(names, warn=warn)
    out = [canonical_line_name(n, warn=warn) for n in names]
    if isinstance(names, (tuple, set, frozenset)):
        return type(names)(out)
    return out


def canonical_line_keys(mapping, *, warn: bool = True):
    """Return a :class:`LineDict` copy of *mapping* under current line keys.

    Parameters
    ----------
    mapping : mapping or None
        A ``{line_name: value}`` mapping, e.g. user-supplied fluxes.
        ``None`` is returned unchanged.
    warn : bool
        Issue a :class:`FutureWarning` for each renamed key.

    Returns
    -------
    LineDict or None
    """
    if mapping is None:
        return None
    if warn:
        for key in mapping:
            if key in LEGACY_LINE_NAMES:
                _warn_renamed(key, LEGACY_LINE_NAMES[key], stacklevel=2)
    return LineDict(mapping)


class LineDict(dict):
    """A ``dict`` of per-line results that still answers to renamed keys.

    Keys are stored under their current names.  Looking up a key from
    :data:`LEGACY_LINE_NAMES` (``res.lines["Ha"]``) returns the entry for
    its replacement and issues a :class:`FutureWarning`.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def __setitem__(self, key, value) -> None:
        super().__setitem__(canonical_line_name(key, warn=False), value)

    def __missing__(self, key):
        new = LEGACY_LINE_NAMES.get(key)
        if new is None or not dict.__contains__(self, new):
            raise KeyError(key)
        _warn_renamed(key, new, stacklevel=2)
        return dict.__getitem__(self, new)

    def __contains__(self, key) -> bool:
        return dict.__contains__(self, canonical_line_name(key, warn=False))

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        new = LEGACY_LINE_NAMES.get(key)
        if new is not None and dict.__contains__(self, new):
            _warn_renamed(key, new, stacklevel=2)
            return dict.__getitem__(self, new)
        return default


def get_line_list(grating: str = "prism") -> list[str]:
    """Return default line names for a given grating.

    For prism (R ~ 30–300), merged doublet entries are used for pairs
    that cannot be resolved.  For medium and high-resolution gratings
    (R ≥ 1000), individual doublet components are returned.

    The user can always override by passing an explicit ``lines=``
    argument to :func:`fit_lines`.

    Parameters
    ----------
    grating : str
        One of ``"prism"``, ``"medium"`` / ``"g140m"`` / ``"g235m"`` /
        ``"g395m"``, ``"high"`` / ``"g140h"`` / ``"g235h"`` / ``"g395h"``,
        or ``"grating"`` (generic resolved mode).

    Returns
    -------
    list of str
        Line names present in :data:`REST_LINES_A`.
    """
    g = grating.lower()
    if "prism" in g:
        return list(_PRISM_LINES)
    # All gratings (medium *and* high) use resolved individual components.
    if any(k in g for k in (
        "medium", "high", "grating", "stack",
        "g140m", "g235m", "g395m",
        "g140h", "g235h", "g395h",
    )):
        return list(_GRATING_LINES)
    return list(_PRISM_LINES)


def observable_lines(
    line_names: list[str],
    z: float,
    wave_min_um: float,
    wave_max_um: float,
    *,
    margin_sigma: float = 3.0,
    sigma_um: float = 0.005,
) -> list[str]:
    """Filter lines to those observable in the wavelength range.

    Parameters
    ----------
    line_names : list of str
        Candidate line names (keys of :data:`REST_LINES_A`).
    z : float
        Source redshift.
    wave_min_um, wave_max_um : float
        Observed wavelength range in microns.
    margin_sigma : float
        Number of sigma margin from the edges.
    sigma_um : float
        Approximate line width in microns (for margin calculation).

    Returns
    -------
    list of str
        Lines whose observed wavelength falls within the range.
    """
    margin = margin_sigma * sigma_um
    lo = wave_min_um + margin
    hi = wave_max_um - margin

    # Exclude lines blueward of NV (IGM-absorbed region).
    # Lya needs special treatment (see lyman_alpha module) and should
    # never be fitted as a regular Gaussian.  NV is the bluest line
    # that can be reliably fitted.
    nv_obs_um = REST_LINES_A["NV_1"] * (1 + z) * 1e-4

    out = []
    for name in line_names:
        lam_obs_um = REST_LINES_A[name] * (1 + z) * 1e-4
        if lam_obs_um < nv_obs_um:
            continue
        if lo <= lam_obs_um <= hi:
            out.append(name)
    return out


def rest_wave_A(name: str) -> float:
    """Return rest wavelength in Angstroms for a line name.

    Parameters
    ----------
    name : str
        Line name (key of :data:`REST_LINES_A`).

    Returns
    -------
    float
        Rest wavelength in Angstroms.

    Raises
    ------
    KeyError
        If the line name is not found.
    """
    return REST_LINES_A[name]


def observed_wave_A(name: str, z: float) -> float:
    """Return observed wavelength in Angstroms for a line at redshift *z*."""
    return REST_LINES_A[name] * (1.0 + z)


def observed_wave_um(name: str, z: float) -> float:
    """Return observed wavelength in microns for a line at redshift *z*."""
    return REST_LINES_A[name] * (1.0 + z) * 1e-4


def show_lines(
    *,
    rest_min_A: float | None = None,
    rest_max_A: float | None = None,
    search: str | None = None,
) -> None:
    """Print the available emission/absorption lines in :data:`REST_LINES_A`.

    The printed names are the keys you can pass to the ``lines=`` or
    ``add_lines=`` arguments of
    :func:`~jwspecfit.plotting.plot_spectrum_interactive` (and to the
    fitter), grouped by wavelength region.

    Parameters
    ----------
    rest_min_A, rest_max_A : float, optional
        Restrict to lines with rest wavelengths in this range
        (Angstroms).
    search : str, optional
        Case-insensitive substring filter on the line name.

    Examples
    --------
    >>> import jwspecfit
    >>> jwspecfit.show_lines(rest_min_A=4000, rest_max_A=5100)
    >>> jwspecfit.show_lines(search="Fe")
    """
    rows = []
    for name, rest_A in REST_LINES_A.items():
        if rest_min_A is not None and rest_A < rest_min_A:
            continue
        if rest_max_A is not None and rest_A > rest_max_A:
            continue
        if search is not None and search.lower() not in name.lower():
            continue
        rows.append((name, rest_A))

    if not rows:
        print("No lines match the given filters.")
        return

    rows.sort(key=lambda r: r[1])

    regions = [
        ("UV (< 3000 Å)",          lambda w: w < 3000),
        ("Optical (3000–7500 Å)",  lambda w: 3000 <= w < 7500),
        ("Near-IR (≥ 7500 Å)",     lambda w: w >= 7500),
    ]
    name_w = max(len(n) for n, _ in rows)

    print(f"{'name':<{name_w}}   rest λ (Å)")
    print("-" * (name_w + 14))
    for region_name, pred in regions:
        sub = [r for r in rows if pred(r[1])]
        if not sub:
            continue
        print(f"\n# {region_name}")
        for name, rest_A in sub:
            print(f"{name:<{name_w}}   {rest_A:10.3f}")
    print(
        "\nUse with: plot_spectrum_interactive(..., z=..., "
        'add_lines=["NAME", ...])\n'
        "    or:   plot_spectrum_interactive(..., z=..., "
        "lines=[\"NAME\", ...])   # replaces defaults"
    )
