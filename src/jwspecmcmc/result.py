"""MCMC result containers.

:class:`MCMCResult` holds the full posterior chains and derived
quantities.  :meth:`MCMCResult.to_fit_result` converts the median
posterior to a :class:`jwspecfit.fitter.FitResult` for compatibility
with :func:`jwspecfit.plotting.plot_fit`.

:class:`MCMCBroadFitResult` wraps an :class:`MCMCResult` with BIC
model-selection metadata for broad Balmer component fitting.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from math import sqrt, pi
from typing import Any

import numpy as np

from jwspecfit.constraints import ConstraintSet
from jwspecfit.fitter import (
    FitResult,
    LineResult,
    _canonicalise_result_names,
    _cont_snr,
    _ew0_limit,
    _ew_obs,
    _renamed,
)
from jwspecfit.io import Spectrum, _ujy_to_flam, _flam_to_ujy
from jwspecfit.lines import REST_LINES_A
from jwspecfit.models import build_model

logger = logging.getLogger(__name__)

_SQRT2PI = sqrt(2.0 * pi)


@dataclass
class MCMCLineResult:
    """MCMC posterior summary for a single emission line.

    Parameters
    ----------
    name : str
        Line name.
    rest_wave_A : float
        Rest-frame wavelength (Angstrom).
    amplitude : float
        Median posterior amplitude.
    amplitude_err : tuple of float
        (lower, upper) 68% credible interval half-widths on amplitude.
    centroid_A : float
        Median posterior centroid (Angstrom).
    centroid_err : tuple of float
        (lower, upper) 68% CI half-widths on centroid.
    sigma_A : float
        Median posterior sigma (Angstrom).
    sigma_err : tuple of float
        (lower, upper) 68% CI half-widths on sigma.
    flux : float
        Median integrated flux (= amplitude for area-normalised Gaussians).
    flux_err : tuple of float
        (lower, upper) 68% CI half-widths on flux.
    flux_posterior : np.ndarray
        Full flux posterior samples.
    ew0_A : float
        Median rest-frame equivalent width (Angstrom).  (``ew_A``,
        ``ew_err`` and ``ew_posterior`` are the deprecated names of
        ``ew0_A``, ``ew0_err`` and ``ew0_posterior``.)  Observed-frame
        values are :attr:`ew_obs_A` and :attr:`ew_obs_err`.
    ew0_err : tuple of float or None
        (lower, upper) 68% CI half-widths on the equivalent width.
        ``None`` when no posterior could be formed -- no continuum, or a
        continuum consistent with zero.
    ew0_posterior : np.ndarray or None
        Full rest-frame equivalent-width posterior samples.  Carries both
        the line-flux and the continuum uncertainty; see
        :func:`jwspecmcmc._engine._ew_posterior` for how the continuum
        term enters, and why these samples must not be combined across
        lines.
    snr : float
        Signal-to-noise ratio (flux / mean of flux_err tuple).
    flux_err_cont : float or None
        1σ flux uncertainty for a line of *assumed* width at this
        position, measured from the local continuum noise.  This is
        what :meth:`upper_limit` quotes; see :mod:`jwspecfit.limits`.
        For a weak line the posterior is prior-dominated, so its width
        is no more usable than a least-squares fit's.
    sigma_assumed_A : float or None
        The assumed Gaussian σ (Angstrom) behind ``flux_err_cont``.
    ul_method : str or None
        How ``flux_err_cont`` was obtained; see
        :class:`jwspecfit.limits.FluxNoise`.
    cont_flam : float or None
        Continuum f_λ at the line that ``ew0_A`` is measured against and
        :meth:`ew0_upper_limit` divides by.
    cont_err_flam : float or None
        Its 1σ uncertainty (NaN/None when the continuum model gives none).
    z : float or None
        Redshift used for the rest-frame conversion.
    """

    name: str
    rest_wave_A: float
    amplitude: float
    amplitude_err: tuple[float, float]
    centroid_A: float
    centroid_err: tuple[float, float]
    sigma_A: float
    sigma_err: tuple[float, float]
    flux: float
    flux_err: tuple[float, float]
    flux_posterior: np.ndarray
    ew0_A: float
    snr: float
    ew0_err: tuple[float, float] | None = None
    ew0_posterior: np.ndarray | None = None
    flux_err_cont: float | None = None
    sigma_assumed_A: float | None = None
    ul_method: str | None = None
    cont_flam: float | None = None
    cont_err_flam: float | None = None
    z: float | None = None
    absorbed_frac: float | None = None

    @property
    def ew_obs_A(self) -> float:
        """Observed-frame equivalent width (Å): ``ew0_A * (1 + z)``."""
        return _ew_obs(self.ew0_A, self.z)

    @property
    def ew_obs_err(self) -> tuple[float, float] | None:
        """Observed-frame EW 68 % half-widths: ``ew0_err * (1 + z)``."""
        if self.ew0_err is None or self.z is None:
            return None
        return (self.ew0_err[0] * (1.0 + self.z), self.ew0_err[1] * (1.0 + self.z))

    @property
    def cont_snr(self) -> float | None:
        """Continuum SNR at the line (``None`` without a continuum error)."""
        return _cont_snr(self)

    @property
    def ew_A(self) -> float:
        """Deprecated name of :attr:`ew0_A`."""
        return _renamed(self, "ew_A", "ew0_A")

    @property
    def ew_err(self) -> tuple[float, float] | None:
        """Deprecated name of :attr:`ew0_err`."""
        return _renamed(self, "ew_err", "ew0_err")

    @property
    def ew_posterior(self) -> np.ndarray | None:
        """Deprecated name of :attr:`ew0_posterior`."""
        return _renamed(self, "ew_posterior", "ew0_posterior")

    def ew0_upper_limit(self, n_sigma: float = 3.0) -> float:
        """Return the n-sigma rest-frame equivalent-width upper limit.

        ``upper_limit(n_sigma) / cont_flam / (1 + z)``; see
        :meth:`jwspecfit.fitter.LineResult.ew0_upper_limit`.

        Parameters
        ----------
        n_sigma : float
            Number of sigma for the limit (default 3).

        Returns
        -------
        float
            Rest-frame EW upper limit (Å), NaN without a positive
            continuum at the line.
        """
        return _ew0_limit(self.upper_limit(n_sigma), self.cont_flam, self.z)

    def upper_limit(self, n_sigma: float = 3.0) -> float:
        """Return the n-sigma flux upper limit.

        Uses the local continuum noise filtered through a line of
        assumed width, falling back to the mean of the posterior
        credible interval only when that could not be measured.

        Parameters
        ----------
        n_sigma : float
            Number of sigma for the limit (default 3).

        Returns
        -------
        float
            Integrated flux upper limit, in f_lam × Angstrom.
        """
        if self.flux_err_cont is not None and self.flux_err_cont > 0:
            return n_sigma * self.flux_err_cont
        return n_sigma * 0.5 * (self.flux_err[0] + self.flux_err[1])


@dataclass
class MCMCResult:
    """Container for a complete MCMC fitting result.

    Parameters
    ----------
    lines : dict of MCMCLineResult
        Per-line posterior summaries, keyed by line name.
    flat_chains : np.ndarray
        Flattened posterior samples in the **full** parameter space,
        shape ``(n_samples, 3 * n_lines)``.
    flat_chains_free : np.ndarray
        Flattened posterior samples in the **free** parameter space,
        shape ``(n_samples, n_free)``.
    flat_log_prob : np.ndarray
        Log-posterior for each sample.
    chains : np.ndarray or None
        Raw chains of shape ``(n_walkers, n_steps, n_free)`` (emcee)
        or ``None`` (nautilus).
    params : np.ndarray
        Median posterior in the full parameter space.
    model_flux : np.ndarray
        Median model flux (µJy, continuum-subtracted).
    continuum : np.ndarray
        Continuum estimate (µJy).
    spectrum : Spectrum
        Input spectrum.
    line_names : list of str
        Ordered line names.
    constraints : ConstraintSet
        Applied constraints.
    convergence : dict
        Convergence diagnostics (R-hat, ESS).
    sampler_name : str
        Name of the sampler used (``"emcee"`` or ``"nautilus"``).
    sampler_meta : dict
        Additional sampler metadata (n_walkers, n_steps, etc.).
    """

    lines: dict[str, MCMCLineResult]
    flat_chains: np.ndarray
    flat_chains_free: np.ndarray
    flat_log_prob: np.ndarray
    chains: np.ndarray | None
    params: np.ndarray
    model_flux: np.ndarray
    continuum: np.ndarray
    spectrum: Spectrum
    line_names: list[str] = field(default_factory=list)
    constraints: ConstraintSet | None = None
    convergence: dict[str, Any] = field(default_factory=dict)
    sampler_name: str = ""
    sampler_meta: dict[str, Any] = field(default_factory=dict)
    lya_params: np.ndarray | None = None  # [A_peak, mu, sigma, alpha]
    continuum_check: dict | None = None

    def __post_init__(self) -> None:
        _canonicalise_result_names(self)

    def to_fit_result(self) -> FitResult:
        """Convert to a :class:`jwspecfit.fitter.FitResult`.

        Uses the median posterior as the best fit and the mean of the
        asymmetric 68% CI as the symmetric flux error.

        Returns
        -------
        FitResult
        """
        # Convert median model to residuals.
        spec = self.spectrum
        resid_ujy = spec.flux_ujy - self.continuum - self.model_flux

        # Reduced chi-squared from median model.
        flam = _ujy_to_flam(spec.flux_ujy - self.continuum, spec.wave_um)
        flam_err = _ujy_to_flam(spec.err_ujy, spec.wave_um)
        model_flam = _ujy_to_flam(self.model_flux, spec.wave_um)
        valid = np.isfinite(flam) & np.isfinite(flam_err) & (flam_err > 0)
        r = np.zeros_like(flam)
        r[valid] = (flam[valid] - model_flam[valid]) / flam_err[valid]
        n_data = np.sum(valid)
        n_free = self.flat_chains_free.shape[1] if self.flat_chains_free.ndim == 2 else 0
        dof = max(n_data - n_free, 1)
        chi2_red = float(np.nansum(r**2)) / dof

        line_results = {}
        for name, mlr in self.lines.items():
            # Symmetric flux error = mean of asymmetric CI half-widths.
            flux_err_sym = 0.5 * (mlr.flux_err[0] + mlr.flux_err[1])
            line_results[name] = LineResult(
                name=mlr.name,
                rest_wave_A=mlr.rest_wave_A,
                amplitude=mlr.amplitude,
                centroid_A=mlr.centroid_A,
                sigma_A=mlr.sigma_A,
                flux=mlr.flux,
                flux_err=flux_err_sym,
                ew0_A=mlr.ew0_A,
                cont_flam=mlr.cont_flam,
                cont_err_flam=mlr.cont_err_flam,
                z=mlr.z,
                snr_int_err=mlr.snr,
                snr_int_cont=0.0,
                snr_peak_err=0.0,
                snr_peak_cont=0.0,
                flux_err_cont=mlr.flux_err_cont,
                sigma_assumed_A=mlr.sigma_assumed_A,
                ul_method=mlr.ul_method,
            )

        return FitResult(
            lines=line_results,
            params=self.params,
            model_flux=self.model_flux,
            continuum=self.continuum,
            residuals=resid_ujy,
            chi2=chi2_red,
            spectrum=spec,
            line_names=self.line_names,
            constraints=self.constraints,
            success=True,
            lya_params=self.lya_params,
            multiplet_flux_err={
                k: 0.5 * (m.flux_err[0] + m.flux_err[1])
                for k, m in self.multiplets.items()
            },
        )

    @property
    def multiplets(self) -> dict:
        """Fitted optical multiplets (``optical_multiplets=``), keyed by name.

        The total flux is summarised from its posterior (the member flux
        posteriors summed sample by sample); the velocity and intrinsic
        width carry 68% half-widths.

        Returns
        -------
        dict of str to :class:`jwspecfit.multiplets.MultipletResult`
        """
        from jwspecfit.multiplets import summarise_multiplets

        return summarise_multiplets(self)

    def doublet_flux_posterior(
        self,
        line_a: str,
        line_b: str,
    ) -> np.ndarray:
        """Compute the combined flux posterior for a doublet.

        Sums the flux posteriors sample-by-sample, giving the correct
        combined distribution even when individual members are degenerate
        (e.g. blended CIII] 1907+1909).

        Parameters
        ----------
        line_a : str
            First doublet member.
        line_b : str
            Second doublet member.

        Returns
        -------
        np.ndarray
            Posterior samples of ``flux(line_a) + flux(line_b)``.
        """
        if line_a not in self.lines:
            raise KeyError(f"Line '{line_a}' not found in result.")
        if line_b not in self.lines:
            raise KeyError(f"Line '{line_b}' not found in result.")
        return self.lines[line_a].flux_posterior + self.lines[line_b].flux_posterior

    def doublet_snr(
        self,
        line_a: str,
        line_b: str,
    ) -> float:
        """Compute the SNR of a combined doublet flux.

        Uses the summed flux posterior to get a single SNR that is not
        degraded by the amplitude degeneracy between blended members.

        Parameters
        ----------
        line_a : str
            First doublet member.
        line_b : str
            Second doublet member.

        Returns
        -------
        float
            SNR of the combined doublet.
        """
        combined = self.doublet_flux_posterior(line_a, line_b)
        med = float(np.median(combined))
        lo = med - float(np.percentile(combined, 16))
        hi = float(np.percentile(combined, 84)) - med
        mean_err = 0.5 * (lo + hi)
        return med / mean_err if mean_err > 0 else 0.0

    def flux_upper_limit(
        self,
        line_name: str,
        n_sigma: float = 3.0,
        sigma_v_kms: float | None = None,
    ) -> float | None:
        """Noise-based flux upper limit for a line.

        The line is assumed to have the instrumental width at its
        expected position broadened by the galaxy's intrinsic velocity
        width, measured from the detected lines; that profile is slid
        across the line-free residuals and the scatter of the fluxes it
        recovers is the 1σ uncertainty.  Independent of the posterior,
        which is prior-dominated for weak lines — in both its flux and
        its width.

        Parameters
        ----------
        line_name : str
            Line name.
        n_sigma : float
            Number of sigma for the upper limit (default 3).
        sigma_v_kms : float, optional
            Override the intrinsic velocity width (km/s).  When
            ``None`` the value cached at fit time is used.

        Returns
        -------
        float or None
            Integrated flux upper limit in f_lam units, or ``None``
            if there are insufficient pixels near the line.

        See Also
        --------
        jwspecfit.limits : How the assumed width and the noise are set.
        """
        if line_name not in self.lines:
            raise KeyError(f"Line '{line_name}' not found in result.")

        lr = self.lines[line_name]
        if sigma_v_kms is None:
            if lr.flux_err_cont is None:
                return None
            return n_sigma * lr.flux_err_cont

        from jwspecfit.io import _ujy_to_flam
        from jwspecfit.limits import (
            assumed_sigma_A,
            flux_upper_limit,
            resolution_of,
        )

        spec = self.spectrum
        resid = (
            _ujy_to_flam(spec.flux_ujy, spec.wave_um)
            - _ujy_to_flam(self.continuum, spec.wave_um)
            - _ujy_to_flam(self.model_flux, spec.wave_um)
        )
        grating, R = resolution_of(spec)
        _z = getattr(spec, "z", None)
        lam_obs = lr.rest_wave_A * (1.0 + _z) if _z is not None else lr.centroid_A
        sig_A = assumed_sigma_A(lam_obs, sigma_v_kms, grating=grating, R=R)
        return flux_upper_limit(
            spec.wave_A, resid, np.isfinite(resid), lam_obs, sig_A,
            n_sigma=n_sigma, err=spec.err_flam,
        )

    def ew0_upper_limit(
        self,
        line_name: str,
        n_sigma: float = 3.0,
        sigma_v_kms: float | None = None,
    ) -> float:
        """Rest-frame equivalent-width upper limit for a line.

        :meth:`flux_upper_limit` divided by the continuum f_λ at the line
        and by (1 + z), so it uses the same noise and the same assumed
        width as the flux limit.

        Parameters
        ----------
        line_name : str
            Key into :attr:`lines`.
        n_sigma : float
            Number of sigma for the limit (default 3).
        sigma_v_kms : float, optional
            Override the assumed intrinsic velocity width, as for
            :meth:`flux_upper_limit`.

        Returns
        -------
        float
            Rest-frame EW upper limit (Å); NaN without a positive
            continuum at the line or a measurable flux limit.
        """
        flux_ul = self.flux_upper_limit(line_name, n_sigma, sigma_v_kms)
        lr = self.lines[line_name]
        return _ew0_limit(np.nan if flux_ul is None else flux_ul, lr.cont_flam, lr.z)

    def flux_upper_limits(
        self,
        line_names: list[str] | None = None,
        n_sigma: float = 3.0,
        snr_threshold: float = 3.0,
        sigma_v_kms: float | None = None,
    ) -> dict[str, float]:
        """Compute noise-based upper limits for low-SNR lines.

        Parameters
        ----------
        line_names : list of str, optional
            Lines to check.  If ``None``, checks all fitted lines.
        n_sigma : float
            Number of sigma for the upper limit (default 3).
        snr_threshold : float
            Only compute upper limits for lines with SNR below this
            (default 3.0).  Lines above this threshold are detections.
        sigma_v_kms : float, optional
            Override the assumed intrinsic velocity width (km/s).

        Returns
        -------
        dict of {str: float}
            ``{line_name: flux_upper_limit}`` for each line below
            the SNR threshold.
        """
        names = line_names if line_names is not None else list(self.lines.keys())
        uls: dict[str, float] = {}
        for name in names:
            if name not in self.lines:
                continue
            if self.lines[name].snr >= snr_threshold:
                continue
            ul = self.flux_upper_limit(
                name, n_sigma=n_sigma, sigma_v_kms=sigma_v_kms,
            )
            if ul is not None:
                uls[name] = ul
        return uls

    def flux_ratio_posterior(
        self,
        line_a: str,
        line_b: str,
    ) -> np.ndarray:
        """Compute the posterior distribution of a flux ratio.

        Parameters
        ----------
        line_a : str
            Numerator line name.
        line_b : str
            Denominator line name.

        Returns
        -------
        np.ndarray
            Posterior samples of ``flux(line_a) / flux(line_b)``.

        Raises
        ------
        KeyError
            If either line is not in the result.
        """
        if line_a not in self.lines:
            raise KeyError(f"Line '{line_a}' not found in result.")
        if line_b not in self.lines:
            raise KeyError(f"Line '{line_b}' not found in result.")

        flux_a = self.lines[line_a].flux_posterior
        flux_b = self.lines[line_b].flux_posterior

        # Avoid division by zero: mask samples where denominator is non-positive.
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(flux_b > 0, flux_a / flux_b, np.nan)
        return ratio


@dataclass
class MCMCBroadFitResult:
    """MCMC result with BIC-based broad Balmer component selection.

    Wraps an :class:`MCMCResult` (full MCMC posteriors on the winning
    model) together with BIC model-selection metadata.

    Parameters
    ----------
    mcmc_result : MCMCResult
        Full MCMC posteriors for the selected model.
    selected_model : str
        Model name: ``"narrow"``, ``"broad1"``, ``"broad2"``, or ``"both"``.
    bic_narrow : float
        BIC for narrow-only model.
    bic_broad1 : float
        BIC for narrow + intermediate broad model (NaN if not attempted).
    bic_broad2 : float
        BIC for narrow + very broad model (NaN if not attempted).
    bic_both : float
        BIC for narrow + both broad components (NaN if not attempted).
    """

    mcmc_result: MCMCResult
    selected_model: str
    bic_narrow: float
    bic_broad1: float
    bic_broad2: float
    bic_both: float
    # Independent [OIII] outflow component selection.  Mirrors the
    # Balmer fields: oiii_selected is one of "off" / "broad1" /
    # "broad2" / "both"; the matching OIII broad lines (e.g.
    # ``OIII_5007_BROAD``, ``OIII_4959_BROAD2``) appear in the MCMC
    # posteriors when selected.
    oiii_selected: str = "off"
    bic_oiii_off: float = float("nan")
    bic_oiii_broad1: float = float("nan")
    bic_oiii_broad2: float = float("nan")
    bic_oiii_both: float = float("nan")
    # He I broad component selection — same shape as OIII.  Within each
    # tier, all observable HeI broads share kinematics (anchored on the
    # first present in HEI_BROAD_CANDIDATES).
    hei_selected: str = "off"
    bic_hei_off: float = float("nan")
    bic_hei_broad1: float = float("nan")
    bic_hei_broad2: float = float("nan")
    bic_hei_both: float = float("nan")
    # Per-line selection (``broad_selection="per_line"``, the default):
    # the variant chosen for each tested Balmer / He I line and, in
    # per-line mode, each line's BICs on its own window.  In that mode
    # ``selected_model`` is the variant shared by the Balmer lines that
    # took a broad (or "mixed") and the grouped broad BICs are NaN.
    broad_selection: str = "grouped"
    balmer_selected: dict[str, str] = field(default_factory=dict)
    bic_balmer_lines: dict[str, dict[str, float]] = field(default_factory=dict)
    hei_selected_lines: dict[str, str] = field(default_factory=dict)
    bic_hei_lines: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def oiii_broad_selected(self) -> bool:
        """Convenience: True if any OIII broad component was selected."""
        return self.oiii_selected != "off"

    @property
    def hei_broad_selected(self) -> bool:
        """Convenience: True if any HeI broad component was selected."""
        return self.hei_selected != "off"

    # Delegate all MCMCResult attributes for full API compatibility.

    @property
    def lines(self) -> dict[str, MCMCLineResult]:
        """Per-line posterior summaries."""
        return self.mcmc_result.lines

    @property
    def continuum_check(self) -> dict | None:
        """Absorbed-flux check of the MCMC model (see ``MCMCResult``)."""
        return self.mcmc_result.continuum_check

    @property
    def flat_chains(self) -> np.ndarray:
        """Flattened posterior samples (full parameter space)."""
        return self.mcmc_result.flat_chains

    @property
    def flat_chains_free(self) -> np.ndarray:
        """Flattened posterior samples (free parameter space)."""
        return self.mcmc_result.flat_chains_free

    @property
    def flat_log_prob(self) -> np.ndarray:
        """Log-posterior for each sample."""
        return self.mcmc_result.flat_log_prob

    @property
    def chains(self) -> np.ndarray | None:
        """Raw walker chains (emcee) or None (nautilus)."""
        return self.mcmc_result.chains

    @property
    def params(self) -> np.ndarray:
        """Median posterior in the full parameter space."""
        return self.mcmc_result.params

    @property
    def multiplets(self) -> dict:
        """Fitted optical multiplets; see :attr:`MCMCResult.multiplets`."""
        return self.mcmc_result.multiplets

    @property
    def model_flux(self) -> np.ndarray:
        """Median model flux (continuum-subtracted)."""
        return self.mcmc_result.model_flux

    @property
    def continuum(self) -> np.ndarray:
        """Continuum estimate."""
        return self.mcmc_result.continuum

    @property
    def spectrum(self) -> Spectrum:
        """Input spectrum."""
        return self.mcmc_result.spectrum

    @property
    def line_names(self) -> list[str]:
        """Ordered line names."""
        return self.mcmc_result.line_names

    @property
    def constraints(self) -> ConstraintSet | None:
        """Applied constraints."""
        return self.mcmc_result.constraints

    @property
    def convergence(self) -> dict[str, Any]:
        """Convergence diagnostics."""
        return self.mcmc_result.convergence

    @property
    def sampler_name(self) -> str:
        """Name of the sampler used."""
        return self.mcmc_result.sampler_name

    @property
    def sampler_meta(self) -> dict[str, Any]:
        """Additional sampler metadata."""
        return self.mcmc_result.sampler_meta

    def to_fit_result(self) -> FitResult:
        """Convert to a :class:`jwspecfit.fitter.FitResult`.

        Delegates to :meth:`MCMCResult.to_fit_result`.

        Returns
        -------
        FitResult
        """
        return self.mcmc_result.to_fit_result()

    def doublet_flux_posterior(self, line_a: str, line_b: str) -> np.ndarray:
        """Combined flux posterior for a doublet.

        Delegates to :meth:`MCMCResult.doublet_flux_posterior`.
        """
        return self.mcmc_result.doublet_flux_posterior(line_a, line_b)

    def doublet_snr(self, line_a: str, line_b: str) -> float:
        """SNR of a combined doublet flux.

        Delegates to :meth:`MCMCResult.doublet_snr`.
        """
        return self.mcmc_result.doublet_snr(line_a, line_b)

    def flux_upper_limit(
        self, line_name: str, n_sigma: float = 3.0,
        sigma_v_kms: float | None = None,
    ) -> float | None:
        """Noise-based flux upper limit for a line.

        Delegates to :meth:`MCMCResult.flux_upper_limit`.
        """
        return self.mcmc_result.flux_upper_limit(
            line_name, n_sigma=n_sigma, sigma_v_kms=sigma_v_kms,
        )

    def flux_upper_limits(
        self, line_names: list[str] | None = None,
        n_sigma: float = 3.0, snr_threshold: float = 3.0,
        sigma_v_kms: float | None = None,
    ) -> dict[str, float]:
        """Noise-based upper limits for low-SNR lines.

        Delegates to :meth:`MCMCResult.flux_upper_limits`.
        """
        return self.mcmc_result.flux_upper_limits(
            line_names=line_names, n_sigma=n_sigma, snr_threshold=snr_threshold,
            sigma_v_kms=sigma_v_kms,
        )

    def ew0_upper_limit(
        self, line_name: str, n_sigma: float = 3.0,
        sigma_v_kms: float | None = None,
    ) -> float:
        """Rest-frame EW upper limit.

        Delegates to :meth:`MCMCResult.ew0_upper_limit`.
        """
        return self.mcmc_result.ew0_upper_limit(
            line_name, n_sigma=n_sigma, sigma_v_kms=sigma_v_kms,
        )

    def flux_ratio_posterior(self, line_a: str, line_b: str) -> np.ndarray:
        """Compute the posterior distribution of a flux ratio.

        Delegates to :meth:`MCMCResult.flux_ratio_posterior`.

        Parameters
        ----------
        line_a : str
            Numerator line name.
        line_b : str
            Denominator line name.

        Returns
        -------
        np.ndarray
            Posterior samples of ``flux(line_a) / flux(line_b)``.
        """
        return self.mcmc_result.flux_ratio_posterior(line_a, line_b)
