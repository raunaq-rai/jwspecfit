"""Named ``params=`` in jwspecmcmc's corner and trace plots pick the right columns.

Lya is listed first in ``result.line_names`` but has no [A, mu, sigma] slot in
the Gaussian parameter vector (its four parameters come after it), so
resolving a name by position in ``line_names`` shifted every line by one.
"""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

GAUSS = ["HBETA", "OIII_5007", "HALPHA"]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _fake_result(with_lya: bool) -> SimpleNamespace:
    """Every chain column holds its own index (+ tiny jitter), so a plot shows which it took."""
    n_g, n_lya = 3 * len(GAUSS), 4 if with_lya else 0
    rng = np.random.default_rng(0)
    cols = np.arange(n_g + n_lya, dtype=float)
    chains = cols + 1e-3 * rng.standard_normal((4, 50, n_g + n_lya))
    return SimpleNamespace(
        chains=chains,
        flat_chains_free=chains.reshape(-1, n_g + n_lya),
        flat_chains=chains.reshape(-1, n_g + n_lya)[:, :n_g],
        line_names=(["Lya"] if with_lya else []) + GAUSS,
        constraints=None,
        sampler_meta={},
    )


# Expected column of each name in the Gaussian block [A.., mu.., sigma..].
EXPECTED = {"A_HALPHA": 2, "mu_HBETA": 3, "sigma_OIII_5007": 7}


@pytest.mark.parametrize("with_lya", [False, True])
def test_corner_columns(with_lya, monkeypatch):
    import corner

    from jwspecmcmc.plotting import plot_corner

    seen = {}
    real = corner.corner

    def spy(data, **kw):
        seen["data"] = data
        return real(data, **kw)

    monkeypatch.setattr(corner, "corner", spy)
    plot_corner(_fake_result(with_lya), params=list(EXPECTED))
    np.testing.assert_allclose(np.median(seen["data"], axis=0), list(EXPECTED.values()), atol=0.01)


@pytest.mark.parametrize("with_lya", [False, True])
def test_trace_columns(with_lya):
    from jwspecmcmc.plotting import plot_traces

    fig = plot_traces(_fake_result(with_lya), params=list(EXPECTED))
    for ax, col in zip(fig.axes, EXPECTED.values()):
        assert np.median(ax.lines[0].get_ydata()) == pytest.approx(col, abs=0.01)


def test_unknown_line_is_skipped_not_aliased_to_column_zero():
    from jwspecmcmc.plotting import plot_traces

    fig = plot_traces(_fake_result(True), params=["mu_NOPE", "A_HALPHA"])
    assert len(fig.axes) == 1
    assert np.median(fig.axes[0].lines[0].get_ydata()) == pytest.approx(2, abs=0.01)


@pytest.mark.parametrize("plot", ["plot_corner", "plot_traces"])
def test_no_resolvable_name_raises(plot):
    import jwspecmcmc.plotting as mp

    with pytest.raises(ValueError, match="None of"):
        getattr(mp, plot)(_fake_result(True), params=["A_NOPE", "Lya"])
