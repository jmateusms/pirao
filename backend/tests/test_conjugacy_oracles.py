"""Prior-only checks against closed-form distributions.

With the likelihood switched off the posterior is the prior, so these check
the prior and truncation terms of the generated program on their own, end to
end (spec -> resolve -> render -> compile -> sample -> summarise).  The
posteriors with data are checked in test_exact_posteriors.py, with Monte Carlo
tolerances.  The last test checks the summary of draws that overflow.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from pirao.core.results import summarize
from pirao.core.sample import run
from pirao.core.spec import ModelSpec, ParamSpec, PriorSpec, SamplerConfig

SAMPLER = SamplerConfig(chains=4, iter_warmup=1000, iter_sampling=4000, seed=20260729)


def _check_against(draws: np.ndarray, exact, label: str, tol_q: float = 0.02) -> None:
    """Compare posterior draws with an exact distribution."""
    assert np.isfinite(draws).all(), f"{label}: non-finite draws"

    exact_mean, exact_sd = float(exact.mean()), float(exact.std())
    got_mean, got_sd = float(draws.mean()), float(draws.std())

    # Monte Carlo error on the mean, generously allowed for autocorrelation.
    mcse = exact_sd / np.sqrt(len(draws)) * 6
    assert abs(got_mean - exact_mean) < max(mcse, 0.01 * exact_sd), (
        f"{label}: posterior mean {got_mean:.6g} differs from the exact "
        f"{exact_mean:.6g}"
    )
    assert abs(got_sd - exact_sd) < 0.06 * exact_sd, (
        f"{label}: posterior sd {got_sd:.6g} differs from the exact {exact_sd:.6g}"
    )

    for p in (0.05, 0.25, 0.5, 0.75, 0.95):
        got, want = float(np.quantile(draws, p)), float(exact.ppf(p))
        assert abs(got - want) < tol_q * exact_sd + 0.03 * abs(want), (
            f"{label}: {p:.0%} quantile {got:.6g} differs from the exact {want:.6g}"
        )


@pytest.mark.slow
def test_prior_only_recovers_the_prior():
    """With the likelihood switched off, the posterior must be the prior.

    This is the check that catches a wrong truncation term: the normalisation
    is a constant and so cannot show up here, but a *misplaced* truncation
    changes the shape and would.
    """
    a, b = 2.0, 8.0
    spec = ModelSpec(
        likelihood="bernoulli_geometric",
        mission_demands=1,
        prior_only=True,
        params={
            "prob": ParamSpec(prior=PriorSpec(family="beta", hyper={"a": a, "b": b}))
        },
    )
    rows = [{"device": "A", "n": 50, "failure": 1, "relevance": 1.0}]
    result = run(spec, rows, SAMPLER)
    draws = np.asarray(result.fit.stan_variable("prob"), dtype=float)
    _check_against(draws, stats.beta(a, b), "prior-only / beta")


@pytest.mark.slow
def test_truncated_prior_is_the_truncated_distribution():
    """Bounds must produce the *truncated* prior, not the unbounded one."""
    lo, hi = 0.2, 0.6
    a, b = 2.0, 3.0
    spec = ModelSpec(
        likelihood="bernoulli_geometric",
        mission_demands=1,
        prior_only=True,
        params={
            "prob": ParamSpec(
                lower=lo,
                upper=hi,
                prior=PriorSpec(family="beta", hyper={"a": a, "b": b}),
            )
        },
    )
    result = run(spec, [], SAMPLER)
    draws = np.asarray(result.fit.stan_variable("prob"), dtype=float)

    base = stats.beta(a, b)
    lo_p, hi_p = base.cdf(lo), base.cdf(hi)

    class Truncated:
        def mean(self):
            xs = np.linspace(lo, hi, 20001)
            w = base.pdf(xs) / (hi_p - lo_p)
            return np.trapezoid(xs * w, xs)

        def std(self):
            xs = np.linspace(lo, hi, 20001)
            w = base.pdf(xs) / (hi_p - lo_p)
            m = np.trapezoid(xs * w, xs)
            return np.sqrt(np.trapezoid((xs - m) ** 2 * w, xs))

        def ppf(self, p):
            return base.ppf(lo_p + p * (hi_p - lo_p))

    assert draws.min() >= lo - 1e-9 and draws.max() <= hi + 1e-9
    _check_against(draws, Truncated(), "truncated beta prior")


@pytest.mark.slow
def test_non_finite_draws_are_left_out_of_the_mean_as_the_diagnostic_says():
    """A Weibull mean life overflows to inf for shapes near 0 (see results.py)."""
    spec = ModelSpec(
        likelihood="weibull",
        mission_times=[100.0],
        prior_only=True,
        params={
            "shape": ParamSpec(
                lower=0.0,
                prior=PriorSpec(family="half_cauchy", hyper={"sigma": 0.5}),
            ),
            "scale": ParamSpec(
                lower=0.0,
                prior=PriorSpec(family="gamma", hyper={"shape": 2.0, "rate": 0.01}),
            ),
        },
    )
    sampler = SamplerConfig(chains=2, iter_warmup=500, iter_sampling=2000, seed=3)
    result = run(spec, [], sampler)
    mttf = np.asarray(result.fit.stan_variable("mttf"), dtype=float)
    finite = mttf[np.isfinite(mttf)]
    assert 0 < len(finite) < len(mttf), "the case needs some non-finite draws"

    summary = summarize(result)
    assert any(d.code == "partly_non_finite" for d in summary.diagnostics)
    row = summary.table.loc["mttf"]
    assert row["mean"] == pytest.approx(finite.mean(), rel=1e-9)
    assert row["sd"] == pytest.approx(finite.std(ddof=1), rel=1e-9)
    # The quantiles keep the overflowed draws: they are still the largest.
    assert row["median"] == pytest.approx(np.median(mttf), rel=1e-9)
