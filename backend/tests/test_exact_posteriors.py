"""Sampled posteriors against closed-form ones, with Monte Carlo tolerances.

Every model here is conjugate, or conjugate up to truncation, so the posterior
is known exactly.  Each check allows ``Z`` Monte Carlo standard errors, computed
from the effective sample size of the very draws being checked:

    mean      sd / sqrt(ESS_mean)
    sd        sd * sqrt((kurtosis - 1) / (4 ESS_sd))     delta method on s^2
    quantile  sqrt(p (1 - p) / ESS_p) / f(q_p)           asymptotic quantile

so a tolerance shrinks or grows with the run instead of being a fixed
percentage.  The seeds are fixed, so each test gives the same answer every run;
Z = 4 makes a false alarm from an unlucky seed about 6e-5 per comparison.

The two shipped examples whose notes quote an exact answer are checked twice:
the quoted numbers against the closed form (fast), and the run as shipped
against the closed form (slow).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, special, stats

from pirao.core.data import CURVE_HEADROOM
from pirao.core.examples import get_example
from pirao.core.results import reliability_over_time, summarize
from pirao.core.sample import run
from pirao.core.spec import ModelSpec, ParamSpec, PriorSpec, SamplerConfig

Z = 4.0
SAMPLER = SamplerConfig(chains=4, iter_warmup=1000, iter_sampling=4000, seed=20261216)
QUANTILES = (0.05, 0.5, 0.95)


class Truncated:
    """A scipy distribution restricted to [lo, hi], with what the checks need."""

    def __init__(self, base, lo: float, hi: float):
        self.base, self.lo, self.hi = base, lo, hi
        self.cdf_lo, self.cdf_hi = base.cdf(lo), base.cdf(hi)
        self.mass = self.cdf_hi - self.cdf_lo

    def pdf(self, x):
        return self.base.pdf(x) / self.mass

    def ppf(self, p):
        return self.base.ppf(self.cdf_lo + p * self.mass)

    def expect(self, func):
        # Split at the median so quad sees the narrow peak of a skewed density.
        mid = float(self.ppf(0.5))
        f = lambda x: func(x) * self.pdf(x)  # noqa: E731
        return sum(
            integrate.quad(f, a, b, limit=200, epsabs=0)[0]
            for a, b in ((self.lo, mid), (mid, self.hi))
        )

    def mean(self):
        return self.expect(lambda x: x)

    def std(self):
        m = self.mean()
        return math.sqrt(self.expect(lambda x: (x - m) ** 2))

    def kurtosis(self):
        """Excess kurtosis, as scipy reports it."""
        m, s = self.mean(), self.std()
        return self.expect(lambda x: ((x - m) / s) ** 4) - 3.0


def _excess_kurtosis(dist) -> float:
    if isinstance(dist, Truncated):
        return dist.kurtosis()
    return float(dist.stats(moments="k"))


def _ess(chains: np.ndarray, method: str, prob: float | None = None) -> float:
    import arviz as az

    kwargs = {"prob": prob} if prob is not None else {}
    return float(az.ess(chains, method=method, **kwargs))


def _by_chain(result, name: str) -> np.ndarray:
    draws = np.asarray(result.fit.stan_variable(name), dtype=float)
    return draws.reshape(result.sampler.chains, -1, *draws.shape[1:])


def check_draws(chains: np.ndarray, exact, label: str) -> None:
    """Mean, sd and the 5/50/95% quantiles of ``chains`` against ``exact``."""
    draws = chains.ravel()
    assert np.isfinite(draws).all(), f"{label}: non-finite draws"
    mean, sd = float(exact.mean()), float(exact.std())

    tol = Z * sd / math.sqrt(_ess(chains, "mean"))
    got = float(draws.mean())
    assert abs(got - mean) < tol, (
        f"{label}: mean {got:.6g}, exact {mean:.6g}, allowed +-{tol:.3g}"
    )

    kurt = 3.0 + _excess_kurtosis(exact)
    tol = Z * sd * math.sqrt((kurt - 1.0) / (4.0 * _ess(chains, "sd")))
    got = float(draws.std())
    assert abs(got - sd) < tol, (
        f"{label}: sd {got:.6g}, exact {sd:.6g}, allowed +-{tol:.3g}"
    )

    for p in QUANTILES:
        want = float(exact.ppf(p))
        ess = _ess(chains, "quantile", p)
        tol = Z * math.sqrt(p * (1 - p) / ess) / float(exact.pdf(want))
        got = float(np.quantile(draws, p))
        assert abs(got - want) < tol, (
            f"{label}: {p:.0%} quantile {got:.6g}, exact {want:.6g}, "
            f"allowed +-{tol:.3g}"
        )


def check_reliability(result, index, want: float, label: str) -> None:
    """The posterior mean of R at a mission against its exact value."""
    chains = _by_chain(result, "reliability")
    if index is not None:
        chains = chains[..., index]
    tol = Z * float(chains.std()) / math.sqrt(_ess(chains, "mean"))
    got = float(chains.mean())
    assert abs(got - want) < tol, (
        f"{label}: E[R] {got:.6g}, exact {want:.6g}, allowed +-{tol:.3g}"
    )


def check_table(result, name: str, exact, label: str) -> None:
    """The summary table shows the sampled numbers, under the right names."""
    chains = _by_chain(result, name)
    row = summarize(result).table.loc[name]
    draws = chains.ravel()
    assert row["mean"] == pytest.approx(draws.mean(), rel=1e-9), label
    for column, p in (("q05", 0.05), ("median", 0.5), ("q95", 0.95)):
        assert row[column] == pytest.approx(np.quantile(draws, p), rel=1e-9), (
            f"{label}: {column}"
        )


def check_curve(result, draws, survival, kind: str, horizon: float) -> None:
    """Each point of the reliability curve is the mean of ``survival(draws, x)``.

    The curve comes from the same Stan function as R at the missions, so this
    checks that function is the survival function over the whole grid.
    """
    curve = reliability_over_time(result)
    assert curve is not None and curve["kind"] == kind
    grid = np.asarray([point["x"] for point in curve["points"]], dtype=float)
    assert grid[-1] == pytest.approx(horizon)
    if kind == "demands":
        assert np.all(grid == np.round(grid))
    expected = survival(draws[:, None], grid[None, :]).mean(axis=0)
    np.testing.assert_allclose(
        [point["mean"] for point in curve["points"]], expected, rtol=1e-8, atol=1e-10
    )


def gamma_reliability(shape: float, rate: float, t: float) -> float:
    # E[exp(-lambda t)] for lambda ~ Gamma(shape, rate): the Laplace transform.
    return (rate / (rate + t)) ** shape


def beta_reliability(a: float, b: float, m: int) -> float:
    # E[(1 - p)^m] for p ~ Beta(a, b) is B(a, b + m) / B(a, b).
    return math.exp(special.betaln(a, b + m) - special.betaln(a, b))


TIME_ROWS = [
    {"device": "A", "time": 120.0, "failure": 1, "relevance": 1.0},
    {"device": "B", "time": 300.0, "failure": 0, "relevance": 1.0},
    {"device": "C", "time": 45.0, "failure": 1, "relevance": 0.8},
    {"device": "D", "time": 900.0, "failure": 0, "relevance": 0.5},
    {"device": "E", "time": 210.0, "failure": 1, "relevance": 1.0},
    {"device": "F", "time": 650.0, "failure": 1, "relevance": 1.0},
]
#: Relevance-weighted failures and exposure, the gamma posterior's statistics.
W = sum(r["relevance"] * r["failure"] for r in TIME_ROWS)
S = sum(r["relevance"] * r["time"] for r in TIME_ROWS)

GROUP_ROWS = [
    {"device": "lot 1", "n": 40, "failures": 3, "relevance": 1.0},
    {"device": "lot 2", "n": 25, "failures": 0, "relevance": 1.0},
    {"device": "lot 3", "n": 60, "failures": 5, "relevance": 0.5},
    {"device": "lot 4", "n": 10, "failures": 2, "relevance": 0.25},
]
F = sum(r["relevance"] * r["failures"] for r in GROUP_ROWS)
SURVIVED = sum(r["relevance"] * (r["n"] - r["failures"]) for r in GROUP_ROWS)


def exponential_spec(prior: PriorSpec, lower=0.0, upper=None) -> ModelSpec:
    return ModelSpec(
        likelihood="exponential",
        mission_times=[50.0, 200.0],
        params={"rate": ParamSpec(lower=lower, upper=upper, prior=prior)},
    )


def binomial_spec(prior: PriorSpec, lower=0.0, upper=1.0) -> ModelSpec:
    return ModelSpec(
        likelihood="binomial",
        mission_demands=20,
        params={"prob": ParamSpec(lower=lower, upper=upper, prior=prior)},
    )


# --------------------------------------------------------------------------
# exponential likelihood


@pytest.mark.slow
@pytest.mark.parametrize(
    "prior, a, b",
    [
        (PriorSpec(family="gamma", hyper={"shape": 2.0, "rate": 400.0}), 2.0, 400.0),
        # Exponential(r) is Gamma(1, r).
        (PriorSpec(family="exponential", hyper={"rate": 250.0}), 1.0, 250.0),
    ],
    ids=["gamma", "exponential"],
)
def test_exponential_with_a_gamma_family_prior(prior, a, b):
    exact = stats.gamma(a + W, scale=1.0 / (b + S))
    result = run(exponential_spec(prior), TIME_ROWS, SAMPLER)
    check_draws(_by_chain(result, "rate"), exact, f"exponential / {prior.family}")
    for index, t in enumerate((50.0, 200.0)):
        check_reliability(
            result, index, gamma_reliability(a + W, b + S, t), f"R({t:g})"
        )
    check_table(result, "rate", exact, "table")

    rate = np.asarray(result.fit.stan_variable("rate"), dtype=float)
    reliability = np.asarray(result.fit.stan_variable("reliability"), dtype=float)
    np.testing.assert_allclose(
        reliability, np.exp(-rate[:, None] * [50.0, 200.0]), rtol=1e-8, atol=1e-12
    )
    check_curve(
        result, rate, lambda r, t: np.exp(-r * t), "time", CURVE_HEADROOM * 200.0
    )
    # The table names each mission rather than a vector index.
    index = summarize(result).table.index
    assert {"reliability(t=50 h)", "reliability(t=200 h)"} <= set(index)


@pytest.mark.slow
def test_exponential_with_a_truncated_gamma_prior():
    # Bounds near the posterior's own 20% and 90% quantiles, so the truncation
    # changes the answer a lot and a misplaced normalisation would show.
    a, b, lo, hi = 2.0, 400.0, 0.0018, 0.0060
    exact = Truncated(stats.gamma(a + W, scale=1.0 / (b + S)), lo, hi)
    spec = exponential_spec(
        PriorSpec(family="gamma", hyper={"shape": a, "rate": b}), lower=lo, upper=hi
    )
    result = run(spec, TIME_ROWS, SAMPLER)
    chains = _by_chain(result, "rate")
    assert chains.min() >= lo and chains.max() <= hi
    check_draws(chains, exact, "exponential / truncated gamma")
    want = exact.expect(lambda x: np.exp(-x * 200.0))
    check_reliability(result, 1, want, "R(200)")


@pytest.mark.slow
def test_exponential_with_a_bounded_jeffreys_prior():
    # A 1/x prior on [lo, hi] times the likelihood is Gamma(W, S) on [lo, hi].
    lo, hi = 1e-5, 0.1
    exact = Truncated(stats.gamma(W, scale=1.0 / S), lo, hi)
    spec = exponential_spec(
        PriorSpec(family="jeffreys_scale", hyper={}), lower=lo, upper=hi
    )
    result = run(spec, TIME_ROWS, SAMPLER)
    check_draws(_by_chain(result, "rate"), exact, "exponential / jeffreys")


# --------------------------------------------------------------------------
# binomial likelihood


@pytest.mark.slow
@pytest.mark.parametrize(
    "prior, a, b",
    [
        (PriorSpec(family="beta", hyper={"a": 2.0, "b": 30.0}), 2.0, 30.0),
        (PriorSpec(family="beta", hyper={"a": 0.5, "b": 0.5}), 0.5, 0.5),
        # Uniform on [0, 1] is Beta(1, 1); its bounds come from its hypers.
        (PriorSpec(family="uniform", hyper={"a": 0.0, "b": 1.0}), 1.0, 1.0),
        (PriorSpec(family="flat", hyper={}), 1.0, 1.0),
    ],
    ids=["beta", "jeffreys-beta", "uniform", "flat"],
)
def test_binomial_with_a_beta_family_prior(prior, a, b):
    exact = stats.beta(a + F, b + SURVIVED)
    result = run(binomial_spec(prior), GROUP_ROWS, SAMPLER)
    check_draws(_by_chain(result, "prob"), exact, f"binomial / {prior.family}")
    check_reliability(
        result, None, beta_reliability(a + F, b + SURVIVED, 20), "R(n=20)"
    )
    check_table(result, "prob", exact, "table")


@pytest.mark.slow
def test_binomial_with_a_truncated_beta_prior():
    a, b, lo, hi = 2.0, 30.0, 0.02, 0.06
    exact = Truncated(stats.beta(a + F, b + SURVIVED), lo, hi)
    spec = binomial_spec(
        PriorSpec(family="beta", hyper={"a": a, "b": b}), lower=lo, upper=hi
    )
    result = run(spec, GROUP_ROWS, SAMPLER)
    check_draws(_by_chain(result, "prob"), exact, "binomial / truncated beta")
    want = exact.expect(lambda p: (1.0 - p) ** 20)
    check_reliability(result, None, want, "R(n=20)")


# --------------------------------------------------------------------------
# Bernoulli (censored geometric) likelihood

GEOMETRIC_ROWS = [
    {"device": "A", "n": 4, "failure": 1, "relevance": 1.0},
    {"device": "B", "n": 12, "failure": 0, "relevance": 1.0},
    {"device": "C", "n": 7, "failure": 1, "relevance": 0.5},
    {"device": "D", "n": 30, "failure": 0, "relevance": 0.25},
    {"device": "E", "n": 3, "failure": 1, "relevance": 1.0},
]


@pytest.mark.slow
def test_bernoulli_geometric_with_a_beta_prior():
    # Beta(a + B, b + A), A = sum w (n - f) survived demands, B = sum w f.
    a, b, m = 2.0, 5.0, 3
    survived = sum(r["relevance"] * (r["n"] - r["failure"]) for r in GEOMETRIC_ROWS)
    failed = sum(r["relevance"] * r["failure"] for r in GEOMETRIC_ROWS)
    exact = stats.beta(a + failed, b + survived)
    spec = ModelSpec(
        likelihood="bernoulli_geometric",
        mission_demands=m,
        params={
            "prob": ParamSpec(prior=PriorSpec(family="beta", hyper={"a": a, "b": b}))
        },
    )
    result = run(spec, GEOMETRIC_ROWS, SAMPLER)
    check_draws(_by_chain(result, "prob"), exact, "bernoulli_geometric / beta")
    check_reliability(
        result, None, beta_reliability(a + failed, b + survived, m), f"R(n={m})"
    )
    check_table(result, "prob", exact, "table")

    prob = np.asarray(result.fit.stan_variable("prob"), dtype=float)
    reliability = np.asarray(result.fit.stan_variable("reliability"), dtype=float)
    np.testing.assert_allclose(
        reliability.ravel(), (1.0 - prob) ** m, rtol=1e-8, atol=1e-12
    )
    check_curve(
        result,
        prob,
        lambda p, n: (1.0 - p) ** n,
        "demands",
        math.ceil(CURVE_HEADROOM * m),
    )
    assert not summarize(result).dropped_columns


# --------------------------------------------------------------------------
# the examples whose notes quote the exact answer

AIRCONDIT = stats.gamma(13, scale=1.0 / 1397)
RELAY = stats.beta(3.5, 9997.5)


def test_the_aircondit_note_quotes_the_exact_posterior():
    example = get_example("aircondit-exponential")
    rows, prior = example["rows"], example["spec"]["params"]["rate"]["prior"]
    assert prior["family"] == "gamma"
    shape = prior["hyper"]["shape"] + sum(r["failure"] for r in rows)
    rate = prior["hyper"]["rate"] + sum(r["time"] for r in rows)
    assert (shape, rate) == (13, 1397)

    note = example["note"]
    for text, value in (
        ("mean 9.31e-3", AIRCONDIT.mean()),
        ("5.50e-3", AIRCONDIT.ppf(0.05)),
        ("1.39e-2", AIRCONDIT.ppf(0.95)),
        ("R(24 h) = 0.801", gamma_reliability(13, 1397, 24)),
        ("R(100 h) = 0.407", gamma_reliability(13, 1397, 100)),
    ):
        assert text in note
        quoted = float(text.split()[-1])
        assert value == pytest.approx(quoted, rel=6e-3), text


def test_the_relay_note_quotes_the_exact_posterior():
    example = get_example("relay-binomial")
    rows = example["rows"]
    failures = sum(r["failures"] for r in rows)
    trials = sum(r["n"] for r in rows)
    assert (0.5 + failures, 0.5 + trials - failures) == (3.5, 9997.5)

    note = example["note"]
    for text, value in (
        ("mean 3.5e-4", RELAY.mean()),
        ("1.08e-4", RELAY.ppf(0.05)),
        ("7.03e-4", RELAY.ppf(0.95)),
    ):
        assert text in note
        quoted = float(text.split()[-1])
        assert value == pytest.approx(quoted, rel=6e-3), text


def _run_example(example_id: str):
    example = get_example(example_id)
    return run(
        ModelSpec.model_validate(example["spec"]),
        example["rows"],
        SamplerConfig.model_validate(example["sampler"]),
    )


@pytest.mark.slow
def test_the_aircondit_example_as_shipped_matches_its_exact_posterior():
    result = _run_example("aircondit-exponential")
    check_draws(_by_chain(result, "rate"), AIRCONDIT, "aircondit")
    for index, t in enumerate((24.0, 100.0)):
        check_reliability(
            result, index, gamma_reliability(13, 1397, t), f"aircondit R({t:g})"
        )


@pytest.mark.slow
def test_the_relay_example_as_shipped_matches_its_exact_posterior():
    result = _run_example("relay-binomial")
    check_draws(_by_chain(result, "prob"), RELAY, "relay")
    check_reliability(
        result, None, beta_reliability(3.5, 9997.5, 100), "relay R(n=100)"
    )
