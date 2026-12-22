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

The closed forms are ``pirao.core.exact``, which the results page uses too;
the fast tests here check it against the conjugate update done by hand and
against independent draws.

The two shipped examples whose notes quote an exact answer are checked twice:
the quoted numbers against the closed form (fast), and the run as shipped
against the closed form (slow).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from pirao.core.data import CURVE_HEADROOM, to_stan_data, validate_table
from pirao.core.exact import (
    ExactPosterior,
    Truncated,
    beta_reliability,
    exact_posterior,
    gamma_reliability,
)
from pirao.core.examples import get_example
from pirao.core.resolve import resolve
from pirao.core.results import reliability_over_time, summarize
from pirao.core.sample import run
from pirao.core.spec import ModelSpec, ParamSpec, PriorSpec, SamplerConfig

Z = 4.0
SAMPLER = SamplerConfig(chains=4, iter_warmup=1000, iter_sampling=4000, seed=20261216)
QUANTILES = (0.05, 0.5, 0.95)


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


def library_exact(spec: ModelSpec, rows: list[dict]) -> ExactPosterior:
    """The posterior pirao.core.exact derives, as the results page gets it."""
    exact = exact_posterior(
        resolve(spec), to_stan_data(spec, validate_table(spec, rows))
    )
    assert exact is not None, "not recognised as conjugate"
    return exact


# --------------------------------------------------------------------------
# exponential likelihood


@pytest.mark.slow
@pytest.mark.parametrize(
    "prior",
    [
        PriorSpec(family="gamma", hyper={"shape": 2.0, "rate": 400.0}),
        # Exponential(r) is Gamma(1, r).
        PriorSpec(family="exponential", hyper={"rate": 250.0}),
    ],
    ids=["gamma", "exponential"],
)
def test_exponential_with_a_gamma_family_prior(prior):
    posterior = library_exact(exponential_spec(prior), TIME_ROWS)
    exact = posterior.dist
    result = run(exponential_spec(prior), TIME_ROWS, SAMPLER)
    check_draws(_by_chain(result, "rate"), exact, f"exponential / {prior.family}")
    for index, t in enumerate((50.0, 200.0)):
        check_reliability(result, index, posterior.reliability_moment(t), f"R({t:g})")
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
    spec = exponential_spec(
        PriorSpec(family="gamma", hyper={"shape": a, "rate": b}), lower=lo, upper=hi
    )
    posterior = library_exact(spec, TIME_ROWS)
    result = run(spec, TIME_ROWS, SAMPLER)
    chains = _by_chain(result, "rate")
    assert chains.min() >= lo and chains.max() <= hi
    check_draws(chains, posterior.dist, "exponential / truncated gamma")
    check_reliability(result, 1, posterior.reliability_moment(200.0), "R(200)")


@pytest.mark.slow
def test_exponential_with_a_bounded_jeffreys_prior():
    # A 1/x prior on [lo, hi] times the likelihood is Gamma(W, S) on [lo, hi].
    lo, hi = 1e-5, 0.1
    spec = exponential_spec(
        PriorSpec(family="jeffreys_scale", hyper={}), lower=lo, upper=hi
    )
    exact = library_exact(spec, TIME_ROWS).dist
    result = run(spec, TIME_ROWS, SAMPLER)
    check_draws(_by_chain(result, "rate"), exact, "exponential / jeffreys")


# --------------------------------------------------------------------------
# binomial likelihood


@pytest.mark.slow
@pytest.mark.parametrize(
    "prior",
    [
        PriorSpec(family="beta", hyper={"a": 2.0, "b": 30.0}),
        PriorSpec(family="beta", hyper={"a": 0.5, "b": 0.5}),
        # Uniform on [0, 1] is Beta(1, 1); its bounds come from its hypers.
        PriorSpec(family="uniform", hyper={"a": 0.0, "b": 1.0}),
        PriorSpec(family="flat", hyper={}),
    ],
    ids=["beta", "jeffreys-beta", "uniform", "flat"],
)
def test_binomial_with_a_beta_family_prior(prior):
    posterior = library_exact(binomial_spec(prior), GROUP_ROWS)
    exact = posterior.dist
    result = run(binomial_spec(prior), GROUP_ROWS, SAMPLER)
    check_draws(_by_chain(result, "prob"), exact, f"binomial / {prior.family}")
    check_reliability(result, None, posterior.reliability_moment(20), "R(n=20)")
    check_table(result, "prob", exact, "table")


@pytest.mark.slow
def test_binomial_with_a_truncated_beta_prior():
    a, b, lo, hi = 2.0, 30.0, 0.02, 0.06
    spec = binomial_spec(
        PriorSpec(family="beta", hyper={"a": a, "b": b}), lower=lo, upper=hi
    )
    posterior = library_exact(spec, GROUP_ROWS)
    result = run(spec, GROUP_ROWS, SAMPLER)
    check_draws(_by_chain(result, "prob"), posterior.dist, "binomial / truncated beta")
    check_reliability(result, None, posterior.reliability_moment(20), "R(n=20)")


# --------------------------------------------------------------------------
# Bernoulli (censored geometric) likelihood

GEOMETRIC_ROWS = [
    {"device": "A", "n": 4, "failure": 1, "relevance": 1.0},
    {"device": "B", "n": 12, "failure": 0, "relevance": 1.0},
    {"device": "C", "n": 7, "failure": 1, "relevance": 0.5},
    {"device": "D", "n": 30, "failure": 0, "relevance": 0.25},
    {"device": "E", "n": 3, "failure": 1, "relevance": 1.0},
]


def geometric_spec(a: float = 2.0, b: float = 5.0, m: int = 3) -> ModelSpec:
    return ModelSpec(
        likelihood="bernoulli_geometric",
        mission_demands=m,
        params={
            "prob": ParamSpec(prior=PriorSpec(family="beta", hyper={"a": a, "b": b}))
        },
    )


@pytest.mark.slow
def test_bernoulli_geometric_with_a_beta_prior():
    m = 3
    spec = geometric_spec(m=m)
    posterior = library_exact(spec, GEOMETRIC_ROWS)
    exact = posterior.dist
    result = run(spec, GEOMETRIC_ROWS, SAMPLER)
    check_draws(_by_chain(result, "prob"), exact, "bernoulli_geometric / beta")
    check_reliability(result, None, posterior.reliability_moment(m), f"R(n={m})")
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
# pirao.core.exact against the conjugate update done by hand (fast)

GEOMETRIC_FAILED = sum(r["relevance"] * r["failure"] for r in GEOMETRIC_ROWS)
GEOMETRIC_SURVIVED = sum(
    r["relevance"] * (r["n"] - r["failure"]) for r in GEOMETRIC_ROWS
)
GAMMA_PRIOR = PriorSpec(family="gamma", hyper={"shape": 2.0, "rate": 400.0})
BETA_PRIOR = PriorSpec(family="beta", hyper={"a": 2.0, "b": 30.0})

#: spec, rows, and (family, a, b, lower, upper) worked out by hand.
CONJUGATE = {
    "exponential / gamma": (
        exponential_spec(GAMMA_PRIOR),
        TIME_ROWS,
        ("gamma", 2.0 + W, 400.0 + S, None, None),
    ),
    "exponential / exponential": (
        exponential_spec(PriorSpec(family="exponential", hyper={"rate": 250.0})),
        TIME_ROWS,
        ("gamma", 1.0 + W, 250.0 + S, None, None),
    ),
    "exponential / truncated gamma": (
        exponential_spec(GAMMA_PRIOR, lower=0.0018, upper=0.0060),
        TIME_ROWS,
        ("gamma", 2.0 + W, 400.0 + S, 0.0018, 0.0060),
    ),
    "exponential / jeffreys": (
        exponential_spec(
            PriorSpec(family="jeffreys_scale", hyper={}), lower=1e-5, upper=0.1
        ),
        TIME_ROWS,
        ("gamma", W, S, 1e-5, 0.1),
    ),
    "exponential / gamma, prior only": (
        exponential_spec(GAMMA_PRIOR).model_copy(update={"prior_only": True}),
        TIME_ROWS,
        ("gamma", 2.0, 400.0, None, None),
    ),
    "binomial / beta": (
        binomial_spec(BETA_PRIOR),
        GROUP_ROWS,
        ("beta", 2.0 + F, 30.0 + SURVIVED, None, None),
    ),
    "binomial / jeffreys beta": (
        binomial_spec(PriorSpec(family="beta", hyper={"a": 0.5, "b": 0.5})),
        GROUP_ROWS,
        ("beta", 0.5 + F, 0.5 + SURVIVED, None, None),
    ),
    "binomial / uniform": (
        binomial_spec(PriorSpec(family="uniform", hyper={"a": 0.0, "b": 1.0})),
        GROUP_ROWS,
        ("beta", 1.0 + F, 1.0 + SURVIVED, None, None),
    ),
    "binomial / flat": (
        binomial_spec(PriorSpec(family="flat", hyper={})),
        GROUP_ROWS,
        ("beta", 1.0 + F, 1.0 + SURVIVED, None, None),
    ),
    "binomial / truncated beta": (
        binomial_spec(BETA_PRIOR, lower=0.02, upper=0.06),
        GROUP_ROWS,
        ("beta", 2.0 + F, 30.0 + SURVIVED, 0.02, 0.06),
    ),
    "bernoulli_geometric / beta": (
        geometric_spec(),
        GEOMETRIC_ROWS,
        ("beta", 2.0 + GEOMETRIC_FAILED, 5.0 + GEOMETRIC_SURVIVED, None, None),
    ),
}


@pytest.mark.parametrize("case", sorted(CONJUGATE))
def test_the_exact_posterior_is_the_conjugate_update(case):
    spec, rows, (family, a, b, lower, upper) = CONJUGATE[case]
    exact = library_exact(spec, rows)
    assert exact.family == family
    assert (exact.a, exact.b) == pytest.approx((a, b), rel=1e-12)
    assert (exact.lower, exact.upper) == (lower, upper)


def test_models_without_a_closed_form_have_no_exact_posterior():
    weibull = ModelSpec(
        likelihood="weibull",
        mission_times=[100.0],
        params={
            "shape": ParamSpec(
                lower=0.0, prior=PriorSpec(family="half_normal", hyper={"sigma": 2.0})
            ),
            "scale": ParamSpec(lower=0.0, prior=GAMMA_PRIOR),
        },
    )
    half_normal = exponential_spec(
        PriorSpec(family="half_normal", hyper={"sigma": 0.01})
    )
    for spec in (weibull, half_normal):
        data = to_stan_data(spec, validate_table(spec, TIME_ROWS))
        assert exact_posterior(resolve(spec), data) is None, spec.likelihood


@pytest.mark.parametrize(
    "case, mission",
    [
        ("exponential / gamma", 200.0),
        ("exponential / truncated gamma", 200.0),
        ("binomial / beta", 20),
        ("binomial / truncated beta", 20),
    ],
)
def test_the_exact_summaries_agree_with_independent_draws(case, mission):
    """Mean, sd and quantiles of the parameter and of R, against iid draws."""
    spec, rows, _ = CONJUGATE[case]
    exact = library_exact(spec, rows)
    dist = exact.dist
    base = dist.base if isinstance(dist, Truncated) else dist
    draws = base.rvs(size=400_000, random_state=np.random.default_rng(139))
    if isinstance(dist, Truncated):
        draws = draws[(draws >= dist.lo) & (draws <= dist.hi)]
    assert draws.size > 100_000

    for got, sample in (
        (exact.summary(), draws),
        (exact.reliability_summary(mission), exact.reliability(draws, mission)),
    ):
        want = {"mean": sample.mean(), "sd": sample.std()}
        want |= {"q05": 0.05, "median": 0.5, "q95": 0.95}
        for key in ("q05", "median", "q95"):
            want[key] = np.quantile(sample, want[key])
        assert got == pytest.approx(want, rel=1e-2), case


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
    exact = library_exact(ModelSpec.model_validate(example["spec"]), rows)
    assert (exact.family, exact.a, exact.b) == ("gamma", 13, 1397)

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
    exact = library_exact(ModelSpec.model_validate(example["spec"]), rows)
    assert (exact.family, exact.a, exact.b) == ("beta", 3.5, 9997.5)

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
