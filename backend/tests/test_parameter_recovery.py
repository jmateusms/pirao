"""Parameter recovery: simulate from known values, fit, find them again.

The argument-order checks in test_core read the generated source; these prove
the order is right where it matters, in the fitted posterior.  Each model gets
data with right-censoring (random, or at a fixed test end) from parameters
whose roles cannot be confused (a Weibull shape of 2.5 with a scale of 1000
swapped would put the shape at 1000), and every parameter, the mean life and
R at the mission must land within ``Z`` posterior standard deviations of the
truth.  With 300 rows the posterior is close to normal, so Z = 4 is a false
alarm about 6e-5 of the time per comparison; the seeds are fixed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from pirao.core.sample import run
from pirao.core.spec import ModelSpec, ParamSpec, PriorSpec, SamplerConfig

Z = 4.0
N = 300
SAMPLER = SamplerConfig(chains=4, iter_warmup=1000, iter_sampling=1000, seed=20261216)
WEAK = {
    "shape": PriorSpec(family="half_normal", hyper={"sigma": 10.0}),
    "scale": PriorSpec(family="half_cauchy", hyper={"sigma": 5000.0}),
    "rate": PriorSpec(family="half_cauchy", hyper={"sigma": 1.0}),
    "mu": PriorSpec(family="normal", hyper={"mu": 0.0, "sigma": 20.0}),
    "sigma": PriorSpec(family="half_normal", hyper={"sigma": 5.0}),
}


def _simulate(dist, censoring: tuple[str, float], seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    life = dist.rvs(size=N, random_state=rng)
    kind, at = censoring
    if kind == "random":
        censor = rng.uniform(0.0, at, size=N)
    else:  # a test stopped at a fixed time (Type I)
        censor = np.full(N, at)
    return [
        {"time": float(min(t, c)), "failure": int(t <= c)}
        for t, c in zip(life, censor, strict=True)
    ]


def _check(result, name: str, truth: float) -> None:
    draws = np.asarray(result.fit.stan_variable(name), dtype=float).ravel()
    mean, sd = float(draws.mean()), float(draws.std())
    assert abs(mean - truth) < Z * sd, (
        f"{name}: posterior {mean:.6g} +- {sd:.3g}, truth {truth:.6g}"
    )


CASES = {
    # (likelihood, true parameters, scipy distribution, censoring)
    "weibull wear-out": (
        "weibull",
        {"shape": 2.5, "scale": 1000.0},
        stats.weibull_min(2.5, scale=1000.0),
        ("random", 2500.0),
    ),
    "weibull infant mortality": (
        "weibull",
        {"shape": 0.7, "scale": 50.0},
        stats.weibull_min(0.7, scale=50.0),
        ("random", 300.0),
    ),
    "weibull wear-out, type I": (
        "weibull",
        {"shape": 2.5, "scale": 1000.0},
        stats.weibull_min(2.5, scale=1000.0),
        ("fixed", 900.0),
    ),
    "gamma": (
        "gamma",
        {"shape": 3.0, "rate": 0.01},
        stats.gamma(3.0, scale=100.0),
        ("random", 900.0),
    ),
    "lognormal": (
        "lognormal",
        {"mu": 6.0, "sigma": 0.5},
        stats.lognorm(0.5, scale=math.exp(6.0)),
        ("random", 1200.0),
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("case", sorted(CASES))
def test_known_parameters_are_recovered(case):
    likelihood, truth, dist, censoring = CASES[case]
    rows = _simulate(dist, censoring, seed=sum(map(ord, case)))
    failed = sum(r["failure"] for r in rows)
    assert 0.3 * N < failed < 0.9 * N, f"{case}: {failed} failures, re-pick"

    mission = float(dist.median())
    spec = ModelSpec(
        likelihood=likelihood,
        mission_times=[mission],
        params={
            name: ParamSpec(lower=None if name == "mu" else 0.0, prior=WEAK[name])
            for name in truth
        },
    )
    result = run(spec, rows, SAMPLER)
    for name, value in truth.items():
        _check(result, name, value)
    _check(result, "mttf", float(dist.mean()))
    _check(result, "reliability", float(dist.sf(mission)))
