"""Closed-form posteriors of the conjugate models, to check the sampler against.

Two models have a posterior known exactly, relevance weights included
(docs/design.md, "Two exact answers to test against"):

- exponential likelihood with a gamma-form prior on the rate: the posterior is
  ``Gamma(a + W, b + S)``, ``W = sum w * failure`` and ``S = sum w * time``;
- binomial or censored-geometric likelihood with a beta-form prior on the
  probability: ``Beta(a + F, b + A)``, ``F`` the weighted failures and ``A``
  the weighted survived trials or demands.

"Gamma-form" covers the families whose density is ``x^(a-1) exp(-b x)`` up to a
constant: gamma, exponential (``a = 1``), uniform and flat (``a = 1, b = 0``)
and Jeffreys ``1/x`` (``a = 0, b = 0``); likewise for the beta form.  Bounds
that cut into the posterior's support truncate it, and then the moments are
integrals, computed by quadrature.

Reliability at a mission is a decreasing function of the parameter
(``exp(-rate t)``, ``(1 - p)^m``), so its quantiles are the parameter's
quantiles mapped through it, and its moments have closed forms: the gamma's
Laplace transform and a ratio of beta functions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import integrate, special, stats

from .resolve import ResolvedModel
from .results import reliability_labels
from .sample import RunResult

#: (a, b) each prior family adds to the conjugate posterior's parameters.
GAMMA_FORM = {
    "gamma": lambda h: (h["shape"], h["rate"]),
    "exponential": lambda h: (1.0, h["rate"]),
    "uniform": lambda h: (1.0, 0.0),
    "flat": lambda h: (1.0, 0.0),
    "jeffreys_scale": lambda h: (0.0, 0.0),
}
BETA_FORM = {
    "beta": lambda h: (h["a"], h["b"]),
    "uniform": lambda h: (1.0, 1.0),
    "flat": lambda h: (1.0, 1.0),
    "jeffreys_scale": lambda h: (0.0, 1.0),
}

QUANTILES = {"q05": 0.05, "median": 0.5, "q95": 0.95}

#: Below this posterior mass between the bounds, quadrature is not trusted.
MIN_MASS = 1e-9


class Truncated:
    """A scipy distribution restricted to [lo, hi]."""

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


def gamma_reliability(shape: float, rate: float, t: float) -> float:
    """E[exp(-lambda t)] for lambda ~ Gamma(shape, rate): the Laplace transform."""
    return (rate / (rate + t)) ** shape


def beta_reliability(a: float, b: float, m: float) -> float:
    """E[(1 - p)^m] for p ~ Beta(a, b), which is B(a, b + m) / B(a, b)."""
    return math.exp(special.betaln(a, b + m) - special.betaln(a, b))


@dataclass(frozen=True)
class ExactPosterior:
    """The exact posterior of a one-parameter conjugate model."""

    param: str
    family: Literal["gamma", "beta"]
    #: Gamma(shape a, rate b) or Beta(a, b), before any truncation.
    a: float
    b: float
    #: Bounds that truncate it, or None where they do not cut.
    lower: float | None
    upper: float | None

    @property
    def truncated(self) -> bool:
        return self.lower is not None or self.upper is not None

    @property
    def dist(self):
        if self.family == "gamma":
            base = stats.gamma(self.a, scale=1.0 / self.b)
            hi = math.inf
        else:
            base = stats.beta(self.a, self.b)
            hi = 1.0
        if not self.truncated:
            return base
        return Truncated(
            base,
            0.0 if self.lower is None else self.lower,
            hi if self.upper is None else self.upper,
        )

    def reliability(self, x, mission: float):
        """R at the mission for parameter value(s) ``x``."""
        if self.family == "gamma":
            return np.exp(-np.asarray(x) * mission)
        return np.power(1.0 - np.asarray(x), mission)

    def reliability_moment(self, mission: float, power: int = 1) -> float:
        """E[R^power] at the mission."""
        if self.truncated:
            return self.dist.expect(lambda x: self.reliability(x, mission) ** power)
        if self.family == "gamma":
            return gamma_reliability(self.a, self.b, power * mission)
        return beta_reliability(self.a, self.b, power * mission)

    def summary(self) -> dict[str, float]:
        """Mean, sd and the 5/50/95% quantiles of the parameter."""
        dist = self.dist
        out = {"mean": float(dist.mean()), "sd": float(dist.std())}
        out |= {k: float(dist.ppf(p)) for k, p in QUANTILES.items()}
        return out

    def reliability_summary(self, mission: float) -> dict[str, float]:
        """The same for R at the mission."""
        mean = self.reliability_moment(mission)
        second = self.reliability_moment(mission, power=2)
        out = {"mean": mean, "sd": math.sqrt(max(second - mean * mean, 0.0))}
        # R decreases with the parameter, so its p quantile is R at the
        # parameter's 1 - p quantile.
        dist = self.dist
        out |= {
            k: float(self.reliability(dist.ppf(1.0 - p), mission))
            for k, p in QUANTILES.items()
        }
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "parameter": self.param,
            "family": self.family,
            "a": self.a,
            "b": self.b,
            "lower": self.lower,
            "upper": self.upper,
        }


def exact_posterior(
    resolved: ResolvedModel, stan_data: dict[str, Any]
) -> ExactPosterior | None:
    """The closed-form posterior, or None when the model is not conjugate.

    Reads the counts from the data handed to Stan, so it sees exactly the rows,
    weights and ``prior_only`` switch the sampler saw.
    """
    lik = resolved.likelihood
    if len(resolved.params) != 1:
        return None
    param = resolved.params[0]
    hyper = {
        k: float(v) for k, v in resolved.spec.params[param.name].prior.hyper.items()
    }
    weight = np.asarray(stan_data["relevance"], dtype=float)
    if stan_data.get("prior_only"):
        weight = np.zeros_like(weight)

    if lik.id == "exponential" and param.family in GAMMA_FORM:
        family, form, top = "gamma", GAMMA_FORM, math.inf
        failed = float(weight @ np.asarray(stan_data["failure"], dtype=float))
        other = float(weight @ np.asarray(stan_data["time"], dtype=float))
    elif lik.id in ("binomial", "bernoulli_geometric") and param.family in BETA_FORM:
        family, form, top = "beta", BETA_FORM, 1.0
        n = np.asarray(stan_data["n"], dtype=float)
        f = np.asarray(
            stan_data["failures" if lik.id == "binomial" else "failure"], dtype=float
        )
        failed, other = float(weight @ f), float(weight @ (n - f))
    else:
        return None

    a0, b0 = form[param.family](hyper)
    a, b = a0 + failed, b0 + other
    if not (a > 0 and b > 0):
        return None
    lower = param.lo if param.lo is not None and param.lo > 0.0 else None
    upper = param.hi if param.hi is not None and param.hi < top else None
    exact = ExactPosterior(param.name, family, a, b, lower, upper)
    if exact.truncated and exact.dist.mass < MIN_MASS:
        return None
    return exact


def compare(result: RunResult, table: pd.DataFrame) -> dict[str, Any] | None:
    """The exact posterior beside the summary table, for the results page.

    One row for the parameter and one per mission, each with the exact and
    the sampled mean, sd and 5/50/95% quantiles; None when not conjugate.
    """
    exact = exact_posterior(result.resolved, result.stan_data)
    if exact is None or exact.param not in table.index:
        return None

    def sampled(label: str) -> dict[str, float]:
        row = table.loc[label]
        return {k: float(row[k]) for k in ("mean", "sd", *QUANTILES)}

    rows = [
        {
            "quantity": exact.param,
            "exact": exact.summary(),
            "mcmc": sampled(exact.param),
        }
    ]
    if result.resolved.likelihood.mission == "time":
        missions = [float(t) for t in result.spec.effective_mission_times]
    else:
        missions = [float(result.spec.effective_mission_demands)]
    for label, mission in zip(reliability_labels(result), missions, strict=True):
        if label in table.index:
            rows.append(
                {
                    "quantity": label,
                    "exact": exact.reliability_summary(mission),
                    "mcmc": sampled(label),
                }
            )
    return exact.describe() | {"rows": rows}
