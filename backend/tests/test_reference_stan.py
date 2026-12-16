"""Reference Stan programs, the data contract per program, and stanc on each.

One reference program per (likelihood, prior family) pair the registries allow,
on the first parameter that family fits, plus a few truncated variants.  The
generated source must equal its reference byte for byte, so any change to what
reaches Stan shows up in review as a diff of ``tests/reference_stan``.  After a
deliberate change, rewrite the references with

    PIRAO_UPDATE_REFERENCE=1 pytest tests/test_reference_stan.py

and read the diff.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from pirao.core.data import template_rows, to_stan_data, validate_table
from pirao.core.registry_likelihoods import LIKELIHOODS
from pirao.core.registry_priors import PRIORS
from pirao.core.render import render
from pirao.core.spec import ModelSpec, ParamSpec, PriorSpec

REFERENCE_DIR = Path(__file__).parent / "reference_stan"

#: Priors for the parameters a case does not vary.
OTHER_PRIORS = {
    "rate": PriorSpec(family="gamma", hyper={"shape": 2.0, "rate": 0.01}),
    "scale": PriorSpec(family="gamma", hyper={"shape": 2.0, "rate": 0.01}),
    "shape": PriorSpec(family="half_normal", hyper={"sigma": 2.0}),
    "prob": PriorSpec(family="beta", hyper={"a": 1.0, "b": 1.0}),
    "mu": PriorSpec(family="normal", hyper={"mu": 5.0, "sigma": 2.0}),
    "sigma": PriorSpec(family="half_normal", hyper={"sigma": 1.0}),
}

#: The parameter each likelihood's cases put the varied prior on.
VARIED = {
    "exponential": "rate",
    "weibull": "shape",
    "gamma": "shape",
    "lognormal": "mu",
    "bernoulli_geometric": "prob",
    "binomial": "prob",
}

#: Bounds for families that are improper on an unbounded range.
IMPROPER_BOUNDS = {"rate": (0.001, 1000.0), "shape": (0.001, 1000.0)}
IMPROPER_BOUNDS |= {"mu": (-10.0, 10.0), "sigma": (0.001, 10.0)}
IMPROPER_BOUNDS |= {"prob": (0.001, 0.999)}


def _spec(likelihood, param, family, lower=None, upper=None) -> ModelSpec:
    lik = LIKELIHOODS[likelihood]
    params = {
        p.name: ParamSpec(
            lower=0.0 if p.nat_lo == 0.0 else None, prior=OTHER_PRIORS[p.name]
        )
        for p in lik.params
    }
    hyper = {h.name: h.default for h in PRIORS[family].hypers}
    if family == "uniform":
        lo, hi = IMPROPER_BOUNDS[param]
        hyper = {"a": lo, "b": hi}
    params[param] = ParamSpec(
        lower=lower, upper=upper, prior=PriorSpec(family=family, hyper=hyper)
    )
    kwargs = {"likelihood": likelihood, "params": params}
    if lik.mission == "time":
        kwargs["mission_times"] = [100.0]
    else:
        kwargs["mission_demands"] = 1
    return ModelSpec(**kwargs)


def _cases() -> dict[str, ModelSpec]:
    cases: dict[str, ModelSpec] = {}
    for likelihood in sorted(LIKELIHOODS):
        for family in sorted(PRIORS):
            param = VARIED[likelihood]
            if family == "beta" and param != "prob":
                continue  # refused on a non-probability, tested in test_core
            if family == "jeffreys_scale" and likelihood == "lognormal":
                param = "sigma"  # 1/x needs a positive parameter
            lower = upper = None
            if not PRIORS[family].is_proper and family != "uniform":
                lower, upper = IMPROPER_BOUNDS[param]
            name = f"{likelihood}__{param}__{family}"
            cases[name] = _spec(likelihood, param, family, lower, upper)
    # Truncation: the one-sided normalisers use one tail, the two-sided one
    # the difference of the cdfs.
    cases["exponential__rate__gamma__lower"] = _spec(
        "exponential", "rate", "gamma", lower=0.001
    )
    cases["exponential__rate__gamma__upper"] = _spec(
        "exponential", "rate", "gamma", lower=0.0, upper=0.05
    )
    cases["exponential__rate__gamma__both"] = _spec(
        "exponential", "rate", "gamma", lower=0.001, upper=0.05
    )
    cases["weibull__shape__half_normal__wear_out"] = _spec(
        "weibull", "shape", "half_normal", lower=1.0
    )
    cases["lognormal__mu__normal__both"] = _spec(
        "lognormal", "mu", "normal", lower=2.0, upper=8.0
    )
    cases["binomial__prob__beta__both"] = _spec(
        "binomial", "prob", "beta", lower=1e-4, upper=0.1
    )
    return cases


CASES = _cases()


def test_every_reference_file_belongs_to_a_case():
    if os.environ.get("PIRAO_UPDATE_REFERENCE"):
        for stale in set(REFERENCE_DIR.glob("*.stan")):
            if stale.stem not in CASES:
                stale.unlink()
    on_disk = {p.stem for p in REFERENCE_DIR.glob("*.stan")}
    assert on_disk == set(CASES), (
        f"missing={sorted(set(CASES) - on_disk)}, stale={sorted(on_disk - set(CASES))}"
    )


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_generated_program_equals_its_reference(name):
    source = render(CASES[name]).source
    path = REFERENCE_DIR / f"{name}.stan"
    if os.environ.get("PIRAO_UPDATE_REFERENCE"):
        REFERENCE_DIR.mkdir(exist_ok=True)
        path.write_text(source, encoding="utf-8")
    assert path.exists(), f"no reference for {name}; see the module docstring"
    assert source == path.read_text(encoding="utf-8"), (
        f"{name}: generated source differs from {path.name}"
    )


# --------------------------------------------------------------------------
# the data contract, for every reference program

_DECLARATION = re.compile(
    r"^(?:array\[(?P<size>\w+)\]\s+)?(?P<type>int|real)(?:<[^>]*>)?\s+"
    r"(?P<name>\w+);"
)


def _data_block(source: str) -> dict[str, tuple[str, str | None]]:
    """name -> (Stan type, size variable or None) for the data block."""
    declared: dict[str, tuple[str, str | None]] = {}
    inside = False
    for line in source.splitlines():
        stripped = line.split("//")[0].strip()
        if stripped.startswith("data {"):
            inside = True
            continue
        if inside and stripped == "}":
            return declared
        if inside and stripped:
            match = _DECLARATION.match(stripped)
            assert match, f"unparsed data declaration: {stripped!r}"
            declared[match["name"]] = (match["type"], match["size"])
    raise AssertionError("no data block found")


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_data_dict_fits_the_data_block(name):
    """Same names, and each value has the declared type and length."""
    spec = CASES[name]
    _, rows = template_rows(spec.likelihood)
    data = to_stan_data(spec, validate_table(spec, rows))
    declared = _data_block(render(spec).source)

    assert set(declared) == set(data), (
        f"declared-but-missing={sorted(set(declared) - set(data))}, "
        f"supplied-but-undeclared={sorted(set(data) - set(declared))}"
    )
    for var, (stan_type, size) in declared.items():
        value = data[var]
        check = _is_int if stan_type == "int" else _is_real
        if size is None:
            assert check(value), f"{var}: {value!r} is not a Stan {stan_type}"
        else:
            assert isinstance(value, list), f"{var}: not an array"
            assert len(value) == data[size], f"{var}: length != {size}"
            assert all(check(v) for v in value), f"{var}: not all {stan_type}"


# --------------------------------------------------------------------------
# stanc accepts every reference program


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(CASES))
def test_stanc_accepts_the_reference(name, tmp_path):
    from cmdstanpy import cmdstan_path

    stanc = Path(cmdstan_path()) / "bin" / "stanc"
    out = tmp_path / f"{name}.hpp"
    completed = subprocess.run(
        [str(stanc), str(REFERENCE_DIR / f"{name}.stan"), f"--o={out}"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Warning" not in completed.stderr, completed.stderr
