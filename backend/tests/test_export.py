"""Draws export, in every format, read back."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pirao.core.results import export_draws
from pirao.core.sample import run
from pirao.core.spec import ModelSpec, ParamSpec, PriorSpec, SamplerConfig


@pytest.mark.slow
def test_draws_round_trip_through_csv_and_netcdf(tmp_path):
    import arviz as az

    spec = ModelSpec(
        likelihood="exponential",
        mission_times=[100.0],
        params={
            "rate": ParamSpec(
                lower=0.0,
                prior=PriorSpec(family="gamma", hyper={"shape": 2.0, "rate": 100.0}),
            )
        },
    )
    sampler = SamplerConfig(chains=2, iter_warmup=200, iter_sampling=300, seed=5)
    result = run(spec, [{"time": 50.0, "failure": 1}], sampler)
    rate = np.asarray(result.fit.stan_variable("rate"), dtype=float)

    csv = export_draws(result, str(tmp_path / "draws.csv"), "csv")
    np.testing.assert_allclose(pd.read_csv(csv)["rate"], rate)

    # ArviZ 0.x writes an InferenceData file, 1.x a DataTree one; both read
    # back as a posterior group with one (chain, draw) array per variable.
    nc = export_draws(result, str(tmp_path / "draws.nc"), "netcdf")
    back = az.from_netcdf(nc).posterior["rate"].values
    assert back.shape == (2, 300)
    np.testing.assert_allclose(back.ravel(), rate)
