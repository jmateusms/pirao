# Changelog

## Unreleased

- The compiled-model cache has a size limit: past `PIRAO_CACHE_MAX_MB`
  (2048 by default, `0` for no limit) the least recently used binaries are
  removed. Binaries used in the last 15 minutes or being built are kept.
- Packaging: the wheel and the sdist now carry `LICENSE` and `NOTICE`.
- Docker: the image builds again (it lacked the README the package metadata
  reads) and runs as an unprivileged user (uid 10001). A `pirao-data` volume
  created by an older image is owned by root; hand it over once with
  `docker compose run --rm -u root backend chown -R 10001:10001 /data`.
- Packaging: the license is the SPDX expression `BSD-3-Clause`; the matching
  trove classifier is gone, as PEP 639 asks.
- A fresh install works again: cmdstanpy 2.0 (released after 0.1.1) refuses
  CmdStan before 2.37, so with the pinned CmdStan 2.36 every run failed while
  the health check said the toolchain was fine. cmdstanpy is now kept below 2,
  and the health check reports such a pair as unusable.
- Data checks: a Weibull failure at time 0 is refused whatever the shape's
  lower bound. Below a shape of 1 the density there is infinite, and such a
  run failed in CmdStan with every initial value rejected. Counts above
  2,147,483,647 (Stan's int) are refused with a message instead of failing
  in CmdStan.
- A CSV saved by Excel in a Portuguese locale (semicolons, decimal commas) is
  read, in the interface and by `pirao run`; before, it was refused for having
  no recognised columns.
- ArviZ 1.x is supported (the `arviz<1` cap is gone). The summary table is
  built from ArviZ's array diagnostics instead of `az.summary`, with the same
  numbers on 0.x (checked on every example).
- A quantity that is infinite in some draws (a Weibull mean life when the
  shape nears 0) now has a finite mean and sd from its other draws, as the
  warning said; before, the table showed an empty mean.
- The health check's hint follows the problem: for a cmdstanpy/CmdStan pair
  that does not work together it no longer says to run `pirao install-stan`.
- Results, Table tab: for conjugate models, the exact posterior beside the
  MCMC estimate (mean, median, 90% interval, sd, and the difference), for
  the parameter and for reliability at each mission. The closed forms are
  in `pirao.core.exact`, which the exact-posterior tests use too.
- NetCDF export works with ArviZ 1.x: the `export` extra now installs
  h5netcdf, which ArviZ 0.x used to bring and xarray needs to write NetCDF.
- Interface: keyboard focus is visible on the PT | EN switch and on the selected
  chart view; the results fit a 390 px screen without scrolling the page
  sideways; buttons react to hover and press; reduced motion is honoured.

## 0.1.1 — 2026-10-08

- Security: the API no longer sends `Access-Control-Allow-Origin: *`. Every way
  of running pirão serves the app and the API from one origin, so nothing
  needed it, and it let any web page open in the same browser read your runs
  and download their bundles, data included.
- Docker: the app listens on 127.0.0.1:8080 only, not on every network
  interface, since it has no login.

## 0.1.0 — 2026-10-08

First release on PyPI (`pip install pirao`).

- Choose a likelihood (exponential, Weibull, lognormal, gamma, per-demand
  Bernoulli, binomial) and, separately, a prior for each parameter from
  thirteen families; the Stan program is generated, compiled, cached and sampled.
- Right censoring, relevance weights (fractional pseudo-posterior), prior-only runs.
- Results open on reliability at the mission times with 90% intervals, the
  reliability curve with the data's Kaplan–Meier steps, and each parameter's
  posterior over the prior in force; full table, sampler diagnostics and the
  fitted Stan program in their own tabs.
- `pirao gui`: the interface from one local process, as `farofa gui` and
  `faultree gui`, in Portuguese and English. `pirao install-stan` installs the
  pinned CmdStan.
- Nine ready-made examples on public or illustrative data; `pirao example`
  writes one out for the shell.
- Reproducible runs: a `.zip` with the specification, data, seed, Stan program
  and toolchain versions.
