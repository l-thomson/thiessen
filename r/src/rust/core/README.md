# thiessen

[![CI](https://github.com/l-thomson/thiessen/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/l-thomson/thiessen/actions/workflows/ci.yml)
[![coverage](https://codecov.io/gh/l-thomson/thiessen/branch/dev/graph/badge.svg)](https://codecov.io/gh/l-thomson/thiessen)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/l-thomson/thiessen/badge)](https://scorecard.dev/viewer/?uri=github.com/l-thomson/thiessen)

AddiVortes and related Bayesian tessellation models: a Rust core with R
and Python packages.

> Status: releases are on GitHub, from 0.4.0. Nothing is published to
> crates.io, PyPI or CRAN.

## About

`thiessen` fits AddiVortes, the Bayesian additive Voronoi tessellations
of Stone and Gosling (2025), and its published variants. The method
belongs to its authors. Their R package,
[`AddiVortes`](https://CRAN.R-project.org/package=AddiVortes), is the
reference implementation and is described by Iskauskas, Stone, Thomson,
Maltby and Gosling (2026). `thiessen` is a separate implementation of
the same models; its test suite compares posterior summaries against
that package.

| Model | Reference | R | Python |
|---|---|---|---|
| AddiVortes | Stone and Gosling (2025) | `addivortes()` | `AddiVortesRegressor` |
| Binary AddiVortes | Stone, Ogundimu and Gosling (2025) | `addivortes()`, two-level factor response | `AddiVortesClassifier` |
| H-AddiVortes | Stone and Gosling (2025, arXiv:2503.13037) | `addivortes()`, `variance_params` in `thiessen_control()` | `AddiVortesRegressor(variance_params=)` |

Models and options beyond these are experimental; see
[docs/experimental.md](docs/experimental.md).

The model is `Y = sum_{j=1..m} g(x | T_j, M_j) + e` with
`e ~ N(0, sigma^2)`: a sum of `m` Voronoi tessellations, each
partitioning a random subspace of the covariates, explored by a Gibbs
backfitting sampler with Metropolis-Hastings moves on the tessellation
structure. Where BART-family packages partition with axis-aligned trees,
AddiVortes partitions with Voronoi cells, so a single component captures
interactions between its covariates without deep splits.

The intended users are statisticians and data scientists who would
otherwise reach for BART: the R and Python packages give the familiar
fit and predict surface, and the Rust core gives one tested,
reproducible sampler underneath both.

## Install

Each GitHub release carries Python wheels for Linux, macOS and Windows,
and R-universe builds R binaries from it, so neither needs a Rust
toolchain.

R:

```r
install.packages("thiessen", repos = c(
  "https://l-thomson.r-universe.dev",
  "https://cloud.r-project.org"
))
```

Python: download the wheel for your platform from the assets of the
[latest release](https://github.com/l-thomson/thiessen/releases/latest),
then

    pip install ./thiessen-<version>-<tags>.whl

Rust, at a release tag:

    cargo add thiessen --git https://github.com/l-thomson/thiessen --tag v0.4.0

Building from source needs Cargo and rustc: 1.74 or later for the crate
and the R package, 1.83 or later for the Python package. The
[R package documentation](https://l-thomson.github.io/thiessen/r/) lists
the platform prerequisites.

```r
install.packages("remotes")
remotes::install_github("l-thomson/thiessen", subdir = "r")
```

    pip install "thiessen @ git+https://github.com/l-thomson/thiessen#subdirectory=python"

## Example

```rust
use thiessen::{fit, Config, Data};

fn main() -> thiessen::Result<()> {
    let n = 30;
    let xs: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    let y: Vec<f64> = xs.iter().map(|&v| 3.0 * v * v - v).collect();
    let x = Data::new(xs, n, 1)?;
    let config = Config::new().with_m(10).with_burn_in(20).with_draws(30);
    let model = fit(&config, &x, &y, 42)?;
    println!("{:?}", model.predict(&x)?);
    Ok(())
}
```

## Reproducibility

Same seed, same `thiessen` version and same target triple give identical
draws; the full contract is in the crate-root documentation
([crates/thiessen/src/lib.rs](crates/thiessen/src/lib.rs)).

## Models

`Config::with_outcome` selects the model: `Outcome::gaussian()` for
AddiVortes, `Outcome::probit()` for Binary AddiVortes, and the Gaussian
outcome with a variance ensemble (`Config::with_m_var` above 0) for
H-AddiVortes. Their statements, priors and parameter correspondence with CRAN
AddiVortes and the BART family are in [docs/models.md](docs/models.md).
Components and models beyond the published method are compiled only with
the `experimental` Cargo feature and are outside the semver promise; see
[docs/experimental.md](docs/experimental.md).

## Architecture

[ARCHITECTURE.md](ARCHITECTURE.md) describes the layout of the
repository, the path of a fit and the invariants the code keeps.

## Testing

The suite is layered from unit tests to simulation-based calibration and
comparison against the upstream R package; the layers, their limits and
the numbers are in [docs/testing.md](docs/testing.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Conduct is governed by
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md); security reports follow
[SECURITY.md](SECURITY.md).

## Citation

Cite the software and the works that describe the models you fit.
[CITATION.cff](CITATION.cff) carries the metadata, which GitHub shows
under "Cite this repository"; in R, `citation("thiessen")` gives the
same entries.

```bibtex
@software{thomson_thiessen_2026,
  author  = {Thomson, Leo},
  title   = {thiessen: {AddiVortes} and Related Bayesian Tessellation Models},
  year    = {2026},
  version = {0.4.0},
  url     = {https://github.com/l-thomson/thiessen}
}

@article{stone_gosling_2025,
  author  = {Stone, Adam J. and Gosling, John Paul},
  title   = {{AddiVortes}: (Bayesian) Additive Voronoi Tessellations},
  journal = {Journal of Computational and Graphical Statistics},
  year    = {2025},
  volume  = {34},
  number  = {3},
  pages   = {859--871},
  doi     = {10.1080/10618600.2024.2414104}
}
```

The heteroscedastic model is described in Stone and Gosling (2025,
arXiv:2503.13037) and the binary probit model in Stone, Ogundimu and
Gosling (2025, arXiv:2503.21792). The authors' R package is described in
Iskauskas, Stone, Thomson, Maltby and Gosling (2026, arXiv:2612.18478).
`CITATION.cff` lists all three.

## Licence

Licensed under either of

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))
- MIT licence ([`LICENSE-MIT`](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in the work by you, as defined in the Apache-2.0
licence, shall be dual licensed as above, without any additional terms or
conditions.
