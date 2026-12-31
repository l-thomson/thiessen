# Architecture

This document describes the structure of the repository: what each part
does and where it lives. The module documentation of each file holds the
detail; this page points to it. The layout follows Kladov (2021).

## Bird's-eye view

The core crate, `crates/thiessen`, fits AddiVortes models (Stone and
Gosling, 2025): Bayesian regression on a sum of Voronoi tessellations.
Given a design matrix, a response and a configuration, it runs a Gibbs
sampler with Metropolis-Hastings moves on the structure of each
tessellation, keeps the posterior draws, and predicts from them. The R
and Python packages are thin bindings over the core. Each passes the
configuration to it as JSON, so the core's serde representation is the
single definition of every setting, its default and its validation.

## Codemap

### Core crate: `crates/thiessen/src/`

- `lib.rs`: the public surface, the reproducibility contract and the
  stability rule.
- `config.rs`: `Config` and its parameter groups; `Config::validate`.
- `data.rs`: the design matrix `Data`, input validation and `Warning`.
- `error.rs`: the `Error` type.
- `scaler.rs`: the maps between the caller's scale and the sampler's
  scaled space, and the prior calibration made once at fit.
- `geometry.rs`: the metric of each covariate column.
- `tessellation.rs`: one Voronoi tessellation of a covariate subspace and
  the assignment of observations to its cells.
- `cells.rs`: the conjugate cell families: Gaussian cell means and
  inverse-gamma cell variances.
- `moves.rs`: the six structural moves and their selection table.
- `ensemble.rs`: a set of tessellations over one cell family and its
  backfitting sweep.
- `outcome.rs`: the outcome-model layer, the interface between the
  sampler and the observation models.
- `models/`: one module per observation model, each with its statement,
  priors and prediction semantics. `mod.rs` holds `fit` and its
  variants.
- `sampler.rs`: `Sampler`, one sweep per `step`, with `keep` and
  `finish`.
- `fitted.rs`: `Fitted` and `Posterior`, the kept draws and every
  prediction method.
- `state.rs`: one chain's state, and the warm start from a previous fit.
- `xaddivortes.rs`: the XAddiVortes fast fit.
- `rng.rs`: the chain's random number generator and `chain_seed`.
- `threads.rs`: the scoped threads for chains and prediction rows.
- `maths.rs`: transcendental functions through `libm`.
- `broken.rs`: broken-sampler fixtures, compiled under `cfg(test)` only.

The crate's integration tests are in `crates/thiessen/tests/`, with the
fixed-seed chains under `tests/chains/` and the fixtures under
`tests/fixtures/`.

### Python package: `python/`

- `src/lib.rs`: the PyO3 bindings. The configuration crosses as JSON, the
  arrays as numpy arrays, and the fitted model as an opaque handle.
- `python/thiessen/`: the package. `model.py` holds `Model` and
  `FittedModel`; `estimators.py` the scikit-learn estimators;
  `families.py` and `params.py` the configuration objects;
  `sampler.py` the step interface; `_inference.py` the arviz
  conversion. The private modules coerce arrays, encode categorical
  columns, parse responses and resolve seeds.
- `python/thiessen/_native.pyi`: the type stubs of the compiled module.
- `tests/`: the test suite. `docs/` and `mkdocs.yml`: the documentation
  site.

### R package: `r/`

- `src/rust/src/lib.rs`: the extendr bindings. The configuration crosses
  as JSON, and the fitted model stays on the Rust side behind an
  external pointer; it is encoded as MessagePack only to be saved.
- `src/rust/core/` and `src/rust/vendor.tar.xz`: the vendored core and
  its dependencies, written by `tools/vendor.sh`.
- `R/extendr-wrappers.R`: one R function per `#[extendr]` function in
  `src/rust/src/lib.rs`.
- `R/fit.R`: `addivortes()`. `R/control.R`, `R/params.R` and
  `R/families.R`: the configuration. `R/mold.R` and `R/response.R`:
  the design and the response, through hardhat. `R/methods.R`:
  prediction and the other methods. `R/draws.R`, `R/convergence.R`,
  `R/diagnostics.R` and `R/plot.R`: the posterior draws and their
  checks. `R/sampler.R`: the step interface. `R/xaddivortes.R`: the
  fast fit.
- `tests/testthat/`: the test suite. `vignettes/` and `_pkgdown.yml`:
  the documentation and the site.

### Elsewhere

- `bench/`: criterion wall-clock and gungraun instruction-count
  benchmarks. It sits outside the root workspace, so every command
  passes `--manifest-path bench/Cargo.toml`.
- `benchmarks/suite/`: the sampling-efficiency scorecard against
  committed baselines.
- `benchmarks/comparators/`: the comparison with AddiVortes, BART,
  dbarts, stochtree and XGBoost.
- `benchmarks/upstream/`: the scripts that regenerate the comparison
  fixtures from the AddiVortes R package.
- `benchmarks/bindings/`: the cost of the R and Python boundaries.
- `benchmarks/calibration/`: the evaluation of the calibration runs.
- `docs/`: the model statements (`models.md`), the parameter
  correspondence (`parity.md`), the testing strategy (`testing.md`),
  the experimental items (`experimental.md`) and the calibrated
  configurations (`calibrated.md`).
- `tools/`: `vendor.sh`, the performance comparison scripts and the
  parity table generator.

## The path of a fit

1. The caller builds a `Config` and a `Data`. `Data` rejects missing and
   non-finite values, constant columns and mismatched lengths.
2. `Sampler::new` validates the configuration, scales the response and
   the Euclidean columns to [-0.5, 0.5] (`Scaler`), calibrates the
   priors, builds the mean ensemble, and builds the variance ensemble
   for the heteroscedastic model. Each chain's generator is keyed from
   its seed.
3. `Sampler::step` runs one sweep: the noise update (sigma^2, the latent
   response, or the variance ensemble, by outcome), then, for each mean
   tessellation in turn, a structural move with its accept or reject
   step and the draw of the cell means. The outcome model answers two
   questions per sweep, the working response and the observation
   weights (`outcome.rs`); it never touches the sweep itself.
4. `Sampler::keep` appends the current state to the `Posterior`;
   `fit` keeps every thinned draw after burn-in. `Sampler::finish`
   returns a `Fitted`.
5. `Fitted::predict` and its siblings assign each new row to a cell of
   every kept tessellation, sum the cell values per draw, and map the
   result back to the caller's scale.

`fit_chains` runs several chains, each seeded by `chain_seed(seed, k)`,
and pools their draws in chain order.

## Invariants

- Reproducibility. The same seed, crate version and target triple give
  the same draws, whatever the thread count. Each chain runs on one
  thread with its own generator (`rng.rs`); `threads.rs` splits chains
  and prediction rows into contiguous chunks whose results depend only
  on their own items; pooling is in chain order; `maths.rs` keeps
  transcendental functions independent of the system libc. Patch
  releases keep sampled values; minor releases may change them, with a
  changelog line. `tests/determinism.rs` and the chains under
  `tests/chains/` check this bit for bit on the reference target.
- The experimental gate. Items outside the published method are
  available only with the Cargo feature `experimental`. A configuration
  or a saved fit that names one fails `Config::validate` in a build
  without the feature, with `Error::RequiresFeature`, and the bindings
  map that error to their own condition types. Enabling the feature
  does not change the draws of a configuration that uses no
  experimental item. `docs/experimental.md` lists the items.
- The vendored core. The R package builds offline from the copy in
  `r/src/rust/core`, so a change to the core is followed by
  `tools/vendor.sh`, and CI fails on a stale copy.
- The R wrappers. `R/extendr-wrappers.R` and the `#[extendr]` functions
  of `r/src/rust/src/lib.rs` change together.

## Cross-cutting concerns

- Errors. The core returns `Result<T, Error>`; input validation is an
  error, never a panic, and input is rejected, never repaired. `Warning`
  carries conditions that do not stop a fit.
- Testing. The suite runs from unit and property tests through known
  answers and simulation-based calibration to the comparison with the
  AddiVortes R package; `docs/testing.md` describes each layer.

## References

- Kladov, A. (2021). ARCHITECTURE.md.
  https://matklad.github.io/2021/02/06/ARCHITECTURE.md.html
- Stone, A. J. and Gosling, J. P. (2025). AddiVortes: (Bayesian)
  additive Voronoi tessellations. Journal of Computational and
  Graphical Statistics 34(3), 859-871.
