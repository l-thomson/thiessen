# thiessen (development version)

* (experimental) `probit_outcome()` samples tau, the prior standard deviation
  of f(x), and the intercept (Stone, Ogundimu and Gosling, 2025), in place of
  3 / `k` and Phi^-1(ybar); `tau` and `offset` hold either at a value. A `k`
  other than its default is rejected. The draws of both are in the draws
  object.

* (experimental) `dirichlet_inclusion()`, the sparsity prior of Dirichlet
  AddiVortes (Stone and Gosling, in preparation), for many covariates of
  which few matter; `momentum_params()` adapts its covariate proposals over
  the burn-in. `gaussian_outcome(sigma_hat = "lasso")` calibrates the
  sigma^2 prior with a Lasso fit.

* (experimental) `nominal_outcome()`, the label-symmetric multinomial probit
  model of Stone and Gosling (in preparation), for a factor response of three
  or more levels with no order, which selects it. `predict()`, `fitted()` and
  `residuals()` have a column for each level, and `posterior_epred()` the
  levels as a third dimension. Such a factor was an error before.

# thiessen 0.4.0

First release, built against the core crate 0.4.0 without its
`experimental` feature. `addivortes()` fits the published method:

* the Gaussian model of Stone and Gosling (2025);
* the heteroscedastic model of Stone and Gosling (2025, H-AddiVortes),
  a product of variance tessellations with the structure of HBART
  (Pratola, Chipman, George and McCulloch, 2020);
* Euclidean, categorical and spherical covariate metrics.

These follow semantic versioning. The core's experimental items reach
a fit only in a source build with `THIESSEN_EXPERIMENTAL=1`:
the Minkowski, Manhattan, cosine, Gower and Mahalanobis distances
and per-column composites of them; the weighted and DART (Linero,
2018) inclusion priors; the linear cell basis and soft membership;
the binary probit model of Stone, Ogundimu and Gosling (2025); the
tobit, accelerated failure time, interval-censored, ordinal,
Student-t and Laplace outcomes; the warm start from a previous fit;
and the XAddiVortes fast fit.

## Changes before the first release

* The fit function is `addivortes()`, renamed from `thiessen()`, so the
  function names the model and the package keeps its name. A fit has
  class `c("addivortes", "thiessen")`; the entries below use the old
  name.

* `diabetes`, the data of Efron, Hastie, Johnstone and Tibshirani (2004),
  and a worked example on it: the convergence check, a posterior
  predictive check, held-out error and interval coverage against `lm()`,
  variable inclusion and partial dependence.

* (experimental) `xaddivortes()`, the XAddiVortes fast fit, with
  `xaddivortes_params()` and `xaddivortes_defaults()`, `predict()` with
  prediction intervals from the fit's sigma, and `print()` and `summary()`
  methods. `thiessen(start = "fast")` starts each chain from its own fast
  fit, with the settings in its `fast` argument. The fit's sigma is its
  noise draw, so every method of the fit uses one value. The sigma is
  corrected for the residual degrees of freedom of the final refit but
  not for the choice of the cells, so the intervals can undercover; the
  vignette shows a split-conformal alternative. The fit holds one draw,
  so `log_lik()` refuses it. Both need the Gaussian family.

* (experimental) `thiessen(init = , init_draw = )`: each chain starts from
  a kept draw of a previous fit of the same model to the same data, by
  default the last draw of its counterpart chain, or counting back from
  `init_draw` (the rule of stochtree). A `seed` equal to that of `init`
  warns that the chains replay its random numbers, and the convergence
  warning of such a fit says the chains did not start apart.

* `thiessen()` fits the Gaussian, binary probit and heteroscedastic models
  to a numeric matrix, with `thiessen_control()` carrying the configuration
  in the shape the core stores it: an outcome family from
  `gaussian_outcome()` or `probit_outcome()`, one `term_params()` group per
  ensemble (with
  `geometry_params()` and `structure_params()` nested inside), and the
  sweep schedule from `general_params()`. A positive tessellation count on
  `variance_params` selects the heteroscedastic model, and
  `thiessen_control(tessellations = )` is the one shortcut, setting the
  mean ensemble's size. Methods: `predict()` for the
  posterior mean, the per-draw mean function and variance, and central
  credible and posterior predictive intervals; `sigma()`, `fitted()`,
  `residuals()`, `nobs()`, `print()` and `summary()`.
* `thiessen(formula, data)` and `thiessen(data.frame, y)` through hardhat, so
  `predict(newdata = )` matches columns by name and type and reports a
  missing one. A factor covariate becomes d - 1 treatment-contrast
  indicators, the first level as reference; where `control` declares a
  `metric`, factors pass as integer level codes and each factor column must
  declare `"categorical"`. A two-level factor response becomes 0 and 1 with
  the first level as the zero.
* Methods on the established generics: `posterior::as_draws_df()`,
  `as_draws_array()`, `ndraws()` and `nchains()`, registered on demand so
  posterior is needed only by a session that calls them, with R-hat and
  effective sample sizes coming from `posterior::summarise_draws()`; and
  `posterior_predict()`, `posterior_epred()`, `log_lik()` and
  `predictive_interval()` from rstantools, re-exported so no
  `library(rstantools)` is needed. `loo::loo()` runs on `log_lik()`. The
  draws carry `mu[i]`, `sigma` under the Gaussian model only, and the
  per-draw `cell_count` and `dimension_count`.
* `chains` runs that many chains, each with a seed the core derives from
  `seed`, and pools their draws. Two or more chains give rank-normalised
  split R-hat and the bulk and tail effective sample sizes of sigma and of
  the mean function at up to twenty training rows, through
  `posterior::summarise_draws()`. A fit warns, and `print()` and `summary()`
  repeat the warning, where R-hat exceeds 1.01 or an effective sample size
  falls below 400 (Vehtari and others, 2021); a fit of one chain says so
  instead.
* The defaults are `chains = 4` and `threads = getOption("mc.cores", 1L)`,
  read when the fit is called, as Stan's interfaces do: a session that
  sets nothing runs the four chains on one thread and pays four chains,
  and `options(mc.cores = 4)` runs them on four cores for the same draws,
  in less than half the one-thread time (about 45 per cent at n = 200 on
  four cores of a 2025 laptop). On Friedman #1 with n = 200 and p = 10
  the default schedule reaches a smallest effective sample size of about
  100 and a largest R-hat of about 1.05, so a default fit warns; more
  draws per chain is the remedy.
* Thirteen guides, executed at build and grouped on the site: getting
  started; one page per published model on one template (likelihood,
  priors, posterior, example against a known truth) with a model
  description page holding the notation; the draws through posterior,
  bayesplot, loo and tidybayes; chains, convergence and compute; what
  each prior does; covariates and the covariate space; the control
  surface; the sampler API with a worked censored-response imputation;
  troubleshooting; and related software. Eight are installed as
  vignettes; the three model pages and the convergence and covariates
  guides run longer than a package check allows and are website
  articles. A pkgdown site configuration groups the reference by
  surface.
* `thiessen_sampler()` (experimental) drives the core's Gibbs loop one
  call at a time: `$step(n)`, `$keep()`, `$set_response()`,
  `$fitted_values()`, `$noise_variances()`, `$finish()` returning the fit
  `thiessen()` returns. Burn-in and thinning are the caller's loop, the
  response may be replaced between sweeps, and driving the configured
  schedule by hand reproduces a one-chain fit bit for bit.
* `plot()` on a fit traces the per-draw diagnostics, one panel per
  quantity and one line per chain; distributional displays go through
  `posterior::as_draws_df()` and bayesplot.
* Conformance with the rOpenSci statistical software standards (general
  and Bayesian) is tagged through srr in `R/srr-stats-standards.R`, every
  standard met or waived with its reason.
* `thiessen_diagnostics()` returns the per-draw sigma, mean cells and mean
  active covariates, with the chain each draw comes from, and
  `variable_inclusion()` the share of the active dimensions falling on each
  covariate.
* Progress over the whole fit is signalled with progressr, so a session
  reports it after `progressr::handlers()` and nothing is printed by
  default. The sweeps, pooling the draws, saving the state and the
  convergence summary each report, and each names itself in a sticky
  message a terminal handler pushes above the bar, so the bar stands
  until the fit is complete and the phase running is named. The phases
  after the sweeps take a share of the bar set from their cost against
  the sweeps', which scale with the kept draws and the training rows
  respectively. The draws do not depend on whether a handler is set.
* A fit is a plain R object, so `saveRDS()` writes one and a later
  session reads it without a refit. The fitted state lives on the Rust
  side behind a handle, with a byte encoding alongside for persistence,
  so no method serialises or parses the whole model.
* The call is stored on a fit, so `stats::update()` refits with an argument
  replaced.
* `seed = NULL` draws the chain's seed from R's stream, so `set.seed()`
  governs; a whole number passes to the core unchanged.
* The core is built without its `experimental` feature by default, so a
  released build reaches the published models only. The gated outcome
  families have constructors here whatever the build carries
  (`tobit_outcome()`, `aft_outcome()`, `interval_censored_outcome()`,
  `ordinal_outcome()`, `student_t_outcome()` and `laplace_outcome()`), and
  a build accepting them is installed from source with
  `THIESSEN_EXPERIMENTAL=1` in the environment; `core_experimental()`
  reports the build's setting. Such a build is outside semantic
  versioning, and a fit saved from one does not load in a build without
  the feature.
* Errors carry the condition class `thiessen_error` and warnings
  `thiessen_warning`; an error naming the core's `experimental` feature
  carries `thiessen_requires_feature` before it, so a configuration
  needing an opt-in build is handled apart from an invalid one. Scalar
  arguments are checked by rlang's input checks, re-signalled under that
  class, so a rejected value is reported with the argument's name and
  what was passed.
* `print()` and `format()` on an outcome family or a parameter group give
  the constructor call that builds it: the string parses back to the
  object.
* The response selects the outcome family where `thiessen_control()`
  names none (its `outcome` now defaults to `NULL`): a numeric vector the
  Gaussian family, a two-level factor the probit family, an ordered
  factor the ordinal family (previously encoded as an unordered one), a
  `survival::Surv()` of type `"right"` the AFT family and one of type
  `"interval2"` the interval-censored family. A named family is checked
  against the response and a mismatch is an error naming both. The same
  shapes are taken by the formula method, by `thiessen_sampler()` and its
  `$set_response()`, and by `log_lik(y = )`. `predict(type = "probs")`
  gives the ordinal category probabilities; `sigma()` is 1 under the
  ordinal family.
* Experimental component options, gated as the outcome families are:
  the Minkowski, Manhattan, cosine, Gower and Mahalanobis entries of
  `geometry_params(metric = )` with `precision` for the last and a
  `group` label for composites; `geometry_params(membership =
  soft_membership())`; `structure_params(inclusion = weighted_inclusion()
  or dart_inclusion())`; and `term_params(cell = cell_params(basis =
  "linear"))`. The draws carry `df`, `cutpoint[k]`, `bandwidth[j]`,
  `inclusion_weight[j]` and `concentration` where the model samples
  them.
* Builds and links the core crate offline from vendored sources, the core
  as source under `src/rust/core` and the third-party crates in
  `src/rust/vendor.tar.xz`; `core_version()` reports the core version.
* `predict(interval = )` takes the mean and the interval from one pass
  over the draws rather than two; the values are unchanged.
* The sampler keeps the working buffers of a backfitting step across
  steps rather than allocating them per proposal; sampled values are
  unchanged.
* The backfitting step carries one number per training row and builds
  the current tessellation's cell statistics in the pass that forms
  them, with each cell's statistics in one record; sampled values are
  unchanged and a sweep executes about a fifth fewer instructions.
* The reassignment of the training rows after a dimension move takes
  the nearest centre of every row in one branch-free pass per centre,
  and the rows that lose their centre under a change or removal take a
  plain Euclidean search; sampled values are unchanged and a sweep runs
  about a fifth faster on one machine.
* The backfitting step forms the next tessellation's partial residuals
  and cell statistics in the pass that updates the running total;
  sampled values are unchanged and a sweep runs 3 to 6 per cent faster
  on one machine.
* A proposal whose added or moved centre wins no training row is
  rejected before its cell statistics are accumulated; sampled values
  are unchanged and a sweep runs 4 to 10 per cent faster on one
  machine.
* Where every training row carries the same weight, a cell's total
  weight is read from running sums formed once per sweep in place of an
  addition per row; sampled values are unchanged and a Gaussian or
  probit sweep executes 9 per cent fewer instructions.
* The cell assignments of the training rows take 4 bytes per row and
  tessellation in place of 16 under the default geometry, and the
  nearest-centre search compares each centre with eight rows at a time;
  sampled values are unchanged, a sweep executes 6.5 to 8 per cent fewer
  instructions and prediction 55 per cent fewer, and a fit at
  n = 300,000 peaks at a third of its former memory.
* `thiessen(threads = )` runs the chains of a fit on up to that many
  threads, each chain on one thread with its own generator, and
  `predict()` on the fit, intervals included, splits its rows over the
  same number or over its own `threads` argument; the draws and the
  predictions do not depend on the count. The chains of a fit now
  advance together rather than in turn, so a progress handler reports
  "sampling 2 chains" in place of one message per chain.
* The library is built with the workspace release profile (`lto = "fat"`,
  `codegen-units = 1`), which the detached manifest under `src/rust` did
  not carry: fits about 7 per cent and predictions 10 to 15 per cent
  faster on one machine, the shared library half the size, sampled values
  unchanged.
* `posterior_predict()` draws from each family's own observation model:
  category codes under the ordinal family, times under the AFT family,
  values clipped to the limits under the tobit family, the working value
  under the interval-censored family, and Student-t or Laplace errors at
  the drawn scale under those families; the Gaussian and probit
  replicates are unchanged. `sigma()` and the family resolution at fit
  dispatch on the outcome's class. A fit no longer stores
  `response_levels`; the levels are read from `response`. A saved fit
  naming an item the build gates signals `thiessen_requires_feature`
  through the core's typed load path, and an `NA` event flag is refused
  at the boundary.
* Bug fix: a fit no longer fails where the calling environment defines a
  function named `rhat`, `ess_bulk` or `ess_tail`. The convergence
  measures are passed to `posterior::summarise_draws()` as functions
  rather than by name, so a user's function of the same name is not
  resolved in their place.
