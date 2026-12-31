# Experimental items

The stable surface is the method as published: the Gaussian model and
components of Stone and Gosling (2025, JCGS) and of CRAN AddiVortes.
Everything else the crate adds, the heteroscedastic and binary probit
models included, is available only with the Cargo feature
`experimental`, is tested to the same standard, and is outside the
semver promise: its configuration surface and sampled values may change
in any release, with a changelog line. Enabling the feature does not
change the draws of a configuration that uses no experimental option.

The Python and R packages build the core without the feature by default,
and every released artefact ships that way. The opt-in is a build-time
one, since the feature is a `#[cfg]` in the core and an experimental
item's sampled values may change in a patch release:

```sh
THIESSEN_EXPERIMENTAL=1 R CMD INSTALL r
pip install ./python --config-settings build-args="--features experimental"
```

A binding reports its own setting, `core_experimental()` in R and
`thiessen._native.EXPERIMENTAL` in Python. A configuration or a saved fit
naming a gated item in a build without the feature is rejected by
`Config::validate` with `Error::RequiresFeature`, a saved fit through
`Fitted::load`, which keeps the error's type where the `Deserialize` impl
has only the format's text; it reaches R as the condition class
`thiessen_requires_feature` and Python as `RequiresFeatureError`. The
outcome families have a constructor in both
bindings whatever the build carries, so a script naming one is portable,
and the core's entry points for the gated models (`fit_aft`,
`Sampler::aft`, `Fitted::predict_category_probabilities` and their
siblings) exist in every build and return the same error without the
feature, so a binding wraps one surface. `variance_params` is a field of
the configuration in every build, and the sampler code behind it is
shared: without the feature `Config::validate` rejects a
`variance_params.tessellations` above 0.
A fit saved from a build with the feature does not load in one without
it.

The stabilisation rule is stated once, in the crate-root documentation
(`crates/thiessen/src/lib.rs`, Stability): graduation is a pull request
against that rule, not a ticket. This file is the status table for every
gated item; the pull-request column is the public record of each item's
history. In R, each item's help page carries the experimental badge, and
[`experimental_outcomes`](https://l-thomson.github.io/thiessen/r/reference/experimental_outcomes.html)
states the policy.

## Table

| Item | Kind | Configuration | R entry point | Python entry point | Feature since | Calibration | Status | Pull request |
|---|---|---|---|---|---|---|---|---|
| Minkowski distance (Manhattan as p = 1) | distance | `geometry.metric` entries `{"minkowski": {"p": ...}}`, `{"manhattan": {}}` | `geometry_params(metric = list(list(minkowski = list(p = 3))))`, `"manhattan"` | `GeometryParams(metric=[{"minkowski": {"p": 3.0}}])`, `"manhattan"` | 0.3.0 | conformance, small SBC at p = 1 | experimental | [#61](https://github.com/l-thomson/thiessen/pull/61) |
| Cosine distance | distance | `geometry.metric` entry `{"cosine": {}}` | `geometry_params(metric = list("cosine"))` | `GeometryParams(metric=["cosine"])` | 0.3.0 | conformance (no triangle inequality), small SBC | experimental | [#62](https://github.com/l-thomson/thiessen/pull/62) |
| Gower distance | distance | `geometry.metric` entries `{"gower": {"kind": "numeric" or "categorical"}}` | `geometry_params(metric = list(list(gower = list(kind = "numeric"))))` | `GeometryParams(metric=[{"gower": {"kind": "numeric"}}])` | 0.3.0 | conformance, small SBC | experimental | [#63](https://github.com/l-thomson/thiessen/pull/63) |
| Mahalanobis distance | distance | `geometry.metric` entry `"mahalanobis"` with `geometry.precision` | `geometry_params(metric = list("mahalanobis"), precision = P)` | `GeometryParams(metric=["mahalanobis"], precision=P)` | 0.3.0 | conformance, small SBC | experimental | [#64](https://github.com/l-thomson/thiessen/pull/64) |
| Per-column composite | distance | `group` label on the minkowski, manhattan, cosine and gower entries | `list(cosine = list(group = 1))` entries of `metric` | `{"cosine": {"group": 1}}` entries of `metric` | 0.3.0 | conformance per member metric, small SBC | experimental | [#65](https://github.com/l-thomson/thiessen/pull/65) |
| Weighted inclusion | inclusion prior | `structure.inclusion` entry `{"weighted": {"weights": [...]}}` | `structure_params(inclusion = weighted_inclusion(w))` | `StructureParams(inclusion=weighted_inclusion(w))` | 0.3.0 | conformance, small SBC | experimental | [#66](https://github.com/l-thomson/thiessen/pull/66) |
| DART inclusion (Linero 2018) | inclusion prior (model-grade validation) | `structure.inclusion` entry `{"dart": {"a": ..., "b": ..., "rho": ...}}` | `structure_params(inclusion = dart_inclusion())` | `StructureParams(inclusion=dart_inclusion())` | 0.3.0 | SBC and Geweke, both sizes; broken-sampler fixture | experimental | [#67](https://github.com/l-thomson/thiessen/pull/67) |
| Dirichlet inclusion (Dirichlet AddiVortes; Stone and Gosling, in preparation) | inclusion prior (model-grade validation) | `structure.inclusion` entry `{"dirichlet": {"shape": ..., "rate": ..., "momentum": {...}}}` | `structure_params(inclusion = dirichlet_inclusion())` | `StructureParams(inclusion=dirichlet_inclusion())` | unreleased | known answer (posterior of the weights on a grid); SBC and Geweke, both sizes, with and without the adapted proposals; broken-sampler fixture | experimental | [#200](https://github.com/l-thomson/thiessen/pull/200) |
| Lasso calibration of the sigma^2 prior | prior calibration | `outcome.gaussian.sigma_hat` entry `"lasso"` | `gaussian_outcome(sigma_hat = "lasso")` | `gaussian(sigma_hat="lasso")` | unreleased | `cv.glmnet` reference values | experimental | [#200](https://github.com/l-thomson/thiessen/pull/200) |
| Linear cell basis | cell basis (model-grade validation) | `mean_params.cell.basis` entry `"linear"` | `term_params(cell = cell_params(basis = "linear"))` | `TermParams(cell=CellParams(basis="linear"))` | 0.3.0 | known answer; SBC and Geweke, both sizes; broken-sampler fixture | experimental | [#68](https://github.com/l-thomson/thiessen/pull/68) |
| Soft membership | membership rule (model-grade validation) | `mean_params.geometry.membership` entry `{"soft": {"rate": ...}}` | `geometry_params(membership = soft_membership())` | `GeometryParams(membership=soft_membership())` | 0.3.0 | known answer; SBC and Geweke, both sizes; broken-sampler fixture | experimental | [#78](https://github.com/l-thomson/thiessen/pull/78) |
| Variance ensemble (H-AddiVortes; Stone and Gosling 2025, arXiv:2503.13037) | second ensemble (model-grade validation) | `variance_params.tessellations` above 0 | `thiessen_control(variance_params = term_params(tessellations = 40))` | `Model(variance_params=TermParams(tessellations=40))`, `AddiVortesRegressor(variance_params=)` | 0.4.0 | known answer (cell-mean quadrature at m' = 1); SBC and Geweke, both sizes; broken-sampler fixture; simulation recovery; stored chain | experimental | [#202](https://github.com/l-thomson/thiessen/pull/202) |
| Probit outcome (Binary AddiVortes; Stone, Ogundimu and Gosling 2025) | outcome model (model-grade validation) | `outcome` entry `{"probit": {"offset": ..., "offset_sd": ..., "tau": ..., "tau_shape": ..., "tau_scale": ..., "joint_updates": ...}}` | `addivortes(x, factor)` with two levels, `probit_outcome()` | `AddiVortesClassifier`; `Model().fit(X, y)` with a boolean array, `probit()` | 0.4.0 | known answer (quadrature over tau^2, c and a cell value); SBC and Geweke, both sizes, tau^2 and c covered, with and without the joint updates; broken-sampler fixture; simulation recovery; stored chain | experimental | [#198](https://github.com/l-thomson/thiessen/pull/198), [#199](https://github.com/l-thomson/thiessen/pull/199) |
| Tobit outcome | outcome model (model-grade validation) | `outcome` entry `{"tobit": {"lower": ..., "upper": ...}}` | `thiessen_control(outcome = tobit_outcome(lower = 0))` | `Model(outcome=tobit(lower=0.0))` | 0.3.0 | known answer (censored-likelihood quadrature); SBC and Geweke, both sizes | experimental | [#81](https://github.com/l-thomson/thiessen/pull/81) |
| AFT outcome | outcome model (model-grade validation) | `outcome` entry `{"aft": {}}` with `fit_aft(x, times, events)` | `addivortes(x, Surv(time, event))`, `aft_outcome()` | `Model().fit(X, Surv.from_arrays(event, time))`, `aft()` | 0.3.0 | known answer (censored-likelihood quadrature); SBC and Geweke, both sizes; informational `abart` comparison | experimental | [#82](https://github.com/l-thomson/thiessen/pull/82) |
| Interval-censored outcome | outcome model (model-grade validation) | `outcome` entry `{"interval_censored": {}}` with `fit_interval_censored(x, lower, upper)` | `addivortes(x, Surv(lower, upper, type = "interval2"))`, `interval_censored_outcome()` | `Model().fit(X, np.column_stack([lower, upper]))`, `interval_censored()` | 0.3.0 | known answer (interval-likelihood quadrature); SBC and Geweke, both sizes | experimental | [#83](https://github.com/l-thomson/thiessen/pull/83) |
| Ordinal outcome | outcome model (model-grade validation) | `outcome` entry `{"ordinal": {"categories": ...}}` | `addivortes(x, ordered)`, `ordinal_outcome()`; `predict(type = "probs")` | `Model().fit(X, pd.Categorical(..., ordered=True))`, `ordinal()`; `predict_proba(X)` | 0.3.0 | known answer (cutpoint and cell-mean quadrature); SBC and Geweke, both sizes, cutpoints covered; broken-sampler fixture; full-size cutpoint ESS check | experimental | [#85](https://github.com/l-thomson/thiessen/pull/85) |
| Nominal outcome (label-symmetric multinomial probit; Stone and Gosling, in preparation) | outcome model (model-grade validation) | `outcome` entry `{"nominal": {"categories": ..., "tau": ..., "sample_tau": ..., "tau_shape": ..., "tau_scale": ..., "joint_updates": ...}}` | `addivortes(x, factor)` with three or more levels, `nominal_outcome()` | `Model().fit(X, pd.Categorical(...))`, `nominal()`; `AddiVortesClassifier` | unreleased | known answer (quadrature over tau^2 and the cell values); SBC and Geweke, both sizes, tau^2 covered, with and without the joint update; broken-sampler fixture; simulation recovery; agreement with the probit model at two classes | experimental | [#201](https://github.com/l-thomson/thiessen/pull/201) |
| Student-t outcome | outcome model (model-grade validation) | `outcome` entry `{"student_t": {"df": 4.0}}` or `{"student_t": {"df": [3.0, 6.0, 12.0]}}` | `thiessen_control(outcome = student_t_outcome(df = 4))` | `Model(outcome=student_t(df=4.0))` | 0.3.0 | known answer (marginal t-likelihood quadrature, fixed and grid df); SBC and Geweke, both sizes (fixed df); no acceptance-ratio term, so no broken-sampler fixture | experimental | [#98](https://github.com/l-thomson/thiessen/pull/98) |
| Warm start from a previous fit | initialisation | a fit argument, not a configuration field: `Init` on `fit_chains_with_init` and its censored siblings, `Sampler::start_from`, `Sampler::restore` | `addivortes(x, y, init = fit, init_draw = )` | `Model.fit(X, y, init=fitted, init_draw=)`, `AddiVortesRegressor(warm_start=True)` | 0.3.0 | the transition kernel is unchanged; state round trip, reproducibility and compatibility tests on every model | experimental | [#164](https://github.com/l-thomson/thiessen/pull/164) |
| XAddiVortes fast fit | fit | `XAddiVortesParams`, passed to `Sampler::xaddivortes`, `fit_xaddivortes` and `fit_chains_from_fast`, not a configuration field | `xaddivortes(x, y, params = xaddivortes_params())`, `addivortes(start = "fast", fast = )` | `XAddiVortesRegressor()`, `AddiVortesRegressor(start="fast")`, `Model.fit(start="fast")`, `Sampler.xaddivortes()` | 0.3.0 | regression and cross-binding fixtures; determinism and valid-state property tests; exact trace, Bayes-factor and final-refit unit tests; Friedman 1 accuracy against the evaluated method over four replicates | experimental | [#171](https://github.com/l-thomson/thiessen/pull/171) |
| Laplace outcome | outcome model (model-grade validation) | `outcome` entry `{"laplace": {}}` | `thiessen_control(outcome = laplace_outcome())` | `Model(outcome=laplace())` | 0.3.0 | known answer (marginal Laplace-likelihood quadrature); SBC and Geweke, both sizes; no acceptance-ratio term, so no broken-sampler fixture | experimental | [#99](https://github.com/l-thomson/thiessen/pull/99) |

Columns: the configuration field or variant; the R and Python entry
points that reach it; the first core version carrying the item behind the
feature; calibration status (SBC and Geweke at the two sizes, or the
component conformance tests); experimental or stabilised, with the core
version of stabilisation; the pull request that added the item, its
public record.

## References

- Stone, A. and Gosling, J. P. (2025). AddiVortes: (Bayesian) additive
  Voronoi tessellations. Journal of Computational and Graphical
  Statistics 34(3), 859-871.
