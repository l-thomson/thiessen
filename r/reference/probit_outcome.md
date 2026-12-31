# The binary probit outcome family

**\[experimental\]**

## Usage

``` r
probit_outcome(
  offset = NULL,
  offset_sd = 1,
  tau = NULL,
  tau_shape = 2,
  tau_scale = 1,
  joint_updates = TRUE
)
```

## Arguments

- offset:

  A fixed value of the intercept c. `NULL`, the default, samples it.
  `qnorm(mean(y))` is the `binaryOffset` of `BART::pbart()`.

- offset_sd:

  The prior standard deviation of c. Default 1.

- tau:

  A fixed value of tau. `NULL`, the default, samples it. 3 / k is the
  prior of `BART::pbart()`, whose `k` is 2.

- tau_shape, tau_scale:

  The shape and scale of the inverse gamma prior of tau^2, of mean
  `tau_scale / (tau_shape - 1)`. Default 2 and 1.

- joint_updates:

  Whether tau and c also move jointly with the cell values (Liu and
  Sabatti, 2000), for mixing. The posterior is the same either way.
  Default `TRUE`.

## Value

An object of class `c("thiessen_probit", "thiessen_outcome")`.

## Details

Binary AddiVortes (Stone, Ogundimu and Gosling, 2025): P(y = 1 \| x) =
Phi(c + f(x)) with the Albert and Chib (1993) latent augmentation. The
latent scale is fixed at 1 for identification, so a variance ensemble is
not available under this family.

tau is the prior standard deviation of f(x): each cell value has the
prior N(0, tau^2 / m), with tau^2 ~ Inv-Gamma(`tau_shape`, `tau_scale`).
The intercept has the prior c ~ N(0, `offset_sd`^2). Both are sampled,
and `k` of
[`term_params()`](https://l-thomson.github.io/thiessen/r/reference/term_params.md)
is rejected.

## Experimental

This family is compiled only into a core built with its `experimental`
Cargo feature. The constructor exists in every build, so a script naming
the family is portable, but a fit or a validated configuration is
rejected with the condition class `thiessen_requires_feature` unless the
package was installed from source with `THIESSEN_EXPERIMENTAL=1` in the
environment;
[`core_experimental()`](https://l-thomson.github.io/thiessen/r/reference/core_experimental.md)
reports the setting of the build in use. An experimental family sits
outside semantic versioning: its configuration and the values it draws
may change in any release. The table of experimental items and their
status is
[`docs/experimental.md`](https://github.com/l-thomson/thiessen/blob/dev/docs/experimental.md).

## References

Stone, A. J., Ogundimu, E. and Gosling, J. P. (2025). Binary AddiVortes:
(Bayesian) additive Voronoi tessellations for binary classification with
an application to predicting home mortgage application outcomes.
arXiv:2503.21792.
[doi:10.48550/arXiv.2503.21792](https://doi.org/10.48550/arXiv.2503.21792)

Liu, J. S. and Sabatti, C. (2000). Generalised Gibbs sampler and
multigrid Monte Carlo for Bayesian computation. *Biometrika* 87(2),
353-369.
[doi:10.1093/biomet/87.2.353](https://doi.org/10.1093/biomet/87.2.353)

## See also

[`thiessen_control()`](https://l-thomson.github.io/thiessen/r/reference/thiessen_control.md),
[`core_experimental()`](https://l-thomson.github.io/thiessen/r/reference/core_experimental.md)

## Examples

``` r
probit_outcome()
#> probit_outcome(offset_sd = 1, tau_shape = 2, tau_scale = 1, joint_updates = TRUE)
probit_outcome(tau = 1.5)
#> probit_outcome(offset_sd = 1, tau = 1.5, tau_shape = 2, tau_scale = 1, joint_updates = TRUE)
```
