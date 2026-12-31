# The sparsity prior of Dirichlet AddiVortes over the covariates

**\[experimental\]**

## Usage

``` r
dirichlet_inclusion(shape = 0.5, rate = 1, momentum = NULL)
```

## Arguments

- shape, rate:

  The shape and the rate of the gamma prior on the concentration alpha.
  Defaults 0.5 and 1.

- momentum:

  The adaptation of the covariate proposals over the burn-in, from
  [`momentum_params()`](https://l-thomson.github.io/thiessen/r/reference/momentum_params.md).
  `NULL`, the default, proposes the incoming covariate in proportion to
  its weight. The posterior is the same either way.

## Value

An object of class
`c("thiessen_dirichlet", "thiessen_inclusion", "thiessen_option")`, for
the `inclusion` argument of
[`structure_params()`](https://l-thomson.github.io/thiessen/r/reference/structure_params.md).

## Details

Dirichlet AddiVortes (Stone and Gosling, in preparation), for many
covariates of which few matter. The weights are a sampled vector s ~
Dirichlet(alpha / p, ..., alpha / p) with alpha ~ Gamma(`shape`,
`rate`), and the covariates of a tessellation that uses d of them are
the first d distinct ones drawn one at a time with weights s. The
sampled weights and concentration alpha are carried by
[`posterior::as_draws_df()`](https://mc-stan.org/posterior/reference/draws_df.html)
as `inclusion_weight[j]` and `concentration`.

The settings of the paper also set `lambda_c = 4` and calibrate the
sigma^2 prior with a Lasso fit, as in the example. The weights can mix
slowly: run several chains and compare them.

The cost of the prior doubles with each covariate a tessellation uses,
so the number used is at most 16, and `omega` at most 6 where the design
has more than 16 columns.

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

## See also

[`structure_params()`](https://l-thomson.github.io/thiessen/r/reference/structure_params.md),
[`momentum_params()`](https://l-thomson.github.io/thiessen/r/reference/momentum_params.md),
[`gaussian_outcome()`](https://l-thomson.github.io/thiessen/r/reference/gaussian_outcome.md),
[`core_experimental()`](https://l-thomson.github.io/thiessen/r/reference/core_experimental.md)

## Examples

``` r
thiessen_control(
  outcome = gaussian_outcome(sigma_hat = "lasso"),
  mean_params = term_params(
    lambda_c = 4,
    structure = structure_params(inclusion = dirichlet_inclusion())
  )
)
#> <thiessen_control>
#>   outcome         gaussian_outcome(nu = 6, q = 0.85, sigma_hat = "lasso")
#>   mean_params     term_params(k = 3, lambda_c = 4, structure = structure_params(inclusion = dirichlet_inclusion(shape = 0.5, rate = 1)))
#>   variance_params none (constant spread)
#>   general_params  general_params(burn_in = 200, draws = 1000, thinning = 1, prior_only = FALSE)
```
