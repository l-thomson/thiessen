# The nominal outcome family

**\[experimental\]**

## Usage

``` r
nominal_outcome(
  categories = NULL,
  tau = 1,
  sample_tau = FALSE,
  tau_shape = 2,
  tau_scale = 1,
  joint_updates = TRUE
)
```

## Arguments

- categories:

  Number of classes K, at least 2. `NULL`, the default, is the number of
  levels of the response; a count that differs from it is an error.

- tau:

  The value of tau. Default 1.

- sample_tau:

  Whether tau is sampled in place of the value `tau`. Default `FALSE`.

- tau_shape, tau_scale:

  The shape and scale of the inverse gamma prior of a sampled tau^2.
  Default 2 and 1.

- joint_updates:

  Whether a sampled tau also moves jointly with the cell values, as in
  [`probit_outcome()`](https://l-thomson.github.io/thiessen/r/reference/probit_outcome.md).
  Default `TRUE`.

## Value

An object of class `c("thiessen_nominal", "thiessen_outcome")`.

## Details

The label-symmetric multinomial probit model of Stone and Gosling (in
preparation), for a factor response whose levels have no order. Each
class has a latent utility, normal with unit variance about its mean
G_k(x), and the class of the largest is observed. The K means are the
K - 1 normalised Helmert contrasts of one ensemble whose cells hold
vectors, so the classes share their tessellations and none of them is a
reference: the posterior does not depend on the order of the levels.

Each contrast of a cell has the prior N(0, tau^2 / m), so that tau is
the prior standard deviation of a contrast, and `k` of
[`term_params()`](https://l-thomson.github.io/thiessen/r/reference/term_params.md)
is rejected. At K = 2 the model is
[`probit_outcome()`](https://l-thomson.github.io/thiessen/r/reference/probit_outcome.md)
with `offset = 0`.

[`predict()`](https://rdrr.io/r/stats/predict.html) and
[`fitted()`](https://rdrr.io/r/stats/fitted.values.html) give the class
probabilities, a column for each level, and
[`residuals()`](https://rdrr.io/r/stats/residuals.html) the class
indicators less them.
[`posterior_epred()`](https://mc-stan.org/rstantools/reference/posterior_epred.html),
and [`predict()`](https://rdrr.io/r/stats/predict.html) with
`type = "draws"` or `"latent"`, have the classes as a third dimension. A
variance ensemble, soft membership and the linear basis are not
available under this family.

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

Albert, J. H. and Chib, S. (1993). Bayesian analysis of binary and
polychotomous response data. *Journal of the American Statistical
Association* 88(422), 669-679.
[doi:10.1080/01621459.1993.10476321](https://doi.org/10.1080/01621459.1993.10476321)

## See also

[`probit_outcome()`](https://l-thomson.github.io/thiessen/r/reference/probit_outcome.md),
[`ordinal_outcome()`](https://l-thomson.github.io/thiessen/r/reference/ordinal_outcome.md),
[`thiessen_control()`](https://l-thomson.github.io/thiessen/r/reference/thiessen_control.md),
[`core_experimental()`](https://l-thomson.github.io/thiessen/r/reference/core_experimental.md)

## Examples

``` r
nominal_outcome(categories = 3)
#> nominal_outcome(categories = 3, tau = 1, sample_tau = FALSE, tau_shape = 2, tau_scale = 1, joint_updates = TRUE)
nominal_outcome(sample_tau = TRUE)
#> nominal_outcome(tau = 1, sample_tau = TRUE, tau_shape = 2, tau_scale = 1, joint_updates = TRUE)
```
