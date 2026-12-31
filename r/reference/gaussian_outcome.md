# The Gaussian outcome family

The Gaussian observation model of Stone and Gosling (2025): one sigma^2
drawn per sweep. Attaching a variance ensemble
(`variance_params = term_params(tessellations = ...)` with a positive
count) makes the model heteroscedastic, so the residual variance varies
with x.

## Usage

``` r
gaussian_outcome(nu = 6, q = 0.85, sigma_hat = NULL)
```

## Arguments

- nu:

  Degrees of freedom nu of the sigma^2 prior, sigma^2 ~ nu lambda /
  chi^2_nu. Default 6. A variance ensemble requires nu \> 2.

- q:

  Calibration quantile q of the sigma^2 prior, Pr(sigma \< sigma_hat)
  = q. Default 0.85.

- sigma_hat:

  The estimate the sigma^2 prior is calibrated to: `"least_squares"`,
  the residual standard deviation of a least-squares fit, or the
  standard deviation of y where there are not enough rows for one; or
  `"lasso"`, the ten-fold cross-validated root mean squared error of a
  Lasso fit at its best penalty, for designs with more columns than
  rows. The second is compiled only into a core built with its
  `experimental` feature (see
  [experimental_outcomes](https://l-thomson.github.io/thiessen/r/reference/experimental_outcomes.md)
  for the policy). `NULL`, the default, is `"least_squares"`.

## Value

An object of class `c("thiessen_gaussian", "thiessen_outcome")`.

## See also

[`thiessen_control()`](https://l-thomson.github.io/thiessen/r/reference/thiessen_control.md)

## Examples

``` r
gaussian_outcome(nu = 3)
#> gaussian_outcome(nu = 3, q = 0.85)
```
