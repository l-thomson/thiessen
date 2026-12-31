# The adaptation of the covariate proposals of Dirichlet AddiVortes

**\[experimental\]**

## Usage

``` r
momentum_params(
  boost = 0.1,
  penalty = 0.08,
  decay = 0.2,
  uniform = NULL,
  adapt = NULL,
  average = NULL
)
```

## Arguments

- boost, penalty:

  The gain and the loss of a covariate. Defaults 0.1 and 0.08.

- decay:

  The factor in (0, 1) nu keeps at each sweep. Default 0.2.

- uniform, adapt, average:

  Numbers of sweeps of the burn-in. `NULL`, the default, is a twentieth
  and three quarters of the burn-in, and two thirds of `adapt`.

## Value

An object of class `"momentum_params"`, for the `momentum` argument of
[`dirichlet_inclusion()`](https://l-thomson.github.io/thiessen/r/reference/dirichlet_inclusion.md).

## Details

Under
[`dirichlet_inclusion()`](https://l-thomson.github.io/thiessen/r/reference/dirichlet_inclusion.md)
the covariate a move brings into a tessellation can be drawn in
proportion to s_i exp(nu_i) in place of the weight s_i, with nu learnt
over the burn-in (Stone and Gosling, in preparation). `uniform` sweeps
propose the covariate uniformly; each of the next `adapt` sweeps adds to
nu_i `boost` times the acceptance probability of a proposal to use
covariate i, `boost` times the rejection probability of a proposal to
drop it and minus `penalty` times the acceptance probability of one,
then multiplies nu by `decay`; nu is then held at its mean over the last
`average` of them.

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

[`dirichlet_inclusion()`](https://l-thomson.github.io/thiessen/r/reference/dirichlet_inclusion.md),
[`core_experimental()`](https://l-thomson.github.io/thiessen/r/reference/core_experimental.md)

## Examples

``` r
dirichlet_inclusion(momentum = momentum_params(boost = 0.6, penalty = 0.5))
#> dirichlet_inclusion(shape = 0.5, rate = 1, momentum = momentum_params(boost = 0.6, penalty = 0.5, decay = 0.2))
```
