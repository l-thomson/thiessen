# Worked example: diabetes progression

## Introduction

This page fits the Gaussian model of Stone and Gosling (2025) to real
data and follows the steps of the Bayesian workflow (Gelman and others,
2020): fit, check that the chains have converged, check the model
against the data it was fitted to, and then measure its performance on
held-out rows against a linear model.

## The data

`diabetes` holds the data of Efron, Hastie, Johnstone and Tibshirani
(2004): ten baseline measurements on 442 patients with diabetes, and
`y`, a measure of disease progression one year later. The covariates are
age, sex, body mass index, average blood pressure and six blood serum
measurements;
[`?diabetes`](https://l-thomson.github.io/thiessen/r/reference/diabetes.md)
describes each column.

``` r

library(thiessen)
library(bayesplot)
#> This is bayesplot version 1.17.0
#> - Online documentation and vignettes at mc-stan.org/bayesplot
#> - bayesplot theme set to bayesplot::theme_default()
#>    * Does _not_ affect other ggplot2 plots
#>    * See ?bayesplot_theme_set for details on theme setting
library(ggplot2)

str(diabetes)
#> 'data.frame':    442 obs. of  11 variables:
#>  $ age: num  59 48 72 24 50 23 36 66 60 29 ...
#>  $ sex: num  2 1 2 1 1 1 2 2 2 1 ...
#>  $ bmi: num  32.1 21.6 30.5 25.3 23 22.6 22 26.2 32.1 30 ...
#>  $ bp : num  101 87 93 84 101 89 90 114 83 85 ...
#>  $ s1 : num  157 183 156 198 192 139 160 255 179 180 ...
#>  $ s2 : num  93.2 103.2 93.6 131.4 125.4 ...
#>  $ s3 : num  38 70 41 40 52 61 50 56 42 43 ...
#>  $ s4 : num  4 3 4 5 4 2 3 4.55 4 4 ...
#>  $ s5 : num  4.86 3.89 4.67 4.89 4.29 ...
#>  $ s6 : num  87 69 85 89 80 68 82 92 94 88 ...
#>  $ y  : num  151 75 141 206 135 97 138 63 110 310 ...
```

## Training and test rows

Every fourth row is held out as a test row. The rule needs no random
seed, so the Python version of this page holds out the same rows.

``` r

test_rows <- seq(4, nrow(diabetes), by = 4)
train <- diabetes[-test_rows, ]
test <- diabetes[test_rows, ]
```

The model is fitted to 332 rows and evaluated on the other 110.

## Fit and convergence

The fit uses the published configuration, which is the default: 200
tessellations, and four chains of 200 burn-in sweeps and 1000 kept draws
each.

``` r

fit <- addivortes(y ~ ., data = train, seed = 1)
fit
#> AddiVortes fit
#> Call: addivortes(formula = y ~ ., data = train, seed = 1)
#> gaussian model, 332 observations, 10 covariates
#> 200 tessellations, 4000 draws kept after 200 burn-in, thinning 1
#> In-sample RMSE 46.78, seed 1
#> 4 chains, largest R-hat 1.004, smallest effective sample size 1125
```

A fit of two or more chains checks convergence over sigma and over the
mean function at twenty training rows, with the rank-normalised R-hat
and the bulk and tail effective sample sizes of Vehtari and others
(2021). It warns where R-hat exceeds 1.01 or an effective sample size
falls below 400.

``` r

fit$convergence[c("rhat", "ess_bulk", "ess_tail")]
#> $rhat
#> [1] 1.004487
#> 
#> $ess_bulk
#> [1] 1125.353
#> 
#> $ess_tail
#> [1] 2352.615
```

The largest R-hat is 1.004 and the smallest effective sample size is
1125, so the check passes and the fit carries no warning.

## Posterior predictive check

A posterior predictive check compares the observed response with
responses replicated from the fitted model (Gabry and others, 2019).
[`posterior_predict()`](https://mc-stan.org/rstantools/reference/posterior_predict.html)
draws one replicate of the training response per kept draw; the plot
overlays the density of 50 of them on the density of the observed `y`.

``` r

replicates <- posterior_predict(fit)
ppc_dens_overlay(train$y, replicates[sample(nrow(replicates), 50), ])
```

![Density of the observed training response, a dark line skewed to the
right, over the densities of 50 replicated responses, light lines that
are symmetric and extend below
zero.](diabetes_files/figure-html/ppc-1.png)

The check finds a misfit. The observed response is skewed to the right
and never falls below 25, while the Gaussian error makes the replicates
symmetric about the mean function: 1.8 per cent of the replicated values
are negative. The mean function can follow the data, but one symmetric
error distribution cannot follow their skew. The held-out coverage below
shows whether the predictive intervals are still calibrated.

## Held-out performance

The baseline is a linear model on the same covariates, fitted with
[`lm()`](https://rdrr.io/r/stats/lm.html). Each model gives a point
prediction and a central 90 per cent predictive interval for every test
row.

``` r

score <- function(interval, y) {
  c(
    rmse = sqrt(mean((interval[, "fit"] - y)^2)),
    coverage = mean(y >= interval[, "lower"] & y <= interval[, "upper"]),
    width = mean(interval[, "upper"] - interval[, "lower"])
  )
}

addivortes <- predict(fit, test, interval = "prediction", level = 0.9)
linear <- predict(lm(y ~ ., data = train), test,
                  interval = "prediction", level = 0.9)
colnames(linear) <- c("fit", "lower", "upper")

scores <- rbind(thiessen = score(addivortes, test$y),
                lm = score(linear, test$y))
knitr::kable(scores, digits = c(1, 3, 1))
```

|          | rmse | coverage | width |
|:---------|-----:|---------:|------:|
| thiessen | 50.4 |    0.927 | 182.0 |
| lm       | 53.5 |    0.891 | 183.3 |

On the test rows the root mean squared error is 50.4 for the AddiVortes
fit and 53.5 for the linear model. The 90 per cent intervals cover 93
and 89 per cent of the test responses, with mean widths of 182 and
183.3.

## Which covariates the fit uses

[`variable_inclusion()`](https://l-thomson.github.io/thiessen/r/reference/variable_inclusion.md)
gives the share of the active dimensions of the mean tessellations that
falls on each covariate, averaged over the kept draws. It reports where
the ensemble spent its dimensions; it is not a test of which covariates
matter.

``` r

inclusion <- sort(variable_inclusion(fit), decreasing = TRUE)
round(inclusion, 3)
#>   sex   bmi   age    bp    s4    s6    s5    s2    s3    s1 
#> 0.116 0.103 0.102 0.102 0.099 0.098 0.097 0.096 0.094 0.094
```

The shares lie between 0.094 and 0.116, close to the 0.1 of an even
split, so here they separate the covariates weakly.

## Partial dependence

The partial dependence of the prediction on one covariate is the
prediction averaged over the training rows with that covariate set to a
fixed value (Friedman, 2001). Computed for every kept draw, it has a
posterior, so the plot shows its posterior mean and a central 90 per
cent credible band. Body mass index is the covariate shown.

``` r

grid <- seq(min(train$bmi), max(train$bmi), length.out = 20)
dependence <- sapply(grid, function(value) {
  rows <- train
  rows$bmi <- value
  rowMeans(predict(fit, rows, type = "draws"))
})
curve <- data.frame(
  bmi = grid,
  mean = colMeans(dependence),
  lower = apply(dependence, 2, quantile, 0.05),
  upper = apply(dependence, 2, quantile, 0.95)
)
ggplot(curve, aes(bmi, mean)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.2) +
  geom_line() +
  labs(x = "Body mass index", y = "Partial dependence of y")
```

![Partial dependence of predicted disease progression on body mass
index: a line rising with body mass index, with a shaded 90 per cent
credible band around
it.](diabetes_files/figure-html/partial-dependence-1.png)

## References

Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004). Least
angle regression. The Annals of Statistics 32(2), 407-499.
<doi:10.1214/009053604000000067>

Friedman, J. H. (2001). Greedy function approximation: a gradient
boosting machine. The Annals of Statistics 29(5), 1189-1232.
<doi:10.1214/aos/1013203451>

Gabry, J., Simpson, D., Vehtari, A., Betancourt, M. and Gelman, A.
(2019). Visualization in Bayesian workflow. Journal of the Royal
Statistical Society, Series A 182(2), 389-402. <doi:10.1111/rssa.12378>

Gelman, A., Vehtari, A., Simpson, D., Margossian, C. C., Carpenter, B.,
Yao, Y., Kennedy, L., Gabry, J., Bürkner, P.-C. and Modrák, M. (2020).
Bayesian workflow. arXiv:2011.01808

Stone, A. and Gosling, J. P. (2025). AddiVortes: (Bayesian) additive
Voronoi tessellations. Journal of Computational and Graphical Statistics
34(3), 859-871. <doi:10.1080/10618600.2024.2414104>

Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. and Bürkner, P.-C.
(2021). Rank-normalization, folding, and localization: an improved R-hat
for assessing convergence of MCMC. Bayesian Analysis 16(2), 667-718.
<doi:10.1214/20-BA1221>
