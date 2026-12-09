# Worked example: diabetes progression

This page fits the Gaussian model of Stone and Gosling (2025) to real data
and follows the steps of the Bayesian workflow (Gelman and others, 2020): fit,
check that the chains have converged, check the model against the data it was
fitted to, and then measure its performance on held-out rows against a linear
model. It needs the `sklearn` and `arviz` extras and matplotlib.

## The data

`sklearn.datasets.load_diabetes` returns the data of Efron, Hastie, Johnstone
and Tibshirani (2004): ten baseline measurements on 442 patients with
diabetes, and a measure of disease progression one year later. The covariates
are age, sex, body mass index, average blood pressure and six blood serum
measurements. `scaled=False` gives the values on their original scales.

```python exec="on" source="above" result="text" session="diabetes"
from sklearn.datasets import load_diabetes

data = load_diabetes(scaled=False, as_frame=True)
X, y = data.data, data.target
print(X.describe().loc[["mean", "min", "max"]].round(1).to_string())
```

## Training and test rows

Every fourth row is held out as a test row. The rule needs no random seed, so
the R version of this page holds out the same rows.

```python exec="on" source="above" result="text" session="diabetes"
import numpy as np

test = np.arange(len(X)) % 4 == 3
X_train, X_test = X[~test], X[test]
y_train, y_test = y[~test], y[test]
print(f"training rows: {len(X_train)}, test rows: {len(X_test)}")
```

## Fit and convergence

The fit uses the published configuration, which is the default: 200
tessellations, and four chains of 200 burn-in sweeps and 1000 kept draws
each. `n_threads=4` runs the chains in parallel; the draws do not depend on
it.

A fit of two or more chains checks convergence over sigma and over the mean
function at twenty training rows, with the rank-normalised R-hat and the bulk
and tail effective sample sizes of Vehtari and others (2021). It warns where
R-hat exceeds 1.01 or an effective sample size falls below 400. The block
records the warnings the fit raises, and computes the same diagnostics with
arviz over sigma and over the mean function at every training row.

```python exec="on" source="above" result="text" session="diabetes"
import warnings

import arviz as az
from thiessen import Model

with warnings.catch_warnings(record=True) as raised:
    warnings.simplefilter("always")
    fitted = Model().fit(X_train, y_train, random_state=1, n_threads=4)
posterior = fitted.to_inference_data(X_train, y_train)


def worst(diagnostic, reduce):
    values = [np.ravel(v.values) for v in diagnostic.dataset.data_vars.values()]
    return reduce(np.concatenate(values))


monitored = ["sigma", "mu"]
rhat = worst(az.rhat(posterior, var_names=monitored), np.max)
ess = min(
    worst(az.ess(posterior, var_names=monitored, method=method), np.min)
    for method in ("bulk", "tail")
)
print(f"warnings raised by the fit: {len(raised)}")
print(f"largest R-hat: {rhat:.3f}")
print(f"smallest effective sample size: {ess:.0f}")
```

## Posterior predictive check

A posterior predictive check compares the observed response with responses
replicated from the fitted model (Gabry and others, 2019). The
`posterior_predictive` group of `to_inference_data` holds one replicate of the
training response per kept draw; `arviz.plot_ppc_dist` overlays the density of
50 of them on the density of the observed response.

```python exec="on" source="above" html="on" session="diabetes"
import base64
import io

import matplotlib

matplotlib.use("Agg")


def figure(fig, alt):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f'<img alt="{alt}" src="data:image/svg+xml;base64,{encoded}">'


plot = az.plot_ppc_dist(posterior, num_samples=50, backend="matplotlib")
alt = (
    "Density of the observed training response, a line skewed to the right, "
    "over the densities of 50 replicated responses, lines that are symmetric "
    "and extend below zero."
)
print(figure(plot.get_viz("figure"), alt))
```

```python exec="on" source="above" result="text" session="diabetes"
replicates = posterior["posterior_predictive"]["y"].values
print(f"smallest observed response: {y_train.min():.0f}")
print(f"share of replicated values below zero: {np.mean(replicates < 0):.3f}")
```

The check finds a misfit. The observed response is skewed to the right and
never falls below the value printed above, while the Gaussian error makes the
replicates symmetric about the mean function, and some of them are negative.
The mean function can follow the data, but one symmetric error distribution
cannot follow their skew. The held-out coverage below shows whether the
predictive intervals are still calibrated.

## Held-out performance

The baseline is a linear model on the same covariates, fitted by least
squares with `sklearn.linear_model.LinearRegression`, with the classical
predictive interval of the normal linear model. Each model gives a point
prediction and a central 90 per cent predictive interval for every test row.

```python exec="on" source="above" result="text" session="diabetes"
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression


def score(prediction, lower, upper, truth):
    truth = np.asarray(truth)
    return {
        "rmse": np.sqrt(np.mean((prediction - truth) ** 2)),
        "coverage": np.mean((truth >= lower) & (truth <= upper)),
        "width": np.mean(upper - lower),
    }


interval = fitted.prediction_interval(X_test, level=0.9)
addivortes = score(fitted.predict(X_test), interval[:, 0], interval[:, 1], y_test)

linear = LinearRegression().fit(X_train, y_train)
design = np.column_stack([np.ones(len(X_train)), X_train])
new = np.column_stack([np.ones(len(X_test)), X_test])
residual_df = design.shape[0] - design.shape[1]
s2 = np.sum((y_train - linear.predict(X_train)) ** 2) / residual_df
hat = np.einsum("ij,jk,ik->i", new, np.linalg.inv(design.T @ design), new)
half = stats.t.ppf(0.95, residual_df) * np.sqrt(s2 * (1 + hat))
centre = linear.predict(X_test)
baseline = score(centre, centre - half, centre + half, y_test)

scores = pd.DataFrame({"thiessen": addivortes, "linear": baseline}).T
print(scores.round({"rmse": 1, "coverage": 3, "width": 1}).to_string())
```

## Which covariates the fit uses

`variable_inclusion_proportions()` gives the share of the active dimensions
of the mean tessellations that falls on each covariate, averaged over the kept
draws. It reports where the ensemble spent its dimensions; it is not a test of
which covariates matter.

```python exec="on" source="above" result="text" session="diabetes"
inclusion = pd.Series(fitted.variable_inclusion_proportions(), index=X.columns)
print(inclusion.sort_values(ascending=False).round(3).to_string())
print(f"even split: {1 / len(inclusion):.3f}")
```

## Partial dependence

The partial dependence of the prediction on one covariate is the prediction
averaged over the training rows with that covariate set to a fixed value
(Friedman, 2001). Computed for every kept draw, it has a posterior, so the plot
shows its posterior mean and a central 90 per cent credible band. Body mass
index is the covariate shown. `sklearn.inspection.PartialDependenceDisplay`
gives the posterior mean alone, from the estimators.

```python exec="on" source="above" html="on" session="diabetes"
import matplotlib.pyplot as plt

grid = np.linspace(X_train["bmi"].min(), X_train["bmi"].max(), 20)
dependence = []
for value in grid:
    rows = X_train.assign(bmi=value)
    dependence.append(fitted.predict_draws(rows).mean(axis=1))
dependence = np.column_stack(dependence)
lower, upper = np.quantile(dependence, [0.05, 0.95], axis=0)

fig, ax = plt.subplots(figsize=(7, 4))
ax.fill_between(grid, lower, upper, alpha=0.2, color="grey")
ax.plot(grid, dependence.mean(axis=0), color="black")
ax.set_xlabel("Body mass index")
ax.set_ylabel("Partial dependence of y")
alt = (
    "Partial dependence of predicted disease progression on body mass index: "
    "a line rising with body mass index, with a shaded 90 per cent credible "
    "band around it."
)
print(figure(fig, alt))
plt.close(fig)
```

## References

- Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004). Least angle
  regression. *The Annals of Statistics* 32(2), 407-499.
  doi:10.1214/009053604000000067
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting
  machine. *The Annals of Statistics* 29(5), 1189-1232.
  doi:10.1214/aos/1013203451
- Gabry, J., Simpson, D., Vehtari, A., Betancourt, M. and Gelman, A. (2019).
  Visualization in Bayesian workflow. *Journal of the Royal Statistical
  Society, Series A* 182(2), 389-402. doi:10.1111/rssa.12378
- Gelman, A., Vehtari, A., Simpson, D., Margossian, C. C., Carpenter, B., Yao,
  Y., Kennedy, L., Gabry, J., Bürkner, P.-C. and Modrák, M. (2020). Bayesian
  workflow. arXiv:2011.01808
- Stone, A. J. and Gosling, J. P. (2025). AddiVortes: (Bayesian) additive
  Voronoi tessellations. *Journal of Computational and Graphical Statistics*
  34(3), 859-871. doi:10.1080/10618600.2024.2414104
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. and Bürkner, P.-C.
  (2021). Rank-normalization, folding, and localization: an improved R-hat for
  assessing convergence of MCMC. *Bayesian Analysis* 16(2), 667-718.
  doi:10.1214/20-BA1221
