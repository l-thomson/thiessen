#' Posterior predictions from a fitted model
#'
#' The posterior mean of the response, its draws, the latent mean or the
#' variance, at new rows or the training rows, with an optional credible
#' or predictive interval.
#'
#' @param object An object of class `"thiessen"`.
#' @param newdata New covariates. A fit from a formula or a data frame takes
#'   a data frame, whose columns are matched to the fitted design by name and
#'   type; a fit from a matrix takes a numeric matrix with the fitted
#'   columns. `NULL`, the default, predicts at the training rows.
#' @param type The quantity: `"mean"`, the posterior mean of the response
#'   (the probability under the probit model, the expected category under
#'   the ordinal model, the class probabilities under the nominal model,
#'   f(x) on the log-time scale under the AFT model); `"draws"`, that
#'   quantity for every kept draw; `"latent"`, the latent mean for every
#'   kept draw, f(x), c + f(x) under the probit model, or the mean utility
#'   of each class under the nominal model; `"variance"`, the variance of y
#'   given f for every kept draw; `"probs"`, under the ordinal and nominal
#'   models only, the posterior-mean probability of each category, the
#'   `MASS::polr` name.
#' @param interval `"none"`, the default; `"credible"` for the interval of
#'   the posterior mean; `"prediction"` for the posterior predictive
#'   interval. Only with `type = "mean"`.
#' @param level The mass of a central interval. Default 0.95.
#' @param threads The number of threads, a whole number; `NULL`, the
#'   default, is the count the fit was made with.
#' @param ... Ignored.
#'
#' @details The rows of `newdata` are split over `threads` threads, each
#'   chunk evaluated on a thread of its own; the values do not depend on
#'   the count.
#'
#' @return For `type = "mean"` and `interval = "none"`, a numeric vector of
#'   length `nrow(newdata)`; with an interval, a matrix of that many rows
#'   with columns `fit`, `lower` and `upper`. For `type = "probs"`, a
#'   matrix of one row per row of `newdata` and one column per category,
#'   named by the levels of the response. For the other types, a matrix
#'   of one row per kept draw and one column per row of `newdata`.
#'
#'   Under the nominal model each of these has a further dimension for the
#'   classes, named by the levels, after that of the rows: `type = "mean"`
#'   is the matrix of `type = "probs"`, with an interval an array of rows by
#'   classes by `fit`, `lower` and `upper`, and `"draws"` and `"latent"` are
#'   arrays of draws by rows by classes.
#'
#' @examples
#' n <- 60
#' x <- cbind(seq(0, 1, length.out = n), rep(c(0, 0.5), length.out = n))
#' y <- 2 * (x[, 1] - 0.5)^2 + 0.5 * x[, 2]
#' control <- thiessen_control(
#'   tessellations = 10,
#'   general_params = general_params(burn_in = 20, draws = 40)
#' )
#' fit <- addivortes(x, y, control, seed = 1)
#' head(predict(fit))
#' head(predict(fit, interval = "credible"))
#' @importFrom stats predict
#' @export
predict.thiessen <- function(object, newdata = NULL,
                             type = c("mean", "draws", "latent", "variance",
                                      "probs"),
                             interval = c("none", "credible", "prediction"),
                             level = 0.95, threads = NULL, ...) {
  type <- match.arg(type)
  interval <- match.arg(interval)
  design <- predict_design(object, newdata)
  threads <- if (is.null(threads)) {
    fit_threads(object)
  } else {
    resolve_threads(threads)
  }
  if (interval != "none" && type != "mean") {
    thiessen_abort("An interval is available for `type = \"mean\"` only.")
  }
  check_probability(level)
  state <- fit_state(object)
  core_state_set_threads(state, threads)
  if (type == "probs") {
    probs <- core_call(core_predict_probs(state, design))
    colnames(probs) <- object$response$levels
    return(probs)
  }
  classes <- class_levels(object)
  if (type != "mean") {
    draws <- core_call(core_predict_draws(state, design, type))
    return(draws_by_class(draws, classes))
  }
  if (interval == "none") {
    return(rows_by_class(core_call(core_predict(state, design)), classes))
  }
  out <- core_call(core_predict_interval(state, design, interval, level))
  colnames(out) <- c("fit", "lower", "upper")
  if (is.null(classes)) {
    return(out)
  }
  out <- array(out, c(length(classes), nrow(design), 3L),
               list(classes, NULL, colnames(out)))
  aperm(out, c(2L, 1L, 3L))
}

#' The classes a fit has a value for at each row
#'
#' @param object An object of class `"thiessen"`.
#' @return The levels of the response under the nominal model, `NULL` under
#'   the models with one value for each row.
#' @noRd
class_levels <- function(object) {
  if (inherits(object$control$outcome, "thiessen_nominal")) {
    object$response$levels
  }
}

#' Values of each row as a matrix of rows by classes
#'
#' @param values The core's values, the classes of each row in turn.
#' @param classes The class names, or `NULL`.
#' @return `values` where `classes` is `NULL`, otherwise a matrix.
#' @noRd
rows_by_class <- function(values, classes) {
  if (is.null(classes)) {
    return(values)
  }
  matrix(values, ncol = length(classes), byrow = TRUE,
         dimnames = list(NULL, classes))
}

#' Draws of each row as an array of draws by rows by classes
#'
#' @param draws The core's draws, one row per draw, its columns the classes
#'   of each row in turn.
#' @param classes The class names, or `NULL`.
#' @return `draws` where `classes` is `NULL`, otherwise an array.
#' @noRd
draws_by_class <- function(draws, classes) {
  if (is.null(classes)) {
    return(draws)
  }
  n_rows <- ncol(draws) / length(classes)
  out <- array(draws, c(nrow(draws), length(classes), n_rows),
               list(NULL, classes, NULL))
  aperm(out, c(1L, 3L, 2L))
}

#' Residual standard deviation of a fitted model
#'
#' The `stats` generic `sigma()` for a fit: the posterior mean of the
#' residual scale.
#'
#' @param object An object of class `"thiessen"`.
#' @param ... Ignored.
#'
#' @return A single number: the posterior mean of sigma under a model with
#'   a global residual scale (the Gaussian, tobit, AFT, interval-censored,
#'   Student-t and Laplace models; under the last two the scale of the t
#'   or Laplace errors), and 1 under the probit, ordinal and nominal models,
#'   whose latent scale is fixed. The heteroscedastic model has no single
#'   residual scale; use `predict(type = "variance")`.
#'
#' @examples
#' n <- 60
#' x <- cbind(seq(0, 1, length.out = n), rep(c(0, 0.5), length.out = n))
#' y <- 2 * (x[, 1] - 0.5)^2 + 0.5 * x[, 2]
#' control <- thiessen_control(
#'   tessellations = 10,
#'   general_params = general_params(burn_in = 20, draws = 40)
#' )
#' sigma(addivortes(x, y, control, seed = 1))
#' @importFrom stats sigma
#' @export
sigma.thiessen <- function(object, ...) {
  residual_scale(object$control$outcome, object)
}

#' The single residual scale of a fit under its outcome family
#'
#' @param outcome The fit's outcome family, an object of class
#'   `"thiessen_outcome"`.
#' @param object An object of class `"thiessen"`.
#' @return A single number.
#' @noRd
residual_scale <- function(outcome, object) {
  UseMethod("residual_scale")
}

#' @export
residual_scale.default <- function(outcome, object) {
  draws <- core_call(core_sigma(fit_state(object)))
  if (length(draws) == 0L) {
    thiessen_abort(paste0(
      "The ", object$model, " model has no single residual scale; ",
      "use `predict(type = \"variance\")`."
    ))
  }
  mean(draws)
}

#' @export
residual_scale.thiessen_probit <- function(outcome, object) {
  1
}

#' @export
residual_scale.thiessen_ordinal <- function(outcome, object) {
  1
}

#' @export
residual_scale.thiessen_nominal <- function(outcome, object) {
  1
}

#' Fitted values, residuals and observation count of a fitted model
#'
#' The `stats` generics `fitted()`, `residuals()` and `nobs()` for a fit,
#' on the scale of the response.
#'
#' @param object An object of class `"thiessen"`.
#' @param ... Ignored.
#'
#' @return For `fitted()` and `residuals()`, a numeric vector of length
#'   `nobs(object)`: the posterior mean of the response at each training row,
#'   and the response less that mean. Under the nominal model, matrices with
#'   a column for each class: its probability, and its indicator less that
#'   probability. For `nobs()`, the number of observations.
#'
#' @examples
#' n <- 60
#' x <- cbind(seq(0, 1, length.out = n), rep(c(0, 0.5), length.out = n))
#' y <- 2 * (x[, 1] - 0.5)^2 + 0.5 * x[, 2]
#' control <- thiessen_control(
#'   tessellations = 10,
#'   general_params = general_params(burn_in = 20, draws = 40)
#' )
#' fit <- addivortes(x, y, control, seed = 1)
#' nobs(fit)
#' head(residuals(fit))
#' @importFrom stats fitted
#' @export
fitted.thiessen <- function(object, ...) {
  object$fitted.values
}

#' @rdname fitted.thiessen
#' @importFrom stats residuals
#' @export
residuals.thiessen <- function(object, ...) {
  object$residuals
}

#' @rdname fitted.thiessen
#' @importFrom stats nobs
#' @export
nobs.thiessen <- function(object, ...) {
  length(object$y)
}

#' Print a fitted model
#'
#' Prints the call, the model and its dimensions, the sweep schedule, the
#' in-sample error, the seed and the convergence check.
#'
#' @param x An object of class `"thiessen"`.
#' @param ... Ignored.
#' @return `x`, invisibly.
#' @examples
#' n <- 60
#' x <- cbind(seq(0, 1, length.out = n), rep(c(0, 0.5), length.out = n))
#' y <- 2 * (x[, 1] - 0.5)^2 + 0.5 * x[, 2]
#' control <- thiessen_control(
#'   tessellations = 10,
#'   general_params = general_params(burn_in = 20, draws = 40)
#' )
#' print(addivortes(x, y, control, seed = 1))
#' @export
print.thiessen <- function(x, ...) {
  cat("AddiVortes fit\n")
  cat("Call: ", paste(deparse(x$call), collapse = " "), "\n", sep = "")
  cat(sprintf(
    "%s model, %d observations, %d covariates\n",
    x$model, nobs(x), x$n_features
  ))
  cat(sprintf(
    "%d tessellations, %d draws kept after %d burn-in, thinning %d\n",
    x$control$mean_params$tessellations, x$n_draws,
    x$control$general_params$burn_in, x$control$general_params$thinning
  ))
  cat(sprintf("In-sample RMSE %.4g, seed %.0f\n", x$in_sample_rmse, x$seed))
  cat(convergence_line(x), "\n", sep = "")
  message <- convergence_message(x$convergence)
  if (!is.null(message)) {
    cat("Warning: ", message, "\n", sep = "")
  }
  invisible(x)
}

#' Summarise a fitted model
#'
#' Collects the model, the schedule, the in-sample error, residual and
#' sigma quantiles and the convergence diagnostics of a fit.
#'
#' @param object An object of class `"thiessen"`.
#' @param ... Ignored.
#'
#' @return An object of class `"summary.thiessen"`: a list of the model, the
#'   dimensions of the fit, the sweep schedule, the in-sample root mean
#'   squared error, the quantiles of the residuals, the quantiles of the
#'   posterior draws of sigma where the model has one, and the convergence
#'   diagnostics where two or more chains ran.
#'
#' @examples
#' n <- 60
#' x <- cbind(seq(0, 1, length.out = n), rep(c(0, 0.5), length.out = n))
#' y <- 2 * (x[, 1] - 0.5)^2 + 0.5 * x[, 2]
#' control <- thiessen_control(
#'   tessellations = 10,
#'   general_params = general_params(burn_in = 20, draws = 40)
#' )
#' summary(addivortes(x, y, control, seed = 1))
#' @importFrom stats quantile
#' @export
summary.thiessen <- function(object, ...) {
  probs <- c(0.025, 0.25, 0.5, 0.75, 0.975)
  draws <- core_call(core_sigma(fit_state(object)))
  structure(
    list(
      call = object$call,
      model = object$model,
      nobs = nobs(object),
      n_features = object$n_features,
      control = object$control,
      n_chains = object$n_chains,
      n_draws = object$n_draws,
      convergence = object$convergence,
      in_sample_rmse = object$in_sample_rmse,
      residuals = quantile(object$residuals, probs),
      sigma = if (length(draws) > 0L) quantile(draws, probs) else NULL,
      warnings = object$warnings
    ),
    class = "summary.thiessen"
  )
}

#' @param x An object of class `"summary.thiessen"`.
#' @return `x`, invisibly.
#' @rdname summary.thiessen
#' @export
print.summary.thiessen <- function(x, ...) {
  cat("AddiVortes fit\n")
  cat("Call: ", paste(deparse(x$call), collapse = " "), "\n", sep = "")
  cat(sprintf(
    "%s model, %d observations, %d covariates\n",
    x$model, x$nobs, x$n_features
  ))
  cat(sprintf(
    "%d tessellations, %d draws kept after %d burn-in, thinning %d\n",
    x$control$mean_params$tessellations, x$n_draws,
    x$control$general_params$burn_in, x$control$general_params$thinning
  ))
  cat("\nResiduals:\n")
  print(x$residuals)
  if (!is.null(x$sigma)) {
    cat("\nsigma:\n")
    print(x$sigma)
  }
  cat(sprintf("\nIn-sample RMSE %.4g\n", x$in_sample_rmse))
  cat(convergence_line(x), "\n", sep = "")
  message <- convergence_message(x$convergence)
  if (!is.null(message)) {
    cat("Warning: ", message, "\n", sep = "")
  }
  for (warning in x$warnings) {
    cat("Warning: ", warning, "\n", sep = "")
  }
  invisible(x)
}
