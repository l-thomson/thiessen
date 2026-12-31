//! The Dirichlet inclusion prior,
//! [`Inclusion::Dirichlet`](crate::Inclusion::Dirichlet): Dirichlet
//! AddiVortes (Stone and Gosling, in preparation), for many covariates of
//! which few matter. It replaces the uniform prior on the covariates of a
//! tessellation under any observation model:
//!
//! ```text
//! d_j - 1       ~ Binomial(p - 1, omega / p),
//! D_j | d_j, s  = the first d_j distinct covariates drawn one at a time with weights s,
//! s | alpha     ~ Dirichlet(alpha / p, ..., alpha / p),
//! alpha         ~ Gamma(shape, rate).
//! ```
//!
//! The subset D_j does not record the order of the draws, so its
//! probability is a sum over orders,
//!
//! ```text
//! F(D; s) = sum over orders (i_1, ..., i_d) of D of prod_t s_{i_t} / (1 - s_{i_1} - ... - s_{i_{t-1}}),
//! ```
//!
//! which is computed by a recursion over the 2^d subsets of D. The weights
//! are shared by every tessellation, those of a variance ensemble included.
//!
//! # Structural moves
//!
//! The covariate a move brings in is drawn from those outside D in
//! proportion to its weight, the one it takes out uniformly from D. With
//! q(i | D) the probability of drawing i, the log acceptance ratios of the
//! uniform prior gain
//!
//! ```text
//! add i:             ln F(D + i) - ln F(D) - ln q(i | D) - ln(d + 1),
//! remove i:          the negative of the ratio for adding i to D - i,
//! swap i out, k in:  ln F(D') - ln F(D) + ln q(i | D') - ln q(k | D).
//! ```
//!
//! # Updates of s and alpha
//!
//! After each sweep, under an augmentation with the covariates' arrival
//! times. Let covariate i arrive at rate gamma_i = s_i G, G ~ Gamma(alpha, 1)
//! independent of s, so that gamma_i ~ Gamma(alpha / p, 1) independently.
//! The first d arrivals have the probability F(D; s), and given the arrival
//! times in every tessellation
//!
//! ```text
//! gamma_i | rest ~ Gamma(alpha / p + n_i, 1 + X_i),   s = gamma / sum_i gamma_i,
//! ```
//!
//! n_i the number of tessellations using i and X_i the total time i was at
//! risk (Caron and Doucet 2012, for the Plackett-Luce model). alpha is
//! updated before s, by a random walk on ln alpha with the gamma_i
//! integrated out. s starts at 1 / p and alpha at 1.
//!
//! The posterior is that of the geometric-multinomial augmentation of the
//! paper.
//!
//! # Adapted proposals
//!
//! [`MomentumParams`](crate::MomentumParams) adapts the proposals over
//! the burn-in. The incoming covariate is drawn with probability
//! proportional to s_i exp(nu_i), nu a momentum that starts at 0 and that
//! each adapting sweep replaces by
//!
//! ```text
//! nu_i <- decay (nu_i + Delta_i),
//! Delta_i = sum of boost A                          over the proposals to bring i in,
//!           sum of boost (1 - A) - penalty A        over the proposals to take i out,
//! ```
//!
//! A the acceptance probability of the proposal. The first `uniform` sweeps
//! propose uniformly, `adapt` sweeps adapt, and nu is then fixed at its mean
//! over the last `average` of those. The proposals enter q above and leave
//! the posterior as it is. Every kept draw comes from the fixed kernel: a
//! draw kept before the schedule ends it.
//!
//! # Settings
//!
//! [`Config::sparse`](crate::Config::sparse) holds those of the paper:
//! alpha ~ Gamma(0.5, 1), omega = 1.5, lambda_c = 4, m = 200, nu = 6,
//! q = 0.85, and a Lasso estimate of sigma in the sigma^2 prior
//! ([`SigmaHat::Lasso`](crate::SigmaHat::Lasso)). At the paper's burn-in of
//! 100,000 the default schedule of
//! [`MomentumParams`](crate::MomentumParams) is 5,000, 75,000 and 50,000
//! sweeps. The weights can mix slowly: run several chains and compare them.
//!
//! # Restrictions
//!
//! The cost of F doubles with each dimension, so the prior on d is
//! truncated at 16, and where p is above 16 omega is at most 6, at which
//! the truncation removes less than 0.001 of the prior.
//!
//! # Fitted model
//!
//! [`Fitted::inclusion_weight_draws`](crate::Fitted::inclusion_weight_draws)
//! holds the draws of s and
//! [`Fitted::concentration_draws`](crate::Fitted::concentration_draws) those
//! of alpha.
//! [`Fitted::variable_inclusion_proportions`](crate::Fitted::variable_inclusion_proportions)
//! is the share of the active dimensions that fall on a covariate.
//!
//! # References
//!
//! - Caron, F. and Doucet, A. (2012). Efficient Bayesian inference for
//!   generalized Bradley-Terry models. Journal of Computational and
//!   Graphical Statistics 21(1), 174-196.
//! - Linero, A. R. (2018). Bayesian regression trees for high-dimensional
//!   prediction and variable selection. Journal of the American Statistical
//!   Association 113(522), 626-636.
