//! The Dirichlet inclusion prior (Stone and Gosling, in preparation):
//!
//! ```text
//! s ~ Dirichlet(alpha / p, ..., alpha / p),   alpha ~ Gamma(a, b),
//! ```
//!
//! b a rate, with the subset law of [`crate::sequential`] given s.
//!
//! F(D; s) is not a monomial in s, so s is updated under an augmentation.
//! With gamma_i = s_i G, G ~ Gamma(alpha, 1) independent of s, the prior is
//! gamma_i ~ Gamma(alpha / p, 1) independently, and the members of a
//! subset are the first arrivals at rates gamma_i. Given the arrival times
//! of every tessellation's members,
//!
//! ```text
//! gamma_i | rest ~ Gamma(alpha / p + n_i, 1 + X_i),
//! ```
//!
//! n_i being the number of subsets holding i and X_i the time i was at
//! risk: its arrival time in a subset that holds it, the last arrival's in
//! one that does not (Caron and Doucet 2012, for the Plackett-Luce model).
//! The posterior is that of the geometric-multinomial augmentation of the
//! paper.
//!
//! alpha is updated first, by a random walk on ln alpha with the gamma_i
//! integrated out, then s given the alpha in force.
//!
//! # References
//!
//! - Caron, F. and Doucet, A. (2012). Efficient Bayesian inference for
//!   generalized Bradley-Terry models. Journal of Computational and
//!   Graphical Statistics 21(1), 174-196.

use crate::maths;
use crate::rng::{self, Rng};
use crate::sequential::{ln_add_exp, ln_sum_exp, Weights};

/// The standard deviation of the proposal on ln alpha.
const CONCENTRATION_STEP: f64 = 0.5;

/// Times whose logarithm is above this are added on the log scale.
const LARGE_LN: f64 = 600.0;

/// The sampled state of the prior, s and alpha, with its hyperparameters.
#[derive(Debug, Clone)]
pub(crate) struct Dirichlet {
    shape: f64,
    rate: f64,
    weights: Weights,
    concentration: f64,
}

impl Dirichlet {
    /// s at 1 / p and alpha at 1. The structural moves pick columns in
    /// proportion to s, and a prior draw of s puts most columns out of
    /// their reach.
    pub(crate) fn new(shape: f64, rate: f64, p: usize) -> Self {
        Self {
            shape,
            rate,
            weights: Weights::uniform(p),
            concentration: 1.0,
        }
    }

    pub(crate) fn weights(&self) -> &Weights {
        &self.weights
    }

    pub(crate) fn concentration(&self) -> f64 {
        self.concentration
    }

    /// Replace the state. A weight of 0, which a stored state holds where
    /// the weight is below the smallest positive `f64`, is taken as that
    /// value; the first update redraws it.
    pub(crate) fn set(&mut self, weights: &[f64], concentration: f64) {
        let ln = weights
            .iter()
            .map(|&w| maths::ln(w.max(f64::MIN_POSITIVE)))
            .collect();
        self.weights = Weights::new(ln);
        self.concentration = concentration;
    }

    /// alpha, then s, given the subsets of the ensemble. Draw order: each
    /// subset's order and waits; the gamma and the uniform of G; the
    /// normal and the uniform of alpha; a gamma and a uniform per column.
    pub(crate) fn update<'a>(
        &mut self,
        subsets: impl Iterator<Item = &'a [usize]>,
        rng: &mut Rng,
        #[cfg(test)] breakage: crate::broken::Breakage,
    ) {
        let p = self.weights.len();
        // A subset of every column has probability 1 whatever s is.
        let arrivals: Vec<Vec<(usize, f64)>> = subsets
            .filter(|dims| dims.len() < p)
            .map(|dims| self.weights.draw_arrivals(dims, rng))
            .collect();
        let exposures = Exposures::new(&arrivals, p);
        let ln_total = ln_gamma(self.concentration, rng);
        let at_risk = |ln_time: f64| ln_add_exp(0.0, ln_time - ln_total);
        let ln_rates: Vec<f64> = exposures.ln_used.iter().map(|&v| at_risk(v)).collect();
        let ln_rate_unused = at_risk(exposures.ln_unused);
        #[cfg(test)]
        let ln_rates = match breakage {
            crate::broken::Breakage::DroppedArrivalTimes => vec![ln_rate_unused; ln_rates.len()],
            _ => ln_rates,
        };

        let used = &exposures.used;
        let unused = (p - used.len()) as f64;
        let ln_target = |alpha: f64| {
            let share = alpha / p as f64;
            let columns: f64 = used
                .iter()
                .zip(&ln_rates)
                .map(|(&(_, n), &ln_rate)| {
                    maths::lgamma(share + n) - maths::lgamma(share) - share * ln_rate
                })
                .sum();
            columns - unused * share * ln_rate_unused + self.shape * maths::ln(alpha)
                - self.rate * alpha
        };
        let step = CONCENTRATION_STEP * rng::standard_normal(rng);
        let proposed = self.concentration * maths::exp(step);
        let log_alpha = ln_target(proposed) - ln_target(self.concentration);
        if maths::ln(rng::uniform(rng)) < log_alpha {
            self.concentration = proposed;
        }

        let share = self.concentration / p as f64;
        let mut shapes = vec![share; p];
        let mut ln_rate = vec![ln_rate_unused; p];
        for (&(col, n), &used_rate) in used.iter().zip(&ln_rates) {
            shapes[col] += n;
            ln_rate[col] = used_rate;
        }
        let ln = shapes
            .iter()
            .zip(&ln_rate)
            .map(|(&shape, &ln_rate)| ln_gamma(shape, rng) - ln_rate)
            .collect();
        self.weights = Weights::new(ln);
    }
}

/// ln of a Gamma(shape, 1) draw, which for a small shape is far below the
/// smallest positive `f64`: the product of a Gamma(shape + 1, 1) and
/// U^(1 / shape).
fn ln_gamma(shape: f64, rng: &mut Rng) -> f64 {
    let boosted = maths::ln(rng::gamma(shape + 1.0, 1.0, rng));
    boosted + maths::ln(1.0 - rng::uniform(rng)) / shape
}

/// The time each column was at risk over the subsets, on the scale of s.
struct Exposures {
    /// Each column in some subset, with the number of subsets holding it.
    used: Vec<(usize, f64)>,
    /// ln X_i of each used column.
    ln_used: Vec<f64>,
    /// ln X_i shared by the columns in no subset.
    ln_unused: f64,
}

impl Exposures {
    fn new(arrivals: &[Vec<(usize, f64)>], p: usize) -> Self {
        let mut position = vec![usize::MAX; p];
        let mut used: Vec<(usize, f64)> = Vec::new();
        for &(col, _) in arrivals.iter().flatten() {
            if position[col] == usize::MAX {
                position[col] = used.len();
                used.push((col, 0.0));
            }
            used[position[col]].1 += 1.0;
        }
        let last = |subset: &[(usize, f64)]| subset[subset.len() - 1].1;
        let latest = arrivals.iter().map(|subset| last(subset));
        let ln_unused = ln_sum_exp(latest.clone());

        let ln_used = if latest.fold(f64::NEG_INFINITY, f64::max) < LARGE_LN {
            let mut sums = vec![0.0; used.len()];
            for subset in arrivals {
                let end = maths::exp(last(subset));
                let before: Vec<f64> = subset.iter().map(|&(col, _)| sums[position[col]]).collect();
                sums.iter_mut().for_each(|sum| *sum += end);
                for (&(col, ln_time), before) in subset.iter().zip(before) {
                    sums[position[col]] = before + maths::exp(ln_time);
                }
            }
            sums.into_iter().map(maths::ln).collect()
        } else {
            used.iter()
                .map(|&(col, _)| {
                    ln_sum_exp(arrivals.iter().map(|subset| {
                        let own = subset.iter().find(|&&(member, _)| member == col);
                        own.map_or_else(|| last(subset), |&(_, ln_time)| ln_time)
                    }))
                })
                .collect()
        };
        Self {
            used,
            ln_used,
            ln_unused,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::broken::Breakage;
    use crate::rng::chain_rng;

    fn update(state: &mut Dirichlet, subsets: &[Vec<usize>], rng: &mut Rng) {
        state.update(subsets.iter().map(Vec::as_slice), rng, Breakage::None);
    }

    /// The first `d` distinct columns drawn one at a time.
    fn draw_subset(weights: &Weights, d: usize, rng: &mut Rng) -> Vec<usize> {
        let mut dims = Vec::new();
        for _ in 0..d {
            dims.push(weights.draw_outside(&dims, rng));
        }
        dims
    }

    /// A draw of alpha and s from the prior and of the subsets given s,
    /// then updates of alpha and s given the subsets, leave the prior:
    /// Gamma(a, b) for alpha, Gamma(alpha, 1) times s_1 a Gamma(alpha / p, 1).
    /// Each replicate is independent, so a state the chain is slow to leave
    /// does not blur the test.
    #[test]
    fn the_updates_keep_the_prior() {
        let p = 5;
        for (seed, shape, rate, sizes) in [
            (1, 2.0, 2.0, vec![1, 2, 3, 2]),
            (2, 0.5, 1.0, vec![2, 3, 1]),
            (3, 0.5, 1.0, vec![2]),
            (4, 3.0, 1.0, vec![4, 5, 2]),
        ] {
            let mut rng = chain_rng(seed);
            let n = 20_000;
            // Means of ln alpha, alpha, the largest weight and s_1^2, before
            // and after.
            let mut change = [0.0; 4];
            let mut square = [0.0; 4];
            for _ in 0..n {
                let mut state = Dirichlet::new(shape, rate, p);
                state.concentration = rng::gamma(shape, 1.0 / rate, &mut rng);
                let share = state.concentration / p as f64;
                state.weights = Weights::new((0..p).map(|_| ln_gamma(share, &mut rng)).collect());
                let before = summary(&state);
                let subsets: Vec<_> = sizes
                    .iter()
                    .map(|&d| draw_subset(state.weights(), d, &mut rng))
                    .collect();
                for _ in 0..3 {
                    update(&mut state, &subsets, &mut rng);
                }
                for (k, (after, before)) in summary(&state).iter().zip(before).enumerate() {
                    change[k] += (after - before) / n as f64;
                    square[k] += (after - before).powi(2) / n as f64;
                }
            }
            for (k, (change, square)) in change.iter().zip(square).enumerate() {
                let z = change / (square / n as f64).sqrt();
                assert!(
                    z.abs() < 4.0,
                    "({shape}, {rate}) {sizes:?}, statistic {k}: z = {z}"
                );
            }
        }
    }

    fn summary(state: &Dirichlet) -> [f64; 4] {
        let s = state.weights().values();
        [
            maths::ln(state.concentration()),
            state.concentration(),
            s.iter().copied().fold(0.0, f64::max),
            s[0] * s[0],
        ]
    }

    /// The geometric-multinomial augmentation: before each draw after the
    /// first, a Geometric(W_t) number of repeats of the columns already drawn, each
    /// a column in proportion to its weight.
    fn update_by_repeats(state: &mut Dirichlet, subsets: &[Vec<usize>], rng: &mut Rng) {
        let p = state.weights.len();
        let s = state.weights.values().to_vec();
        let mut counts = vec![0.0_f64; p];
        for dims in subsets {
            let mut drawn: Vec<usize> = Vec::new();
            for (col, _) in state.weights.draw_arrivals(dims, rng) {
                counts[col] += 1.0;
                let held: f64 = drawn.iter().map(|&i| s[i]).sum();
                while rng::uniform(rng) < held {
                    let mut target = rng::uniform(rng) * held;
                    let repeat = drawn.iter().find(|&&i| {
                        target -= s[i];
                        target < 0.0
                    });
                    counts[*repeat.unwrap_or(&drawn[0])] += 1.0;
                }
                drawn.push(col);
            }
        }
        let total: f64 = counts.iter().sum();
        let ln_target = |alpha: f64| {
            let share = alpha / p as f64;
            let columns: f64 = counts
                .iter()
                .map(|n| maths::lgamma(share + n) - maths::lgamma(share))
                .sum();
            columns + maths::lgamma(alpha) - maths::lgamma(alpha + total)
                + state.shape * maths::ln(alpha)
                - state.rate * alpha
        };
        let proposed =
            state.concentration * maths::exp(CONCENTRATION_STEP * rng::standard_normal(rng));
        if maths::ln(rng::uniform(rng)) < ln_target(proposed) - ln_target(state.concentration) {
            state.concentration = proposed;
        }
        let share = state.concentration / p as f64;
        state.weights = Weights::new(counts.iter().map(|n| ln_gamma(share + n, rng)).collect());
    }

    #[test]
    fn the_arrival_times_and_the_repeats_share_a_posterior() {
        let subsets = vec![vec![0, 1], vec![1], vec![0, 1, 2], vec![0], vec![3, 0]];
        type Update = fn(&mut Dirichlet, &[Vec<usize>], &mut Rng);
        let means = |scheme: Update, seed: u64| {
            let mut rng = chain_rng(seed);
            let mut state = Dirichlet::new(4.0, 1.0, 6);
            let n = 100_000;
            let mut means = [0.0; 5];
            for _ in 0..n {
                scheme(&mut state, &subsets, &mut rng);
                let s = state.weights().values();
                let values = [
                    maths::ln(state.concentration()),
                    s[0],
                    s[1],
                    s[2],
                    s[4] + s[5],
                ];
                for (mean, value) in means.iter_mut().zip(values) {
                    *mean += value / n as f64;
                }
            }
            means
        };
        let arrivals = means(update, 5);
        let repeats = means(update_by_repeats, 6);
        for (a, b) in arrivals.iter().zip(repeats) {
            assert!((a - b).abs() < 0.01, "{arrivals:?} against {repeats:?}");
        }
    }

    /// The posterior of (s, alpha) given subsets of three columns, against
    /// its density on a grid of ln s_1/s_0, ln s_2/s_0 and ln alpha.
    /// Column 0 is in every subset, so only the prior keeps the weight of
    /// the other two off zero.
    #[test]
    fn the_posterior_matches_its_density() {
        let subsets = vec![vec![0, 1], vec![1, 0], vec![0], vec![2, 0], vec![0]];
        let (shape, rate) = (2.0, 2.0);
        let logistic = |v: f64| 1.0 / (1.0 + libm::exp(-v));
        // Smooth in the coordinates of the grid.
        let statistics = |s: &[f64], ln_rest: f64, alpha: f64| {
            [
                logistic(ln_rest + 3.0),
                logistic(ln_rest + 10.0),
                s[1] / (s[1] + s[2]),
                alpha / (1.0 + alpha),
            ]
        };

        let alphas: Vec<(f64, f64)> = (-12..5)
            .map(|k| {
                let alpha = libm::exp(0.5 * f64::from(k));
                let ln_prior = libm::lgamma(alpha) - 3.0 * libm::lgamma(alpha / 3.0)
                    + shape * alpha.ln()
                    - rate * alpha;
                (alpha, ln_prior)
            })
            .collect();
        let mut exact = [0.0; 4];
        let mut total = 0.0;
        for i in -150..40 {
            for j in -150..40 {
                let (u, v) = (f64::from(i), f64::from(j));
                let ln_s0 = -libm::log1p(libm::exp(u) + libm::exp(v));
                let ln = [ln_s0, ln_s0 + u, ln_s0 + v];
                let s = ln.map(libm::exp);
                let rest = s[1] + s[2];
                let pair = |k: usize| s[0] * s[k] / rest + s[k] * s[0] / (s[0] + s[3 - k]);
                let data = pair(1).powi(2) * pair(2) * s[0].powi(2);
                for &(alpha, ln_prior) in &alphas {
                    let sum: f64 = ln.iter().sum();
                    let density = data * libm::exp(ln_prior + alpha / 3.0 * sum);
                    total += density;
                    for (e, v) in exact.iter_mut().zip(statistics(&s, rest.ln(), alpha)) {
                        *e += density * v;
                    }
                }
            }
        }

        let mut rng = chain_rng(9);
        let mut state = Dirichlet::new(shape, rate, 3);
        let n = 200_000;
        let mut sampled = [0.0; 4];
        for _ in 0..n {
            update(&mut state, &subsets, &mut rng);
            let weights = state.weights();
            let ln_rest = weights.ln_outside(&[0]);
            let values = statistics(weights.values(), ln_rest, state.concentration());
            for (sum, v) in sampled.iter_mut().zip(values) {
                *sum += v / n as f64;
            }
        }
        for (k, (sampled, exact)) in sampled.iter().zip(exact).enumerate() {
            let exact = exact / total;
            assert!(
                (sampled - exact).abs() < 0.01,
                "statistic {k}: {sampled} against {exact}"
            );
        }
    }

    /// Adding a constant to every ln time takes the sums past the range of
    /// `f64` and adds it to every exposure.
    #[test]
    fn exposures_add_on_the_log_scale_past_the_range() {
        let times = |shift: f64| {
            [
                vec![(0, 0.3), (2, 1.1)],
                vec![(2, -2.0)],
                vec![(1, 0.0), (0, 0.4), (4, 3.0)],
            ]
            .map(|subset: Vec<(usize, f64)>| {
                subset.iter().map(|&(col, t)| (col, t + shift)).collect()
            })
        };
        let near = Exposures::new(&times(0.0), 6);
        let far = Exposures::new(&times(1000.0), 6);
        assert_eq!(near.used, vec![(0, 2.0), (2, 2.0), (1, 1.0), (4, 1.0)]);
        assert_eq!(near.used, far.used);
        let ends = 1.1_f64.exp() + (-2.0_f64).exp() + 3.0_f64.exp();
        assert!((near.ln_unused - ends.ln()).abs() < 1e-14);
        let first = 0.3_f64.exp() + (-2.0_f64).exp() + 0.4_f64.exp();
        assert!((near.ln_used[0] - first.ln()).abs() < 1e-14);
        assert!((far.ln_unused - near.ln_unused - 1000.0).abs() < 1e-12);
        for (far, near) in far.ln_used.iter().zip(&near.ln_used) {
            assert!((far - near - 1000.0).abs() < 1e-12);
        }
    }

    /// alpha at 1e-4 puts the weights near e^-10000 of one another.
    #[test]
    fn a_tiny_concentration_leaves_the_state_finite() {
        let mut rng = chain_rng(7);
        let mut state = Dirichlet::new(0.5, 1.0, 4);
        for _ in 0..2000 {
            state.concentration = 1e-4;
            let subsets: Vec<_> = [1, 3, 2, 4]
                .iter()
                .map(|&d| draw_subset(state.weights(), d, &mut rng))
                .collect();
            update(&mut state, &subsets, &mut rng);
            assert!(state.concentration().is_finite() && state.concentration() > 0.0);
            assert!(state.weights().ln().iter().all(|v| v.is_finite()));
            let total: f64 = state.weights().values().iter().sum();
            assert!((total - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn a_stored_zero_weight_is_restored_as_the_smallest_value() {
        let mut state = Dirichlet::new(0.5, 1.0, 3);
        state.set(&[0.75, 0.0, 0.25], 2.0);
        assert_eq!(state.concentration(), 2.0);
        assert!((state.weights().values()[0] - 0.75).abs() < 1e-15);
        assert!((state.weights().ln()[1] - f64::MIN_POSITIVE.ln()).abs() < 1e-12);
    }
}
