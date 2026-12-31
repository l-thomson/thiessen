//! The probit model for a binary response,
//! [`Outcome::Probit`](crate::Outcome::Probit), Binary AddiVortes (Stone,
//! Ogundimu and Gosling 2025):
//!
//! ```text
//! y_i = 1 if z_i > 0, else 0,   z_i ~ N(c + f(x_i), 1),   f(x) = sum_{j=1}^m g(x; T_j, M_j),
//! ```
//!
//! so that P(y_i = 1 | x_i) = Phi(c + f(x_i)). The latent variance is 1 for
//! identification.
//!
//! # Priors
//!
//! ```text
//! mu ~ N(0, tau^2 / m),   tau^2 ~ Inv-Gamma(a, b),   c ~ N(0, offset_sd^2),
//! ```
//!
//! tau the prior standard deviation of f(x). The defaults are a = 2, b = 1
//! and offset_sd = 1. [`ProbitParams::tau`] and [`ProbitParams::offset`]
//! hold tau and c at a value. The structural priors are those of the
//! Gaussian model. The response is not scaled.
//!
//! # Sampler
//!
//! Each sweep draws z given y (Albert and Chib 1993, with the truncated
//! normal of Robert 1995), then the ensemble as in the Gaussian model with
//! z - c as the response and unit variance, then, N the number of cell
//! values,
//!
//! ```text
//! c | z, f     ~ N(V sum_i (z_i - f(x_i)), V),   V = 1 / (n + 1 / offset_sd^2)
//! tau^2 | mu   ~ Inv-Gamma(a + N / 2, b + (m / 2) sum mu^2)
//! (tau, mu)    -> (e^t tau, e^t mu),       t given y, c by a slice step
//! (c, mu)      -> (c - d, mu + d / m),     d ~ N(W (c / offset_sd^2 - sum mu / tau^2), W),
//!                                          W = 1 / (1 / offset_sd^2 + N / (m tau^2)).
//! ```
//!
//! The last two are generalised Gibbs steps (Liu and Sabatti 2000), added
//! for mixing (`models/cell_scale.rs`). They leave the posterior invariant,
//! and [`ProbitParams::joint_updates`] false omits them. The chain starts at
//! f = 0, c = Phi^-1((sum y + 1/2) / (n + 1)) and the prior mode of tau^2.
//!
//! # Correspondence
//!
//! With BART `pbart`: m = `ntree`, tau = 3 / `k`, c = `binaryOffset`,
//! burn_in = `nskip`, draws = `ndpost`, thinning = `keepevery`.
//!
//! # Fitted model
//!
//! `predict` is the posterior mean of P(y = 1 | x) and `predict_draws` its
//! per-draw values; `predict_latent` is c + f(x) per draw; `tau` holds the
//! draws of tau and `offset_draws` those of c, each empty where the
//! parameter is fixed; `credible_interval` is on the probability scale;
//! `log_likelihood` is the Bernoulli log-likelihood; `prediction_interval`
//! and `predict_variance` return
//! [`Error::NotApplicable`](crate::Error::NotApplicable); `sigma` is empty;
//! `in_sample_rmse` is the root Brier score of the posterior-mean
//! probabilities against the labels.
//!
//! # Input
//!
//! The response holds values in {0, 1} with both present; any other value
//! is [`Error::InvalidLabel`](crate::Error::InvalidLabel), a constant
//! response [`Error::DegenerateResponse`](crate::Error::DegenerateResponse).

#[cfg(doc)]
use crate::config::ProbitParams;
use crate::maths;
use crate::models::cell_scale::CellScale;
use crate::outcome::{OutcomeModel, RequiredData, Sigma2Mode};
use crate::rng::{self, Rng};

/// The probit outcome behind the [`OutcomeModel`] contract: labels in
/// {0, 1}, the intercept c and tau with their updates, and the Albert and
/// Chib (1993) latent response refreshed each sweep by the Robert (1995)
/// truncated draw. The latent variance is fixed at 1, so the scale mode is
/// `Fixed(1.0)` and no variance ensemble may attach.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ProbitOutcome {
    labels: Vec<f64>,
    offset: f64,
    /// The prior standard deviation of c; `None` holds c.
    offset_sd: Option<f64>,
    scale: CellScale,
    joint_updates: bool,
    #[cfg(test)]
    pub(crate) uncancelled_jacobian: f64,
}

impl ProbitOutcome {
    /// The outcome at its initial state for the labels `y`. A sampled
    /// intercept starts at Phi^-1((sum y + 1/2) / (n + 1)).
    pub(crate) fn new(params: &crate::config::ProbitParams, y: &[f64]) -> Self {
        let (ones, n) = (y.iter().sum::<f64>(), y.len() as f64);
        let offset = params
            .offset
            .unwrap_or_else(|| maths::normal_quantile((ones + 0.5) / (n + 1.0)));
        Self {
            labels: Vec::new(),
            offset,
            offset_sd: params.offset.is_none().then_some(params.offset_sd),
            scale: Self::cell_scale(params),
            joint_updates: params.joint_updates,
            #[cfg(test)]
            uncancelled_jacobian: 0.0,
        }
    }

    /// The initial tau^2 and its prior.
    pub(crate) fn cell_scale(params: &crate::config::ProbitParams) -> CellScale {
        match params.tau {
            Some(tau) => CellScale::fixed(tau),
            None => CellScale::sampled(params.tau_shape, params.tau_scale),
        }
    }

    /// The intercept c of P(y = 1 | x) = Phi(c + f(x)).
    pub(crate) fn offset(&self) -> f64 {
        self.offset
    }

    /// c where it is sampled.
    pub(crate) fn sampled_offset(&self) -> Option<f64> {
        self.offset_sd.map(|_| self.offset)
    }

    /// tau^2, sampled or fixed.
    pub(crate) fn tau_sq(&self) -> f64 {
        self.scale.tau_sq()
    }

    /// tau^2 where it is sampled.
    pub(crate) fn sampled_tau_sq(&self) -> Option<f64> {
        self.scale.is_sampled().then(|| self.scale.tau_sq())
    }

    /// Set the parameters that are sampled.
    pub(crate) fn restore(&mut self, tau_sq: Option<f64>, offset: Option<f64>) {
        if let Some(tau_sq) = tau_sq {
            self.scale.set_tau_sq(tau_sq);
        }
        if let Some(offset) = offset {
            self.offset = offset;
        }
    }

    /// c | z, f, from the working response `y` = z - c; under
    /// `prior_only`, c from its prior. `y` is stale afterwards.
    pub(crate) fn draw_offset(
        &mut self,
        y: &[f64],
        total: &[f64],
        prior_only: bool,
        rng: &mut Rng,
    ) {
        let Some(sd) = self.offset_sd else {
            return;
        };
        let (n, sum) = if prior_only {
            (0.0, 0.0)
        } else {
            let n = y.len() as f64;
            let residuals: f64 = y.iter().zip(total).map(|(y, f)| y - f).sum();
            (n, residuals + n * self.offset)
        };
        let variance = 1.0 / (n + 1.0 / (sd * sd));
        self.offset = variance * sum + variance.sqrt() * rng::standard_normal(rng);
    }

    /// tau^2 | mu from the number of cell values and (m / 2) sum mu^2.
    pub(crate) fn draw_tau_sq(&mut self, count: usize, half_sum_sq: f64, rng: &mut Rng) {
        self.scale.draw(count, half_sum_sq, rng);
    }

    /// The joint update of tau and the ensemble given the labels and c:
    /// the factor the cell values are to be multiplied by.
    pub(crate) fn draw_joint_scale(
        &mut self,
        total: &[f64],
        prior_only: bool,
        rng: &mut Rng,
    ) -> Option<f64> {
        if !self.joint_updates {
            return None;
        }
        let (labels, offset) = (&self.labels, self.offset);
        #[cfg(test)]
        let jacobian = self.uncancelled_jacobian;
        self.scale.draw_joint(
            |factor| {
                if prior_only {
                    return 0.0;
                }
                let log_likelihood = labels
                    .iter()
                    .zip(total)
                    .map(|(&label, &f)| {
                        let latent = offset + factor * f;
                        maths::ln_normal_cdf(if label == 1.0 { latent } else { -latent })
                    })
                    .sum::<f64>();
                #[cfg(test)]
                let log_likelihood = log_likelihood + jacobian * maths::ln(factor);
                log_likelihood
            },
            rng,
        )
    }

    /// The joint update of c and the ensemble at c + f unchanged, from the
    /// number of cell values, their sum and the number of tessellations:
    /// the amount f is to be raised by, c already lowered.
    pub(crate) fn draw_joint_shift(
        &mut self,
        count: usize,
        sum: f64,
        m: f64,
        rng: &mut Rng,
    ) -> Option<f64> {
        let sd = self.offset_sd.filter(|_| self.joint_updates)?;
        let (prior_precision, tau_sq) = (1.0 / (sd * sd), self.tau_sq());
        let variance = 1.0 / (prior_precision + count as f64 / (m * tau_sq));
        let mean = variance * (prior_precision * self.offset - sum / tau_sq);
        let shift = mean + variance.sqrt() * rng::standard_normal(rng);
        self.offset -= shift;
        Some(shift)
    }

    /// The labels the latent response conditions on.
    pub(crate) fn labels(&self) -> &[f64] {
        &self.labels
    }

    /// Replace the labels; the caller validates them.
    pub(crate) fn set_labels(&mut self, y: &[f64]) {
        self.labels.copy_from_slice(y);
    }
}

impl OutcomeModel for ProbitOutcome {
    fn required_data(&self) -> RequiredData {
        RequiredData::Binary
    }

    fn init(&mut self, y: &[f64]) {
        self.labels = y.to_vec();
    }

    fn draw_extra(&mut self, _y: &[f64], _total: &[f64], _precision: &[f64], _rng: &mut Rng) {}

    /// z_i ~ N(c + f(x_i), 1) truncated to z_i > 0 when y_i = 1 and
    /// z_i < 0 when y_i = 0; the working response is z_i - c. The
    /// precisions are not read: the latent variance is fixed at 1.
    fn working_response(
        &mut self,
        total: &[f64],
        _precision: &[f64],
        y: &mut [f64],
        rng: &mut Rng,
    ) {
        for ((slot, &label), &f) in y.iter_mut().zip(self.labels.iter()).zip(total) {
            let mean = f + self.offset;
            let z = if label == 1.0 {
                mean + rng::truncated_standard_normal_above(-mean, rng)
            } else {
                mean - rng::truncated_standard_normal_above(mean, rng)
            };
            *slot = z - self.offset;
        }
    }

    fn weights(&self) -> Option<&[f64]> {
        None
    }

    fn sigma2_mode(&self) -> Sigma2Mode {
        Sigma2Mode::Fixed(1.0)
    }

    fn predictive_quantile(&self, _mean: f64, _sd: f64, _p: f64) -> Option<f64> {
        None
    }
}

#[cfg(test)]
mod outcome_tests {
    use super::*;
    use crate::config::ProbitParams;
    use crate::rng::chain_rng;

    #[test]
    fn the_initial_state_follows_the_parameters() {
        let labels = [1.0, 0.0, 1.0, 1.0];
        let new = |params: ProbitParams| ProbitOutcome::new(&params, &labels);
        let sampled = new(ProbitParams::default());
        assert!((maths::normal_cdf(sampled.offset()) - 0.7).abs() < 1e-9);
        assert_eq!(sampled.sampled_offset(), Some(sampled.offset()));
        assert_eq!(sampled.sampled_tau_sq(), Some(1.0 / 3.0));
        let fixed = new(ProbitParams::default().with_tau(1.5).with_offset(0.25));
        assert_eq!((fixed.sampled_tau_sq(), fixed.tau_sq()), (None, 2.25));
        assert_eq!((fixed.sampled_offset(), fixed.offset()), (None, 0.25));
    }

    /// c | z, f at n = 4, offset_sd = 0.5 has V = 1 / 8 and mean
    /// V sum(z - f), whatever the current c.
    #[test]
    fn the_intercept_draw_has_its_conditional_moments() {
        let (z, f) = ([1.0, -0.4, 0.3, 2.1], [0.2, 0.1, -0.5, 0.6]);
        let mut outcome = ProbitOutcome::new(&ProbitParams::default().with_offset_sd(0.5), &[1.0]);
        let mut rng = chain_rng(3);
        let draws: Vec<f64> = (0..100_000)
            .map(|_| {
                let y: Vec<f64> = z.iter().map(|z| z - outcome.offset()).collect();
                outcome.draw_offset(&y, &f, false, &mut rng);
                outcome.offset()
            })
            .collect();
        let n = draws.len() as f64;
        let mean = draws.iter().sum::<f64>() / n;
        let variance = draws.iter().map(|c| (c - mean) * (c - mean)).sum::<f64>() / n;
        assert!((mean - 2.6 / 8.0).abs() < 4.0 * (0.125 / n).sqrt());
        assert!((variance - 0.125).abs() < 0.003, "variance {variance}");
    }

    #[test]
    fn the_probit_outcome_answers_the_contract() {
        let labels = [1.0, 0.0, 1.0];
        let mut outcome = ProbitOutcome::new(&ProbitParams::default(), &labels);
        assert!((maths::normal_cdf(outcome.offset()) - 2.5 / 4.0).abs() < 1e-9);
        outcome.init(&labels);
        assert_eq!(outcome.labels(), &labels);
        assert_eq!(outcome.required_data(), RequiredData::Binary);
        assert_eq!(outcome.sigma2_mode(), Sigma2Mode::Fixed(1.0));
        assert_eq!(outcome.weights(), None);
        assert_eq!(outcome.predictive_quantile(0.0, 1.0, 0.5), None);
        let mut rng = chain_rng(11);
        let mut y = vec![0.0; 3];
        outcome.working_response(&[0.0, 0.0, 0.0], &[1.0; 3], &mut y, &mut rng);
        for (z, &label) in y.iter().zip(&labels) {
            assert_eq!((z + outcome.offset() > 0.0), label == 1.0);
        }
        outcome.set_labels(&[0.0, 1.0, 0.0]);
        assert_eq!(outcome.labels(), &[0.0, 1.0, 0.0]);
    }
}

#[cfg(test)]
mod tests {
    use crate::broken::Breakage;
    use crate::config::{Config, Outcome, ProbitParams};
    use crate::data::Data;
    use crate::sampler::Sampler;
    use crate::tessellation::Tessellation;

    /// Posterior mean of mu for a cell with n1 ones and n0 zeros under
    /// p(mu | y) proportional to N(mu; 0, sigma_mu^2) Phi(mu)^n1
    /// (1 - Phi(mu))^n0, by the trapezium rule on [-8, 8]. Independent of
    /// the engine: the normal distribution function through `erfc`.
    fn quadrature_mean(n1: f64, n0: f64, sigma_mu_sq: f64) -> f64 {
        let phi = |m: f64| 0.5 * libm::erfc(-m * std::f64::consts::FRAC_1_SQRT_2);
        let steps = 40_000;
        let (lo, hi) = (-8.0_f64, 8.0_f64);
        let mut log_weights = Vec::with_capacity(steps + 1);
        let mut grid = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let m = lo + (hi - lo) * i as f64 / steps as f64;
            let lp = -0.5 * m * m / sigma_mu_sq + n1 * phi(m).ln() + n0 * (1.0 - phi(m)).ln();
            grid.push(m);
            log_weights.push(lp);
        }
        let max = log_weights
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = log_weights.iter().map(|lp| (lp - max).exp()).collect();
        let total: f64 = weights.iter().sum();
        weights.iter().zip(&grid).map(|(w, m)| w * m).sum::<f64>() / total
    }

    fn batch_means_mcse(values: &[f64]) -> (f64, f64) {
        let batches = 200;
        let size = values.len() / batches;
        let means: Vec<f64> = (0..batches)
            .map(|k| values[k * size..(k + 1) * size].iter().sum::<f64>() / size as f64)
            .collect();
        let mean = means.iter().sum::<f64>() / batches as f64;
        let var =
            means.iter().map(|m| (m - mean) * (m - mean)).sum::<f64>() / (batches as f64 - 1.0);
        (mean, (var / batches as f64).sqrt())
    }

    /// On a fixed tessellation with c = 0 the chain is the Albert-Chib Gibbs
    /// sampler for independent cells; its mean of mu_k matches quadrature
    /// within 4 batch-means MCSE. With tau = 1 and m = 1, sigma_mu^2 = 1.
    #[test]
    fn fixed_tessellation_posterior_matches_quadrature() {
        let n = 12;
        let xs: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64 - 0.5).collect();
        let labels: Vec<f64> = (0..n)
            .map(|i| if (i * 5) % 7 < 3 { 1.0 } else { 0.0 })
            .collect();
        let x = Data::new(xs, n, 1).unwrap();
        let config = Config::new()
            .with_outcome(Outcome::Probit(ProbitParams::default().with_tau(1.0)))
            .with_offset(0.0)
            .with_m(1);
        for (centres, seed) in [(vec![-0.35, 0.0, 0.3], 31_u64), (vec![0.0], 32)] {
            let b = centres.len();
            let mut sampler = Sampler::pinned_prior(&config, &x, &labels, 1.0, seed).unwrap();
            assert_eq!(sampler.mean_sigma_mu_sq(), 1.0);
            sampler.fix_mean_tessellation(
                0,
                Tessellation {
                    centres,
                    dims: vec![0],
                    mus: vec![0.0; b],
                    betas: Vec::new(),
                    contrasts: Vec::new(),
                    tau: None,
                },
            );
            let cells = sampler.mean_cells(0).to_vec();
            let mut n1 = vec![0.0; b];
            let mut n0 = vec![0.0; b];
            for (&cell, &label) in cells.iter().zip(&labels) {
                if label == 1.0 {
                    n1[cell as usize] += 1.0;
                } else {
                    n0[cell as usize] += 1.0;
                }
            }
            assert!(n1.iter().zip(&n0).all(|(a, z)| a + z > 0.0));

            for _ in 0..500 {
                sampler.conjugate_sweep();
            }
            let kept = 60_000;
            let mut mus: Vec<Vec<f64>> = vec![Vec::with_capacity(kept); b];
            for _ in 0..kept {
                sampler.conjugate_sweep();
                for (k, series) in mus.iter_mut().enumerate() {
                    series.push(sampler.tessellations()[0].mus()[k]);
                }
            }
            for k in 0..b {
                let reference = quadrature_mean(n1[k], n0[k], 1.0);
                let (mean, mcse) = batch_means_mcse(&mus[k]);
                assert!(
                    (mean - reference).abs() < 4.0 * mcse,
                    "mu_{k} {mean} vs {reference} +- {mcse}"
                );
            }
        }
    }

    /// Posterior means of (ln tau^2, c, mu_1, ..., mu_b) under
    /// tau^2 ~ Inv-Gamma(shape, scale), c ~ N(0, sd^2),
    /// mu_k ~ N(0, tau^2) and P(y = 1) = Phi(c + mu_k), for cells with
    /// (ones, zeros) labels, by the trapezium rule over ln tau^2 and c and,
    /// inside it, over each latent mean v = c + mu_k.
    fn hierarchical_reference(cells: &[(f64, f64)], shape: f64, scale: f64, sd: f64) -> Vec<f64> {
        let phi = |v: f64| 0.5 * libm::erfc(-v * std::f64::consts::FRAC_1_SQRT_2);
        let grid = |lo: f64, hi: f64, steps: usize| -> Vec<f64> {
            (0..=steps)
                .map(|i| lo + (hi - lo) * i as f64 / steps as f64)
                .collect()
        };
        let latents = grid(-12.0, 12.0, 480);
        let likelihoods: Vec<Vec<f64>> = cells
            .iter()
            .map(|&(ones, zeros)| {
                latents
                    .iter()
                    .map(|&v| phi(v).powf(ones) * phi(-v).powf(zeros))
                    .collect()
            })
            .collect();
        let mut total = 0.0;
        let mut sums = vec![0.0; 2 + cells.len()];
        for &log_tau_sq in &grid(-5.0, 6.0, 110) {
            let tau_sq = log_tau_sq.exp();
            let tau_prior = (-shape * log_tau_sq - scale / tau_sq).exp();
            for &c in &grid(-5.0 * sd, 5.0 * sd, 100) {
                let mut weight = tau_prior * (-0.5 * c * c / (sd * sd)).exp();
                let density: Vec<f64> = latents
                    .iter()
                    .map(|&v| (-0.5 * (v - c) * (v - c) / tau_sq).exp() / tau_sq.sqrt())
                    .collect();
                let mut means = Vec::with_capacity(cells.len());
                for likelihood in &likelihoods {
                    let (mut mass, mut first) = (0.0, 0.0);
                    for ((&v, d), l) in latents.iter().zip(&density).zip(likelihood) {
                        mass += d * l;
                        first += d * l * (v - c);
                    }
                    weight *= mass;
                    means.push(first / mass);
                }
                total += weight;
                sums[0] += weight * log_tau_sq;
                sums[1] += weight * c;
                for (sum, mean) in sums[2..].iter_mut().zip(&means) {
                    *sum += weight * mean;
                }
            }
        }
        sums.iter().map(|s| s / total).collect()
    }

    /// The largest |chain mean - reference| in MCSE over ln tau^2, c and
    /// the cell means of one fixed tessellation of three cells.
    fn hierarchical_discrepancy(params: ProbitParams, breakage: Breakage, seed: u64) -> f64 {
        let n = 24;
        let xs: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64 - 0.5).collect();
        let labels: Vec<f64> = (0..n)
            .map(|i| f64::from(i < 7 || (i > 15 && i % 3 != 0)))
            .collect();
        let x = Data::new(xs, n, 1).unwrap();
        let config = Config::new()
            .with_outcome(Outcome::Probit(params.clone()))
            .with_m(1);
        let mut sampler = Sampler::pinned_prior(&config, &x, &labels, 1.0, seed).unwrap();
        sampler.breakage = breakage;
        sampler.fix_mean_tessellation(
            0,
            Tessellation {
                centres: vec![-0.35, 0.0, 0.3],
                dims: vec![0],
                mus: vec![0.0; 3],
                betas: Vec::new(),
                contrasts: Vec::new(),
                tau: None,
            },
        );
        let mut cells = vec![(0.0, 0.0); 3];
        for (&cell, &label) in sampler.mean_cells(0).iter().zip(&labels) {
            let counts = &mut cells[cell as usize];
            if label == 1.0 {
                counts.0 += 1.0;
            } else {
                counts.1 += 1.0;
            }
        }
        for _ in 0..1000 {
            sampler.conjugate_sweep();
        }
        let kept = 100_000;
        let mut series = vec![Vec::new(); 5];
        for _ in 0..kept {
            sampler.conjugate_sweep();
            let mus = sampler.tessellations()[0].mus();
            let state = [
                sampler.tau_sq().unwrap().ln(),
                sampler.sampled_offset().unwrap(),
                mus[0],
                mus[1],
                mus[2],
            ];
            for (series, value) in series.iter_mut().zip(state) {
                series.push(value);
            }
        }
        let sd = params.offset_sd;
        hierarchical_reference(&cells, params.tau_shape, params.tau_scale, sd)
            .iter()
            .zip(&series)
            .map(|(reference, series)| {
                let (mean, mcse) = batch_means_mcse(series);
                (mean - reference).abs() / mcse
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn sampled_scale_and_intercept_match_quadrature() {
        let params = ProbitParams::default()
            .with_offset_sd(1.0)
            .with_tau_prior(2.0, 1.0);
        for (joint, seed) in [(true, 33), (false, 34)] {
            let params = params.clone().with_joint_updates(joint);
            let z = hierarchical_discrepancy(params, Breakage::None, seed);
            assert!(z < 4.0, "joint {joint}: {z} MCSE from the reference");
        }
    }

    #[test]
    fn an_uncancelled_scale_jacobian_is_rejected_by_the_known_answer_gate() {
        let params = ProbitParams::default()
            .with_offset_sd(1.0)
            .with_tau_prior(2.0, 1.0);
        let z = hierarchical_discrepancy(params, Breakage::UncancelledScaleJacobian, 35);
        assert!(
            z > 8.0,
            "the broken chain stayed at the reference: {z} MCSE"
        );
    }
}
