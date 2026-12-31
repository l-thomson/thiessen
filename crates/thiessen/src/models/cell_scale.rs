//! tau^2, the prior variance of f(x), as a parameter of the chain. Each
//! coefficient of the ensemble has the prior N(0, tau^2 / m), so that
//! Var f(x) = tau^2, and tau^2 ~ Inv-Gamma(a, b).
//!
//! Two updates leave p(tau^2, mu | y) invariant. The first is the
//! conjugate draw, N the number of coefficients over the ensemble:
//!
//! ```text
//! tau^2 | mu ~ Inv-Gamma(a + N / 2, b + (m / 2) sum mu^2).
//! ```
//!
//! The second, for mixing, moves both at once, (mu, tau) -> (e^t mu, e^t tau),
//! the generalised Gibbs step of Liu and Sabatti (2000) on the scale group.
//! The prior of mu given tau is unchanged by the map up to the
//! Jacobian, which cancels it, and t has the density
//!
//! ```text
//! ln h(t) = ln p(y | e^t f) - a ln(tau^2 e^{2t}) - b / (tau^2 e^{2t}) + const,
//! ```
//!
//! sampled by one step of the slice sampler of Neal (2003) from t = 0.
//! The likelihood is that of the observed response, the augmentation
//! integrated out, so the latent response must be redrawn before anything
//! conditions on it.
//!
//! # References
//!
//! - Liu, J. S. and Sabatti, C. (2000). Generalised Gibbs sampler and
//!   multigrid Monte Carlo for Bayesian computation. Biometrika 87(2),
//!   353-369.
//! - Neal, R. M. (2003). Slice sampling. The Annals of Statistics 31(3),
//!   705-767.

use crate::maths;
use crate::rng::{self, Rng};

/// The initial width of the slice in t.
const SLICE_WIDTH: f64 = 0.3;

/// tau^2, fixed or with its prior.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CellScale {
    tau_sq: f64,
    prior: Option<InverseGamma>,
}

/// Inv-Gamma(shape, scale): density proportional to
/// v^{-shape - 1} exp(-scale / v).
#[derive(Debug, Clone, Copy, PartialEq)]
struct InverseGamma {
    shape: f64,
    scale: f64,
}

impl CellScale {
    /// tau held at the given value.
    pub(crate) fn fixed(tau: f64) -> Self {
        Self {
            tau_sq: tau * tau,
            prior: None,
        }
    }

    /// tau^2 ~ Inv-Gamma(shape, scale), started at the prior mode.
    pub(crate) fn sampled(shape: f64, scale: f64) -> Self {
        Self {
            tau_sq: scale / (shape + 1.0),
            prior: Some(InverseGamma { shape, scale }),
        }
    }

    pub(crate) fn tau_sq(&self) -> f64 {
        self.tau_sq
    }

    pub(crate) fn set_tau_sq(&mut self, tau_sq: f64) {
        self.tau_sq = tau_sq;
    }

    pub(crate) fn is_sampled(&self) -> bool {
        self.prior.is_some()
    }

    /// tau^2 | mu from the coefficient count and (m / 2) sum mu^2.
    pub(crate) fn draw(&mut self, count: usize, half_sum_sq: f64, rng: &mut Rng) {
        if let Some(prior) = self.prior {
            let shape = prior.shape + 0.5 * count as f64;
            let scale = prior.scale + half_sum_sq;
            self.tau_sq = 1.0 / rng::gamma(shape, 1.0 / scale, rng);
        }
    }

    /// The joint update of tau and the coefficients: the factor e^t the
    /// coefficients are to be multiplied by, tau already multiplied.
    /// `log_likelihood` takes the factor. `None` where tau is fixed.
    pub(crate) fn draw_joint(
        &mut self,
        log_likelihood: impl Fn(f64) -> f64,
        rng: &mut Rng,
    ) -> Option<f64> {
        let prior = self.prior?;
        let tau_sq = self.tau_sq;
        let t = slice_step(
            |t| {
                let factor = maths::exp(t);
                let scaled = tau_sq * factor * factor;
                log_likelihood(factor) - prior.shape * maths::ln(scaled) - prior.scale / scaled
            },
            SLICE_WIDTH,
            rng,
        );
        let factor = maths::exp(t);
        self.tau_sq *= factor * factor;
        Some(factor)
    }
}

/// One slice-sampling step from 0 for the log density `h`: stepping out
/// by `width`, then shrinkage (Neal 2003, figures 3 and 5).
fn slice_step(h: impl Fn(f64) -> f64, width: f64, rng: &mut Rng) -> f64 {
    let level = h(0.0) + maths::ln(1.0 - rng::uniform(rng));
    let mut lo = -width * rng::uniform(rng);
    let mut hi = lo + width;
    while h(lo) > level {
        lo -= width;
    }
    while h(hi) > level {
        hi += width;
    }
    loop {
        let t = lo + (hi - lo) * rng::uniform(rng);
        if h(t) >= level {
            return t;
        }
        if t < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::chain_rng;

    fn mean_and_variance(values: &[f64]) -> (f64, f64) {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
        (mean, variance)
    }

    #[test]
    fn a_fixed_scale_never_moves() {
        let mut scale = CellScale::fixed(1.5);
        let mut rng = chain_rng(1);
        assert_eq!(scale.tau_sq(), 2.25);
        assert!(!scale.is_sampled());
        scale.draw(10, 3.0, &mut rng);
        assert_eq!(scale.draw_joint(|_| 0.0, &mut rng), None);
        assert_eq!(scale.tau_sq(), 2.25);
    }

    #[test]
    fn a_sampled_scale_starts_at_the_prior_mode() {
        let scale = CellScale::sampled(3.0, 8.0);
        assert!(scale.is_sampled());
        assert_eq!(scale.tau_sq(), 2.0);
    }

    /// Slice steps from a normal target chained as a random walk keep its
    /// first two moments.
    #[test]
    fn slice_steps_keep_a_normal_target() {
        let mut rng = chain_rng(5);
        let mut x = 0.0;
        let draws: Vec<f64> = (0..200_000)
            .map(|_| {
                let at = x;
                x += slice_step(
                    |t| -0.5 * (at + t - 1.0) * (at + t - 1.0) / 4.0,
                    0.3,
                    &mut rng,
                );
                x
            })
            .collect();
        let (mean, variance) = mean_and_variance(&draws);
        assert!((mean - 1.0).abs() < 0.06, "mean {mean}");
        assert!((variance - 4.0).abs() < 0.15, "variance {variance}");
    }

    /// With no likelihood, alternating the two updates with draws of the
    /// coefficients from their prior given tau leaves 1 / tau^2 at
    /// Gamma(a, 1 / b), of mean a / b and variance a / b^2.
    #[test]
    fn the_updates_keep_the_prior() {
        let (shape, scale, m) = (4.0, 6.0, 5.0_f64);
        for joint in [false, true] {
            let mut rng = chain_rng(9);
            let mut state = CellScale::sampled(shape, scale);
            let draws: Vec<f64> = (0..200_000)
                .map(|_| {
                    let sd = (state.tau_sq() / m).sqrt();
                    let mut mus: Vec<f64> = (0..3)
                        .map(|_| sd * rng::standard_normal(&mut rng))
                        .collect();
                    if joint {
                        let factor = state.draw_joint(|_| 0.0, &mut rng).unwrap();
                        mus.iter_mut().for_each(|v| *v *= factor);
                    }
                    let half_sum_sq = 0.5 * m * mus.iter().map(|v| v * v).sum::<f64>();
                    state.draw(mus.len(), half_sum_sq, &mut rng);
                    1.0 / state.tau_sq()
                })
                .collect();
            let (mean, variance) = mean_and_variance(&draws);
            assert!((mean - shape / scale).abs() < 0.01, "{joint} mean {mean}");
            assert!(
                (variance - shape / (scale * scale)).abs() < 0.01,
                "{joint} variance {variance}"
            );
        }
    }
}
