//! Momentum-adapted proposals of the incoming covariate (Stone and
//! Gosling, in preparation): column i outside the subset is proposed with
//! probability proportional to s_i exp(nu_i). nu changes the proposals and
//! their reverse probabilities, never the prior.
//!
//! The chain adapts nu over a fixed number of its first sweeps:
//!
//! 1. `uniform` sweeps propose the incoming covariate uniformly;
//! 2. `adapt` sweeps from nu = 0 set nu = delta (nu + Delta) after each,
//!    Delta_i summing over the sweep's proposals, A the probability that
//!    each was accepted: beta A where i would have come in,
//!    beta (1 - A) - gamma A where i would have gone out;
//! 3. nu is then fixed at its mean over the last `average` of them.
//!
//! The kernel does not change after the last of these sweeps, so the draws
//! that follow need no diminishing-adaptation argument.

use crate::config::MomentumParams;
use crate::sequential::Weights;

#[derive(Debug, Clone)]
pub(crate) struct Momentum {
    params: MomentumParams,
    uniform: usize,
    adapt: usize,
    average: usize,
    nu: Vec<f64>,
    /// The sum of nu over the sweeps averaged so far, and their number.
    sum: Vec<f64>,
    averaged: usize,
    sweeps: usize,
}

impl Momentum {
    pub(crate) fn new(params: &MomentumParams, burn_in: usize, p: usize) -> Self {
        let (uniform, adapt, average) = params.schedule(burn_in);
        Self {
            params: params.clone(),
            uniform,
            adapt,
            average,
            nu: vec![0.0; p],
            sum: vec![0.0; p],
            averaged: 0,
            sweeps: 0,
        }
    }

    /// Whether the next sweep's proposals change nu.
    fn adapting(&self) -> bool {
        (self.uniform..self.uniform + self.adapt).contains(&self.sweeps)
    }

    /// Where the next sweep records its proposals, if it adapts nu.
    pub(crate) fn gains(&self) -> Option<Gains> {
        self.adapting().then(|| Gains {
            boost: self.params.boost,
            penalty: self.params.penalty,
            total: vec![0.0; self.nu.len()],
        })
    }

    /// The weights of the incoming covariate at the next sweep.
    pub(crate) fn proposals(&self, s: &Weights) -> Weights {
        if self.sweeps < self.uniform {
            return Weights::uniform(s.len());
        }
        Weights::new(s.ln().iter().zip(&self.nu).map(|(s, nu)| s + nu).collect())
    }

    /// Close a sweep, given the gains of each ensemble.
    pub(crate) fn close_sweep(&mut self, gains: impl Iterator<Item = Gains>) {
        if self.adapting() {
            for gains in gains {
                self.nu
                    .iter_mut()
                    .zip(&gains.total)
                    .for_each(|(v, g)| *v += g);
            }
            self.nu.iter_mut().for_each(|v| *v *= self.params.decay);
            if self.sweeps + self.average >= self.uniform + self.adapt {
                self.sum.iter_mut().zip(&self.nu).for_each(|(s, v)| *s += v);
                self.averaged += 1;
            }
        }
        self.sweeps += 1;
        if self.sweeps == self.uniform + self.adapt {
            self.freeze();
        }
    }

    /// Fix nu at its mean so far. A kept draw must come from a kernel that
    /// no longer changes, whatever the schedule.
    pub(crate) fn freeze(&mut self) {
        if self.averaged > 0 {
            let n = self.averaged as f64;
            self.nu = self.sum.iter().map(|v| v / n).collect();
            self.averaged = 0;
        }
        self.sweeps = self.sweeps.max(self.uniform + self.adapt);
    }
}

/// Delta of one sweep.
#[derive(Debug, Clone)]
pub(crate) struct Gains {
    boost: f64,
    penalty: f64,
    total: Vec<f64>,
}

impl Gains {
    /// Record a proposal accepted with probability `accept`.
    pub(crate) fn record(&mut self, incoming: Option<usize>, outgoing: Option<usize>, accept: f64) {
        if let Some(col) = incoming {
            self.total[col] += self.boost * accept;
        }
        if let Some(col) = outgoing {
            self.total[col] += self.boost * (1.0 - accept) - self.penalty * accept;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn momentum(uniform: usize, adapt: usize, average: usize) -> Momentum {
        let params = MomentumParams::default()
            .with_rates(0.5, 0.3, 0.25)
            .with_schedule(uniform, adapt, average);
        Momentum::new(&params, 100, 3)
    }

    /// One sweep in which column 0 is added with acceptance probability 1.
    fn sweep(momentum: &mut Momentum) {
        let gains = momentum.gains().map(|mut gains| {
            gains.record(Some(0), None, 1.0);
            gains
        });
        momentum.close_sweep(gains.into_iter());
    }

    #[test]
    fn gains_follow_the_acceptance_probabilities() {
        let mut gains = momentum(0, 1, 1).gains().unwrap();
        gains.record(Some(0), None, 0.5);
        gains.record(None, Some(1), 0.25);
        gains.record(Some(1), Some(2), 0.0);
        let expected = [0.25, 0.5 * 0.75 - 0.3 * 0.25, 0.5];
        for (total, expected) in gains.total.iter().zip(expected) {
            assert!((total - expected).abs() < 1e-15, "{total} vs {expected}");
        }
    }

    #[test]
    fn nu_is_adapted_then_held_at_its_mean() {
        let s = Weights::new(vec![0.0, 1.0, 2.0]);
        let mut momentum = momentum(2, 3, 2);
        for _ in 0..2 {
            assert!(momentum.gains().is_none());
            let proposals = momentum.proposals(&s);
            assert!(proposals
                .values()
                .iter()
                .all(|v| (v - 1.0 / 3.0).abs() < 1e-15));
            sweep(&mut momentum);
        }
        // nu = delta (nu + beta): 0.125, 0.15625, 0.1640625.
        for expected in [0.125, 0.15625] {
            assert!(momentum.gains().is_some());
            sweep(&mut momentum);
            assert_eq!(momentum.nu, [expected, 0.0, 0.0]);
        }
        sweep(&mut momentum);
        assert_eq!(momentum.nu, [(0.15625 + 0.1640625) / 2.0, 0.0, 0.0]);
        let held = momentum.nu.clone();
        for _ in 0..3 {
            assert!(momentum.gains().is_none());
            sweep(&mut momentum);
            assert_eq!(momentum.nu, held);
        }
        let proposals = momentum.proposals(&s);
        let odds = proposals.ln()[0] - proposals.ln()[1];
        assert!((odds - (held[0] - 1.0)).abs() < 1e-14);
    }

    #[test]
    fn freezing_early_ends_the_adaptation() {
        let mut momentum = momentum(1, 10, 10);
        for _ in 0..4 {
            sweep(&mut momentum);
        }
        momentum.freeze();
        let held = momentum.nu.clone();
        assert!(held[0] > 0.0);
        assert!(momentum.gains().is_none());
        sweep(&mut momentum);
        momentum.freeze();
        assert_eq!(momentum.nu, held);
    }
}
