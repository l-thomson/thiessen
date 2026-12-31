//! The nominal model for an unordered categorical response,
//! [`Outcome::Nominal`](crate::Outcome::Nominal): the label-symmetric
//! multinomial probit ensemble of Stone and Gosling (in preparation).
//! Observation i has a latent utility for each of the K classes and shows
//! the class of the largest:
//!
//! ```text
//! y_i = argmax_k z_ik,   z_i ~ N_K(G(x_i), I_K),   G(x) = H F(x),
//! F(x) = sum_{j=1}^m theta_{j, k},   k the cell of x in T_j.
//! ```
//!
//! H is the K x (K - 1) normalised Helmert matrix, whose column q is
//! 1 / sqrt(q (q + 1)) in rows 1 to q and -q / sqrt(q (q + 1)) in row
//! q + 1, so that H'H = I and H'1 = 0. The utilities of G sum to zero, and
//! a cell holds a vector theta of K - 1 contrasts. Every class shares the
//! tessellations.
//!
//! # Prior
//!
//! ```text
//! theta ~ N_{K-1}(0, (tau^2 / m) I).
//! ```
//!
//! H theta has covariance (tau^2 / m) (I - 11' / K), the same for every pair
//! of classes, and H followed by a permutation of the classes is H followed
//! by a rotation of theta: relabelling the classes relabels the posterior,
//! and no class is a reference. 2 tau^2 is the prior variance of the
//! difference of two utilities. tau is [`NominalParams::tau`], 1 by default;
//! [`NominalParams::sample_tau`] samples it instead, under
//! tau^2 ~ Inv-Gamma(a, b) with a = 2 and b = 1. At K = 2 the model is the
//! probit model with c = 0: G_2 - G_1 = -sqrt(2) F, so that
//! P(y = 2) = Phi(-F).
//!
//! The structural priors are those of the Gaussian model. The response is
//! not scaled.
//!
//! # Sampler
//!
//! Given the utilities, r_i = H' z_i ~ N_{K-1}(F(x_i), I) is the working
//! response of a Gaussian ensemble with vector-valued cells. With n_k the
//! observations of cell k, s_k the sum of their partial residuals and
//! v = tau^2 / m,
//!
//! ```text
//! ln p(r | T) = sum_k [ -(K - 1) / 2 ln(1 + n_k v) + v |s_k|^2 / (2 (1 + n_k v)) ] + const,
//! theta_k | r ~ N(v s_k / (1 + n_k v), v / (1 + n_k v) I),
//! ```
//!
//! K - 1 copies of the scalar model that share the cells. A sweep first
//! draws the utilities of each observation given F and its class y: the
//! largest from its law with the others integrated out, then the others
//! below it,
//!
//! ```text
//! p(z_y) proportional to phi(z_y - G_y) prod_{k != y} Phi(z_y - G_k),
//! z_k | z_y ~ N(G_k, 1) truncated to z_k < z_y.
//! ```
//!
//! The first density is log-concave and is drawn by rejection from a unit
//! normal that bounds it. The pair is a joint draw of the utilities given F.
//!
//! Where tau is sampled, the ensemble is followed by, N the number of cells
//! over it,
//!
//! ```text
//! tau^2 | theta ~ Inv-Gamma(a + (K - 1) N / 2, b + (m / 2) sum |theta|^2),
//! (tau, theta)  -> (e^t tau, e^t theta),   t given y and u by a slice step,
//! ```
//!
//! u_i = z_iy - G_y(x_i) being the residual of the largest utility. The
//! second is the generalised Gibbs step of the probit model
//! (`models/cell_scale.rs`), with likelihood
//! sum_i sum_{k != y} ln Phi(u_i + e^t (G_y(x_i) - G_k(x_i))), the other
//! utilities integrated out. [`NominalParams::joint_updates`] false omits it.
//!
//! # Class probabilities
//!
//! ```text
//! P(y = k | x) = integral of phi(z - G_k) prod_{l != k} Phi(z - G_l) dz,
//! ```
//!
//! by the trapezium rule, whose error is below 1e-8 up to K = 5 and 1e-5 at
//! K = 20.
//!
//! # Fitted model
//!
//! `predict` is the posterior mean of the class probabilities at each row,
//! row-major (`n_rows` by K), and `predict_draws` its per-draw values;
//! `predict_latent` holds the utilities G(x) in the same layout; `tau` the
//! draws of tau, empty where it is fixed; `credible_interval` is on the
//! probability scale; `log_likelihood` is ln P(y_i | x_i);
//! `prediction_interval` and `predict_variance` return
//! [`Error::NotApplicable`](crate::Error::NotApplicable); `sigma` is empty;
//! `in_sample_rmse` is the root mean square over rows and classes of the
//! posterior-mean probability less the class indicator, the value of the
//! probit model at K = 2.
//!
//! # Input
//!
//! The response holds integer class codes 0 to K - 1, with
//! `categories` = K; any other value is
//! [`Error::InvalidOrdinalLabel`](crate::Error::InvalidOrdinalLabel), a
//! constant response
//! [`Error::DegenerateResponse`](crate::Error::DegenerateResponse). A class
//! may be absent. The cells are hard with the constant basis.

#[cfg(doc)]
use crate::config::NominalParams;
use crate::maths;
use crate::models::cell_scale::CellScale;
use crate::outcome::{OutcomeModel, RequiredData, Sigma2Mode};
use crate::rng::{self, Rng};

/// 1 / sqrt(2 pi).
const NORMAL_DENSITY_AT_ZERO: f64 = 0.398_942_280_401_432_7;

/// phi(t) / Phi(t).
fn inverse_mills(t: f64) -> f64 {
    NORMAL_DENSITY_AT_ZERO * maths::exp(-0.5 * t * t - maths::ln_normal_cdf(t))
}

/// The normalised Helmert matrix, applied in O(K).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Helmert {
    /// 1 / sqrt(q (q + 1)) for q = 1, ..., K - 1.
    scales: Vec<f64>,
}

impl Helmert {
    pub(crate) fn new(classes: usize) -> Self {
        Self {
            scales: (1..classes)
                .map(|q| 1.0 / ((q * (q + 1)) as f64).sqrt())
                .collect(),
        }
    }

    fn classes(&self) -> usize {
        self.scales.len() + 1
    }

    /// H f, the utilities of the contrasts `f`.
    pub(crate) fn utilities(&self, f: &[f64], out: &mut [f64]) {
        let mut above = 0.0;
        for k in (1..self.classes()).rev() {
            let scaled = f[k - 1] * self.scales[k - 1];
            out[k] = above - k as f64 * scaled;
            above += scaled;
        }
        out[0] = above;
    }

    /// H' z, the contrasts of the utilities `z`.
    fn contrasts(&self, z: &[f64], out: &mut [f64]) {
        let mut below = z[0];
        for (q, (slot, scale)) in (1..).zip(out.iter_mut().zip(&self.scales)) {
            *slot = scale * (below - q as f64 * z[q]);
            below += z[q];
        }
    }
}

/// The step of the trapezium rule.
const STEP: f64 = 0.5;

/// How far the rule extends beyond the integrand's mass, in standard
/// deviations.
const REACH: f64 = 5.5;

/// P(y = k) under the utilities `g` for every class, into `out`; `cdf` is
/// a buffer of the same length.
pub(crate) fn class_probabilities(g: &[f64], cdf: &mut [f64], out: &mut [f64]) {
    let (mut least, mut largest) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in g {
        least = least.min(v);
        largest = largest.max(v);
    }
    out.fill(0.0);
    // The integrand of the least probable class peaks half-way between its
    // own utility and the largest.
    let start = 0.5 * (least + largest) - REACH;
    let steps = ((largest + REACH - start) / STEP).ceil() as usize;
    for step in 0..=steps {
        let z = start + STEP * step as f64;
        let mut product = 1.0;
        for (slot, &v) in cdf.iter_mut().zip(g) {
            *slot = maths::normal_cdf(z - v);
            product *= *slot;
        }
        if product > 0.0 {
            for ((slot, &v), &below) in out.iter_mut().zip(g).zip(cdf.iter()) {
                *slot += product / below * maths::exp(-0.5 * (z - v) * (z - v));
            }
        }
    }
    let total: f64 = out.iter().sum();
    out.iter_mut().for_each(|p| *p /= total);
}

/// The root mean square over rows and classes of the class probabilities
/// `mean`, row-major, less the class indicators.
pub(crate) fn in_sample_rmse(mean: &[f64], labels: &[f64]) -> f64 {
    let classes = mean.len() / labels.len();
    let sum: f64 = mean
        .chunks_exact(classes)
        .zip(labels)
        .flat_map(|(row, &label)| {
            row.iter().enumerate().map(move |(class, p)| {
                let r = p - f64::from(class == label as usize);
                r * r
            })
        })
        .sum();
    (sum / mean.len() as f64).sqrt()
}

/// The largest utility given its class: a draw from the density
/// proportional to phi(w - `own`) prod_k Phi(w - `others`_k).
fn draw_largest(own: f64, others: &[f64], rng: &mut Rng) -> f64 {
    let mut at = others.iter().copied().fold(own, f64::max) + 0.3;
    for _ in 0..2 {
        let (mut gradient, mut curvature) = (own - at, -1.0);
        for &g in others {
            let ratio = inverse_mills(at - g);
            gradient += ratio;
            curvature -= ratio * (at - g + ratio);
        }
        at -= gradient / curvature;
    }
    let slope: f64 = others.iter().map(|&g| inverse_mills(at - g)).sum();
    let height: f64 = others.iter().map(|&g| maths::ln_normal_cdf(at - g)).sum();
    loop {
        let w = own + slope + rng::standard_normal(rng);
        let log_accept = others
            .iter()
            .map(|&g| maths::ln_normal_cdf(w - g))
            .sum::<f64>()
            - height
            - slope * (w - at);
        if maths::ln(1.0 - rng::uniform(rng)) <= log_accept {
            return w;
        }
    }
}

/// The nominal outcome behind the [`OutcomeModel`] contract: class codes in
/// 0..K, tau with its updates, and the utilities redrawn each sweep. Totals
/// and working responses hold the rows of one contrast after those of
/// another. The error covariance is the identity, so the scale mode is
/// `Fixed(1.0)` and no variance ensemble may attach.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NominalOutcome {
    labels: Vec<f64>,
    helmert: Helmert,
    /// The utility of the class of each row, drawn at the start of the
    /// sweep.
    largest: Vec<f64>,
    scale: CellScale,
    joint_updates: bool,
    #[cfg(test)]
    pub(crate) uncancelled_jacobian: f64,
}

impl NominalOutcome {
    pub(crate) fn new(params: &crate::config::NominalParams) -> Self {
        Self {
            labels: Vec::new(),
            helmert: Helmert::new(params.categories),
            largest: Vec::new(),
            scale: Self::cell_scale(params),
            joint_updates: params.joint_updates,
            #[cfg(test)]
            uncancelled_jacobian: 0.0,
        }
    }

    /// The initial tau^2 and its prior.
    pub(crate) fn cell_scale(params: &crate::config::NominalParams) -> CellScale {
        if params.sample_tau {
            CellScale::sampled(params.tau_shape, params.tau_scale)
        } else {
            CellScale::fixed(params.tau)
        }
    }

    /// K.
    pub(crate) fn classes(&self) -> usize {
        self.helmert.classes()
    }

    /// tau^2, sampled or fixed.
    pub(crate) fn tau_sq(&self) -> f64 {
        self.scale.tau_sq()
    }

    /// tau^2 where it is sampled.
    pub(crate) fn sampled_tau_sq(&self) -> Option<f64> {
        self.scale.is_sampled().then(|| self.scale.tau_sq())
    }

    pub(crate) fn set_tau_sq(&mut self, tau_sq: f64) {
        self.scale.set_tau_sq(tau_sq);
    }

    /// The class codes the utilities condition on.
    pub(crate) fn labels(&self) -> &[f64] {
        &self.labels
    }

    /// Replace the class codes; the caller validates them.
    pub(crate) fn set_labels(&mut self, y: &[f64]) {
        self.labels.copy_from_slice(y);
    }

    /// Row `i`'s contrasts from the columns of `total` into `f`, and their
    /// utilities into `g`.
    fn row_utilities(&self, total: &[f64], i: usize, f: &mut [f64], g: &mut [f64]) {
        let n = self.labels.len();
        for (slot, column) in f.iter_mut().zip(total.chunks_exact(n)) {
            *slot = column[i];
        }
        self.helmert.utilities(f, g);
    }

    /// The utilities of every row, row-major, from the columns of `total`.
    pub(crate) fn utilities(&self, total: &[f64]) -> Vec<f64> {
        let k = self.classes();
        let mut out = vec![0.0; self.labels.len() * k];
        let mut f = vec![0.0; k - 1];
        for (i, g) in out.chunks_exact_mut(k).enumerate() {
            self.row_utilities(total, i, &mut f, g);
        }
        out
    }

    /// Add the class probabilities of every row, row-major, to `sums`.
    pub(crate) fn add_class_probabilities(&self, total: &[f64], sums: &mut [f64]) {
        let k = self.classes();
        let (mut cdf, mut p) = (vec![0.0; k], vec![0.0; k]);
        let utilities = self.utilities(total);
        for (g, sums) in utilities.chunks_exact(k).zip(sums.chunks_exact_mut(k)) {
            class_probabilities(g, &mut cdf, &mut p);
            for (sum, p) in sums.iter_mut().zip(&p) {
                *sum += p;
            }
        }
    }

    /// tau^2 | theta from the number of cell values and (m / 2) sum
    /// |theta|^2.
    pub(crate) fn draw_tau_sq(&mut self, count: usize, half_sum_sq: f64, rng: &mut Rng) {
        self.scale.draw(count, half_sum_sq, rng);
    }

    /// The joint update of tau and the ensemble given the class codes and
    /// the residuals of the largest utilities: the factor the cell values
    /// are to be multiplied by.
    pub(crate) fn draw_joint_scale(
        &mut self,
        total: &[f64],
        prior_only: bool,
        rng: &mut Rng,
    ) -> Option<f64> {
        if !(self.joint_updates && self.scale.is_sampled()) {
            return None;
        }
        // Each row's residual, and the lead of its class over each other.
        let mut margins: Vec<(f64, f64)> = Vec::new();
        if !prior_only {
            let k = self.helmert.classes();
            margins.reserve(self.labels.len() * (k - 1));
            let (mut f, mut g) = (vec![0.0; k - 1], vec![0.0; k]);
            for (i, (&label, &largest)) in self.labels.iter().zip(&self.largest).enumerate() {
                self.row_utilities(total, i, &mut f, &mut g);
                let own = g[label as usize];
                for (class, &other) in g.iter().enumerate() {
                    if class != label as usize {
                        margins.push((largest - own, own - other));
                    }
                }
            }
        }
        #[cfg(test)]
        let uncancelled_jacobian = self.uncancelled_jacobian;
        self.scale.draw_joint(
            |factor| {
                let log_likelihood: f64 = margins
                    .iter()
                    .map(|&(residual, lead)| maths::ln_normal_cdf(residual + factor * lead))
                    .sum();
                #[cfg(test)]
                let log_likelihood = log_likelihood + uncancelled_jacobian * maths::ln(factor);
                log_likelihood
            },
            rng,
        )
    }
}

impl OutcomeModel for NominalOutcome {
    fn required_data(&self) -> RequiredData {
        RequiredData::Nominal
    }

    fn init(&mut self, y: &[f64]) {
        self.labels = y.to_vec();
        self.largest = vec![0.0; y.len()];
    }

    fn draw_extra(&mut self, _y: &[f64], _total: &[f64], _precision: &[f64], _rng: &mut Rng) {}

    /// The utilities of each row given its class, projected on the
    /// contrasts: r_i = H' z_i. Draw order per row: the largest, then the
    /// others in class order. The precisions are not read: the error
    /// covariance is the identity.
    fn working_response(
        &mut self,
        total: &[f64],
        _precision: &[f64],
        y: &mut [f64],
        rng: &mut Rng,
    ) {
        let n = self.labels.len();
        let k = self.helmert.classes();
        let (mut f, mut g, mut z) = (vec![0.0; k - 1], vec![0.0; k], vec![0.0; k]);
        let mut others = Vec::with_capacity(k - 1);
        for i in 0..n {
            self.row_utilities(total, i, &mut f, &mut g);
            let label = self.labels[i] as usize;
            others.clear();
            others.extend_from_slice(&g[..label]);
            others.extend_from_slice(&g[label + 1..]);
            let largest = draw_largest(g[label], &others, rng);
            self.largest[i] = largest;
            for (class, (slot, &mean)) in z.iter_mut().zip(&g).enumerate() {
                *slot = if class == label {
                    largest
                } else {
                    mean - rng::truncated_standard_normal_above(mean - largest, rng)
                };
            }
            self.helmert.contrasts(&z, &mut f);
            for (&value, column) in f.iter().zip(y.chunks_exact_mut(n)) {
                column[i] = value;
            }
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
mod unit {
    use super::*;
    use crate::config::NominalParams;
    use crate::rng::chain_rng;

    /// Column q, counted from one, of the K x (K - 1) matrix, written out.
    fn dense(classes: usize) -> Vec<Vec<f64>> {
        (0..classes)
            .map(|k| {
                (1..classes)
                    .map(|q| {
                        let norm = ((q * (q + 1)) as f64).sqrt();
                        match k.cmp(&q) {
                            std::cmp::Ordering::Less => 1.0 / norm,
                            std::cmp::Ordering::Equal => -(q as f64) / norm,
                            std::cmp::Ordering::Greater => 0.0,
                        }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn the_transforms_are_the_helmert_matrix_and_its_transpose() {
        for classes in 2..=7 {
            let helmert = Helmert::new(classes);
            let h = dense(classes);
            for q in 0..classes - 1 {
                assert!(h.iter().map(|row| row[q]).sum::<f64>().abs() < 1e-15);
                for r in 0..classes - 1 {
                    let product: f64 = h.iter().map(|row| row[q] * row[r]).sum();
                    assert!((product - f64::from(q == r)).abs() < 1e-15);
                }
            }
            let f: Vec<f64> = (1..classes).map(|q| (1.7 * q as f64).sin()).collect();
            let mut g = vec![0.0; classes];
            helmert.utilities(&f, &mut g);
            for (g, row) in g.iter().zip(&h) {
                let want: f64 = row.iter().zip(&f).map(|(h, f)| h * f).sum();
                assert!((g - want).abs() < 1e-14);
            }
            let z: Vec<f64> = (0..classes).map(|k| (2.3 * k as f64).cos()).collect();
            let mut r = vec![0.0; classes - 1];
            helmert.contrasts(&z, &mut r);
            for (q, r) in r.iter().enumerate() {
                let want: f64 = h.iter().zip(&z).map(|(row, z)| row[q] * z).sum();
                assert!((r - want).abs() < 1e-14);
            }
        }
    }

    fn probabilities(g: &[f64]) -> Vec<f64> {
        let mut p = vec![0.0; g.len()];
        class_probabilities(g, &mut vec![0.0; g.len()], &mut p);
        p
    }

    #[test]
    fn two_classes_reduce_to_the_probit_model() {
        let helmert = Helmert::new(2);
        for f in [-6.0, -2.3, -0.4, 0.0, 0.9, 4.0] {
            let mut g = [0.0; 2];
            helmert.utilities(&[f], &mut g);
            let p = probabilities(&g);
            for (p, want) in p.iter().zip([maths::normal_cdf(f), maths::normal_cdf(-f)]) {
                assert!((p / want - 1.0).abs() < 1e-7, "{p} vs {want} at {f}");
            }
        }
    }

    /// The rule against one of a hundredth of its step.
    #[test]
    fn class_probabilities_match_a_fine_rule() {
        for (g, tolerance) in [
            (vec![0.3, -0.1, -0.2], 1e-8),
            (vec![4.0, -1.0, -3.0], 1e-8),
            (vec![1.0, 1.0, -0.5, -0.5, -1.0], 1e-8),
            ((0..20).map(|k| (k as f64).sin()).collect(), 1e-5),
        ] {
            let p = probabilities(&g);
            assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-14);
            for (class, (p, &own)) in p.iter().zip(&g).enumerate() {
                let want: f64 = (0..4000)
                    .map(|i| {
                        let z = -10.0 + 0.005 * i as f64;
                        let others: f64 = g
                            .iter()
                            .enumerate()
                            .filter(|&(k, _)| k != class)
                            .map(|(_, v)| maths::normal_cdf(z - v))
                            .product();
                        0.005
                            * NORMAL_DENSITY_AT_ZERO
                            * maths::exp(-0.5 * (z - own).powi(2))
                            * others
                    })
                    .sum();
                assert!((p - want).abs() < tolerance, "class {class}: {p} vs {want}");
            }
        }
    }

    /// The first two moments of the largest utility against quadrature, a
    /// common and a rare class.
    #[test]
    fn the_largest_utility_has_its_conditional_moments() {
        let mut rng = chain_rng(7);
        for (own, others) in [
            (0.4, vec![0.1, -0.5]),
            (-2.0, vec![1.5, 0.5]),
            (3.0, vec![-1.0, -2.0]),
            (-1.0, vec![0.8, 0.5, 0.2, -0.1, -0.4]),
        ] {
            let mut moments = [0.0; 3];
            for i in 0..6000 {
                let w = -10.0 + 0.004 * i as f64;
                let density = others
                    .iter()
                    .fold(maths::exp(-0.5 * (w - own) * (w - own)), |density, g| {
                        density * maths::normal_cdf(w - g)
                    });
                for (power, slot) in (0..).zip(&mut moments) {
                    *slot += density * w.powi(power);
                }
            }
            let mean = moments[1] / moments[0];
            let variance = moments[2] / moments[0] - mean * mean;
            let n = 200_000.0;
            let draws: Vec<f64> = (0..200_000)
                .map(|_| draw_largest(own, &others, &mut rng))
                .collect();
            let average = draws.iter().sum::<f64>() / n;
            let spread = draws.iter().map(|w| (w - average).powi(2)).sum::<f64>() / n;
            assert!((average - mean).abs() < 4.0 * (variance / n).sqrt());
            assert!(
                (spread / variance - 1.0).abs() < 0.02,
                "{spread} vs {variance}"
            );
        }
    }

    /// The mean over many draws of the working response of one row with the
    /// contrasts `f` and class `label`.
    fn mean_working_response(f: &[f64], label: usize, rng: &mut Rng) -> Vec<f64> {
        let n = 200_000;
        let mut outcome = NominalOutcome::new(&NominalParams::new(f.len() + 1));
        outcome.init(&vec![label as f64; n]);
        let total: Vec<f64> = f.iter().flat_map(|&f| vec![f; n]).collect();
        let mut y = vec![0.0; total.len()];
        outcome.working_response(&total, &[], &mut y, rng);
        y.chunks_exact(n)
            .map(|column| column.iter().sum::<f64>() / n as f64)
            .collect()
    }

    /// The conditional mean of the utilities under four classes: that of
    /// the largest and, given it, those of the truncated normals below.
    #[test]
    fn the_working_response_has_its_conditional_mean() {
        let mut rng = chain_rng(8);
        let f = [0.9, -0.6, 0.4];
        let helmert = Helmert::new(4);
        let mut g = vec![0.0; 4];
        helmert.utilities(&f, &mut g);
        for label in 0..4 {
            let (mut mass, mut z) = (0.0, vec![0.0; 4]);
            for i in 0..6000 {
                let w = -10.0 + 0.004 * i as f64;
                let mut density = maths::exp(-0.5 * (w - g[label]).powi(2));
                for (k, g) in g.iter().enumerate() {
                    if k != label {
                        density *= maths::normal_cdf(w - g);
                    }
                }
                mass += density;
                for (k, (z, g)) in z.iter_mut().zip(&g).enumerate() {
                    let mean = if k == label {
                        w
                    } else {
                        g - inverse_mills(w - g)
                    };
                    *z += density * mean;
                }
            }
            z.iter_mut().for_each(|z| *z /= mass);
            let mut want = vec![0.0; 3];
            helmert.contrasts(&z, &mut want);
            for (got, want) in mean_working_response(&f, label, &mut rng).iter().zip(&want) {
                // The standard deviation of a contrast is at most one.
                let gap = (got - want).abs();
                assert!(gap < 4.0 / 200_000.0_f64.sqrt(), "{got} vs {want}");
            }
        }
    }

    /// At two classes the working response is the latent normal of the
    /// probit model, positive exactly under class 0.
    #[test]
    fn two_classes_have_the_latent_response_of_the_probit_model() {
        let mut rng = chain_rng(9);
        for f in [-1.2, 0.0, 0.7] {
            for (label, sign) in [(0, 1.0), (1, -1.0)] {
                let want = f + sign * inverse_mills(sign * f);
                let got = mean_working_response(&[f], label, &mut rng)[0];
                let gap = (got - want).abs();
                assert!(gap < 4.0 / 200_000.0_f64.sqrt(), "{got} vs {want}");
            }
        }
    }

    #[test]
    fn the_nominal_outcome_answers_the_contract() {
        let labels = [2.0, 0.0, 1.0, 2.0];
        let mut outcome = NominalOutcome::new(&NominalParams::new(3));
        outcome.init(&labels);
        assert_eq!(outcome.labels(), &labels);
        assert_eq!(outcome.required_data(), RequiredData::Nominal);
        assert_eq!(outcome.sigma2_mode(), Sigma2Mode::Fixed(1.0));
        assert_eq!(outcome.weights(), None);
        assert_eq!(outcome.predictive_quantile(0.0, 1.0, 0.5), None);
        assert_eq!((outcome.tau_sq(), outcome.sampled_tau_sq()), (1.0, None));
        let sampled = NominalOutcome::new(&NominalParams::new(3).with_tau_prior(2.0, 1.0));
        assert_eq!(sampled.sampled_tau_sq(), Some(1.0 / 3.0));

        // H H' z is z less its mean, which leaves its largest entry in
        // place.
        let mut rng = chain_rng(11);
        let mut y = vec![0.0; 8];
        outcome.working_response(&[0.0; 8], &[1.0; 4], &mut y, &mut rng);
        for (row, &label) in outcome.utilities(&y).chunks_exact(3).zip(&labels) {
            assert!(row.iter().all(|&z| z <= row[label as usize]));
        }
        outcome.set_labels(&[0.0, 1.0, 2.0, 0.0]);
        assert_eq!(outcome.labels(), &[0.0, 1.0, 2.0, 0.0]);
    }

    #[test]
    fn the_in_sample_rmse_is_over_rows_and_classes() {
        let mean = [0.7, 0.2, 0.1, 0.0, 1.0, 0.0];
        let want = ((0.09 + 0.04 + 0.01) / 6.0_f64).sqrt();
        assert!((in_sample_rmse(&mean, &[0.0, 1.0]) - want).abs() < 1e-15);
    }
}

#[cfg(test)]
mod tests {
    use crate::broken::Breakage;
    use crate::config::{Config, NominalParams, Outcome};
    use crate::data::Data;
    use crate::sampler::Sampler;
    use crate::tessellation::Tessellation;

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

    fn grid(lo: f64, hi: f64, steps: usize) -> Vec<f64> {
        (0..=steps)
            .map(|i| lo + (hi - lo) * i as f64 / steps as f64)
            .collect()
    }

    /// Posterior means of ln tau^2 and of the two contrasts of each cell
    /// of three classes, for cells with the class counts `cells`, by the
    /// trapezium rule over the contrasts and over the values of ln tau^2
    /// with their weights in `prior`. Independent of the engine: the
    /// normal distribution function through `erfc`, H written out.
    fn reference(cells: &[[f64; 3]], prior: &[(f64, f64)]) -> Vec<f64> {
        let phi = |v: f64| 0.5 * libm::erfc(-v * std::f64::consts::FRAC_1_SQRT_2);
        let (a, b) = (0.5_f64.sqrt(), (1.0_f64 / 6.0).sqrt());
        let nodes = grid(-14.0, 14.0, 140);
        let axis = grid(-9.0, 9.0, 90);
        // Each point of the plane, with the log likelihood of each cell.
        let mut points = Vec::new();
        for &f1 in &axis {
            for &f2 in &axis {
                let g = [a * f1 + b * f2, -a * f1 + b * f2, -2.0 * b * f2];
                let mut p = [0.0_f64; 3];
                for &z in &nodes {
                    let cdf = g.map(|v| phi(z - v));
                    let density = g.map(|v| (-0.5 * (z - v) * (z - v)).exp());
                    p[0] += density[0] * cdf[1] * cdf[2];
                    p[1] += density[1] * cdf[0] * cdf[2];
                    p[2] += density[2] * cdf[0] * cdf[1];
                }
                let total: f64 = p.iter().sum();
                let logs: Vec<f64> = cells
                    .iter()
                    .map(|counts| {
                        counts
                            .iter()
                            .zip(&p)
                            .map(|(n, p)| n * (p / total).max(1e-300).ln())
                            .sum()
                    })
                    .collect();
                points.push((f1, f2, logs));
            }
        }
        let mut total = 0.0;
        let mut sums = vec![0.0; 1 + 2 * cells.len()];
        for &(log_tau_sq, weight) in prior {
            let tau_sq = log_tau_sq.exp();
            let mut log_weight = weight.ln();
            let mut means = Vec::new();
            for cell in 0..cells.len() {
                let mut moments = [0.0; 3];
                for (f1, f2, logs) in &points {
                    let w = (logs[cell] - 0.5 * (f1 * f1 + f2 * f2) / tau_sq).exp() / tau_sq;
                    moments[0] += w;
                    moments[1] += w * f1;
                    moments[2] += w * f2;
                }
                log_weight += moments[0].ln();
                means.extend([moments[1] / moments[0], moments[2] / moments[0]]);
            }
            let weight = log_weight.exp();
            total += weight;
            sums[0] += weight * log_tau_sq;
            for (sum, mean) in sums[1..].iter_mut().zip(means) {
                *sum += weight * mean;
            }
        }
        sums.iter().map(|s| s / total).collect()
    }

    /// The largest |chain mean - reference| in MCSE over ln tau^2 and the
    /// contrasts of one fixed tessellation of two cells.
    fn discrepancy(params: NominalParams, breakage: Breakage, seed: u64) -> f64 {
        let n = 24;
        let xs = grid(-0.5, 0.5, n - 1);
        let labels: Vec<f64> = (0..n)
            .map(|i| match i {
                0..=5 => 0.0,
                6..=8 => 1.0,
                _ => [2.0, 1.0, 2.0, 0.0, 2.0][i % 5],
            })
            .collect();
        let x = Data::new(xs, n, 1).unwrap();
        let config = Config::new()
            .with_outcome(Outcome::Nominal(params.clone()))
            .with_m(1);
        let mut sampler = Sampler::pinned_prior(&config, &x, &labels, 1.0, seed).unwrap();
        sampler.breakage = breakage;
        sampler.fix_mean_tessellation(
            0,
            Tessellation {
                centres: vec![-0.35, 0.2],
                dims: vec![0],
                mus: vec![0.0; 2],
                betas: Vec::new(),
                contrasts: vec![0.0; 2],
                tau: None,
            },
        );
        let mut cells = [[0.0; 3]; 2];
        for (&cell, &label) in sampler.mean_cells(0).iter().zip(&labels) {
            cells[cell as usize][label as usize] += 1.0;
        }
        for _ in 0..1000 {
            sampler.conjugate_sweep();
        }
        let mut series = vec![Vec::new(); 5];
        for _ in 0..100_000 {
            sampler.conjugate_sweep();
            let t = &sampler.tessellations()[0];
            let log_tau_sq = sampler.mean_sigma_mu_sq().ln();
            let (first, second) = (t.contrast(0), t.contrast(1));
            let state = [log_tau_sq, first[0], second[0], first[1], second[1]];
            for (series, value) in series.iter_mut().zip(state) {
                series.push(value);
            }
        }
        let prior: Vec<(f64, f64)> = match params.sample_tau {
            false => vec![(2.0 * params.tau.ln(), 1.0)],
            true => grid(-5.0, 4.0, 90)
                .into_iter()
                .map(|v| {
                    let log = -params.tau_shape * v - params.tau_scale / v.exp();
                    (v, log.exp())
                })
                .collect(),
        };
        let skip = usize::from(!params.sample_tau);
        reference(&cells, &prior)
            .iter()
            .zip(&series)
            .skip(skip)
            .map(|(reference, series)| {
                let (mean, mcse) = batch_means_mcse(series);
                (mean - reference).abs() / mcse
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn fixed_tessellation_posterior_matches_quadrature() {
        let z = discrepancy(NominalParams::new(3).with_tau(1.0), Breakage::None, 41);
        assert!(z < 4.0, "{z} MCSE from the reference");
    }

    #[test]
    fn sampled_scale_matches_quadrature() {
        for (joint, seed) in [(true, 42), (false, 43)] {
            let params = NominalParams::new(3)
                .with_tau_prior(2.0, 1.0)
                .with_joint_updates(joint);
            let z = discrepancy(params, Breakage::None, seed);
            assert!(z < 4.0, "joint {joint}: {z} MCSE from the reference");
        }
    }

    #[test]
    fn an_uncancelled_scale_jacobian_is_rejected_by_the_known_answer_gate() {
        let z = discrepancy(
            NominalParams::new(3).with_tau_prior(2.0, 1.0),
            Breakage::UncancelledScaleJacobian,
            44,
        );
        assert!(
            z > 8.0,
            "the broken chain stayed at the reference: {z} MCSE"
        );
    }
}
