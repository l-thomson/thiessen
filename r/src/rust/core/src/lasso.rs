//! The residual standard deviation of a Lasso fit, for the calibration of
//! the sigma^2 prior where least squares has too many columns: the root of
//! the cross-validated mean squared error at the penalty that minimises
//! it.
//!
//! The steps are those of `cv.glmnet` at its defaults: standardised
//! columns, 100 penalties equally spaced on the log scale from the
//! smallest that leaves every coefficient at zero, ten folds, and cyclic
//! coordinate descent with warm starts (Friedman, Hastie and Tibshirani
//! 2010). Every fold is fitted at the penalties of the fit to all rows,
//! where `cv.glmnet` interpolates. The folds are drawn from a fixed seed,
//! not the chain's: the prior is then the same for every chain.
//!
//! # References
//!
//! - Friedman, J., Hastie, T. and Tibshirani, R. (2010). Regularization
//!   paths for generalized linear models via coordinate descent. Journal
//!   of Statistical Software 33(1), 1-22.

use crate::data::Data;
use crate::maths;
use crate::rng;

const PENALTIES: usize = 100;
const FOLDS: usize = 10;
const FOLD_SEED: u64 = 0;

/// Convergence of a coordinate pass: the largest change in fit from one
/// coefficient, relative to the variance of the response.
const TOLERANCE: f64 = 1e-7;

/// The share of the variance explained at which the path stops.
const SATURATED: f64 = 0.999;

/// The cross-validated root mean squared error at the best penalty.
/// `None` below three rows, for a response that is constant in a fold's
/// training rows, and where the error is not positive.
pub(crate) fn cv_residual_sd(x: &Data, y: &[f64]) -> Option<f64> {
    let n = y.len();
    let folds = FOLDS.min(n);
    if folds < 3 {
        return None;
    }
    let fold = assign_folds(n, folds);
    let all: Vec<usize> = (0..n).collect();
    let mut full = Fit::new(x, y, &all)?;
    let ratio: f64 = if n < x.n_cols() { 1e-2 } else { 1e-4 };
    let largest = full.largest_penalty();
    let mut penalties = Vec::with_capacity(PENALTIES);
    for k in 0..PENALTIES {
        let penalty = largest * maths::exp(maths::ln(ratio) * k as f64 / (PENALTIES - 1) as f64);
        penalties.push(penalty);
        full.descend(penalty);
        if full.explained() > SATURATED {
            break;
        }
    }

    let mut sse = vec![0.0; penalties.len()];
    for k in 0..folds {
        let (held, kept): (Vec<usize>, Vec<usize>) = all.iter().partition(|&&i| fold[i] == k);
        let mut fit = Fit::new(x, y, &kept)?;
        for (sse, &penalty) in sse.iter_mut().zip(&penalties) {
            if fit.explained() <= SATURATED {
                fit.descend(penalty);
            }
            *sse += held
                .iter()
                .map(|&i| (y[i] - fit.predict(x.row(i))).powi(2))
                .sum::<f64>();
        }
    }
    let best = sse.into_iter().fold(f64::INFINITY, f64::min);
    let sd = (best / n as f64).sqrt();
    (sd.is_finite() && sd > 0.0).then_some(sd)
}

/// The fold of each row: sizes that differ by one at most, in a fixed
/// random order.
fn assign_folds(n: usize, folds: usize) -> Vec<usize> {
    let mut rng = rng::chain_rng(FOLD_SEED);
    let mut fold: Vec<usize> = (0..n).map(|i| i % folds).collect();
    for i in (1..n).rev() {
        fold.swap(i, rng::uniform_index(i + 1, &mut rng));
    }
    fold
}

/// One fit along the path, on standardised columns.
struct Fit {
    n: usize,
    /// Standardised columns, one after the other; a constant one is zero.
    columns: Vec<f64>,
    mean: Vec<f64>,
    sd: Vec<f64>,
    y_mean: f64,
    y_variance: f64,
    residual: Vec<f64>,
    beta: Vec<f64>,
    active: Vec<usize>,
}

impl Fit {
    fn new(x: &Data, y: &[f64], rows: &[usize]) -> Option<Self> {
        let n = rows.len();
        let size = n as f64;
        let p = x.n_cols();
        let mut columns = Vec::with_capacity(n * p);
        let (mut mean, mut sd) = (Vec::with_capacity(p), Vec::with_capacity(p));
        for col in 0..p {
            let start = columns.len();
            columns.extend(rows.iter().map(|&i| x.row(i)[col]));
            let values = &mut columns[start..];
            let m = values.iter().sum::<f64>() / size;
            let v = values.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / size;
            let scale = if v > 1e-24 { v.sqrt() } else { f64::INFINITY };
            values.iter_mut().for_each(|v| *v = (*v - m) / scale);
            mean.push(m);
            sd.push(scale);
        }
        let y_mean = rows.iter().map(|&i| y[i]).sum::<f64>() / size;
        let residual: Vec<f64> = rows.iter().map(|&i| y[i] - y_mean).collect();
        let y_variance = residual.iter().map(|r| r * r).sum::<f64>() / size;
        (y_variance > 0.0).then_some(Self {
            n,
            columns,
            mean,
            sd,
            y_mean,
            y_variance,
            residual,
            beta: vec![0.0; p],
            active: Vec::new(),
        })
    }

    fn column(&self, col: usize) -> &[f64] {
        &self.columns[col * self.n..(col + 1) * self.n]
    }

    fn covariance(&self, col: usize) -> f64 {
        let products = self.column(col).iter().zip(&self.residual);
        products.map(|(x, r)| x * r).sum::<f64>() / self.n as f64
    }

    /// The smallest penalty at which every coefficient is zero.
    fn largest_penalty(&self) -> f64 {
        (0..self.beta.len())
            .map(|col| self.covariance(col).abs())
            .fold(0.0, f64::max)
    }

    /// The share of the response's variance the fit explains.
    fn explained(&self) -> f64 {
        let rss = self.residual.iter().map(|r| r * r).sum::<f64>();
        1.0 - rss / self.n as f64 / self.y_variance
    }

    /// Minimise the penalised loss at `penalty` from the coefficients in
    /// force: passes over every column until one changes nothing, each
    /// followed by passes over the columns that have entered.
    fn descend(&mut self, penalty: f64) {
        while self.pass(0..self.beta.len(), penalty) {
            let active = std::mem::take(&mut self.active);
            while self.pass(active.iter().copied(), penalty) {}
            self.active = active;
        }
    }

    /// One pass; whether a coefficient changed the fit.
    fn pass(&mut self, cols: impl Iterator<Item = usize>, penalty: f64) -> bool {
        let mut largest = 0.0_f64;
        for col in cols {
            if self.sd[col].is_infinite() {
                continue;
            }
            let old = self.beta[col];
            let target = self.covariance(col) + old;
            let new = target.signum() * (target.abs() - penalty).max(0.0);
            if new == old {
                continue;
            }
            if old == 0.0 && !self.active.contains(&col) {
                self.active.push(col);
            }
            self.beta[col] = new;
            let change = new - old;
            let values = &self.columns[col * self.n..(col + 1) * self.n];
            for (r, x) in self.residual.iter_mut().zip(values) {
                *r -= change * x;
            }
            largest = largest.max(change * change);
        }
        largest > TOLERANCE * self.y_variance
    }

    fn predict(&self, row: &[f64]) -> f64 {
        let slopes = (0..row.len()).filter(|&col| self.beta[col] != 0.0);
        self.y_mean
            + slopes
                .map(|col| self.beta[col] * (row[col] - self.mean[col]) / self.sd[col])
                .sum::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fixed data with three columns that matter, on unequal scales.
    fn problem(n: usize, p: usize) -> (Data, Vec<f64>) {
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..p)
                    .map(|j| (j % 3 + 1) as f64 * libm::sin((i * (2 * j + 3) + j * j) as f64))
                    .collect()
            })
            .collect();
        let y = rows
            .iter()
            .enumerate()
            .map(|(i, r)| 2.0 * r[0] - r[1] + 0.5 * r[2] + libm::cos((7 * i * i) as f64))
            .collect();
        (Data::from_rows(&rows).unwrap(), y)
    }

    /// At the minimum the covariance of a standardised column with the
    /// residual is the penalty with the sign of its coefficient, and at
    /// most the penalty where the coefficient is zero.
    #[test]
    fn the_descent_stops_at_the_minimum() {
        for (n, p) in [(40, 6), (20, 60)] {
            let (x, y) = problem(n, p);
            let rows: Vec<usize> = (0..n).collect();
            let mut fit = Fit::new(&x, &y, &rows).unwrap();
            let largest = fit.largest_penalty();
            fit.descend(largest);
            assert!(fit.beta.iter().all(|&b| b == 0.0));
            for share in [0.5, 0.1, 0.03] {
                let penalty = share * largest;
                fit.descend(penalty);
                assert!(fit.beta.iter().any(|&b| b != 0.0));
                for (col, &beta) in fit.beta.iter().enumerate() {
                    let covariance = fit.covariance(col);
                    let gap = if beta == 0.0 {
                        (covariance.abs() - penalty).max(0.0)
                    } else {
                        (covariance - penalty * beta.signum()).abs()
                    };
                    assert!(gap < 2e-3, "{n} x {p}, column {col}: {gap}");
                }
            }
        }
    }

    /// The root of min(cvm) of cv.glmnet(x, y, lambda, foldid) on the same
    /// folds, lambda being the path of the fit to every row; glmnet 5.0
    /// with thresh = 1e-12. Without lambda each fold follows its own path
    /// and the errors are interpolated.
    #[test]
    fn the_error_is_that_of_cv_glmnet() {
        for (n, p, expected) in [(40, 6, 0.652562700194), (60, 80, 0.787536771234)] {
            let (x, y) = problem(n, p);
            let sd = cv_residual_sd(&x, &y).unwrap();
            assert!((sd / expected - 1.0).abs() < 1e-3, "{n} x {p}: {sd}");
        }
    }

    #[test]
    fn degenerate_data_give_no_estimate() {
        let (x, _) = problem(10, 3);
        assert_eq!(cv_residual_sd(&x, &[1.0; 10]), None);
        let (x, y) = problem(2, 3);
        assert_eq!(cv_residual_sd(&x, &y), None);
    }

    #[test]
    fn a_constant_column_is_left_out() {
        let (x, y) = problem(40, 6);
        let with_constant: Vec<Vec<f64>> = (0..40).map(|i| [x.row(i), &[3.0]].concat()).collect();
        let widened = Data::from_rows(&with_constant).unwrap();
        assert_eq!(cv_residual_sd(&widened, &y), cv_residual_sd(&x, &y));
    }
}
