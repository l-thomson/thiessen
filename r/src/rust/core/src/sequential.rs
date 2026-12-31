//! The subset law of the Dirichlet inclusion prior: a tessellation's d
//! covariates are the first d distinct ones drawn one at a time with
//! weights s (Stone and Gosling, in preparation).
//!
//! The subset does not record the order of the draws, so its probability
//! sums over the d! orders,
//!
//! ```text
//! F(D; s) = sum over orders (i_1, ..., i_d) of prod_t s_{i_t} / W_t,
//! ```
//!
//! W_t being the weight not yet drawn before draw t. The sum is formed
//! over the 2^d subsets A of D from
//!
//! ```text
//! F(A) = sum_{i in A} F(A \ i) s_i / W(A \ i),   F({}) = 1,
//! ```
//!
//! W(B) = 1 - sum_{i in B} s_i, which is added up from the weights
//! outside B: a subtraction would lose the small weights when B holds
//! nearly all of the total. The latent order given D has the last member
//! i with probability F(D \ i) s_i / (W(D \ i) F(D)), then recursively.
//!
//! The same law arises when covariate i arrives at an Exponential(s_i)
//! time and D is the first d arrivals, draw t then being preceded by an
//! Exponential(W_t) wait. [`Weights::draw_arrivals`] draws those arrival
//! times given D: an order, then its waits.

use crate::maths;
use crate::rng::{uniform, Rng};

/// The largest dimension count under this law, whose cost doubles with
/// each dimension. The dimension-count prior is truncated here.
pub(crate) const MAX_DIMS: usize = 16;

/// A weight total below this is formed on the log scale.
const SMALL: f64 = 1e-290;

/// Weights over the columns, summing to 1. A small concentration puts
/// most of them far below the smallest positive `f64`, so the logarithms
/// are the state.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Weights {
    ln: Vec<f64>,
    values: Vec<f64>,
    cumulative: Vec<f64>,
}

impl Weights {
    /// The weights proportional to exp(`ln`).
    pub(crate) fn new(mut ln: Vec<f64>) -> Self {
        // The largest is taken out first: the total of what is left is then
        // rounded at the scale of 1, not of the logarithms.
        let max = ln.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        ln.iter_mut().for_each(|v| *v -= max);
        let total = ln_sum_exp(ln.iter().copied());
        ln.iter_mut().for_each(|v| *v -= total);
        let values: Vec<f64> = ln.iter().map(|&v| maths::exp(v)).collect();
        let cumulative = values
            .iter()
            .scan(0.0, |sum, &v| {
                *sum += v;
                Some(*sum)
            })
            .collect();
        Self {
            ln,
            values,
            cumulative,
        }
    }

    pub(crate) fn uniform(p: usize) -> Self {
        Self::new(vec![0.0; p])
    }

    pub(crate) fn len(&self) -> usize {
        self.ln.len()
    }

    pub(crate) fn ln(&self) -> &[f64] {
        &self.ln
    }

    /// The weights, those below the smallest positive `f64` at 0.
    pub(crate) fn values(&self) -> &[f64] {
        &self.values
    }

    fn outside<'a>(&'a self, dims: &'a [usize]) -> impl Iterator<Item = usize> + Clone + 'a {
        (0..self.len()).filter(move |col| !dims.contains(col))
    }

    /// ln of the total weight of the columns not in `dims`.
    pub(crate) fn ln_outside(&self, dims: &[usize]) -> f64 {
        let held: f64 = dims.iter().map(|&col| self.values[col]).sum();
        if held < 0.999 {
            return maths::ln(1.0 - held);
        }
        let rest: f64 = self.outside(dims).map(|col| self.values[col]).sum();
        if rest > SMALL {
            maths::ln(rest)
        } else {
            ln_sum_exp(self.outside(dims).map(|col| self.ln[col]))
        }
    }

    /// ln of the probability that [`draw_outside`](Self::draw_outside)
    /// returns `col`.
    pub(crate) fn ln_pick(&self, col: usize, dims: &[usize]) -> f64 {
        self.ln[col] - self.ln_outside(dims)
    }

    /// A column not in `dims`, with probability proportional to its
    /// weight. While `dims` holds less than nine tenths of the total,
    /// columns are drawn from all of them until one is outside; otherwise
    /// one uniform is inverted over the columns outside.
    pub(crate) fn draw_outside(&self, dims: &[usize], rng: &mut Rng) -> usize {
        let held: f64 = dims.iter().map(|&col| self.values[col]).sum();
        if held < 0.9 {
            loop {
                let u = uniform(rng) * self.cumulative[self.len() - 1];
                let col = self.cumulative.partition_point(|&c| c <= u);
                if col < self.len() && !dims.contains(&col) {
                    return col;
                }
            }
        }
        let ln_total = self.ln_outside(dims);
        let u = uniform(rng);
        let mut cumulative = 0.0;
        let mut heaviest = (f64::NEG_INFINITY, 0);
        for col in self.outside(dims) {
            cumulative += maths::exp(self.ln[col] - ln_total);
            if u < cumulative {
                return col;
            }
            if self.ln[col] > heaviest.0 {
                heaviest = (self.ln[col], col);
            }
        }
        // Rounding left the cumulative total below u.
        heaviest.1
    }

    /// ln F(D; s) for the columns `dims`.
    pub(crate) fn ln_subset_prob(&self, dims: &[usize]) -> f64 {
        if dims.len() == self.len() {
            return 0.0;
        }
        maths::ln(Orders::new(self, dims).total())
    }

    /// The arrival times of the columns `dims` given that they are the
    /// first arrivals, as (column, ln time) in the order of arrival. One
    /// uniform per column for the order, then one per wait.
    pub(crate) fn draw_arrivals(&self, dims: &[usize], rng: &mut Rng) -> Vec<(usize, f64)> {
        let orders = Orders::new(self, dims);
        let mut ln_time = f64::NEG_INFINITY;
        let mut drawn = 0;
        orders
            .draw(rng)
            .into_iter()
            .map(|member| {
                let ln_wait = maths::ln(-maths::ln(1.0 - uniform(rng))) - orders.ln_outside(drawn);
                ln_time = ln_add_exp(ln_time, ln_wait);
                drawn |= 1 << member;
                (dims[member], ln_time)
            })
            .collect()
    }
}

/// The recursion over the subsets of one tessellation's columns, a
/// subset being a bit set over the positions in `dims`.
struct Orders {
    ln_members: Vec<f64>,
    ln_rest: f64,
    members: Vec<f64>,
    /// W(B), the weight outside each subset B.
    outside: Vec<f64>,
    /// F(A) of each subset A.
    prob: Vec<f64>,
}

impl Orders {
    fn new(weights: &Weights, dims: &[usize]) -> Self {
        let d = dims.len();
        debug_assert!((1..=MAX_DIMS).contains(&d));
        let ln_rest = if d == weights.len() {
            f64::NEG_INFINITY
        } else {
            weights.ln_outside(dims)
        };
        let full = (1_usize << d) - 1;
        let mut orders = Self {
            ln_members: dims.iter().map(|&col| weights.ln[col]).collect(),
            members: dims.iter().map(|&col| weights.values[col]).collect(),
            ln_rest,
            outside: vec![0.0; full + 1],
            prob: vec![0.0; full + 1],
        };
        orders.outside[full] = maths::exp(ln_rest);
        for b in (0..full).rev() {
            let member = (!b).trailing_zeros() as usize;
            orders.outside[b] = orders.outside[b | 1 << member] + orders.members[member];
        }
        orders.prob[0] = 1.0;
        for a in 1..=full {
            orders.prob[a] = members_of(a).map(|i| orders.last(i, a)).sum();
        }
        orders
    }

    /// F(D).
    fn total(&self) -> f64 {
        self.prob[self.prob.len() - 1]
    }

    /// The part of F(A) from the orders whose last member is `i`.
    fn last(&self, i: usize, a: usize) -> f64 {
        let before = a & !(1 << i);
        let share = if self.outside[before] > SMALL {
            self.members[i] / self.outside[before]
        } else {
            maths::exp(self.ln_members[i] - self.ln_outside(before))
        };
        self.prob[before] * share
    }

    /// ln W(B).
    fn ln_outside(&self, b: usize) -> f64 {
        if self.outside[b] > SMALL {
            return maths::ln(self.outside[b]);
        }
        let full = self.prob.len() - 1;
        let members = members_of(full & !b).map(|i| self.ln_members[i]);
        ln_sum_exp(members.chain(std::iter::once(self.ln_rest)))
    }

    /// An order of the members given the subset, first to last.
    fn draw(&self, rng: &mut Rng) -> Vec<usize> {
        let mut left = self.prob.len() - 1;
        let mut order = Vec::with_capacity(self.members.len());
        while left != 0 {
            let u = uniform(rng) * self.prob[left];
            let mut cumulative = 0.0;
            let member = members_of(left)
                .find(|&i| {
                    cumulative += self.last(i, left);
                    u < cumulative
                })
                .unwrap_or_else(|| left.trailing_zeros() as usize);
            order.push(member);
            left &= !(1 << member);
        }
        order.reverse();
        order
    }
}

/// The positions set in `a`, ascending.
fn members_of(mut a: usize) -> impl Iterator<Item = usize> + Clone {
    std::iter::from_fn(move || {
        (a != 0).then(|| {
            let i = a.trailing_zeros() as usize;
            a &= a - 1;
            i
        })
    })
}

/// ln(e^a + e^b).
pub(crate) fn ln_add_exp(a: f64, b: f64) -> f64 {
    let (high, low) = if a >= b { (a, b) } else { (b, a) };
    if low == f64::NEG_INFINITY {
        return high;
    }
    high + maths::ln_1p(maths::exp(low - high))
}

/// ln of the sum of the exponentials.
pub(crate) fn ln_sum_exp(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let max = values.clone().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return max;
    }
    max + maths::ln(values.map(|v| maths::exp(v - max)).sum())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::chain_rng;

    fn weights(values: &[f64]) -> Weights {
        Weights::new(values.iter().map(|&v| maths::ln(v)).collect())
    }

    /// Every order of `items`.
    fn orders(items: &[usize]) -> Vec<Vec<usize>> {
        if items.is_empty() {
            return vec![Vec::new()];
        }
        let mut out = Vec::new();
        for (k, &first) in items.iter().enumerate() {
            let mut rest = items.to_vec();
            rest.remove(k);
            for mut order in orders(&rest) {
                order.insert(0, first);
                out.push(order);
            }
        }
        out
    }

    /// The probability of drawing `order` one at a time.
    fn order_prob(s: &[f64], order: &[usize]) -> f64 {
        let mut left = 1.0;
        let mut prob = 1.0;
        for &col in order {
            prob *= s[col] / left;
            left -= s[col];
        }
        prob
    }

    fn subsets(p: usize, d: usize) -> Vec<Vec<usize>> {
        (0..1_usize << p)
            .filter(|a| a.count_ones() as usize == d)
            .map(|a| members_of(a).collect())
            .collect()
    }

    /// F(D; s) = integral of r e^{-r t} prod (1 - e^{-s_i t}) dt, r the
    /// weight outside D: every member arrives before the first of the
    /// others. By the trapezoidal rule in ln t.
    fn by_arrivals(ln_members: &[f64], ln_rest: f64) -> f64 {
        let step = 0.01;
        (-6000..1000)
            .map(|k| {
                let v = f64::from(k) * step;
                let inside: f64 = ln_members
                    .iter()
                    .map(|&ln_s| -libm::expm1(-(ln_s - ln_rest + v).exp()))
                    .product();
                step * (v - v.exp()).exp() * inside
            })
            .sum()
    }

    #[test]
    fn the_recursion_sums_over_the_orders() {
        let s = [0.4, 0.05, 0.25, 0.1, 0.2];
        let w = weights(&s);
        for d in 1..=4 {
            let mut total = 0.0;
            for dims in subsets(5, d) {
                let expected: f64 = orders(&dims).iter().map(|o| order_prob(&s, o)).sum();
                let got = w.ln_subset_prob(&dims).exp();
                assert!((got / expected - 1.0).abs() < 1e-13, "{dims:?}: {got}");
                total += got;
            }
            assert!((total - 1.0).abs() < 1e-13, "d = {d}: {total}");
        }
        assert_eq!(w.ln_subset_prob(&[3, 1, 0, 4, 2]), 0.0);
    }

    /// Weights far below the smallest positive `f64`, against the integral
    /// form, which depends on the ratios to the outside weight alone.
    #[test]
    fn the_recursion_holds_for_weights_out_of_range() {
        for ln in [
            vec![0.0, -0.5, -900.0, -901.0, -903.0],
            vec![0.0, -800.0, -1600.0, -1601.0, -1599.5],
            vec![0.0, -2.0, -4.0, -6.0, -8.0],
            vec![-3.0, -1.0, -2.0, 0.0, -745.0],
        ] {
            let w = Weights::new(ln);
            for d in 1..=4 {
                for dims in subsets(5, d) {
                    let ln_members: Vec<f64> = dims.iter().map(|&col| w.ln()[col]).collect();
                    let expected = by_arrivals(&ln_members, w.ln_outside(&dims));
                    let got = w.ln_subset_prob(&dims).exp();
                    assert!(
                        (got - expected).abs() <= 1e-9 * expected,
                        "{:?} {dims:?}: {got} against {expected}",
                        w.ln()
                    );
                }
            }
        }
    }

    #[test]
    fn the_largest_subset_matches_the_integral() {
        let ln: Vec<f64> = (0..40).map(|i| -0.3 * f64::from(i % 11)).collect();
        let w = Weights::new(ln);
        let dims: Vec<usize> = (0..MAX_DIMS).map(|i| 2 * i).collect();
        let ln_members: Vec<f64> = dims.iter().map(|&col| w.ln()[col]).collect();
        let expected = by_arrivals(&ln_members, w.ln_outside(&dims));
        let got = w.ln_subset_prob(&dims).exp();
        assert!((got / expected - 1.0).abs() < 1e-9, "{got} {expected}");
    }

    #[test]
    fn columns_are_drawn_in_proportion_to_their_weight() {
        let mut rng = chain_rng(3);
        // The second set of dimensions holds over nine tenths of the
        // total, the third all but e^-800 of it.
        for (ln, dims) in [
            (vec![0.0, 0.5, 1.0, -1.0], vec![1]),
            (vec![4.0, 0.5, 1.0, -1.0], vec![0]),
            (vec![0.0, -800.0, -801.0, -799.0], vec![0]),
        ] {
            let w = Weights::new(ln);
            let n = 100_000;
            let mut counts = [0_usize; 4];
            for _ in 0..n {
                counts[w.draw_outside(&dims, &mut rng)] += 1;
            }
            for (col, &count) in counts.iter().enumerate() {
                let expected = if dims.contains(&col) {
                    0.0
                } else {
                    w.ln_pick(col, &dims).exp()
                };
                let share = count as f64 / n as f64;
                assert!(
                    (share - expected).abs() < 0.01,
                    "{dims:?} {col}: {share} against {expected}"
                );
            }
        }
    }

    /// Given D, an order has probability in proportion to its own, and the
    /// waits are exponential at the rates of the weights not yet drawn.
    #[test]
    fn arrivals_follow_the_orders_and_the_waits() {
        let s = [0.45, 0.3, 0.15, 0.06, 0.04];
        let w = weights(&s);
        let dims = [2, 0, 1];
        let all = orders(&dims);
        let total: f64 = all.iter().map(|o| order_prob(&s, o)).sum();
        let mut rng = chain_rng(8);
        let n = 200_000;
        let mut counts = vec![0_usize; all.len()];
        let mut scaled_waits = [0.0; 3];
        for _ in 0..n {
            let arrivals = w.draw_arrivals(&dims, &mut rng);
            let order: Vec<usize> = arrivals.iter().map(|&(col, _)| col).collect();
            counts[all.iter().position(|o| *o == order).unwrap()] += 1;
            let (mut left, mut time) = (1.0, 0.0);
            for (scaled, &(col, ln_time)) in scaled_waits.iter_mut().zip(&arrivals) {
                *scaled += left * (ln_time.exp() - time) / n as f64;
                time = ln_time.exp();
                left -= s[col];
            }
        }
        for (order, count) in all.iter().zip(counts) {
            let expected = order_prob(&s, order) / total;
            let share = count as f64 / n as f64;
            assert!(
                (share - expected).abs() < 0.005,
                "{order:?}: {share} against {expected}"
            );
        }
        for wait in scaled_waits {
            assert!((wait - 1.0).abs() < 0.01, "{wait}");
        }
    }

    #[test]
    fn arrivals_stay_finite_for_weights_out_of_range() {
        let w = Weights::new(vec![0.0, -1.0, -900.0, -950.0]);
        let mut rng = chain_rng(4);
        for _ in 0..1000 {
            let arrivals = w.draw_arrivals(&[2, 0, 1], &mut rng);
            assert_eq!(arrivals[2].0, 2);
            assert!((arrivals[2].1 - 900.0).abs() < 20.0, "{arrivals:?}");
        }
    }
}
