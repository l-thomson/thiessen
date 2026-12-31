//! An ensemble of tessellations over one conjugate cell family: the
//! tessellations, their assignment caches, the running total, and the
//! backfitting sweep of Stone and Gosling (2025, Algorithm 1) with the
//! Metropolis-Hastings structural moves. The Gaussian mean function is an
//! additive ensemble of [`GaussianCells`](crate::cells::GaussianCells); the
//! heteroscedastic variance function is a multiplicative ensemble of
//! [`InverseGammaCells`](crate::cells::InverseGammaCells).

#[cfg(feature = "experimental")]
use crate::cells::GaussianCells;
use crate::cells::{CellFamily, Context, Stats};
use crate::data::Data;
use crate::geometry::Geometry;
use crate::maths;
#[cfg(feature = "experimental")]
use crate::momentum::Gains;
#[cfg(feature = "experimental")]
use crate::moves::SubsetPrior;
use crate::moves::{self, Prior};
use crate::rng::{self, Rng};
use crate::tessellation::{Assignment, Tessellation};

/// The standard deviation of the soft-membership bandwidth proposal on
/// ln tau.
const BANDWIDTH_STEP: f64 = 0.5;

/// Writes the cell of every training row under tessellation `j` into the
/// buffer, replacing its contents.
#[cfg(feature = "experimental")]
pub(crate) type CellSource<'a> = &'a dyn Fn(usize, &mut Vec<usize>);

/// The tessellations of one cell family and their running total at the
/// training rows.
#[derive(Debug, Clone)]
pub(crate) struct Ensemble<F: CellFamily> {
    family: F,
    prior: Prior,
    /// Rate of the exponential prior on the soft-membership bandwidth;
    /// `None` under hard membership.
    bandwidth_rate: Option<f64>,
    tessellations: Vec<Tessellation>,
    /// One per tessellation once built, empty until then:
    /// [`assign`](Self::assign) builds them and a sweep calls it first.
    assignments: Vec<Assignment>,
    /// The combined value of the ensemble at each training row, the rows
    /// of one contrast after those of another.
    total: Vec<f64>,
    /// Whether `total` holds each row's values folded over the
    /// tessellations in order from the identity, as a restore leaves it,
    /// rather than a running total updated by sweeps.
    folded: bool,
    /// For the sweep in progress, [`Context::uniform`]'s running sums;
    /// empty when the weights differ.
    running: Vec<f64>,
    scratch: Scratch<F::Stats>,
    #[cfg(feature = "experimental")]
    gains: Option<Gains>,
}

/// The running sums of `weights` into `out` when every weight has the
/// same bits: entry c is c copies added in turn from zero. Empty
/// otherwise.
fn running_sums(weights: &[f64], out: &mut Vec<f64>) {
    out.clear();
    let Some(&w) = weights.first() else {
        return;
    };
    if weights.iter().any(|v| v.to_bits() != w.to_bits()) {
        return;
    }
    let mut sum = 0.0;
    out.push(sum);
    for _ in weights {
        sum += w;
        out.push(sum);
    }
}

/// [`Context::uniform`] from [`running_sums`].
fn uniform_of(running: &[f64]) -> Option<&[f64]> {
    (!running.is_empty()).then_some(running)
}

/// The buffers of one backfitting step, kept across steps with their
/// capacity. A proposal is built here and swapped into the ensemble on
/// acceptance, so the hard-membership path allocates nothing per step.
#[derive(Debug, Clone)]
struct Scratch<S> {
    partials: Vec<f64>,
    /// Scratch of the streaming assignment paths.
    keys: Vec<f64>,
    tessellation: Tessellation,
    assignment: Assignment,
    /// Statistics of the proposal; after an accepting swap, of the
    /// tessellation the proposal replaced.
    proposed: S,
    /// Statistics of the tessellation in the ensemble.
    current: S,
    values: Vec<f64>,
    slopes: Vec<f64>,
    /// Whether `partials` and `current` already hold the next
    /// tessellation's, formed in the previous tessellation's running-total
    /// pass.
    primed: bool,
}

impl<S: Default> Default for Scratch<S> {
    fn default() -> Self {
        Self {
            partials: Vec::new(),
            keys: Vec::new(),
            tessellation: Tessellation::empty(),
            assignment: Assignment::default(),
            proposed: S::default(),
            current: S::default(),
            values: Vec::new(),
            slopes: Vec::new(),
            primed: false,
        }
    }
}

impl<F: CellFamily> Ensemble<F> {
    /// `m` single-cell tessellations on one covariate each, every cell
    /// holding `cell_value`, the total set to `total` at every row, the
    /// assignment caches not built. Draw order per tessellation: the
    /// covariate, then the centre coordinate, then, under soft
    /// membership, the bandwidth from its prior.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        family: F,
        prior: Prior,
        bandwidth_rate: Option<f64>,
        x: &Data,
        m: usize,
        cell_value: f64,
        total: f64,
        rng: &mut Rng,
    ) -> Self {
        let tessellations: Vec<Tessellation> = (0..m)
            .map(|_| {
                let dim = prior.initial_dim(rng);
                let centre = prior.coordinate(dim, rng);
                let tau = bandwidth_rate.map(|rate| -maths::ln(1.0 - rng::uniform(rng)) / rate);
                Tessellation {
                    centres: vec![centre],
                    dims: vec![dim],
                    mus: vec![cell_value],
                    betas: Vec::new(),
                    contrasts: vec![cell_value; family.contrasts() - 1],
                    tau,
                }
            })
            .collect();
        Self {
            total: vec![total; x.n_rows() * family.contrasts()],
            family,
            prior,
            bandwidth_rate,
            tessellations,
            assignments: Vec::new(),
            folded: false,
            running: Vec::new(),
            scratch: Scratch::default(),
            #[cfg(feature = "experimental")]
            gains: None,
        }
    }

    #[cfg(any(test, feature = "experimental"))]
    pub(crate) fn family(&self) -> &F {
        &self.family
    }

    pub(crate) fn tessellations(&self) -> &[Tessellation] {
        &self.tessellations
    }

    pub(crate) fn geometry(&self) -> &Geometry {
        &self.prior.geometry
    }

    pub(crate) fn total(&self) -> &[f64] {
        &self.total
    }

    /// The total when it holds each row's values folded over the
    /// tessellations in order since a restore, with no sweep since.
    pub(crate) fn folded_total(&self) -> Option<&[f64]> {
        self.folded.then_some(self.total.as_slice())
    }

    /// Replace the subset prior; the updates of the inclusion weights write
    /// the sampled weights here each sweep.
    #[cfg(feature = "experimental")]
    pub(crate) fn set_subset_prior(&mut self, subsets: SubsetPrior) {
        self.prior.subsets = Some(subsets);
    }

    /// Where the next sweep records its covariate proposals; `None` for
    /// nowhere.
    #[cfg(feature = "experimental")]
    pub(crate) fn set_gains(&mut self, gains: Option<Gains>) {
        self.gains = gains;
    }

    #[cfg(feature = "experimental")]
    pub(crate) fn take_gains(&mut self) -> Option<Gains> {
        self.gains.take()
    }

    /// The cell of every training row under each tessellation; empty
    /// while the caches are not built.
    pub(crate) fn assignments(&self) -> &[Assignment] {
        &self.assignments
    }

    /// Build the assignment caches of the training rows `x`, unless built.
    pub(crate) fn assign(&mut self, x: &Data) {
        self.folded = false;
        if self.assignments.len() != self.tessellations.len() {
            let geometry = &self.prior.geometry;
            self.assignments = self
                .tessellations
                .iter()
                .map(|t| Assignment::full(x, t, geometry))
                .collect();
        }
    }

    /// Drop the assignment caches; the next sweep rebuilds them.
    #[cfg(feature = "experimental")]
    pub(crate) fn release_assignments(&mut self) {
        self.assignments = Vec::new();
    }

    /// Each training row's value under hard membership, summed over the
    /// tessellations in order from zero, laid out as the total. Where the
    /// caches are not built one tessellation is assigned at a time.
    pub(crate) fn hard_values(&self, x: &Data) -> Vec<f64> {
        let n = x.n_rows();
        let cached = self.assignments.len() == self.tessellations.len();
        let mut values = vec![0.0; self.total.len()];
        let mut scratch = Assignment::default();
        for (j, t) in self.tessellations.iter().enumerate() {
            let cells = if cached {
                &self.assignments[j].cells
            } else {
                Assignment::full_into(x, t, &self.prior.geometry, &mut scratch);
                &scratch.cells
            };
            let (first, others) = values.split_at_mut(n);
            for (i, (v, &cell)) in first.iter_mut().zip(cells).enumerate() {
                *v += t.value_in_cell(cell as usize, x.row(i));
            }
            for (r, values) in (1..).zip(others.chunks_exact_mut(n)) {
                let contrast = t.contrast(r);
                for (v, &cell) in values.iter_mut().zip(cells) {
                    *v += contrast[cell as usize];
                }
            }
        }
        values
    }

    /// Replace every tessellation by `tessellations`, of the same count,
    /// rebuilding the total and leaving the assignment caches unbuilt;
    /// one tessellation's assignment is held at a time. `identity` is the
    /// family's neutral value, 0 for an additive ensemble and 1 for a
    /// multiplicative one: each row's total folds the tessellations'
    /// values into it through the family's own update. Returns the index
    /// of the first tessellation with a cell no training row falls in.
    #[cfg(feature = "experimental")]
    pub(crate) fn restore(
        &mut self,
        x: &Data,
        tessellations: Vec<Tessellation>,
        identity: f64,
    ) -> std::result::Result<(), usize> {
        debug_assert_eq!(tessellations.len(), self.tessellations.len());
        let geometry = &self.prior.geometry;
        let mut a = Assignment::default();
        for (j, t) in tessellations.iter().enumerate() {
            Assignment::full_into(x, t, geometry, &mut a);
            let mut occupied = vec![false; t.n_cells()];
            a.cells.iter().for_each(|&k| occupied[k as usize] = true);
            if occupied.iter().any(|&o| !o) {
                return Err(j);
            }
        }
        for (r, totals) in self.total.chunks_exact_mut(x.n_rows()).enumerate() {
            for (i, slot) in totals.iter_mut().enumerate() {
                let row = x.row(i);
                let mut total = identity;
                for t in &tessellations {
                    let partial = self.family.partial(0.0, total, identity);
                    let own = match r {
                        0 => t.value_at(row, geometry),
                        _ => t.contrast(r)[t.nearest(row, geometry).0],
                    };
                    total = self.family.total(0.0, partial, own);
                }
                *slot = total;
            }
        }
        self.tessellations = tessellations;
        self.assignments = Vec::new();
        self.folded = true;
        Ok(())
    }

    /// [`restore`](Self::restore) from the cell of every training row
    /// under each tessellation, which `cells(j, out)` writes into `out`;
    /// the cells must be those of the nearest centres, lowest index on
    /// ties. Each row's total is formed as `restore` forms it.
    #[cfg(feature = "experimental")]
    pub(crate) fn restore_from_cells(
        &mut self,
        x: &Data,
        tessellations: Vec<Tessellation>,
        identity: f64,
        cells: CellSource<'_>,
    ) -> std::result::Result<(), usize> {
        debug_assert_eq!(tessellations.len(), self.tessellations.len());
        let mut column = Vec::with_capacity(x.n_rows());
        self.total.iter_mut().for_each(|v| *v = identity);
        for (j, t) in tessellations.iter().enumerate() {
            cells(j, &mut column);
            let mut occupied = vec![false; t.n_cells()];
            column.iter().for_each(|&k| occupied[k] = true);
            if occupied.iter().any(|&o| !o) {
                return Err(j);
            }
            for (i, (slot, &k)) in self.total.iter_mut().zip(&column).enumerate() {
                let partial = self.family.partial(0.0, *slot, identity);
                *slot = self
                    .family
                    .total(0.0, partial, t.value_in_cell(k, x.row(i)));
            }
        }
        self.tessellations = tessellations;
        self.assignments = Vec::new();
        self.folded = true;
        Ok(())
    }

    /// One sweep: every tessellation in turn through [`backfit`](Self::backfit).
    pub(crate) fn sweep(
        &mut self,
        x: &Data,
        input: &[f64],
        weights: &[f64],
        rng: &mut Rng,
        #[cfg(test)] breakage: crate::broken::Breakage,
    ) {
        self.assign(x);
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.primed = false;
        running_sums(weights, &mut self.running);
        for j in 0..self.tessellations.len() {
            self.backfit(
                &mut scratch,
                j,
                x,
                input,
                weights,
                rng,
                #[cfg(test)]
                breakage,
            );
        }
        self.scratch = scratch;
    }

    /// The partials of tessellation `j` at every training row into
    /// `scratch.partials` and its statistics into `scratch.current`, in
    /// one pass.
    fn partials(
        &self,
        scratch: &mut Scratch<F::Stats>,
        j: usize,
        x: &Data,
        input: &[f64],
        weights: &[f64],
        soft: Option<&[f64]>,
    ) {
        let current = &self.tessellations[j];
        let cells = &self.assignments[j].cells;
        let b = current.n_cells();
        let context = Context {
            x,
            tessellation: current,
            soft,
            uniform: uniform_of(&self.running),
        };
        self.family.begin(b, &context, &mut scratch.current);
        scratch.partials.resize(input.len(), 0.0);
        if soft.is_none() && current.betas.is_empty() {
            self.family.hard_partials(
                cells,
                input,
                weights,
                &self.total,
                &mut scratch.partials,
                &context,
                &mut scratch.current,
            );
            return;
        }
        let n = input.len();
        let (weights, total, cells) = (&weights[..n], &self.total[..n], &cells[..n]);
        let partials = &mut scratch.partials[..n];
        for i in 0..n {
            let cell = cells[i] as usize;
            let own = match soft {
                Some(w) => soft_value(&current.mus, &w[i * b..(i + 1) * b]),
                None => current.training_value(cell, x, i),
            };
            let partial = self.family.partial(input[i], total[i], own);
            partials[i] = partial;
            self.family.add(
                &mut scratch.current,
                i,
                cell,
                input[i],
                weights[i],
                partial,
                &context,
            );
        }
    }

    /// The backfitting update of tessellation `j`: the partials against the
    /// rest of the ensemble, one structural move with the empty-cell guard,
    /// under soft membership one bandwidth move, the cell values, and the
    /// running total.
    #[allow(clippy::too_many_arguments)]
    fn backfit(
        &mut self,
        scratch: &mut Scratch<F::Stats>,
        j: usize,
        x: &Data,
        input: &[f64],
        weights: &[f64],
        rng: &mut Rng,
        #[cfg(test)] breakage: crate::broken::Breakage,
    ) {
        let tau = self.tessellations[j].tau;
        let mut soft_weights = tau.map(|tau| self.assignments[j].soft_weights(tau));
        if !std::mem::take(&mut scratch.primed) {
            self.partials(scratch, j, x, input, weights, soft_weights.as_deref());
        }
        let current = &self.tessellations[j];

        let m = moves::select(current, &self.prior, rng);
        let proposal = moves::propose(m, current, &self.prior, rng, &mut scratch.tessellation);
        let known_empty = self.assignments[j].updated_into(
            x,
            &scratch.tessellation,
            proposal.delta,
            &self.prior.geometry,
            &mut scratch.keys,
            &mut scratch.assignment,
        );
        let proposed_weights = tau.map(|tau| scratch.assignment.soft_weights(tau));
        if !known_empty {
            self.family.accumulate(
                &scratch.assignment.cells,
                input,
                weights,
                &scratch.partials,
                scratch.tessellation.n_cells(),
                &Context {
                    x,
                    tessellation: &scratch.tessellation,
                    soft: proposed_weights.as_deref(),
                    uniform: uniform_of(&self.running),
                },
                &mut scratch.proposed,
            );
        }
        #[cfg(feature = "experimental")]
        let mut log_acceptance = f64::NEG_INFINITY;
        // A proposal leaving a cell empty is rejected before the acceptance
        // draw, so no uniform is consumed.
        if !known_empty && scratch.proposed.all_occupied() {
            #[allow(unused_mut)]
            let mut log_alpha = self.family.log_marginal(
                &scratch.proposed,
                #[cfg(test)]
                breakage,
            ) - self.family.log_marginal(
                &scratch.current,
                #[cfg(test)]
                breakage,
            ) + proposal.log_structure_ratio
                + moves::log_selection_ratio(m, current, &scratch.tessellation, &self.prior);
            #[cfg(test)]
            {
                log_alpha += crate::broken::log_alpha_shift(
                    breakage,
                    m,
                    current,
                    &scratch.tessellation,
                    &self.prior,
                    self.family.cell_normaliser(),
                );
            }
            debug_assert!(!log_alpha.is_nan());
            #[cfg(feature = "experimental")]
            {
                log_acceptance = log_alpha;
            }
            let u = rng::uniform(rng);
            if maths::ln(u) < log_alpha {
                std::mem::swap(&mut self.tessellations[j], &mut scratch.tessellation);
                std::mem::swap(&mut self.assignments[j], &mut scratch.assignment);
                std::mem::swap(&mut scratch.current, &mut scratch.proposed);
                soft_weights = proposed_weights;
            }
        }
        #[cfg(feature = "experimental")]
        if let Some(gains) = &mut self.gains {
            let accept = maths::exp(log_acceptance.min(0.0));
            gains.record(proposal.incoming, proposal.outgoing, accept);
        }
        if tau.is_some() {
            self.update_bandwidth(
                scratch,
                j,
                x,
                input,
                weights,
                &mut soft_weights,
                rng,
                #[cfg(test)]
                breakage,
            );
        }
        self.redraw(
            scratch,
            j,
            x,
            input,
            soft_weights.as_deref(),
            Some(weights),
            rng,
        );
    }

    /// The bandwidth move of soft tessellation `j`: a random-walk
    /// Metropolis step on ln tau with the cell values integrated out,
    /// prior tau ~ Exponential(rate). Draw order: the proposal normal,
    /// then the acceptance uniform.
    #[allow(clippy::too_many_arguments)]
    fn update_bandwidth(
        &mut self,
        scratch: &mut Scratch<F::Stats>,
        j: usize,
        x: &Data,
        input: &[f64],
        weights: &[f64],
        soft_weights: &mut Option<Vec<f64>>,
        rng: &mut Rng,
        #[cfg(test)] breakage: crate::broken::Breakage,
    ) {
        let rate = self
            .bandwidth_rate
            .expect("a soft ensemble carries a bandwidth prior");
        let tau = self.tessellations[j].tau.expect("a soft tessellation");
        let proposed_tau = tau * maths::exp(BANDWIDTH_STEP * rng::standard_normal(rng));
        let proposed_weights = self.assignments[j].soft_weights(proposed_tau);
        self.family.accumulate(
            &self.assignments[j].cells,
            input,
            weights,
            &scratch.partials,
            self.tessellations[j].n_cells(),
            &Context {
                x,
                tessellation: &self.tessellations[j],
                soft: Some(&proposed_weights),
                uniform: None,
            },
            &mut scratch.proposed,
        );
        // The exponential prior ratio and the Jacobian of the log-scale
        // walk, tau' / tau.
        let log_alpha = self.family.log_marginal(
            &scratch.proposed,
            #[cfg(test)]
            breakage,
        ) - self.family.log_marginal(
            &scratch.current,
            #[cfg(test)]
            breakage,
        ) - rate * (proposed_tau - tau)
            + maths::ln(proposed_tau)
            - maths::ln(tau);
        debug_assert!(!log_alpha.is_nan());
        if maths::ln(rng::uniform(rng)) < log_alpha {
            self.tessellations[j].tau = Some(proposed_tau);
            *soft_weights = Some(proposed_weights);
            std::mem::swap(&mut scratch.current, &mut scratch.proposed);
        }
    }

    /// The cell values of tessellation `j` from the statistics in
    /// `scratch.current`, then the running total. Given the sweep's
    /// `weights`, when tessellation `j` and the next are both hard with the
    /// constant basis, the next one's partials and statistics are formed
    /// in the same pass and `scratch.primed` is set.
    #[allow(clippy::too_many_arguments)]
    fn redraw(
        &mut self,
        scratch: &mut Scratch<F::Stats>,
        j: usize,
        x: &Data,
        input: &[f64],
        soft: Option<&[f64]>,
        weights: Option<&[f64]>,
        rng: &mut Rng,
    ) {
        let tessellation = &mut self.tessellations[j];
        let cells = &self.assignments[j].cells;
        self.family.draw(
            &scratch.current,
            rng,
            &mut scratch.values,
            &mut scratch.slopes,
        );
        let b = tessellation.n_cells();
        tessellation.contrasts.clear();
        tessellation
            .contrasts
            .extend_from_slice(&scratch.values[b..]);
        scratch.values.truncate(b);
        std::mem::swap(&mut tessellation.mus, &mut scratch.values);
        std::mem::swap(&mut tessellation.betas, &mut scratch.slopes);
        let n = cells.len();
        let hard = |t: &Tessellation| t.tau.is_none() && t.betas.is_empty();
        if soft.is_none() && tessellation.betas.is_empty() {
            let tessellation = &self.tessellations[j];
            if let (Some(weights), Some(next)) = (weights, self.tessellations.get(j + 1)) {
                if hard(next) {
                    let context = Context {
                        x,
                        tessellation: next,
                        soft: None,
                        uniform: uniform_of(&self.running),
                    };
                    self.family
                        .begin(next.n_cells(), &context, &mut scratch.current);
                    self.family.hard_totals_then_partials(
                        cells,
                        tessellation,
                        &self.assignments[j + 1].cells,
                        input,
                        weights,
                        &mut self.total,
                        &mut scratch.partials,
                        &context,
                        &mut scratch.current,
                    );
                    scratch.primed = true;
                    return;
                }
            }
            let rows = self
                .total
                .chunks_exact_mut(n)
                .zip(input.chunks_exact(n))
                .zip(scratch.partials.chunks_exact(n));
            for (r, ((total, input), partials)) in rows.enumerate() {
                let values = tessellation.contrast(r);
                for i in 0..n {
                    total[i] = self
                        .family
                        .total(input[i], partials[i], values[cells[i] as usize]);
                }
            }
            return;
        }
        let (total, partials, cells) = (&mut self.total[..n], &scratch.partials[..n], &cells[..n]);
        for i in 0..n {
            let own = match soft {
                Some(w) => soft_value(&tessellation.mus, &w[i * b..(i + 1) * b]),
                None => tessellation.training_value(cells[i] as usize, x, i),
            };
            total[i] = self.family.total(input[i], partials[i], own);
        }
    }
}

#[cfg(feature = "experimental")]
impl Ensemble<GaussianCells> {
    /// Set the prior variance of every coefficient.
    pub(crate) fn set_sigma_mu_sq(&mut self, sigma_mu_sq: f64) {
        self.family.sigma_mu_sq = sigma_mu_sq;
    }

    /// The number of cell values over the ensemble and their sum.
    pub(crate) fn cell_value_sum(&self) -> (usize, f64) {
        self.tessellations
            .iter()
            .flat_map(|t| &t.mus)
            .fold((0, 0.0), |(count, sum), &v| (count + 1, sum + v))
    }

    /// The number of coefficients over the ensemble, slopes and further
    /// contrasts included, and their sum of squares.
    pub(crate) fn coefficient_sum_sq(&self) -> (usize, f64) {
        self.tessellations
            .iter()
            .flat_map(|t| t.mus.iter().chain(&t.betas).chain(&t.contrasts))
            .fold((0, 0.0), |(count, sum), &v| (count + 1, sum + v * v))
    }

    /// Multiply every coefficient by `factor`, then add `shift` to every
    /// cell value of the first contrast. The total is summed again from
    /// the cells: a running total multiplied in place would have its
    /// rounding error multiplied by every later factor.
    pub(crate) fn transform(&mut self, x: &Data, factor: f64, shift: f64) {
        self.assign(x);
        for t in &mut self.tessellations {
            t.mus.iter_mut().for_each(|v| *v = factor * *v + shift);
            t.betas.iter_mut().for_each(|v| *v *= factor);
            t.contrasts.iter_mut().for_each(|v| *v *= factor);
        }
        self.total.iter_mut().for_each(|v| *v = 0.0);
        for (t, a) in self.tessellations.iter().zip(&self.assignments) {
            match t.tau.map(|tau| a.soft_weights(tau)) {
                Some(weights) => {
                    let rows = weights.chunks_exact(t.n_cells());
                    for (slot, row) in self.total.iter_mut().zip(rows) {
                        *slot += soft_value(&t.mus, row);
                    }
                }
                None => {
                    let (first, others) = self.total.split_at_mut(a.cells.len());
                    for (i, (slot, &cell)) in first.iter_mut().zip(&a.cells).enumerate() {
                        *slot += t.training_value(cell as usize, x, i);
                    }
                    for (r, total) in (1..).zip(others.chunks_exact_mut(a.cells.len())) {
                        let contrast = t.contrast(r);
                        for (slot, &cell) in total.iter_mut().zip(&a.cells) {
                            *slot += contrast[cell as usize];
                        }
                    }
                }
            }
        }
    }
}

/// The kernel-weighted sum of the cell values at one observation.
fn soft_value(mus: &[f64], weights: &[f64]) -> f64 {
    mus.iter().zip(weights).map(|(&mu, &w)| mu * w).sum()
}

#[cfg(test)]
impl<F: CellFamily> Ensemble<F> {
    /// One sweep with the structural moves disabled: every tessellation's
    /// cell values given its current structure. On fixed tessellations the
    /// chain is the conjugate Gibbs sampler of the known-answer tests.
    pub(crate) fn conjugate_sweep(
        &mut self,
        x: &Data,
        input: &[f64],
        weights: &[f64],
        rng: &mut Rng,
    ) {
        self.assign(x);
        let mut scratch = std::mem::take(&mut self.scratch);
        running_sums(weights, &mut self.running);
        for j in 0..self.tessellations.len() {
            let tau = self.tessellations[j].tau;
            let soft = tau.map(|tau| self.assignments[j].soft_weights(tau));
            self.partials(&mut scratch, j, x, input, weights, soft.as_deref());
            self.redraw(&mut scratch, j, x, input, soft.as_deref(), None, rng);
        }
        self.scratch = scratch;
    }

    /// Replace tessellation `j` and rebuild its cache; the caller resets
    /// the total.
    pub(crate) fn set_tessellation(&mut self, j: usize, x: &Data, t: Tessellation, total: f64) {
        self.assign(x);
        self.assignments[j] = Assignment::full(x, &t, &self.prior.geometry);
        self.tessellations[j] = t;
        self.total.iter_mut().for_each(|v| *v = total);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn weight() -> impl Strategy<Value = f64> {
        prop::num::f64::ANY
    }

    proptest! {
        /// Entry c is c copies added in turn from zero, and nothing is
        /// formed unless every weight has the same bits.
        #[test]
        fn running_sums_are_the_in_order_sums_of_equal_weights(
            w in weight(),
            n in 0usize..64,
            other in prop::option::of((0usize..64, weight())),
        ) {
            let mut weights = vec![w; n];
            if let Some((i, v)) = other {
                if i < n {
                    weights[i] = v;
                }
            }
            let mut out = vec![1.0];
            running_sums(&weights, &mut out);
            let equal = weights.iter().all(|v| v.to_bits() == w.to_bits());
            if n == 0 || !equal {
                prop_assert!(out.is_empty());
            } else {
                let want: Vec<u64> = (0..=n)
                    .map(|c| weights[..c].iter().fold(0.0, |s, v| s + v).to_bits())
                    .collect();
                let got: Vec<u64> = out.iter().map(|v| v.to_bits()).collect();
                prop_assert_eq!(got, want);
            }
        }
    }
}
