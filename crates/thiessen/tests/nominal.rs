//! The nominal model at the fit boundary: the input contract, the layout
//! and semantics of its predictions, persistence, agreement with the
//! probit model at two classes, symmetry in the labels, and recovery of a
//! known generating process.

#![cfg(feature = "experimental")]

mod common;

use common::{fixture, TestRng, SEED};
use thiessen::{
    fit, fit_chains, Basis, Config, Data, Error, Fitted, IntervalKind, Membership, NominalParams,
    Outcome, ProbitParams, Sampler,
};

/// The Gaussian fixture's rows with a class for each third of the first
/// covariate, exchanged on every seventh row.
fn nominal_fixture() -> (Config, Data, Vec<f64>) {
    let (config, x, _) = fixture();
    let labels = (0..x.n_rows())
        .map(|i| {
            let third = (3.0 * x.row(i)[0]).min(2.0).floor();
            if i % 7 == 0 {
                2.0 - third
            } else {
                third
            }
        })
        .collect();
    (config.with_outcome(Outcome::nominal(3)), x, labels)
}

#[test]
fn the_codes_are_validated_at_fit() {
    let (config, x, labels) = nominal_fixture();
    for bad in [3.0, -1.0, 1.5] {
        let mut labels = labels.clone();
        labels[5] = bad;
        assert_eq!(
            fit(&config, &x, &labels, SEED).unwrap_err(),
            Error::InvalidOrdinalLabel {
                row: 5,
                categories: 3
            }
        );
    }
    assert_eq!(
        fit(&config, &x, &vec![1.0; labels.len()], SEED).unwrap_err(),
        Error::DegenerateResponse
    );
    let mut sampler = Sampler::new(&config, &x, &labels, SEED).unwrap();
    sampler.step();
    let without_a_class: Vec<f64> = labels.iter().map(|&v| v.min(1.0)).collect();
    sampler.set_response(&without_a_class).unwrap();
    sampler.step();
    assert_eq!(sampler.training_response(), without_a_class);
    assert_eq!(
        sampler.set_response(&vec![3.0; labels.len()]).unwrap_err(),
        Error::InvalidOrdinalLabel {
            row: 0,
            categories: 3
        }
    );
    assert_eq!(
        sampler.set_response(&[0.0]).unwrap_err(),
        Error::RowCountMismatch {
            y_len: 1,
            x_rows: labels.len()
        }
    );
}

#[test]
fn the_configuration_is_validated() {
    let nominal = |params: NominalParams| Config::new().with_outcome(Outcome::Nominal(params));
    let rejects = |config: Config, name: &str| match config.validate().unwrap_err() {
        Error::InvalidHyperparameter { name: got, .. } => assert_eq!(got, name),
        other => panic!("{other}"),
    };
    let base = NominalParams::new(3);
    rejects(nominal(NominalParams::new(1)), "categories");
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        rejects(nominal(base.clone().with_tau(bad)), "tau");
        rejects(nominal(base.clone().with_tau_prior(bad, 1.0)), "tau_shape");
        rejects(nominal(base.clone().with_tau_prior(1.0, bad)), "tau_scale");
    }
    let config = nominal(base);
    assert!(config.validate().is_ok());
    rejects(config.clone().with_k(2.0), "mean_params.k");
    rejects(
        config.clone().with_membership(Membership::soft()),
        "mean_params.geometry.membership",
    );
    rejects(
        config.clone().with_basis(Basis::Linear),
        "mean_params.cell.basis",
    );
    let error = config.with_m_var(5).validate().unwrap_err();
    assert!(error.to_string().contains("identification"), "{error}");
}

#[test]
fn predictions_hold_the_classes_of_each_row_in_turn() {
    let (config, x, labels) = nominal_fixture();
    let fitted = fit(&config, &x, &labels, SEED).unwrap();
    assert_eq!(fitted.model_name(), "nominal");
    let n = labels.len();
    let mean = fitted.predict(&x).unwrap();
    assert_eq!(mean.len(), 3 * n);
    for row in mean.chunks_exact(3) {
        assert!(row.iter().all(|p| (0.0..=1.0).contains(p)));
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
    assert_eq!(
        fitted.predict_category_probabilities(&x).unwrap().concat(),
        mean
    );
    let draws = fitted.predict_draws(&x).unwrap();
    assert_eq!((draws.len(), draws[0].len()), (60, 3 * n));
    for utilities in fitted.predict_latent(&x).unwrap() {
        for row in utilities.chunks_exact(3) {
            assert!(row.iter().sum::<f64>().abs() < 1e-12);
        }
    }
    let terms = fitted.log_likelihood(&x, &labels).unwrap();
    for (terms, draw) in terms.iter().zip(&draws) {
        for (i, term) in terms.iter().enumerate() {
            assert_eq!(*term, libm::log(draw[3 * i + labels[i] as usize]));
        }
    }

    let intervals = fitted.credible_interval(&x, 0.9).unwrap();
    assert_eq!(intervals.len(), 3 * n);
    let quantiles = fitted.predict_quantiles(&x, &[0.05, 0.95]).unwrap();
    for (interval, pair) in intervals.iter().zip(quantiles.chunks_exact(2)) {
        assert!(0.0 <= interval.lower && interval.upper <= 1.0);
        assert!((interval.lower - pair[0]).abs() < 1e-12);
        assert!((interval.upper - pair[1]).abs() < 1e-12);
    }
    assert_eq!(
        fitted
            .predict_with_interval(&x, IntervalKind::Credible, 0.9)
            .unwrap(),
        (mean.clone(), intervals)
    );

    let squares: f64 = mean
        .iter()
        .enumerate()
        .map(|(i, p)| (p - f64::from(labels[i / 3] == (i % 3) as f64)).powi(2))
        .sum();
    let rmse = (squares / (3 * n) as f64).sqrt();
    assert!((fitted.in_sample_rmse() - rmse).abs() < 1e-12);

    let inapplicable = |error: Error| assert!(matches!(error, Error::NotApplicable { .. }));
    inapplicable(fitted.predict_variance(&x).unwrap_err());
    inapplicable(fitted.prediction_interval(&x, 0.9).unwrap_err());
    assert!(fitted.sigma().is_empty());
    assert!(fitted.tau().is_empty());

    let mut threaded = fitted.clone();
    threaded.set_threads(3);
    assert_eq!(threaded.predict_draws(&x).unwrap(), draws);
}

/// The sums a chain keeps, its state and its saved form all give the
/// predictions of the kept draws.
#[test]
fn a_chain_its_fit_and_its_saved_form_agree() {
    let (config, x, labels) = nominal_fixture();
    let params = NominalParams::new(3).with_tau_prior(2.0, 1.0);
    let config = config.with_outcome(Outcome::Nominal(params));
    let mut sampler = Sampler::new(&config, &x, &labels, SEED).unwrap();
    for _ in 0..30 {
        sampler.step();
    }
    let mut utilities = Vec::new();
    for _ in 0..10 {
        sampler.step();
        sampler.keep();
        utilities.push(sampler.fitted_values());
    }
    let fitted = sampler.finish().unwrap();
    assert_eq!(fitted.tau().len(), 10);
    for (a, b) in utilities
        .iter()
        .flatten()
        .zip(fitted.predict_latent(&x).unwrap().iter().flatten())
    {
        assert!((a - b).abs() < 1e-10, "{a} vs {b}");
    }

    let json = serde_json::to_string(&fitted).unwrap();
    let saved: Fitted = serde_json::from_str(&json).unwrap();
    assert_eq!(saved, fitted);
    assert_eq!(saved.predict(&x).unwrap(), fitted.predict(&x).unwrap());

    let edited = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
        edit(&mut value);
        serde_json::from_value::<Fitted>(value)
    };
    assert!(edited(&|_| ()).is_ok());
    let contrasts = |value: &mut serde_json::Value| {
        value["posterior"]["tessellations"][3][2]
            .as_object_mut()
            .unwrap()
            .remove("contrasts")
            .unwrap();
    };
    assert!(edited(&contrasts).is_err());
    let more_classes = |value: &mut serde_json::Value| {
        value["config"]["outcome"]["nominal"]["categories"] = 4.into();
    };
    assert!(edited(&more_classes).is_err());
    let fixed_scale = |value: &mut serde_json::Value| {
        value["config"]["outcome"]["nominal"]["sample_tau"] = false.into();
    };
    assert!(edited(&fixed_scale).is_err());
}

#[test]
fn pooled_chains_average_their_draws() {
    let (config, x, labels) = nominal_fixture();
    let (pooled, values) = fit_chains(&config, &x, &labels, SEED, 3).unwrap();
    assert_eq!(pooled.n_draws(), 180);
    for (a, b) in values.iter().zip(pooled.predict(&x).unwrap()) {
        assert!((a - b).abs() < 1e-12);
    }
}

/// The posterior mean at the training rows from four chains of 21,000
/// sweeps. Two such runs on [`nominal_fixture`] under different seeds
/// differ by less than 0.02 in every entry.
fn long_run(config: &Config, outcome: Outcome, x: &Data, labels: &[f64]) -> Vec<f64> {
    let config = config
        .clone()
        .with_outcome(outcome)
        .with_burn_in(1000)
        .with_draws(5000)
        .with_thinning(4);
    fit_chains(&config, x, labels, SEED, 4).unwrap().1
}

fn largest_gap(a: &[f64], b: &[f64]) -> f64 {
    let gaps = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    gaps.fold(0.0, f64::max)
}

/// Two classes have the likelihood and the prior of the probit model with
/// its intercept at zero.
#[test]
#[ignore = "full size, nightly"]
fn two_classes_have_the_posterior_of_the_probit_model() {
    let (config, x, labels) = common::probit_fixture();
    let params = NominalParams::new(2).with_tau_prior(2.0, 1.0);
    let nominal = long_run(&config, Outcome::Nominal(params), &x, &labels);
    let ones: Vec<f64> = nominal.chunks_exact(2).map(|row| row[1]).collect();
    let params = ProbitParams::default().with_offset(0.0);
    let probit = long_run(&config, Outcome::Probit(params), &x, &labels);
    let gap = largest_gap(&ones, &probit);
    assert!(gap < 0.03, "{gap}");
}

/// No class is a reference: exchanging the labels exchanges the columns of
/// the posterior mean.
#[test]
#[ignore = "full size, nightly"]
fn the_posterior_is_symmetric_in_the_labels() {
    let (config, x, labels) = nominal_fixture();
    let mean = long_run(&config, Outcome::nominal(3), &x, &labels);
    let cycled: Vec<f64> = labels.iter().map(|&v| (v + 1.0) % 3.0).collect();
    let back: Vec<f64> = long_run(&config, Outcome::nominal(3), &x, &cycled)
        .chunks_exact(3)
        .flat_map(|row| [row[1], row[2], row[0]])
        .collect();
    let gap = largest_gap(&mean, &back);
    assert!(gap < 0.03, "{gap}");
}

/// Three classes under a multinomial logistic model of two covariates of
/// five: the class functions of equation (3) of the paper.
#[test]
fn recovers_the_class_probabilities_of_a_logistic_model() {
    let (n, p) = (600, 5);
    let mut rng = TestRng(2027);
    let mut rows = || -> Vec<Vec<f64>> {
        (0..n)
            .map(|_| (0..p).map(|_| rng.uniform()).collect())
            .collect()
    };
    let (train, test) = (rows(), rows());
    let probabilities = |r: &[f64]| {
        let pi = std::f64::consts::PI;
        let utilities = [
            2.0 * (3.0 * (pi * r[0] * r[1]).sin() - 1.8),
            2.0 * (3.0 * (r[0] - 0.5) * (r[1] - 0.5)),
            2.0 * (2.0 * (pi * (r[0] + r[1])).cos() + 0.6),
        ];
        let weights = utilities.map(f64::exp);
        let total: f64 = weights.iter().sum();
        weights.map(|w| w / total)
    };
    let labels: Vec<f64> = train
        .iter()
        .map(|r| {
            let (u, p) = (rng.uniform(), probabilities(r));
            f64::from(u > p[0]) + f64::from(u > p[0] + p[1])
        })
        .collect();
    let config = Config::new()
        .with_outcome(Outcome::nominal(3))
        .with_m(50)
        .with_burn_in(500)
        .with_draws(500);
    let x = Data::from_rows(&train).unwrap();
    let fitted = fit(&config, &x, &labels, 19).unwrap();
    let mean = fitted.predict(&Data::from_rows(&test).unwrap()).unwrap();
    let truth: Vec<f64> = test.iter().flat_map(|r| probabilities(r)).collect();
    let shares: Vec<f64> = (0..3)
        .map(|k| labels.iter().filter(|&&v| v == k as f64).count() as f64 / n as f64)
        .collect();
    let error = |estimate: &dyn Fn(usize) -> f64| {
        truth
            .iter()
            .enumerate()
            .map(|(i, p)| (estimate(i) - p).powi(2))
            .sum::<f64>()
            / n as f64
    };
    let (ours, baseline) = (error(&|i| mean[i]), error(&|i| shares[i % 3]));
    assert!(ours < 0.2 * baseline, "{ours} against {baseline}");
}
