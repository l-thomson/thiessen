//! The inclusion priors at the fit boundary: the equal-weight equivalence
//! with the uniform prior, zero-weight exclusion, the weights kept under a
//! prior that samples them, and the configuration surface.

#![cfg(feature = "experimental")]

mod common;

use common::{fixture, SEED};
use thiessen::{
    fit, Config, DirichletParams, Error, Fitted, Inclusion, MomentumParams, Sampler, SigmaHat,
};

fn weighted(weights: Vec<f64>) -> Inclusion {
    Inclusion::Weighted { weights }
}

fn dart() -> Inclusion {
    Inclusion::Dart {
        a: 0.5,
        b: 1.0,
        rho: None,
    }
}

fn dirichlet() -> Inclusion {
    Inclusion::Dirichlet(DirichletParams::default())
}

fn momentum() -> Inclusion {
    Inclusion::Dirichlet(DirichletParams::default().with_momentum(MomentumParams::default()))
}

/// The priors that sample the weights.
fn sampled() -> [Inclusion; 3] {
    [dart(), dirichlet(), momentum()]
}

#[test]
fn equal_weights_reproduce_the_uniform_chain() {
    let (config, x, y) = fixture();
    let uniform = fit(&config.clone(), &x, &y, SEED).unwrap();
    let fitted = fit(
        &config.with_inclusion(weighted(vec![0.5, 0.5])),
        &x,
        &y,
        SEED,
    )
    .unwrap();
    assert_eq!(uniform.sigma(), fitted.sigma());
    assert_eq!(
        uniform.predict_draws(&x).unwrap(),
        fitted.predict_draws(&x).unwrap()
    );
}

#[test]
fn a_zero_weight_excludes_the_column() {
    let (config, x, y) = fixture();
    let fitted = fit(
        &config.with_inclusion(weighted(vec![1.0, 0.0])),
        &x,
        &y,
        SEED,
    )
    .unwrap();
    assert_eq!(fitted.variable_inclusion_proportions()[1], 0.0);
    for draw in fitted.posterior().tessellations() {
        for t in draw {
            assert_eq!(t.dims(), [0]);
        }
    }
}

#[test]
fn unequal_weights_change_the_chain_and_round_trip() {
    let (config, x, y) = fixture();
    let uniform = fit(&config.clone(), &x, &y, SEED).unwrap();
    let fitted = fit(
        &config.with_inclusion(weighted(vec![0.75, 0.25])),
        &x,
        &y,
        SEED,
    )
    .unwrap();
    assert_ne!(uniform.sigma(), fitted.sigma());
    let json = serde_json::to_string(&fitted).unwrap();
    let back: thiessen::Fitted = serde_json::from_str(&json).unwrap();
    assert_eq!(fitted.predict(&x).unwrap(), back.predict(&x).unwrap());
}

#[test]
fn a_wrong_length_is_a_fit_error() {
    let (config, x, y) = fixture();
    assert!(fit(
        &config.with_inclusion(weighted(vec![1.0, 1.0, 1.0])),
        &x,
        &y,
        SEED
    )
    .is_err());
}

#[test]
fn the_inclusion_serialises_compactly_and_round_trips() {
    let json = serde_json::to_string(&Config::new()).unwrap();
    assert!(!json.contains("inclusion"), "{json}");
    let config = Config::new().with_inclusion(weighted(vec![0.75, 0.25]));
    let json = serde_json::to_string(&config).unwrap();
    assert!(
        json.contains(r#""inclusion":{"weighted":{"weights":[0.75,0.25]}}"#),
        "{json}"
    );
    let back: Config = serde_json::from_str(&json).unwrap();
    assert_eq!(back, config);
}

#[test]
fn dart_defaults_parse_and_round_trip() {
    let json = r#"{"mean_params": {"structure": {"inclusion": {"dart": {}}}}}"#;
    let config: Config = serde_json::from_str(json).unwrap();
    let expected = Inclusion::Dart {
        a: 0.5,
        b: 1.0,
        rho: None,
    };
    assert_eq!(config.mean_params.structure.inclusion, expected);
    let config = Config::new().with_inclusion(Inclusion::Dart {
        a: 2.0,
        b: 2.0,
        rho: Some(3.0),
    });
    let json = serde_json::to_string(&config).unwrap();
    assert!(
        json.contains(r#""inclusion":{"dart":{"a":2.0,"b":2.0,"rho":3.0}}"#),
        "{json}"
    );
    let back: Config = serde_json::from_str(&json).unwrap();
    assert_eq!(back, config);
}

#[test]
fn dirichlet_defaults_parse_and_round_trip() {
    let json = r#"{"mean_params": {"structure": {"inclusion": {"dirichlet": {}}}}}"#;
    let config: Config = serde_json::from_str(json).unwrap();
    assert_eq!(config.mean_params.structure.inclusion, dirichlet());
    let params = DirichletParams::default()
        .with_concentration(1.0, 2.0)
        .with_momentum(
            MomentumParams::default()
                .with_rates(0.5, 0.25, 0.75)
                .with_schedule(10, 60, 40),
        );
    let config = Config::new().with_inclusion(Inclusion::Dirichlet(params));
    let json = serde_json::to_string(&config).unwrap();
    assert!(
        json.contains(
            r#""inclusion":{"dirichlet":{"shape":1.0,"rate":2.0,"momentum":{"boost":0.5,"penalty":0.25,"decay":0.75,"uniform":10,"adapt":60,"average":40}}}"#
        ),
        "{json}"
    );
    let back: Config = serde_json::from_str(&json).unwrap();
    assert_eq!(back, config);
}

#[test]
fn a_dirichlet_setting_out_of_range_is_named() {
    let with = |params: DirichletParams| {
        Config::new()
            .with_burn_in(100)
            .with_inclusion(Inclusion::Dirichlet(params))
            .validate()
    };
    let adapted = |momentum| with(DirichletParams::default().with_momentum(momentum));
    let default = MomentumParams::default;
    for (result, field) in [
        (
            with(DirichletParams::default().with_concentration(0.0, 1.0)),
            "shape",
        ),
        (
            with(DirichletParams::default().with_concentration(1.0, -1.0)),
            "rate",
        ),
        (adapted(default().with_rates(0.0, 0.1, 0.2)), "boost"),
        (adapted(default().with_rates(0.1, f64::NAN, 0.2)), "penalty"),
        (adapted(default().with_rates(0.1, 0.1, 1.0)), "decay"),
        (adapted(default().with_schedule(50, 51, 10)), "momentum"),
        (adapted(default().with_schedule(10, 50, 51)), "average"),
        (adapted(default().with_schedule(10, 50, 0)), "average"),
    ] {
        let message = result.unwrap_err().to_string();
        assert!(message.contains(field), "{message}");
    }
    assert!(adapted(default().with_schedule(50, 50, 50)).is_ok());
}

/// The subset recursion costs 2^d, so the prior stops at 16 dimensions and
/// an omega that would crowd that bound is refused.
#[test]
fn a_large_omega_is_refused_under_the_dirichlet_prior() {
    let (x, y) = friedman(60, 40, 5);
    let config = Config::new().with_m(5).with_burn_in(5).with_draws(5);
    let config = config.with_inclusion(dirichlet());
    assert!(fit(&config.clone().with_omega(6.0), &x, &y, SEED).is_ok());
    let error = fit(&config.with_omega(6.5), &x, &y, SEED).unwrap_err();
    assert!(error.to_string().contains("omega"), "{error}");
}

#[test]
fn the_sparse_settings_are_the_dirichlet_prior_with_a_lasso_scale() {
    let config = Config::sparse();
    assert_eq!(config.mean_params.structure.inclusion, dirichlet());
    assert_eq!(config.mean_params.lambda_c, 4.0);
    let json = serde_json::to_string(&config).unwrap();
    assert!(json.contains(r#""sigma_hat":"lasso""#), "{json}");
    let back: Config = serde_json::from_str(&json).unwrap();
    assert_eq!(back, config);
}

/// With more columns than rows least squares has no residual and the
/// default falls back to the standard deviation of y, which holds the
/// signal too.
#[test]
fn the_lasso_scale_lowers_the_prior_on_a_wide_design() {
    let (x, y) = friedman(60, 80, 6);
    let lambda = |config: Config| Sampler::new(&config, &x, &y, SEED).unwrap().lambda();
    let default = lambda(Config::new());
    let lasso = lambda(Config::new().with_sigma_hat(SigmaHat::Lasso));
    assert!(lasso < 0.6 * default, "{lasso} against {default}");
}

#[test]
fn a_fit_with_sampled_weights_round_trips() {
    let (config, x, y) = fixture();
    for prior in sampled() {
        let fitted = fit(&config.clone().with_inclusion(prior), &x, &y, SEED).unwrap();
        let json = serde_json::to_string(&fitted).unwrap();
        let back: thiessen::Fitted = serde_json::from_str(&json).unwrap();
        assert_eq!(fitted.predict(&x).unwrap(), back.predict(&x).unwrap());
    }
}

/// The response of the fixture depends on both columns; rebuilt on the
/// first column alone, inclusion concentrates there.
#[test]
fn sampled_weights_concentrate_on_the_informative_column() {
    let (config, x, _) = fixture();
    let y: Vec<f64> = (0..x.n_rows())
        .map(|i| {
            let v = x.row(i)[0];
            3.0 * (v - 0.4) * (v - 0.4)
        })
        .collect();
    let noisy: Vec<f64> = y
        .iter()
        .enumerate()
        .map(|(i, v)| v + 0.05 * (((i * 29) % 17) as f64 / 16.0 - 0.5))
        .collect();
    // The default omega resolves to p here and every tessellation then
    // uses both columns; concentration needs a varying subset, so the
    // test lowers omega.
    for prior in sampled() {
        let config = config.clone().with_omega(0.5).with_inclusion(prior);
        let fitted = fit(&config, &x, &noisy, SEED).unwrap();
        let proportions = fitted.variable_inclusion_proportions();
        assert!(proportions[0] > 2.0 * proportions[1], "{proportions:?}");
    }
}

#[test]
fn a_fit_keeps_its_sampled_weights_and_concentration() {
    let (config, x, y) = fixture();
    for prior in sampled() {
        let fitted = fit(&config.clone().with_inclusion(prior), &x, &y, SEED).unwrap();
        let weights = fitted.inclusion_weight_draws();
        assert_eq!(weights.len(), fitted.n_draws());
        assert_eq!(fitted.concentration_draws().len(), fitted.n_draws());
        for draw in weights {
            assert_eq!(draw.len(), x.n_cols());
            assert!((draw.iter().sum::<f64>() - 1.0).abs() < 1e-9, "{draw:?}");
        }
        assert!(fitted.concentration_draws().iter().all(|t| *t > 0.0));
    }
}

/// The weights kept are those the sampler used, not merely of the right
/// shape: the same schedule driven by hand records the same values.
#[test]
fn the_kept_weights_are_the_ones_the_sampler_drew() {
    for prior in sampled() {
        assert_kept_weights(prior);
    }
}

fn assert_kept_weights(prior: Inclusion) {
    let (config, x, y) = fixture();
    let config = config.with_inclusion(prior);
    let fitted = fit(&config, &x, &y, SEED).unwrap();

    let mut sampler = Sampler::new(&config, &x, &y, SEED).unwrap();
    let schedule = &config.general_params;
    for _ in 0..schedule.burn_in {
        sampler.step();
    }
    let mut expected = Vec::new();
    for _ in 0..schedule.draws {
        for _ in 0..schedule.thinning {
            sampler.step();
        }
        let (s, theta) = sampler.inclusion_state().expect("sampled weights");
        expected.push((s.to_vec(), theta));
        sampler.keep();
    }

    assert_eq!(
        fitted.inclusion_weight_draws(),
        expected.iter().map(|(s, _)| s.clone()).collect::<Vec<_>>()
    );
    assert_eq!(
        fitted.concentration_draws(),
        expected.iter().map(|(_, t)| *t).collect::<Vec<_>>()
    );
}

#[test]
fn another_inclusion_prior_keeps_neither() {
    let (config, x, y) = fixture();
    let uniform = fit(&config.clone(), &x, &y, SEED).unwrap();
    assert!(uniform.inclusion_weight_draws().is_empty());
    assert!(uniform.concentration_draws().is_empty());

    let weighted = fit(
        &config.with_inclusion(weighted(vec![0.5, 0.5])),
        &x,
        &y,
        SEED,
    )
    .unwrap();
    assert!(weighted.inclusion_weight_draws().is_empty());
    assert!(weighted.concentration_draws().is_empty());
}

#[test]
fn sampled_weights_survive_a_round_trip_and_a_payload_without_them() {
    let (config, x, y) = fixture();
    for prior in sampled() {
        let fitted = fit(&config.clone().with_inclusion(prior), &x, &y, SEED).unwrap();
        let json = serde_json::to_string(&fitted).unwrap();
        assert!(json.contains(r#""inclusion_weights":"#), "{json}");
        let back: thiessen::Fitted = serde_json::from_str(&json).unwrap();
        assert_eq!(
            back.inclusion_weight_draws(),
            fitted.inclusion_weight_draws()
        );
        assert_eq!(back.concentration_draws(), fitted.concentration_draws());
    }

    // A payload written before the fields existed carries neither name.
    let uniform = fit(&config, &x, &y, SEED).unwrap();
    let json = serde_json::to_string(&uniform).unwrap();
    assert!(!json.contains("inclusion_weights"), "{json}");
    assert!(!json.contains("concentration"), "{json}");
    let back: thiessen::Fitted = serde_json::from_str(&json).unwrap();
    assert_eq!(back.predict(&x).unwrap(), uniform.predict(&x).unwrap());
}

/// The draws are present exactly under a prior that samples the weights,
/// one weight per covariate.
#[test]
fn loading_checks_the_weight_draws_against_the_prior() {
    for prior in sampled() {
        assert_checked_on_load(prior);
    }
}

fn assert_checked_on_load(prior: Inclusion) {
    let (config, x, y) = fixture();
    let fitted = fit(&config.clone().with_inclusion(prior), &x, &y, SEED).unwrap();
    let invalid = |saved: &serde_json::Value| {
        matches!(Fitted::load(saved), Err(Error::InvalidSavedModel { .. }))
    };

    let mut stripped = serde_json::to_value(&fitted).unwrap();
    let posterior = stripped["posterior"].as_object_mut().unwrap();
    let weights = posterior.remove("inclusion_weights").unwrap();
    let concentration = posterior.remove("concentration").unwrap();
    assert!(invalid(&stripped));

    let uniform = fit(&config, &x, &y, SEED).unwrap();
    let mut stale = serde_json::to_value(&uniform).unwrap();
    stale["posterior"]["inclusion_weights"] = weights;
    stale["posterior"]["concentration"] = concentration;
    assert!(invalid(&stale));

    let mut wide = serde_json::to_value(&fitted).unwrap();
    for draw in wide["posterior"]["inclusion_weights"]
        .as_array_mut()
        .unwrap()
    {
        draw.as_array_mut().unwrap().push(serde_json::json!(0.0));
    }
    assert!(invalid(&wide));
}

/// Friedman #1 on the first five of `p` uniform columns, unit noise.
fn friedman(n: usize, p: usize, seed: u64) -> (thiessen::Data, Vec<f64>) {
    let mut rng = common::TestRng(seed);
    let mut rows = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let x: Vec<f64> = (0..p).map(|_| rng.uniform()).collect();
        let f = 10.0 * (std::f64::consts::PI * x[0] * x[1]).sin()
            + 20.0 * (x[2] - 0.5) * (x[2] - 0.5)
            + 10.0 * x[3]
            + 5.0 * x[4];
        y.push(f + rng.normal());
        rows.push(x);
    }
    (thiessen::Data::from_rows(&rows).unwrap(), y)
}

/// Four chains at p = 50 agree on the weight of the five informative
/// columns. The structural moves pick columns in proportion to the
/// weights, so a chain whose weights start spiky never proposes the
/// columns that start near zero; started uniform, every chain finds
/// them. omega = 1 keeps the dimension budget near the informative
/// count.
#[test]
#[ignore = "twelve chains at p = 50, nightly"]
fn chains_agree_on_the_informative_columns() {
    let (x, y) = friedman(300, 50, 1);
    for prior in sampled() {
        let config = Config::new()
            .with_omega(1.0)
            .with_burn_in(1000)
            .with_draws(1000)
            .with_inclusion(prior);
        let shares: Vec<f64> = (1..=4)
            .map(|seed| {
                let fitted = fit(&config, &x, &y, seed).unwrap();
                let draws = fitted.inclusion_weight_draws();
                draws
                    .iter()
                    .map(|s| s[..5].iter().sum::<f64>())
                    .sum::<f64>()
                    / draws.len() as f64
            })
            .collect();
        for share in &shares {
            assert!(*share > 0.5, "{shares:?}");
        }
    }
}
