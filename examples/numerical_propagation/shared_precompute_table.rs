//! Share one precomputed table across propagators and across force models,
//! and clear it after changing global data.

use brahe as bh;
use brahe::traits::DStatePropagator;
use nalgebra as na;

fn main() {
    bh::initialize_eop().unwrap();

    let epoch = bh::Epoch::from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, bh::TimeSystem::UTC);
    let target = epoch + 6.0 * 3600.0;
    let prop_config = bh::NumericalPropagationConfig {
        method: bh::IntegratorMethod::RK4,
        integrator: bh::IntegratorConfig::fixed_step(30.0),
        ..Default::default()
    };

    let force_model = |third_body: Vec<bh::ThirdBody>, precompute: bh::PrecomputeConfig| {
        bh::ForceModelConfig {
            gravity: bh::GravityConfiguration::SphericalHarmonic {
                source: bh::GravityModelSource::ModelType(bh::GravityModelType::EGM2008_120),
                degree: 20,
                order: 20,
                parallel: bh::ParallelMode::Auto,
            },
            third_body: Some(third_body.into_iter().map(Into::into).collect()),
            precompute: Some(precompute),
            ..bh::ForceModelConfig::two_body_gravity()
        }
    };

    let propagator = |altitude: f64, force_config: bh::ForceModelConfig| {
        let oe = na::SVector::<f64, 6>::new(bh::R_EARTH + altitude, 0.001, 97.8, 15.0, 30.0, 45.0);
        let state = bh::state_koe_to_eci(oe, bh::AngleFormat::Degrees);
        bh::DNumericalOrbitPropagator::new(
            epoch,
            na::DVector::from_column_slice(state.as_slice()),
            prop_config.clone(),
            force_config,
            None,
            None,
            None,
            None,
        )
        .unwrap()
    };

    let table_config = |table: Option<bh::PrecomputeTable>| bh::PrecomputeConfig {
        frame_rotation_step: Some(600.0),
        ephemeris_step: Some(60.0),
        cache_space_weather: false,
        table,
        ..bh::PrecomputeConfig::default()
    };

    let position_difference = |a: &bh::DNumericalOrbitPropagator,
                               b: &bh::DNumericalOrbitPropagator| {
        (a.current_state().rows(0, 3) - b.current_state().rows(0, 3)).norm()
    };

    // Every propagator built from this configuration reads and extends one table
    let table = bh::PrecomputeTable::new();
    let shared = table_config(Some(table.clone()));

    for altitude in [500e3, 550e3, 600e3] {
        let mut shared_prop =
            propagator(altitude, force_model(vec![bh::ThirdBody::Sun], shared.clone()));
        let mut private_prop =
            propagator(altitude, force_model(vec![bh::ThirdBody::Sun], table_config(None)));
        shared_prop.propagate_to(target).unwrap();
        private_prop.propagate_to(target).unwrap();
        let difference = position_difference(&shared_prop, &private_prop);
        println!("Shared vs private table, Sun only: {:.1e} m", difference);
        assert_eq!(difference, 0.0);
    }

    // A Sun and Moon model reuses the Sun nodes already in the table and adds the Moon
    let sun_moon_third_body = vec![bh::ThirdBody::Sun, bh::ThirdBody::Moon];
    let mut sun_moon = propagator(
        500e3,
        force_model(sun_moon_third_body.clone(), shared.clone()),
    );
    let mut sun_moon_private = propagator(
        500e3,
        force_model(sun_moon_third_body.clone(), table_config(None)),
    );
    sun_moon.propagate_to(target).unwrap();
    sun_moon_private.propagate_to(target).unwrap();
    let difference = position_difference(&sun_moon, &sun_moon_private);
    println!("Shared vs private table, Sun and Moon: {:.1e} m", difference);
    assert_eq!(difference, 0.0);

    // par_propagate_to_d makes members without a shared table adopt one common table
    let mut constellation: Vec<bh::DNumericalOrbitPropagator> = [500e3, 550e3, 600e3]
        .iter()
        .map(|&altitude| {
            propagator(
                altitude,
                force_model(sun_moon_third_body.clone(), table_config(None)),
            )
        })
        .collect();
    bh::par_propagate_to_d(&mut constellation, target).unwrap();
    for prop in &constellation {
        assert_eq!(prop.current_epoch(), target);
    }
    println!(
        "Propagated {} propagators with an adopted table",
        constellation.len()
    );

    // After changing EOP data, space-weather data, or loaded kernels, drop every node
    // so the next propagation recomputes them
    table.clear();
    let mut rerun = propagator(500e3, force_model(sun_moon_third_body, shared));
    rerun.propagate_to(target).unwrap();
    let difference = position_difference(&rerun, &sun_moon_private);
    println!("After clear(): {:.1e} m", difference);
    assert_eq!(difference, 0.0);
}
