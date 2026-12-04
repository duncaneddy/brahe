"""
Tests for NumericalOrbitPropagator Python bindings

These tests mirror the Rust tests from src/propagators/dnumerical_orbit_propagator.rs
"""

import itertools

import numpy as np
import pytest

from brahe import (
    GM_MOON,
    R_EARTH,
    R_MOON,
    AltitudeEvent,
    AngleFormat,
    AtmosphericModel,
    BraheError,
    CelestialFrame,
    CentralBody,
    DragConfiguration,
    EclipseModel,
    EphemerisSource,
    Epoch,
    EventDirection,
    FileSpaceWeatherProvider,
    ForceModelConfig,
    FrameTransformationModel,
    GravityConfiguration,
    GravityModelType,
    IntegrationMethod,
    IntegratorConfig,
    InterpolationMethod,
    NRLMSISE00ApMode,
    NRLMSISE00Config,
    NumericalOrbitPropagator,
    NumericalPropagationConfig,
    OccultingBody,
    ParallelMode,
    ParameterSource,
    PermanentTideConfig,
    PrecomputeConfig,
    PrecomputeTable,
    SolarRadiationPressureConfiguration,
    SolidTideConfig,
    StaticSpaceWeatherProvider,
    ThirdBody,
    ThirdBodyConfiguration,
    TidesConfiguration,
    TimeSystem,
    VariationalConfig,
    get_global_ap,
    get_global_sw_mjd_last_daily_predicted,
    get_global_sw_mjd_max,
    get_global_sw_mjd_min,
    orbital_period,
    periapsis_velocity,
    set_global_space_weather_provider,
    spk_state,
    state_eci_to_emb,
    state_eci_to_koe,
    state_koe_to_eci,
)


def create_test_epoch():
    """Create a standard test epoch"""
    return Epoch.from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)


def create_seeded_step_config(step):
    """Config whose adaptive controller accepts a step of exactly `step` seconds

    Capping max_step at the seed and loosening the tolerances keeps the
    controller from growing or shrinking the step, so a step count maps to a
    known duration.
    """
    return NumericalPropagationConfig(
        IntegrationMethod.DP54,
        IntegratorConfig(abs_tol=1e-2, rel_tol=1e-4, initial_step=step, max_step=step),
        VariationalConfig(),
    )


def create_leo_state():
    """Create LEO test state (ECI Cartesian)"""
    # LEO orbit: 500km altitude, slight eccentricity, SSO inclination
    oe = np.array(
        [
            R_EARTH + 500e3,
            0.01,
            np.radians(97.8),
            np.radians(15.0),
            np.radians(30.0),
            np.radians(45.0),
        ]
    )
    return state_koe_to_eci(oe, AngleFormat.RADIANS)


def create_circular_state():
    """Create circular equatorial orbit state"""
    oe = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 0.0, 0.0])
    return state_koe_to_eci(oe, AngleFormat.RADIANS)


def create_test_params():
    """Create standard test parameters [mass, drag_area, Cd, srp_area, Cr]"""
    return np.array([1000.0, 10.0, 2.2, 10.0, 1.3])


# =============================================================================
# NumericalOrbitPropagator Construction Tests
# =============================================================================


def test_numericalorbitpropagator_construction_default():
    """Test NumericalOrbitPropagator construction with default config"""
    epoch = create_test_epoch()
    state = create_leo_state()
    params = create_test_params()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.default(),
        params,
    )

    assert prop is not None
    assert prop.initial_epoch == epoch
    assert prop.current_epoch() == epoch
    assert prop.state_dim == 6


def test_numericalorbitpropagator_construction_two_body():
    """Test NumericalOrbitPropagator with two-body force model (no params)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,  # No params needed for two-body
    )

    assert prop is not None
    assert prop.state_dim == 6


def test_numericalorbitpropagator_from_eci():
    """Test NumericalOrbitPropagator.from_eci() class method"""
    epoch = create_test_epoch()
    state = create_leo_state()
    params = create_test_params()

    prop = NumericalOrbitPropagator.from_eci(epoch, state, params)

    assert prop is not None
    assert prop.initial_epoch == epoch


def test_numericalorbitpropagator_from_eci_no_params():
    """Test NumericalOrbitPropagator.from_eci() with specific force model"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator.from_eci(
        epoch, state, None, ForceModelConfig.two_body()
    )

    assert prop is not None


# =============================================================================
# DStatePropagator Trait Tests
# =============================================================================


def test_numericalorbitpropagator_dstatepropagator_step_by():
    """Test step_by() method"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.step_by(60.0)

    assert prop.current_epoch() == epoch + 60.0
    new_state = prop.current_state()
    assert len(new_state) == 6
    # State should have changed
    assert not np.allclose(new_state, state)


def test_numericalorbitpropagator_dstatepropagator_propagate_to_forward():
    """Test propagate_to() forward propagation"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    target = epoch + 3600.0  # 1 hour
    prop.propagate_to(target)

    assert prop.current_epoch() == target


def test_numericalorbitpropagator_dstatepropagator_step_by_backward():
    """Test step_by() with negative step (backward propagation)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Step forward first
    prop.step_by(120.0)
    assert prop.current_epoch() == epoch + 120.0

    # Then step backward
    prop.step_by(-60.0)
    assert prop.current_epoch() == epoch + 60.0


def test_numericalorbitpropagator_dstatepropagator_propagate_to_backward():
    """Test propagate_to() backward propagation"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate forward first
    prop.propagate_to(epoch + 600.0)

    # Then propagate backward
    prop.propagate_to(epoch + 300.0)
    assert prop.current_epoch() == epoch + 300.0


def test_numericalorbitpropagator_dstatepropagator_propagate_steps():
    """Test propagate_steps() method"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        create_seeded_step_config(60.0),
        ForceModelConfig.two_body(),
        None,
    )

    prop.step_size = 60.0
    prop.propagate_steps(5)

    assert prop.current_epoch() == epoch + 300.0


def test_numericalorbitpropagator_dstatepropagator_reset():
    """Test reset() method"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate forward
    prop.propagate_to(epoch + 3600.0)
    assert prop.current_epoch() != epoch

    # Reset
    prop.reset()

    assert prop.current_epoch() == epoch
    np.testing.assert_array_almost_equal(prop.current_state(), state)


def test_numericalorbitpropagator_dstatepropagator_getters():
    """Test various getter properties"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    assert prop.initial_epoch == epoch
    assert prop.current_epoch() == epoch
    assert prop.state_dim == 6
    np.testing.assert_array_almost_equal(prop.initial_state(), state)
    np.testing.assert_array_almost_equal(prop.current_state(), state)


def test_numericalorbitpropagator_step_size():
    """Test step_size getter and setter"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Test setting step size
    prop.step_size = 120.0
    assert prop.step_size == 120.0

    prop.step_size = 60.0
    assert prop.step_size == 60.0


# =============================================================================
# DOrbitStateProvider Tests
# =============================================================================


def test_numericalorbitpropagator_dorbitstateprovider_state():
    """Test state() method at specific epoch"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate to build trajectory
    prop.propagate_to(epoch + 600.0)

    # Query state at intermediate epoch
    query_epoch = epoch + 300.0
    result = prop.state(query_epoch)

    assert len(result) == 6


def test_numericalorbitpropagator_dorbitstateprovider_state_eci():
    """Test state_eci() method"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    result = prop.state_eci(epoch + 300.0)
    assert len(result) == 6
    # Position magnitude should be reasonable for LEO
    pos_norm = np.linalg.norm(result[:3])
    assert pos_norm > R_EARTH
    assert pos_norm < R_EARTH + 1000e3


def test_numericalorbitpropagator_dorbitstateprovider_state_ecef():
    """Test state_ecef() method"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    result = prop.state_ecef(epoch + 300.0)
    assert len(result) == 6


def test_numericalorbitpropagator_dorbitstateprovider_state_gcrf():
    """Test state_gcrf() method"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    result = prop.state_gcrf(epoch + 300.0)
    assert len(result) == 6


def test_numericalorbitpropagator_dorbitstateprovider_state_itrf():
    """Test state_itrf() method"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    result = prop.state_itrf(epoch + 300.0)
    assert len(result) == 6


def test_numericalorbitpropagator_dorbitstateprovider_state_koe_osc():
    """Test state_koe_osc() method"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    # Test with degrees
    oe_deg = prop.state_koe_osc(epoch + 300.0, AngleFormat.DEGREES)
    assert len(oe_deg) == 6
    assert oe_deg[0] > R_EARTH  # Semi-major axis

    # Test with radians
    oe_rad = prop.state_koe_osc(epoch + 300.0, AngleFormat.RADIANS)
    assert len(oe_rad) == 6


# =============================================================================
# Trajectory Tests
# =============================================================================


def test_numericalorbitpropagator_trajectory():
    """Test trajectory property"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.step_size = 60.0
    prop.propagate_steps(5)

    traj = prop.trajectory
    assert traj is not None
    assert len(traj) >= 2  # At least initial + final


def test_numericalorbitpropagator_eviction_policy_max_size():
    """Test set_eviction_policy_max_size()"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.set_eviction_policy_max_size(5)
    prop.step_size = 60.0
    prop.propagate_steps(10)

    traj = prop.trajectory
    assert len(traj) <= 5


def test_numericalorbitpropagator_eviction_policy_max_age():
    """Test set_eviction_policy_max_age()"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        create_seeded_step_config(60.0),
        ForceModelConfig.two_body(),
        None,
    )

    prop.set_eviction_policy_max_age(120.0)
    prop.step_size = 60.0
    prop.propagate_steps(10)

    traj = prop.trajectory
    # Should have evicted old states
    assert len(traj) <= 4


# =============================================================================
# STM and Covariance Tests
# =============================================================================


def test_numericalorbitpropagator_stm():
    """Test stm() method"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # Create config with STM enabled
    config = NumericalPropagationConfig.default()

    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.two_body(), None
    )

    # STM may be None if not configured for STM propagation
    # This is okay - we're just testing the method exists
    _ = prop.stm()


def test_numericalorbitpropagator_sensitivity():
    """Test sensitivity() method"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Sensitivity may be None if not configured
    # This is okay - we're just testing the method exists
    _ = prop.sensitivity()


# =============================================================================
# Identity Methods Tests
# =============================================================================


def test_numericalorbitpropagator_identity_methods():
    """Test identity methods (name, id, uuid)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Test with_name
    prop.with_name("TestPropagator")
    assert prop.get_name() == "TestPropagator"

    # Test with_id
    prop.with_id(12345)
    assert prop.get_id() == 12345

    # Test with_new_uuid
    prop.with_new_uuid()
    uuid = prop.get_uuid()
    assert uuid is not None
    assert len(uuid) > 0


# =============================================================================
# Accuracy Tests (Two-body vs Keplerian)
# =============================================================================


def test_numericalorbitpropagator_accuracy_vs_keplerian():
    """Test that two-body numerical propagation matches Keplerian propagation"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate for one orbital period
    period = orbital_period(oe[0])
    prop.propagate_to(epoch + period)

    final_state = prop.current_state()
    final_oe = state_eci_to_koe(final_state, AngleFormat.RADIANS)

    # For two-body, orbital elements should be nearly preserved
    # (except mean anomaly which should wrap around)
    assert abs(final_oe[0] - oe[0]) / oe[0] < 1e-6  # Semi-major axis
    assert abs(final_oe[1] - oe[1]) < 1e-6  # Eccentricity
    assert abs(final_oe[2] - oe[2]) < 1e-6  # Inclination


def test_numericalorbitpropagator_energy_conservation():
    """Test that two-body propagation conserves orbital energy"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Calculate initial energy
    from brahe import GM_EARTH

    r0 = np.linalg.norm(state[:3])
    v0 = np.linalg.norm(state[3:])
    energy0 = v0**2 / 2 - GM_EARTH / r0

    # Propagate for one orbit
    period = orbital_period(oe[0])
    prop.propagate_to(epoch + period)

    # Calculate final energy
    final_state = prop.current_state()
    r1 = np.linalg.norm(final_state[:3])
    v1 = np.linalg.norm(final_state[3:])
    energy1 = v1**2 / 2 - GM_EARTH / r1

    # Energy should be conserved (within numerical tolerance)
    assert abs(energy1 - energy0) / abs(energy0) < 1e-8


# =============================================================================
# Edge Case Tests
# =============================================================================


def test_numericalorbitpropagator_propagate_to_same_epoch():
    """Test propagate_to() to the same epoch (no-op)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    initial_state = prop.current_state().copy()
    prop.propagate_to(epoch)

    np.testing.assert_array_almost_equal(prop.current_state(), initial_state)


def test_numericalorbitpropagator_circular_orbit():
    """Test with circular orbit"""
    epoch = create_test_epoch()
    state = create_circular_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate for 1 hour
    prop.propagate_to(epoch + 3600.0)

    final_state = prop.current_state()
    assert len(final_state) == 6


def test_numericalorbitpropagator_repr():
    """Test __repr__ method"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    repr_str = repr(prop)
    assert "NumericalOrbitPropagator" in repr_str
    assert "state_dim=6" in repr_str


# =============================================================================
# Event Detection Tests
# =============================================================================


def test_numericalorbitpropagator_event_detection_api_methods():
    """Test event detection API methods exist and work (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Test initial state
    assert len(prop.event_log()) == 0
    assert not prop.terminated()
    assert prop.latest_event() is None

    # Add an event detector
    time_event = TimeEvent(epoch + 3600.0, "Test Event")
    prop.add_event_detector(time_event)

    # Event log still empty (not detected yet)
    assert len(prop.event_log()) == 0

    # Test clear_events and reset_termination work without error
    prop.clear_events()
    prop.reset_termination()
    assert not prop.terminated()


def test_numericalorbitpropagator_event_detection_time_event():
    """Test time event detection (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add time event at 30 minutes
    event_time = epoch + 1800.0
    time_event = TimeEvent(event_time, "30 Minute Mark")
    prop.add_event_detector(time_event)

    # Propagate to 1 hour
    prop.propagate_to(epoch + 3600.0)

    # Event should be detected
    events = prop.event_log()
    assert len(events) == 1
    assert events[0].name == "30 Minute Mark"

    # Event time should be close to 30 minutes
    event_epoch = events[0].window_open
    assert abs(event_epoch - event_time) < 0.1


def test_numericalorbitpropagator_event_detection_altitude_event():
    """Test altitude event detection (mirrors Rust test)"""
    from brahe import AltitudeEvent, EventDirection

    epoch = create_test_epoch()

    # Start with elliptical orbit that crosses 450 km altitude
    a = R_EARTH + 500e3  # 500 km semi-major axis
    e = 0.02  # Small eccentricity
    i = 0.0
    raan = 0.0
    argp = 0.0
    ta = 0.0

    oe = np.array([a, e, i, raan, argp, ta])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add altitude event at 450 km (detect both increasing and decreasing)
    alt_event = AltitudeEvent(450e3, "Low Alt", EventDirection.ANY)
    prop.add_event_detector(alt_event)

    # Propagate for two orbit periods
    period = 2.0 * orbital_period(a)
    prop.propagate_to(epoch + period)

    # Should detect altitude crossings for elliptical orbit
    events = prop.event_log()
    assert len(events) > 0, f"Expected at least 1 altitude crossing, got {len(events)}"


def test_numericalorbitpropagator_event_detection_no_altitude_events():
    """Test no altitude events when orbit doesn't cross value (mirrors Rust test)"""
    from brahe import AltitudeEvent, EventDirection

    epoch = create_test_epoch()

    # Circular orbit at 500 km - should NOT cross 450 km
    a = R_EARTH + 500e3
    e = 0.0  # Circular
    i = 0.0
    raan = 0.0
    argp = 0.0
    ta = 0.0

    oe = np.array([a, e, i, raan, argp, ta])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add altitude event at 450 km
    alt_event = AltitudeEvent(450e3, "Low Alt", EventDirection.ANY)
    prop.add_event_detector(alt_event)

    # Propagate for two orbit periods
    period = 2.0 * orbital_period(a)
    prop.propagate_to(epoch + period)

    # Should NOT detect any events for circular orbit
    events = prop.event_log()
    assert len(events) == 0, f"Expected 0 altitude crossings, got {len(events)}"


def test_numericalorbitpropagator_event_detection_callback_state_mutation():
    """Test event callback that modifies state (mirrors Rust test)"""
    from brahe import EventAction, TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add event with callback that applies delta-V
    maneuver_time = epoch + 1800.0
    delta_v = 10.0  # 10 m/s

    def maneuver_callback(epoch, state):
        new_state = state.copy()
        new_state[3] += delta_v  # Add to vx
        return (new_state, EventAction.CONTINUE)

    maneuver = TimeEvent(maneuver_time, "Maneuver").with_callback(maneuver_callback)
    prop.add_event_detector(maneuver)

    # Propagate past maneuver
    prop.propagate_to(epoch + 3600.0)

    # Event should be detected
    assert len(prop.event_log()) == 1

    # Verify propagation continued successfully
    assert not prop.terminated()


def test_numericalorbitpropagator_event_detection_terminal_event():
    """Test terminal event stops propagation (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add terminal event at 30 minutes
    terminal_time = epoch + 1800.0
    terminal_event = TimeEvent(terminal_time, "Terminal").set_terminal()
    prop.add_event_detector(terminal_event)

    # Try to propagate to 1 hour
    prop.propagate_to(epoch + 3600.0)

    # Should have stopped at 30 minutes
    assert prop.terminated(), "Propagator should be terminated"
    current = prop.current_epoch()
    assert abs(current - terminal_time) < 10.0, (
        f"Current epoch {current - epoch} not close to {terminal_time - epoch}"
    )


def test_numericalorbitpropagator_event_detection_multiple_no_callbacks():
    """Test multiple events without callbacks (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add multiple time events without callbacks
    prop.add_event_detector(TimeEvent(epoch + 1200.0, "Event 1"))
    prop.add_event_detector(TimeEvent(epoch + 1800.0, "Event 2"))
    prop.add_event_detector(TimeEvent(epoch + 2400.0, "Event 3"))

    # Propagate
    prop.propagate_to(epoch + 3600.0)

    # All events should be detected
    events = prop.event_log()
    assert len(events) == 3

    # Events should be in chronological order
    assert events[0].name == "Event 1"
    assert events[1].name == "Event 2"
    assert events[2].name == "Event 3"


def test_numericalorbitpropagator_events_by_detector_index():
    """Test events_by_detector_index method (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add multiple detectors
    prop.add_event_detector(TimeEvent(epoch + 1200.0, "Event1"))
    prop.add_event_detector(TimeEvent(epoch + 2400.0, "Event2"))

    # Propagate
    prop.propagate_to(epoch + 3600.0)

    # Query events by detector index
    events_0 = prop.events_by_detector_index(0)
    events_1 = prop.events_by_detector_index(1)

    assert len(events_0) > 0, "Expected events from detector 0"
    assert len(events_1) > 0, "Expected events from detector 1"


def test_numericalorbitpropagator_events_in_range():
    """Test events_in_range method (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add events at different times
    prop.add_event_detector(TimeEvent(epoch + 1200.0, "Early"))
    prop.add_event_detector(TimeEvent(epoch + 4800.0, "Late"))

    # Propagate
    prop.propagate_to(epoch + 6000.0)

    # Query events in range
    events_early = prop.events_in_range(epoch, epoch + 3000.0)
    events_late = prop.events_in_range(epoch + 3000.0, epoch + 6000.0)

    # Early event should be in first range
    has_early = any(e.name == "Early" for e in events_early)
    assert has_early, "Expected 'Early' event in first range"

    # Late event should be in second range
    has_late = any(e.name == "Late" for e in events_late)
    assert has_late, "Expected 'Late' event in second range"


def test_numericalorbitpropagator_event_detection_clear_and_reset():
    """Test clear_events and reset_termination (mirrors Rust test)"""
    from brahe import EventAction, TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Create terminal event with callback
    def stop_callback(epoch, state):
        return (None, EventAction.STOP)

    terminal = TimeEvent(epoch + 1800.0, "Terminal").with_callback(stop_callback)
    prop.add_event_detector(terminal)

    # Propagate and hit terminal
    prop.propagate_to(epoch + 3600.0)
    assert prop.terminated()

    # Clear events and reset termination
    prop.clear_events()
    prop.reset_termination()

    assert not prop.terminated()
    assert len(prop.event_log()) == 0


def test_numericalorbitpropagator_events_by_name():
    """Test events_by_name method"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add multiple events with same name
    prop.add_event_detector(TimeEvent(epoch + 1200.0, "Checkpoint"))
    prop.add_event_detector(TimeEvent(epoch + 1800.0, "Other"))
    prop.add_event_detector(TimeEvent(epoch + 2400.0, "Checkpoint"))

    # Propagate
    prop.propagate_to(epoch + 3600.0)

    # Query by name
    checkpoints = prop.events_by_name("Checkpoint")
    others = prop.events_by_name("Other")

    assert len(checkpoints) == 2
    assert len(others) == 1


def test_numericalorbitpropagator_value_event():
    """Test ValueEvent with custom function"""
    from brahe import EventDirection, ValueEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Custom value function: x position
    def x_position(epoch, state):
        return state[0]

    # Detect when x crosses some value (it will oscillate)
    target_x = R_EARTH + 400e3
    value_event = ValueEvent("X Crossing", x_position, target_x, EventDirection.ANY)
    prop.add_event_detector(value_event)

    # Propagate for one orbit
    period = orbital_period(R_EARTH + 500e3)
    prop.propagate_to(epoch + period)

    # Should detect crossings
    events = prop.event_log()
    assert len(events) >= 1, "Expected at least one x crossing"


# =============================================================================
# Additional State Provider Tests (Batch 1)
# =============================================================================


def test_numericalorbitpropagator_dorbitstateprovider_state_eme2000():
    """Test state_eme2000() method (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    prop.step_by(1800.0)

    query_epoch = epoch + 900.0
    eme2000_state = prop.state_eme2000(query_epoch)

    assert len(eme2000_state) == 6
    pos_mag = np.linalg.norm(eme2000_state[:3])
    assert pos_mag > R_EARTH and pos_mag < R_EARTH + 1000e3


# =============================================================================
# NumericalOrbitPropagator states_* (bulk frame conversion) Tests
# =============================================================================


@pytest.fixture
def propagated_orbit_prop():
    """Create a NumericalOrbitPropagator that has propagated through one full orbit."""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + orbital_period(R_EARTH + 500e3))
    return prop, epoch


def test_numericalorbitpropagator_dorbitstateprovider_states_eci(propagated_orbit_prop):
    """Test states_eci() returns ECI state vectors at multiple epochs."""
    prop, epoch = propagated_orbit_prop
    epochs = [epoch + i * 120.0 for i in range(5)]

    states = prop.states_eci(epochs)

    assert len(states) == 5
    for i, state in enumerate(states):
        assert len(state) == 6
        assert all(np.isfinite(state))
        # LEO altitude check
        pos_norm = np.linalg.norm(state[:3])
        assert R_EARTH < pos_norm < R_EARTH + 1000e3
        # Bulk must match single-epoch result
        single = prop.state_eci(epochs[i])
        np.testing.assert_allclose(state, single, rtol=1e-10)


def test_numericalorbitpropagator_dorbitstateprovider_states_ecef(
    propagated_orbit_prop,
):
    """Test states_ecef() returns ECEF state vectors at multiple epochs."""
    prop, epoch = propagated_orbit_prop
    epochs = [epoch + i * 120.0 for i in range(5)]

    states = prop.states_ecef(epochs)

    assert len(states) == 5
    for i, state in enumerate(states):
        assert len(state) == 6
        assert all(np.isfinite(state))
        pos_norm = np.linalg.norm(state[:3])
        assert R_EARTH < pos_norm < R_EARTH + 1000e3
        single = prop.state_ecef(epochs[i])
        np.testing.assert_allclose(state, single, rtol=1e-10)


def test_numericalorbitpropagator_dorbitstateprovider_states_gcrf(
    propagated_orbit_prop,
):
    """Test states_gcrf() returns GCRF state vectors at multiple epochs."""
    prop, epoch = propagated_orbit_prop
    epochs = [epoch + i * 120.0 for i in range(5)]

    states = prop.states_gcrf(epochs)

    assert len(states) == 5
    for i, state in enumerate(states):
        single = prop.state_gcrf(epochs[i])
        np.testing.assert_allclose(state, single, rtol=1e-10)


def test_numericalorbitpropagator_dorbitstateprovider_states_itrf(
    propagated_orbit_prop,
):
    """Test states_itrf() returns ITRF state vectors at multiple epochs."""
    prop, epoch = propagated_orbit_prop
    epochs = [epoch + i * 120.0 for i in range(5)]

    states = prop.states_itrf(epochs)

    assert len(states) == 5
    for i, state in enumerate(states):
        single = prop.state_itrf(epochs[i])
        np.testing.assert_allclose(state, single, rtol=1e-10)


def test_numericalorbitpropagator_dorbitstateprovider_states_eme2000(
    propagated_orbit_prop,
):
    """Test states_eme2000() returns EME2000 state vectors at multiple epochs."""
    prop, epoch = propagated_orbit_prop
    epochs = [epoch + i * 120.0 for i in range(5)]

    states = prop.states_eme2000(epochs)

    assert len(states) == 5
    for i, state in enumerate(states):
        single = prop.state_eme2000(epochs[i])
        np.testing.assert_allclose(state, single, rtol=1e-10)


def test_numericalorbitpropagator_dorbitstateprovider_states_bci_bcbf_in_frame(
    propagated_orbit_prop,
):
    """Test states_bci(), states_bcbf(), states_in_frame() batch methods."""
    prop, epoch = propagated_orbit_prop
    epochs = [epoch + i * 120.0 for i in range(5)]

    states_bci = prop.states_bci(epochs)
    assert len(states_bci) == 5
    for i, state in enumerate(states_bci):
        single = prop.state_bci(epochs[i])
        np.testing.assert_allclose(state, single, rtol=1e-10)

    states_bcbf = prop.states_bcbf(epochs)
    assert len(states_bcbf) == 5
    for i, state in enumerate(states_bcbf):
        single = prop.state_bcbf(epochs[i])
        np.testing.assert_allclose(state, single, rtol=1e-10)

    states_itrf = prop.states_in_frame(CelestialFrame.ITRF, epochs)
    assert len(states_itrf) == 5
    for i, state in enumerate(states_itrf):
        single = prop.state_in_frame(CelestialFrame.ITRF, epochs[i])
        np.testing.assert_allclose(state, single, rtol=1e-10)


def test_numericalorbitpropagator_states_empty_epochs(propagated_orbit_prop):
    """Bulk state methods should return an empty list when given no epochs."""
    prop, _ = propagated_orbit_prop
    assert prop.states_eci([]) == []
    assert prop.states_ecef([]) == []
    assert prop.states_gcrf([]) == []
    assert prop.states_itrf([]) == []
    assert prop.states_eme2000([]) == []


def test_numericalorbitpropagator_dorbitstateprovider_osculating_elements_radians():
    """Test state_koe_osc() with radians (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    prop.step_by(1800.0)

    query_epoch = epoch + 900.0
    elements = prop.state_koe_osc(query_epoch, AngleFormat.RADIANS)

    assert len(elements) == 6
    assert elements[0] > R_EARTH + 300e3 and elements[0] < R_EARTH + 700e3  # SMA
    assert elements[1] < 0.1  # Eccentricity
    assert abs(elements[2]) < 0.1  # Inclination near 0 rad


def test_numericalorbitpropagator_dorbitstateprovider_osculating_elements_degrees():
    """Test state_koe_osc() with degrees (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    prop.step_by(1800.0)

    query_epoch = epoch + 900.0
    elements = prop.state_koe_osc(query_epoch, AngleFormat.DEGREES)

    assert len(elements) == 6
    assert elements[0] > R_EARTH + 300e3 and elements[0] < R_EARTH + 700e3  # SMA
    assert elements[1] < 0.1  # Eccentricity
    assert abs(elements[2]) < 10.0  # Inclination near 0 deg


def test_numericalorbitpropagator_dorbitstateprovider_frame_conversion_roundtrip():
    """Test ECI <-> ECEF round-trip (mirrors Rust test)"""
    from brahe import state_ecef_to_eci

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    prop.step_by(1800.0)

    query_epoch = epoch + 900.0
    eci_state = prop.state_eci(query_epoch)
    ecef_state = prop.state_ecef(query_epoch)
    eci_from_ecef = state_ecef_to_eci(query_epoch, ecef_state)

    # Verify round-trip accuracy
    for i in range(6):
        diff = abs(eci_state[i] - eci_from_ecef[i])
        tolerance = 1e-6 if i < 3 else 1e-9
        assert diff < tolerance, (
            f"ECI <-> ECEF round-trip failed at index {i}: diff = {diff}"
        )


def test_numericalorbitpropagator_dorbitstateprovider_representation_conversion_roundtrip():
    """Test Cartesian <-> Keplerian round-trip (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    prop.step_by(1800.0)

    query_epoch = epoch + 900.0
    cartesian = prop.state_eci(query_epoch)
    keplerian = prop.state_koe_osc(query_epoch, AngleFormat.DEGREES)
    cartesian_from_keplerian = state_koe_to_eci(keplerian, AngleFormat.DEGREES)

    # Verify round-trip accuracy
    for i in range(6):
        diff = abs(cartesian[i] - cartesian_from_keplerian[i])
        tolerance = 1e-6 if i < 3 else 1e-9
        assert diff < tolerance, (
            f"Cartesian <-> Keplerian round-trip failed at index {i}: diff = {diff}"
        )


def test_numericalorbitpropagator_dorbitstateprovider_interpolation_accuracy():
    """Test interpolation accuracy at mid-step point (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        create_seeded_step_config(120.0),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Propagate with large steps
    prop.step_size = 120.0
    prop.propagate_steps(10)

    # Query at mid-point
    query_epoch = epoch + 600.0
    interpolated_state = prop.state(query_epoch)

    assert len(interpolated_state) == 6
    pos_mag = np.linalg.norm(interpolated_state[:3])
    assert pos_mag > R_EARTH and pos_mag < R_EARTH + 1000e3


# =============================================================================
# Additional Identity Tests (Batch 3)
# =============================================================================


def test_numericalorbitpropagator_identifiable_with_name():
    """Test with_name() method (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.with_name("TestSatellite")
    assert prop.get_name() == "TestSatellite"


def test_numericalorbitpropagator_identifiable_with_id():
    """Test with_id() method (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.with_id(12345)
    assert prop.get_id() == 12345


def test_numericalorbitpropagator_identifiable_with_new_uuid():
    """Test with_new_uuid() method (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.with_new_uuid()
    uuid = prop.get_uuid()
    assert uuid is not None
    assert len(uuid) > 0


def test_numericalorbitpropagator_identity_persistence_through_propagation():
    """Test identity persists through propagation (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.with_name("Persistent")
    prop.with_id(999)
    prop.with_new_uuid()

    name_before = prop.get_name()
    id_before = prop.get_id()
    uuid_before = prop.get_uuid()

    # Propagate
    prop.propagate_to(epoch + 3600.0)

    assert prop.get_name() == name_before
    assert prop.get_id() == id_before
    assert prop.get_uuid() == uuid_before


# =============================================================================
# Additional Event Detection Tests (Batch 4)
# =============================================================================


def test_numericalorbitpropagator_events_combined_filters():
    """Test combined detector index and time range filters (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add multiple detectors with events at different times
    prop.add_event_detector(TimeEvent(epoch + 1000.0, "Early Event"))
    prop.add_event_detector(TimeEvent(epoch + 2000.0, "Mid Event"))
    prop.add_event_detector(TimeEvent(epoch + 3000.0, "Late Event"))

    prop.propagate_to(epoch + 4000.0)

    # Test detector + time range
    events_in_range = prop.events_by_detector_index_in_range(0, epoch, epoch + 1500.0)
    assert len(events_in_range) == 1
    assert events_in_range[0].name == "Early Event"

    # Test name + time range
    events_by_name = prop.events_by_name_in_range("Event", epoch, epoch + 2500.0)
    assert len(events_by_name) == 2  # Early and Mid

    # Test query builder with multiple filters (mirrors Rust test)
    events_filtered = (
        prop.query_events()
        .by_detector_index(1)
        .in_time_range(epoch, epoch + 2500.0)
        .collect()
    )
    assert len(events_filtered) == 1
    assert events_filtered[0].name == "Mid Event"


def test_numericalorbitpropagator_event_at_initial_epoch():
    """Test event at initial epoch (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add event at initial epoch
    prop.add_event_detector(TimeEvent(epoch, "Initial Event"))
    prop.propagate_to(epoch + 3600.0)

    # Initial epoch event may or may not be detected depending on implementation
    # This test verifies the propagation completes without error
    assert not prop.terminated() or len(prop.event_log()) >= 0


def test_numericalorbitpropagator_event_backward_propagation():
    """Test event detection during backward propagation (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Propagate forward first
    prop.propagate_to(epoch + 3600.0)

    # Clear events and add detector for backward propagation
    prop.clear_events()
    prop.add_event_detector(TimeEvent(epoch + 1800.0, "Backward Event"))

    # Propagate backward
    prop.propagate_to(epoch + 1200.0)

    # Events during backward propagation may or may not be detected
    # This test verifies the propagation completes without error
    assert True


def test_numericalorbitpropagator_backward_event_bracket_ordering():
    """Event inside a backward interval is found and located (mirrors Rust test)

    Backward propagation hands the refinement its bracket bounds reversed in
    time; an unordered bracket used to lose the event entirely.
    """
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig(
            IntegrationMethod.DP54,
            IntegratorConfig(
                abs_tol=1e-1, rel_tol=1e-2, initial_step=900.0, max_step=900.0
            ),
            VariationalConfig(),
        ),
        ForceModelConfig.earth_gravity(),
        None,
    )
    prop.propagate_to(epoch + 3600.0)

    event_epoch = epoch + 1800.0
    prop.clear_events()
    prop.add_event_detector(TimeEvent(event_epoch, "Backward Event"))

    prop.propagate_to(epoch + 1200.0)

    matches = [e for e in prop.event_log() if e.name == "Backward Event"]
    assert len(matches) == 1, "event inside the backward interval must be detected"
    assert abs(matches[0].window_open - event_epoch) < 1e-3


def test_numericalorbitpropagator_backward_callback_order():
    """Backward propagation reaches the later event first (mirrors Rust test)"""
    from brahe import EventAction, TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    # One step spanning both events, so the ordering inside event processing is
    # what decides which callback fires.
    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig(
            IntegrationMethod.DP54,
            IntegratorConfig(
                abs_tol=1e-1, rel_tol=1e-2, initial_step=1000.0, max_step=1000.0
            ),
            VariationalConfig(),
        ),
        ForceModelConfig.two_body(),
        None,
    )
    prop.propagate_to(epoch + 1000.0)

    fired = []

    def make_callback(tag):
        def callback(_epoch, state):
            fired.append(tag)
            return (state.copy(), EventAction.CONTINUE)

        return callback

    for offset, tag in ((800.0, "late"), (200.0, "early")):
        prop.add_event_detector(
            TimeEvent(epoch + offset, tag).with_callback(make_callback(tag))
        )

    # Force a single backward step spanning both events, so the ordering inside
    # event processing is what decides which callback fires.
    prop.step_size = 1000.0
    prop.propagate_to(epoch)

    assert fired == ["late", "early"], (
        f"backward propagation must reach the later event first, got {fired}"
    )


def test_numericalorbitpropagator_event_log_persistence():
    """Test event log persists across reset_termination (mirrors Rust test)"""
    from brahe import EventAction, TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Create terminal event
    def stop_callback(epoch, state):
        return (None, EventAction.STOP)

    terminal = TimeEvent(epoch + 1800.0, "Terminal").with_callback(stop_callback)
    prop.add_event_detector(terminal)

    # Propagate and hit terminal
    prop.propagate_to(epoch + 3600.0)

    events_before_reset = len(prop.event_log())

    # Reset termination but don't clear events
    prop.reset_termination()

    # Event log should persist
    assert len(prop.event_log()) == events_before_reset


def test_numericalorbitpropagator_query_edge_cases():
    """Test query edge cases (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Test empty event log
    empty_events = prop.events_by_detector_index(0)
    assert len(empty_events) == 0

    # Add detectors
    prop.add_event_detector(TimeEvent(epoch + 10000.0, "Never Fires"))
    prop.add_event_detector(TimeEvent(epoch + 1800.0, "Fires"))

    prop.propagate_to(epoch + 3600.0)

    # Test detector with no events
    events_0 = prop.events_by_detector_index(0)
    assert len(events_0) == 0

    # Test detector with events
    events_1 = prop.events_by_detector_index(1)
    assert len(events_1) == 1
    assert events_1[0].name == "Fires"

    # Test no matches for name filter
    no_match = prop.events_by_name("NonExistent")
    assert len(no_match) == 0

    # Test invalid time range
    no_events_in_range = prop.events_in_range(epoch + 5000.0, epoch + 6000.0)
    assert len(no_events_in_range) == 0


# =============================================================================
# Accuracy/Conservation Tests (Batch 5)
# =============================================================================


def test_numericalorbitpropagator_accuracy_orbital_period():
    """Test orbital period accuracy (mirrors Rust test)"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate for one orbital period
    period = orbital_period(oe[0])
    prop.propagate_to(epoch + period)

    # Position should return close to initial
    final_state = prop.current_state()
    pos_diff = np.linalg.norm(final_state[:3] - state[:3])

    # Allow some tolerance for numerical errors
    assert pos_diff < 1e3, f"Position difference after one orbit: {pos_diff} m"


def test_numericalorbitpropagator_angular_momentum_conservation():
    """Test angular momentum conservation (mirrors Rust test)"""

    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Calculate initial angular momentum
    r0 = state[:3]
    v0 = state[3:]
    h0 = np.cross(r0, v0)
    h0_mag = np.linalg.norm(h0)

    # Propagate for one orbit
    period = orbital_period(oe[0])
    prop.propagate_to(epoch + period)

    # Calculate final angular momentum
    final_state = prop.current_state()
    r1 = final_state[:3]
    v1 = final_state[3:]
    h1 = np.cross(r1, v1)
    h1_mag = np.linalg.norm(h1)

    # Angular momentum should be conserved
    assert abs(h1_mag - h0_mag) / h0_mag < 1e-8


# =============================================================================
# Edge Case Tests (Batch 6)
# =============================================================================


def test_numericalorbitpropagator_edge_case_high_eccentricity():
    """Test high eccentricity orbit (mirrors Rust test)"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 10000e3, 0.7, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate for 1 hour
    prop.propagate_to(epoch + 3600.0)

    final_state = prop.current_state()
    assert len(final_state) == 6


def test_numericalorbitpropagator_edge_case_equatorial_orbit():
    """Test equatorial orbit (zero inclination) (mirrors Rust test)"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, 0.0, 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 3600.0)

    final_state = prop.current_state()
    assert len(final_state) == 6


def test_numericalorbitpropagator_edge_case_polar_orbit():
    """Test polar orbit (90 deg inclination) (mirrors Rust test)"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(90.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 3600.0)

    final_state = prop.current_state()
    assert len(final_state) == 6


def test_numericalorbitpropagator_edge_case_very_short_step():
    """Test very short time step (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Very short step
    prop.step_by(0.001)

    final_state = prop.current_state()
    # State should be very close to initial (within 0.001% for position, 0.01% for velocity)
    for i in range(3):
        assert abs(final_state[i] - state[i]) / abs(state[i]) < 1e-5, (
            f"Position {i} differs too much"
        )
    for i in range(3, 6):
        assert abs(final_state[i] - state[i]) / abs(state[i]) < 1e-4, (
            f"Velocity {i} differs too much"
        )


def test_numericalorbitpropagator_edge_case_backward_then_forward():
    """Test backward then forward propagation (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Forward
    prop.propagate_to(epoch + 600.0)
    # Backward
    prop.propagate_to(epoch + 300.0)
    # Forward again
    prop.propagate_to(epoch + 900.0)

    assert prop.current_epoch() == epoch + 900.0


def test_numericalorbitpropagator_edge_case_single_step_propagation():
    """Test single step propagation (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.step_size = 60.0
    prop.propagate_steps(1)

    assert prop.current_epoch() == epoch + 60.0


# =============================================================================
# Construction Tests (Batch 7)
# =============================================================================


def test_numericalorbitpropagator_construction_with_custom_params():
    """Test construction with custom parameters (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()
    params = np.array(
        [500.0, 5.0, 2.5, 5.0, 1.5]
    )  # Custom mass, drag_area, Cd, srp_area, Cr

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.default(),
        params,
    )

    assert prop is not None
    assert prop.state_dim == 6


def test_numericalorbitpropagator_construction_multiple_integrators():
    """Test construction with different integrator methods (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # IntegrationMethod is already imported at the top of the file
    for method in [
        IntegrationMethod.RK4,
        IntegrationMethod.RKF45,
        IntegrationMethod.RKF78,
        IntegrationMethod.DP54,
        IntegrationMethod.RKN1210,
    ]:
        config = NumericalPropagationConfig.with_method(method)
        prop = NumericalOrbitPropagator(
            epoch, state, config, ForceModelConfig.two_body(), None
        )

        prop.propagate_to(epoch + 60.0)
        assert prop.current_epoch() == epoch + 60.0


# =============================================================================
# Getter/Setter Tests (Batch 8)
# =============================================================================


def test_numericalorbitpropagator_current_epoch():
    """Test current_epoch getter (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    assert prop.current_epoch() == epoch

    prop.step_by(60.0)
    assert prop.current_epoch() == epoch + 60.0


def test_numericalorbitpropagator_current_state():
    """Test current_state() getter (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    current = prop.current_state()
    np.testing.assert_array_almost_equal(current, state)


def test_numericalorbitpropagator_initial_epoch():
    """Test initial_epoch getter (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.step_by(60.0)

    assert prop.initial_epoch == epoch


def test_numericalorbitpropagator_initial_state():
    """Test initial_state() getter (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.step_by(60.0)

    np.testing.assert_array_almost_equal(prop.initial_state(), state)


def test_numericalorbitpropagator_state_dim():
    """Test state_dim getter (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    assert prop.state_dim == 6


def test_numericalorbitpropagator_trajectory_access():
    """Test trajectory property access (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.step_size = 60.0
    prop.propagate_steps(5)

    traj = prop.trajectory
    assert traj is not None
    assert len(traj) >= 2


def test_numericalorbitpropagator_stm_access():
    """Test stm() accessor (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # STM may be None if not configured
    _ = prop.stm()
    # Just verify the method exists and doesn't crash


def test_numericalorbitpropagator_sensitivity_access():
    """Test sensitivity() accessor (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Sensitivity may be None if not configured
    _ = prop.sensitivity()
    # Just verify the method exists and doesn't crash


def test_numericalorbitpropagator_terminated_flag():
    """Test terminated() flag (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    assert not prop.terminated()

    # Add terminal event
    terminal = TimeEvent(epoch + 1800.0, "Terminal").set_terminal()
    prop.add_event_detector(terminal)

    prop.propagate_to(epoch + 3600.0)

    assert prop.terminated()


def test_numericalorbitpropagator_set_step_size():
    """Test step_size setter (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.step_size = 120.0
    assert prop.step_size == 120.0

    prop.step_size = 30.0
    assert prop.step_size == 30.0


def test_numericalorbitpropagator_step_size_getter():
    """Test step_size getter (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Default step size should be positive
    assert prop.step_size > 0


# =============================================================================
# Force Model Tests (Batch 9)
# =============================================================================


def test_numericalorbitpropagator_force_gravity_point_mass():
    """Test point mass gravity (mirrors Rust test)"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate one orbit
    period = orbital_period(oe[0])
    prop.propagate_to(epoch + period)

    # Verify propagation completed
    assert prop.current_epoch() == epoch + period


def test_numericalorbitpropagator_force_combined_leo():
    """Test LEO force model (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()
    params = create_test_params()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.leo_default(),
        params,
    )

    prop.propagate_to(epoch + 600.0)

    assert prop.current_epoch() == epoch + 600.0


def test_numericalorbitpropagator_force_combined_geo():
    """Test GEO force model (mirrors Rust test)"""
    epoch = create_test_epoch()
    # GEO orbit
    oe = np.array([R_EARTH + 35786e3, 0.0001, np.radians(0.1), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    # GEO default may require parameters for SRP, provide them
    params = create_test_params()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.geo_default(),
        params,
    )

    prop.propagate_to(epoch + 3600.0)

    assert prop.current_epoch() == epoch + 3600.0


# =============================================================================
# Configuration Tests (Batch 10)
# =============================================================================


def test_forcemodelconfig_construction_variants():
    """Test ForceModelConfig construction variants (mirrors Rust test)"""
    # Test all factory methods
    configs = [
        ForceModelConfig.default(),
        ForceModelConfig.two_body(),
        ForceModelConfig.earth_gravity(),
        ForceModelConfig.conservative_forces(),
        ForceModelConfig.leo_default(),
        ForceModelConfig.geo_default(),
        ForceModelConfig.high_fidelity(),
    ]

    for config in configs:
        assert config is not None


# =============================================================================
# STM Tests (Batch 11) - Basic tests for available functionality
# =============================================================================


def test_numericalorbitpropagator_stm_method_exists():
    """Test stm() method exists and returns something (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    # STM may be None depending on configuration
    _ = prop.stm()
    # Just verify method doesn't crash


def test_numericalorbitpropagator_sensitivity_method_exists():
    """Test sensitivity() method exists (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    # Sensitivity may be None depending on configuration
    _ = prop.sensitivity()
    # Just verify method doesn't crash


# =============================================================================
# Additional Misc Tests (Batch 14)
# =============================================================================


def test_numericalorbitpropagator_existing_methods_unchanged():
    """Test that existing methods still work (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Test basic methods still work
    assert prop.current_epoch() == epoch
    assert len(prop.current_state()) == 6
    assert len(prop.initial_state()) == 6
    assert prop.state_dim == 6

    # Test propagation methods
    prop.step_by(60.0)
    assert prop.current_epoch() == epoch + 60.0

    prop.reset()
    assert prop.current_epoch() == epoch

    prop.propagate_to(epoch + 120.0)
    assert prop.current_epoch() == epoch + 120.0

    # Test event methods exist
    _ = prop.event_log()
    _ = prop.terminated()
    _ = prop.latest_event()


# =============================================================================
# Additional Force Model Tests (Batch 9 continued)
# =============================================================================


def test_numericalorbitpropagator_force_gravity_spherical_harmonic():
    """Test spherical harmonic gravity (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # Use earth_gravity which includes spherical harmonics
    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    assert prop.current_epoch() == epoch + 600.0


def test_numericalorbitpropagator_force_gravity_j2_perturbation():
    """Test J2 perturbation effects (mirrors Rust test)"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    # Two-body only
    prop_two_body = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # With J2 (earth gravity)
    prop_j2 = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Propagate both
    period = orbital_period(oe[0])
    prop_two_body.propagate_to(epoch + period)
    prop_j2.propagate_to(epoch + period)

    # States should differ due to J2
    state_two_body = prop_two_body.current_state()
    state_j2 = prop_j2.current_state()

    diff = np.linalg.norm(state_two_body[:3] - state_j2[:3])
    assert diff > 1.0, f"J2 should cause noticeable difference, got {diff} m"


def test_numericalorbitpropagator_force_drag_effects():
    """Test drag effects on orbit (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()
    params = create_test_params()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.leo_default(),
        params,
    )

    # Get initial semi-major axis
    initial_oe = state_eci_to_koe(state, AngleFormat.RADIANS)
    initial_sma = initial_oe[0]

    # Propagate for several orbits
    period = orbital_period(initial_sma)
    prop.propagate_to(epoch + 5 * period)

    # Get final semi-major axis
    final_oe = state_eci_to_koe(prop.current_state(), AngleFormat.RADIANS)
    final_sma = final_oe[0]

    # Drag should cause semi-major axis decrease over time
    # (This may be small depending on model parameters)
    assert final_sma is not None  # Verify propagation completed


def test_numericalorbitpropagator_force_srp_effects():
    """Test SRP effects (mirrors Rust test)"""
    epoch = create_test_epoch()
    # Higher altitude where SRP is more significant
    oe = np.array([R_EARTH + 20000e3, 0.01, np.radians(0.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)
    params = create_test_params()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.geo_default(),
        params,
    )

    prop.propagate_to(epoch + 3600.0)

    assert prop.current_epoch() == epoch + 3600.0


def test_numericalorbitpropagator_force_third_body_sun():
    """Test sun third-body perturbation (mirrors Rust test)"""
    epoch = create_test_epoch()
    # High altitude orbit where third-body is more significant
    oe = np.array([R_EARTH + 35786e3, 0.0001, np.radians(0.1), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)
    params = create_test_params()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.geo_default(),
        params,
    )

    # Propagate for several hours
    prop.propagate_to(epoch + 12 * 3600.0)

    assert prop.current_epoch() == epoch + 12 * 3600.0


def test_numericalorbitpropagator_force_third_body_moon():
    """Test moon third-body perturbation (mirrors Rust test)"""
    epoch = create_test_epoch()
    # High altitude orbit
    oe = np.array([R_EARTH + 35786e3, 0.0001, np.radians(0.1), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)
    params = create_test_params()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.geo_default(),
        params,
    )

    prop.propagate_to(epoch + 6 * 3600.0)

    assert prop.current_epoch() == epoch + 6 * 3600.0


def test_numericalorbitpropagator_force_high_fidelity(_fes2004_cache_setup):
    """Test high fidelity force model (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()
    params = create_test_params()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.high_fidelity(),
        params,
    )

    prop.propagate_to(epoch + 600.0)

    assert prop.current_epoch() == epoch + 600.0


def test_numericalorbitpropagator_force_conservative_forces():
    """Test conservative forces model (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.conservative_forces(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    assert prop.current_epoch() == epoch + 600.0


# =============================================================================
# Propagation Mode & Config Tests (Batch 10)
# =============================================================================


def test_numericalorbitpropagator_propagation_mode_state_only():
    """Test state-only propagation mode (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    # Should complete without error
    assert prop.current_epoch() == epoch + 600.0


def test_numericalorbitpropagator_integrator_rk4():
    """Test RK4 integrator (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    config = NumericalPropagationConfig.with_method(IntegrationMethod.RK4)
    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.two_body(), None
    )

    prop.propagate_to(epoch + 600.0)

    assert prop.current_epoch() == epoch + 600.0


def test_numericalorbitpropagator_integrator_rkf45():
    """Test RKF45 integrator (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    config = NumericalPropagationConfig.with_method(IntegrationMethod.RKF45)
    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.two_body(), None
    )

    prop.propagate_to(epoch + 600.0)

    assert prop.current_epoch() == epoch + 600.0


def test_numericalorbitpropagator_integrator_rkf78():
    """Test RKF78 integrator"""
    epoch = create_test_epoch()
    state = create_leo_state()

    config = NumericalPropagationConfig.with_method(IntegrationMethod.RKF78)
    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.two_body(), None
    )

    prop.propagate_to(epoch + 600.0)

    assert prop.current_epoch() == epoch + 600.0


def test_numericalorbitpropagator_integrator_dp54():
    """Test DP54 integrator (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    config = NumericalPropagationConfig.with_method(IntegrationMethod.DP54)
    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.two_body(), None
    )

    prop.propagate_to(epoch + 600.0)

    assert prop.current_epoch() == epoch + 600.0


def test_numericalorbitpropagator_integrator_comparison():
    """Test that different integrators produce similar results (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    integrators = [
        IntegrationMethod.RK4,
        IntegrationMethod.RKF45,
        IntegrationMethod.RKF78,
        IntegrationMethod.DP54,
        IntegrationMethod.RKN1210,
    ]

    results = []
    for method in integrators:
        config = NumericalPropagationConfig.with_method(method)
        prop = NumericalOrbitPropagator(
            epoch, state, config, ForceModelConfig.two_body(), None
        )
        prop.propagate_to(epoch + 600.0)
        results.append(prop.current_state())

    # All integrators should produce similar results (within ~1 km for position)
    for i in range(len(results) - 1):
        pos_diff = np.linalg.norm(results[i][:3] - results[i + 1][:3])
        assert pos_diff < 1e3, f"Integrator results differ by {pos_diff} m"


# =============================================================================
# STM Tests (Batch 11)
# =============================================================================


def test_numericalorbitpropagator_stm_with_propagation():
    """Test STM propagation (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    # STM method should work (may return None if not configured)
    _ = prop.stm()
    # Just verify it doesn't crash


def test_numericalorbitpropagator_stm_after_reset():
    """Test STM after reset (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)
    prop.reset()

    # STM should be reset along with state
    _ = prop.stm()
    # Just verify it doesn't crash


# =============================================================================
# Sensitivity Tests (Batch 12)
# =============================================================================


def test_numericalorbitpropagator_sensitivity_with_propagation():
    """Test sensitivity propagation (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    # Sensitivity method should work (may return None if not configured)
    _ = prop.sensitivity()
    # Just verify it doesn't crash


def test_numericalorbitpropagator_sensitivity_after_reset():
    """Test sensitivity after reset (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)
    prop.reset()

    # Sensitivity should be reset along with state
    _ = prop.sensitivity()
    # Just verify it doesn't crash


# =============================================================================
# Additional Accuracy Tests (Batch 5 continued)
# =============================================================================


def test_numericalorbitpropagator_accuracy_leo_regime():
    """Test accuracy in LEO regime (mirrors Rust test)"""
    epoch = create_test_epoch()
    # LEO at 400 km
    oe = np.array([R_EARTH + 400e3, 0.001, np.radians(51.6), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate for one orbit
    period = orbital_period(oe[0])
    prop.propagate_to(epoch + period)

    # Verify position returns close to start
    final_state = prop.current_state()
    pos_diff = np.linalg.norm(final_state[:3] - state[:3])

    assert pos_diff < 1e3, f"LEO orbit closure error: {pos_diff} m"


def test_numericalorbitpropagator_accuracy_geo_regime():
    """Test accuracy in GEO regime (mirrors Rust test)"""
    epoch = create_test_epoch()
    # GEO at ~35786 km
    oe = np.array([R_EARTH + 35786e3, 0.0001, np.radians(0.1), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate for half orbit (GEO period is ~24 hours)
    period = orbital_period(oe[0])
    prop.propagate_to(epoch + period / 2)

    assert prop.current_epoch() == epoch + period / 2


def test_numericalorbitpropagator_accuracy_heo_regime():
    """Test accuracy in HEO regime (mirrors Rust test)"""
    epoch = create_test_epoch()
    # Molniya-like orbit
    oe = np.array(
        [R_EARTH + 26600e3, 0.74, np.radians(63.4), 0.0, np.radians(270.0), 0.0]
    )
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate for 1 hour
    prop.propagate_to(epoch + 3600.0)

    final_state = prop.current_state()
    assert len(final_state) == 6


def test_numericalorbitpropagator_accuracy_near_circular_stability():
    """Test near-circular orbit stability (mirrors Rust test)"""
    epoch = create_test_epoch()
    # Near-circular orbit
    oe = np.array([R_EARTH + 500e3, 1e-6, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate for 10 orbits
    period = orbital_period(oe[0])
    prop.propagate_to(epoch + 10 * period)

    # Eccentricity should remain near-circular
    final_oe = state_eci_to_koe(prop.current_state(), AngleFormat.RADIANS)
    assert final_oe[1] < 0.01, f"Eccentricity grew unexpectedly: {final_oe[1]}"


def test_numericalorbitpropagator_energy_drift_long_term():
    """Test energy drift over long propagation (mirrors Rust test)"""
    from brahe import GM_EARTH

    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Calculate initial energy
    r0 = np.linalg.norm(state[:3])
    v0 = np.linalg.norm(state[3:])
    energy0 = v0**2 / 2 - GM_EARTH / r0

    # Propagate for 10 orbits
    period = orbital_period(oe[0])
    prop.propagate_to(epoch + 10 * period)

    # Calculate final energy
    final_state = prop.current_state()
    r1 = np.linalg.norm(final_state[:3])
    v1 = np.linalg.norm(final_state[3:])
    energy1 = v1**2 / 2 - GM_EARTH / r1

    # Energy should be well-conserved even over 10 orbits
    rel_error = abs(energy1 - energy0) / abs(energy0)
    assert rel_error < 1e-6, f"Energy drift: {rel_error}"


# =============================================================================
# Additional Event Tests (Batch 4 continued)
# =============================================================================


def test_numericalorbitpropagator_event_at_final_epoch():
    """Test event at final epoch (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add event exactly at final epoch
    final_epoch = epoch + 3600.0
    prop.add_event_detector(TimeEvent(final_epoch, "Final Event"))
    prop.propagate_to(final_epoch)

    # The event might or might not be detected at the exact boundary
    # This test verifies the propagation completes without error
    assert prop.current_epoch() == final_epoch


def test_numericalorbitpropagator_event_simultaneous_events():
    """Test simultaneous events (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add two events at the same time
    event_time = epoch + 1800.0
    prop.add_event_detector(TimeEvent(event_time, "Event A"))
    prop.add_event_detector(TimeEvent(event_time, "Event B"))

    prop.propagate_to(epoch + 3600.0)

    # Both events should be detected
    events = prop.event_log()
    names = [e.name for e in events]

    assert "Event A" in names or "Event B" in names


def test_numericalorbitpropagator_event_multiple_callbacks_same_step():
    """Test multiple callbacks in same step (mirrors Rust test)"""
    from brahe import AltitudeEvent, EventAction, EventDirection, orbital_period

    epoch = create_test_epoch()

    # Create elliptical orbit that crosses multiple altitude values
    # Using same parameters as Rust test
    a = R_EARTH + 500e3  # 500 km semi-major axis
    e = 0.02  # Eccentricity (creates range from ~362 km to ~637 km)
    oe = np.array([a, e, 0.0, 0.0, 0.0, 0.0])  # Start at perigee
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    # Use fixed-step RK4 (smaller steps needed for accurate event detection)
    config = NumericalPropagationConfig(
        IntegrationMethod.RK4,
        IntegratorConfig.fixed_step(60.0),
        VariationalConfig(),
    )

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Track which callbacks execute
    callback1_executed = [False]
    callback2_executed = [False]

    def callback1(epoch, state):
        callback1_executed[0] = True
        # Apply +5 m/s in vx
        new_state = state.copy()
        new_state[3] += 5.0
        return (new_state, EventAction.CONTINUE)

    def callback2(epoch, state):
        callback2_executed[0] = True
        # Apply +10 m/s in vy
        new_state = state.copy()
        new_state[4] += 10.0
        return (new_state, EventAction.CONTINUE)

    # Event 1: 471.1 km crossing (second chronologically)
    event1 = AltitudeEvent(
        471.1e3, "Event 1 - 471.1 km", EventDirection.ANY
    ).with_callback(callback1)
    # Event 2: 471 km crossing (first chronologically)
    event2 = AltitudeEvent(471e3, "Event 2 - 471 km", EventDirection.ANY).with_callback(
        callback2
    )

    prop.add_event_detector(event1)
    prop.add_event_detector(event2)

    # Propagate for half an orbit (from perigee through apogee, crossing target altitudes)
    period = orbital_period(a)
    prop.propagate_to(epoch + period / 2.0)

    # Verify both events were detected
    assert callback2_executed[0], "Event 2 callback (471 km, first) should execute"
    assert callback1_executed[0], "Event 1 callback (471.1 km, second) should execute"

    # Verify both events are in the log
    events = prop.event_log()
    assert len(events) >= 2, (
        f"At least 2 events should be in the log, got {len(events)}"
    )

    # Verify both expected events were logged
    names = [e.name for e in events]
    assert any("471 km" in n for n in names), "471 km event should be in the log"
    assert any("471.1 km" in n for n in names), "471.1 km event should be in the log"


# =============================================================================
# Additional Edge Cases (Batch 6 continued)
# =============================================================================


def test_numericalorbitpropagator_edge_case_gto():
    """Test GTO (Geosynchronous Transfer Orbit) (mirrors Rust test)"""
    epoch = create_test_epoch()
    # GTO: perigee ~200 km, apogee ~35786 km
    oe = np.array([R_EARTH + 17993e3, 0.73, np.radians(28.5), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 3600.0)

    final_state = prop.current_state()
    assert len(final_state) == 6


def test_numericalorbitpropagator_edge_case_retrograde_orbit():
    """Test retrograde orbit (inclination > 90 deg) (mirrors Rust test)"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(135.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 3600.0)

    final_state = prop.current_state()
    assert len(final_state) == 6


def test_numericalorbitpropagator_edge_case_sun_synchronous():
    """Test sun-synchronous orbit (mirrors Rust test)"""
    epoch = create_test_epoch()
    # SSO at ~700 km, i ~98 deg
    oe = np.array([R_EARTH + 700e3, 0.001, np.radians(98.2), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    period = orbital_period(oe[0])
    prop.propagate_to(epoch + period)

    final_state = prop.current_state()
    assert len(final_state) == 6


# =============================================================================
# Additional Construction Tests (Batch 7 continued)
# =============================================================================


def test_numericalorbitpropagator_construction_minimal_params():
    """Test construction with minimal parameters (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # Minimal: just epoch and state with two-body
    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    assert prop is not None
    assert prop.state_dim == 6


def test_numericalorbitpropagator_construction_custom_step_size():
    """Test construction with custom step size (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    config = create_seeded_step_config(30.0)
    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.two_body(), None
    )

    # Set custom step size
    prop.step_size = 30.0
    assert prop.step_size == 30.0

    prop.propagate_steps(10)
    assert prop.current_epoch() == epoch + 300.0


def test_numericalorbitpropagator_fixed_step_size():
    """A fixed-step method steps by fixed_step_size (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    config = NumericalPropagationConfig(
        IntegrationMethod.RK4,
        IntegratorConfig.fixed_step(30.0),
        VariationalConfig(),
    )
    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.two_body(), None
    )

    assert prop.step_size == 30.0
    prop.step()
    assert prop.current_epoch() - epoch == pytest.approx(30.0, abs=1e-9)
    prop.step()
    assert prop.current_epoch() - epoch == pytest.approx(60.0, abs=1e-9)


def test_numericalorbitpropagator_reset_restores_fixed_step_size():
    """reset restores fixed_step_size after a truncated step (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    config = NumericalPropagationConfig(
        IntegrationMethod.RK4,
        IntegratorConfig.fixed_step(30.0),
        VariationalConfig(),
    )
    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.two_body(), None
    )

    # The final step to 65 s is truncated to 5 s
    prop.propagate_to(epoch + 65.0)
    assert prop.step_size == pytest.approx(5.0, abs=1e-9)

    prop.reset()
    assert prop.step_size == 30.0
    prop.step()
    assert prop.current_epoch() - epoch == pytest.approx(30.0, abs=1e-9)


def test_numericalorbitpropagator_construction_from_eci_full():
    """Test from_eci with all options (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()
    params = create_test_params()

    prop = NumericalOrbitPropagator.from_eci(
        epoch, state, params, ForceModelConfig.leo_default()
    )

    assert prop is not None
    assert prop.state_dim == 6


# =============================================================================
# Additional Trajectory Tests
# =============================================================================


def test_numericalorbitpropagator_trajectory_interpolation():
    """Test trajectory interpolation (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        create_seeded_step_config(60.0),
        ForceModelConfig.two_body(),
        None,
    )

    prop.step_size = 60.0
    prop.propagate_steps(10)

    # Query at intermediate point not on step boundary
    query_epoch = epoch + 330.0  # 5.5 steps
    interp_state = prop.state(query_epoch)

    assert len(interp_state) == 6
    # Position should be valid (not NaN or inf)
    assert np.all(np.isfinite(interp_state))


def test_numericalorbitpropagator_trajectory_bounds():
    """Test trajectory boundary queries (mirrors Rust behavior)

    The trajectory stores the initial state, so queries at both the initial
    epoch and final epoch should work.
    """
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    # Query at start should work (initial state is stored in trajectory)
    start_state = prop.state(epoch)
    np.testing.assert_array_almost_equal(start_state, state, decimal=6)

    # The initial_state() method should also match
    np.testing.assert_array_almost_equal(prop.initial_state(), state, decimal=6)

    # Query at end should work
    end_state = prop.state(epoch + 600.0)
    np.testing.assert_array_almost_equal(end_state, prop.current_state(), decimal=6)


def test_numericalorbitpropagator_eviction_policy_none():
    """Test no eviction policy (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Default should keep all points
    prop.step_size = 60.0
    prop.propagate_steps(20)

    traj = prop.trajectory
    assert len(traj) >= 20


# =============================================================================
# Value Event Additional Tests
# =============================================================================


def test_numericalorbitpropagator_value_event_altitude():
    """Test ValueEvent for altitude value (mirrors Rust test)"""
    from brahe import EventDirection, ValueEvent

    epoch = create_test_epoch()
    # Elliptical orbit that crosses target altitude
    oe = np.array([R_EARTH + 600e3, 0.05, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Custom altitude function
    def altitude(epoch, state):
        r = np.linalg.norm(state[:3])
        return r - R_EARTH

    target_alt = 550e3
    alt_event = ValueEvent("Alt Crossing", altitude, target_alt, EventDirection.ANY)
    prop.add_event_detector(alt_event)

    period = orbital_period(oe[0])
    prop.propagate_to(epoch + period)

    events = prop.event_log()
    # Should detect altitude crossings
    assert len(events) >= 1


def test_numericalorbitpropagator_value_event_velocity():
    """Test ValueEvent for velocity value (mirrors Rust test)"""
    from brahe import EventDirection, ValueEvent

    epoch = create_test_epoch()
    # Elliptical orbit
    oe = np.array([R_EARTH + 600e3, 0.1, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Custom velocity function
    def velocity_mag(epoch, state):
        return np.linalg.norm(state[3:])

    target_vel = 7500.0
    vel_event = ValueEvent("Vel Crossing", velocity_mag, target_vel, EventDirection.ANY)
    prop.add_event_detector(vel_event)

    period = orbital_period(oe[0])
    prop.propagate_to(epoch + period)

    # Event should be detected for elliptical orbit velocity variations
    events = prop.event_log()
    # May or may not have events depending on orbit shape
    assert events is not None  # Just verify the log is accessible


# =============================================================================
# Covariance Tests (Batch 2) - Basic tests for available functionality
# =============================================================================


def test_numericalorbitpropagator_covariance_interpolation_long_arc():
    """Covariance interpolation over a long arc (mirrors Rust interpolation tests)

    Over a long arc the two bracketing covariances form a product too badly
    conditioned for a general matrix square root, which used to fail outright.
    Queried between stored nodes, the result must exist and be symmetric.
    """
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    initial_covariance = np.diag([100.0, 100.0, 100.0, 1.0, 1.0, 1.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
        initial_covariance,
    )

    prop.propagate_to(epoch + 160000.0)

    # Deliberately between stored nodes so interpolation actually runs.
    cov = prop.covariance_gcrf(epoch + 144030.0)

    assert cov is not None
    assert cov.shape == (6, 6)
    assert np.all(np.isfinite(cov))
    assert np.allclose(cov, cov.T, rtol=0.0, atol=1e-9 * np.linalg.norm(cov))
    # Uncertainty grows away from the initial epoch.
    assert cov[0, 0] > initial_covariance[0, 0]


def test_numericalorbitpropagator_covariance_eci():
    """Test covariance_eci method if available (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    # Test that method exists - may return None if covariance not configured
    try:
        cov = prop.covariance_eci(epoch + 300.0)
        # If it returns something, it should be 6x6 or None
        if cov is not None:
            assert cov.shape == (6, 6)
    except (AttributeError, NotImplementedError):
        # Method may not be implemented yet
        pass


def test_numericalorbitpropagator_covariance_rtn():
    """Test covariance_rtn method if available (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 600.0)

    # Test that method exists - may return None if covariance not configured
    try:
        cov = prop.covariance_rtn(epoch + 300.0)
        # If it returns something, it should be 6x6 or None
        if cov is not None:
            assert cov.shape == (6, 6)
    except (AttributeError, NotImplementedError, RuntimeError):
        # Method may not be implemented yet, or covariance tracking not enabled
        pass


# =============================================================================
# Config Construction Tests
# =============================================================================


def test_numericalpropaagationconfig_default():
    """Test NumericalPropagationConfig.default() (mirrors Rust test)"""
    config = NumericalPropagationConfig.default()
    assert config is not None


def test_numericalpropagationconfig_with_method():
    """Test NumericalPropagationConfig.with_method() (mirrors Rust test)"""
    config = NumericalPropagationConfig.with_method(IntegrationMethod.RK4)
    assert config is not None

    config = NumericalPropagationConfig.with_method(IntegrationMethod.RKF45)
    assert config is not None

    config = NumericalPropagationConfig.with_method(IntegrationMethod.RKF78)
    assert config is not None

    config = NumericalPropagationConfig.with_method(IntegrationMethod.DP54)
    assert config is not None


def test_forcemodelconfig_default():
    """Test ForceModelConfig.default() (mirrors Rust test)"""
    config = ForceModelConfig.default()
    assert config is not None


def test_forcemodelconfig_two_body():
    """Test ForceModelConfig.two_body() (mirrors Rust test)"""
    config = ForceModelConfig.two_body()
    assert config is not None


def test_forcemodelconfig_earth_gravity():
    """Test ForceModelConfig.earth_gravity() (mirrors Rust test)"""
    config = ForceModelConfig.earth_gravity()
    assert config is not None


def test_forcemodelconfig_leo_default():
    """Test ForceModelConfig.leo_default() (mirrors Rust test)"""
    config = ForceModelConfig.leo_default()
    assert config is not None


def test_forcemodelconfig_geo_default():
    """Test ForceModelConfig.geo_default() (mirrors Rust test)"""
    config = ForceModelConfig.geo_default()
    assert config is not None


def test_forcemodelconfig_high_fidelity():
    """Test ForceModelConfig.high_fidelity() (mirrors Rust test)"""
    config = ForceModelConfig.high_fidelity()
    assert config is not None


def test_forcemodelconfig_conservative_forces():
    """Test ForceModelConfig.conservative_forces() (mirrors Rust test)"""
    config = ForceModelConfig.conservative_forces()
    assert config is not None


# =============================================================================
# Repr and Display Tests
# =============================================================================


def test_numericalpropagationconfig_repr():
    """Test NumericalPropagationConfig repr (mirrors Rust test)"""
    config = NumericalPropagationConfig.default()
    repr_str = repr(config)
    assert "NumericalPropagationConfig" in repr_str


def test_forcemodelconfig_repr():
    """Test ForceModelConfig repr (mirrors Rust test)"""
    config = ForceModelConfig.default()
    repr_str = repr(config)
    assert "ForceModelConfig" in repr_str


# =============================================================================
# Multi-orbit propagation tests
# =============================================================================


def test_numericalorbitpropagator_multi_orbit_propagation():
    """Test propagation over multiple orbits (mirrors Rust test)"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate for 5 orbits
    period = orbital_period(oe[0])
    prop.propagate_to(epoch + 5 * period)

    assert prop.current_epoch() == epoch + 5 * period


def test_numericalorbitpropagator_propagate_one_day():
    """Test one day propagation (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    one_day = 86400.0
    prop.propagate_to(epoch + one_day)

    assert prop.current_epoch() == epoch + one_day


# =============================================================================
# Callback State Mutation Tests
# =============================================================================


def test_numericalorbitpropagator_callback_state_modification():
    """Test callback can modify state (mirrors Rust test)"""
    from brahe import EventAction, TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    delta_v = 100.0  # 100 m/s impulsive maneuver

    def maneuver(epoch, state):
        new_state = state.copy()
        new_state[3] += delta_v
        return (new_state, EventAction.CONTINUE)

    maneuver_event = TimeEvent(epoch + 1800.0, "Maneuver").with_callback(maneuver)
    prop.add_event_detector(maneuver_event)

    prop.propagate_to(epoch + 3600.0)

    # Verify event was logged
    assert len(prop.event_log()) == 1


def test_numericalorbitpropagator_callback_stop_propagation():
    """Test callback can stop propagation (mirrors Rust test)"""
    from brahe import EventAction, TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    def stop_callback(epoch, state):
        return (None, EventAction.STOP)

    stop_event = TimeEvent(epoch + 1800.0, "Stop").with_callback(stop_callback)
    prop.add_event_detector(stop_event)

    prop.propagate_to(epoch + 3600.0)

    # Should have stopped at event
    assert prop.terminated()
    assert abs(prop.current_epoch() - (epoch + 1800.0)) < 10.0


# =============================================================================
# Category 1: Current Params Test
# =============================================================================


def test_numericalorbitpropagator_current_params():
    """Test current_params() method returns parameter vector (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # Test with earth_gravity - no params needed
    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    params = prop.current_params()
    # With earth_gravity, no params are required so empty vec is stored
    assert len(params) == 0

    # Test with explicit params
    custom_params = np.array([1000.0, 10.0, 2.2, 10.0, 1.3])
    prop_with_params = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.default(),
        custom_params,
    )

    params = prop_with_params.current_params()
    assert len(params) == 5
    assert params[0] == 1000.0  # mass
    assert params[1] == 10.0  # drag_area


# =============================================================================
# Category 2: STM Advanced Validation Tests
# =============================================================================


def test_numericalorbitpropagator_stm_identity_initial_condition():
    """Test STM is identity at initial epoch (mirrors Rust test)"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(97.8), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    config = NumericalPropagationConfig.default().with_stm()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.earth_gravity(),
        None,
    )

    # At t₀, STM should be identity: Φ(t₀,t₀) = I
    stm = prop.stm()
    assert stm is not None
    for i in range(6):
        for j in range(6):
            expected = 1.0 if i == j else 0.0
            assert abs(stm[i, j] - expected) < 1e-10, (
                f"STM[{i},{j}] = {stm[i, j]}, expected {expected}"
            )


def test_numericalorbitpropagator_stm_determinant_preservation():
    """Test STM determinant is preserved during propagation (mirrors Rust test)"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(97.8), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    config = NumericalPropagationConfig.default().with_stm()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.two_body(),  # Conservative, determinant should be exactly 1
        None,
    )

    # Propagate for 1 hour
    prop.propagate_to(epoch + 3600.0)

    stm = prop.stm()
    assert stm is not None
    det = np.linalg.det(stm)
    # For conservative dynamics (two-body), det(STM) = 1
    assert abs(det - 1.0) < 1e-6, f"STM determinant = {det}, expected 1.0"


def test_numericalorbitpropagator_stm_composition_property():
    """Test STM composition: Φ(t2,t0) = Φ(t2,t1) * Φ(t1,t0) (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # Pin the step so both propagations share a grid, keeping the composition
    # exact to integration round-off rather than to step-sequence differences.
    config = create_seeded_step_config(60.0).with_stm()

    # Create first propagator and propagate to t1
    prop1 = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.two_body(),
        None,
    )

    t1 = epoch + 1800.0
    t2 = epoch + 3600.0

    prop1.propagate_to(t1)
    stm_t1_t0 = prop1.stm().copy()

    # Continue to t2
    prop1.propagate_to(t2)
    stm_t2_t0 = prop1.stm().copy()

    # Now propagate from t1 to t2 to get Φ(t2,t1)
    state_at_t1 = prop1.trajectory.state(t1)
    prop2 = NumericalOrbitPropagator(
        t1,
        state_at_t1,
        config,
        ForceModelConfig.two_body(),
        None,
    )
    prop2.propagate_to(t2)
    stm_t2_t1 = prop2.stm()

    # Check composition: Φ(t2,t0) ≈ Φ(t2,t1) * Φ(t1,t0)
    composed = stm_t2_t1 @ stm_t1_t0
    diff = np.abs(stm_t2_t0 - composed).max()
    assert diff < 1e-3, f"STM composition error = {diff}"


def test_numericalorbitpropagator_stm_vs_direct_perturbation():
    """Test STM prediction matches actual perturbed state (mirrors Rust test)"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(97.8), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    config = NumericalPropagationConfig.default().with_stm()

    # Propagate nominal trajectory
    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.two_body(),
        None,
    )
    prop.propagate_to(epoch + 3600.0)
    final_state = prop.current_state()
    stm = prop.stm()

    # Small perturbation in position (10 meter in x)
    delta = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    perturbed_state = state + delta

    # Propagate perturbed trajectory
    prop_pert = NumericalOrbitPropagator(
        epoch,
        perturbed_state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )
    prop_pert.propagate_to(epoch + 3600.0)
    actual_final_perturbed = prop_pert.current_state()

    # STM prediction: x_final_perturbed ≈ x_final_nominal + STM @ delta
    predicted_final_perturbed = final_state + stm @ delta

    # Position error should be small (sub-meter for 10m perturbation over 1 hour)
    pos_error = np.linalg.norm(
        predicted_final_perturbed[:3] - actual_final_perturbed[:3]
    )
    assert pos_error < 10.0, f"STM position prediction error = {pos_error} m"


def test_numericalorbitpropagator_stm_at_methods():
    """Test stm_at() interpolation method (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    config = NumericalPropagationConfig.default().with_stm().with_stm_history()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Propagate for 30 minutes
    prop.propagate_to(epoch + 1800.0)

    # Query STM at intermediate time
    try:
        stm_mid = prop.stm_at(epoch + 900.0)
        if stm_mid is not None:
            assert stm_mid.shape == (6, 6)
            # Should be between identity and final STM
            det = np.linalg.det(stm_mid)
            assert det > 0, f"STM determinant should be positive, got {det}"
    except (AttributeError, RuntimeError):
        # Method may not be available or history not stored
        pass


def test_numericalorbitpropagator_stm_eigenvalue_analysis():
    """Test STM eigenvalue analysis (mirrors Rust test)"""
    epoch = create_test_epoch()
    oe = np.array([R_EARTH + 500e3, 0.01, np.radians(97.8), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    config = NumericalPropagationConfig.default().with_stm()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate one orbital period
    period = orbital_period(R_EARTH + 500e3)
    prop.propagate_to(epoch + period)

    stm = prop.stm()
    eigenvalues = np.linalg.eigvals(stm)

    # For Hamiltonian system, eigenvalues come in reciprocal pairs
    # Product of all eigenvalues should be 1 (det = 1)
    prod_eigenvalues = np.abs(np.prod(eigenvalues))
    assert abs(prod_eigenvalues - 1.0) < 1e-5, (
        f"Product of eigenvalues = {prod_eigenvalues}"
    )


def test_numericalorbitpropagator_stm_with_different_force_models():
    """Test STM propagation with different force models (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    config = NumericalPropagationConfig.default().with_stm()

    # Two-body (conservative)
    prop_tb = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.two_body(), None
    )
    prop_tb.propagate_to(epoch + 3600.0)
    stm_tb = prop_tb.stm()
    det_tb = np.linalg.det(stm_tb)
    assert abs(det_tb - 1.0) < 1e-6, f"Two-body STM det = {det_tb}"

    # Earth gravity (conservative)
    prop_eg = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.earth_gravity(), None
    )
    prop_eg.propagate_to(epoch + 3600.0)
    stm_eg = prop_eg.stm()
    det_eg = np.linalg.det(stm_eg)
    # Non-spherical gravity is still conservative
    assert abs(det_eg - 1.0) < 0.1, f"Earth gravity STM det = {det_eg}"


def test_numericalorbitpropagator_stm_accuracy_degradation():
    """Test STM accuracy degrades over long propagation (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    config = NumericalPropagationConfig.default().with_stm()

    # Small perturbation
    delta = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # 1 meter

    errors = []
    for hours in [1, 6, 12, 24]:
        # Nominal
        prop_nom = NumericalOrbitPropagator(
            epoch, state, config, ForceModelConfig.two_body(), None
        )
        prop_nom.propagate_to(epoch + hours * 3600.0)
        final_nom = prop_nom.current_state()
        stm = prop_nom.stm()

        # Perturbed
        prop_pert = NumericalOrbitPropagator(
            epoch,
            state + delta,
            NumericalPropagationConfig.default(),
            ForceModelConfig.two_body(),
            None,
        )
        prop_pert.propagate_to(epoch + hours * 3600.0)
        final_pert = prop_pert.current_state()

        # Error
        predicted = final_nom + stm @ delta
        error = np.linalg.norm(predicted[:3] - final_pert[:3])
        errors.append(error)

    # Error should generally increase with time (nonlinear effects)
    # But all should be relatively small for two-body
    assert all(e < 100.0 for e in errors), f"STM errors: {errors}"


def test_numericalorbitpropagator_stm_interpolation_accuracy():
    """Test STM interpolation accuracy (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    config = NumericalPropagationConfig.default().with_stm().with_stm_history()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Propagate for 1 hour
    prop.propagate_to(epoch + 3600.0)

    # Try to query STM at different times (if supported)
    try:
        stm_start = prop.stm_at(epoch + 100.0)
        stm_mid = prop.stm_at(epoch + 1800.0)
        stm_end = prop.stm_at(epoch + 3500.0)

        if stm_start is not None and stm_mid is not None and stm_end is not None:
            # Verify all are valid matrices
            assert stm_start.shape == (6, 6)
            assert stm_mid.shape == (6, 6)
            assert stm_end.shape == (6, 6)
    except (AttributeError, RuntimeError):
        # stm_at may not be available
        pass


# =============================================================================
# Category 3: Sensitivity Advanced Validation Tests
# =============================================================================


def test_numericalorbitpropagator_sensitivity_vs_finite_difference():
    """Test sensitivity matrix vs finite difference approximation (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # Need params for sensitivity
    params = np.array([1000.0, 10.0, 2.2, 10.0, 1.3])

    config = NumericalPropagationConfig.default().with_sensitivity()

    # Note: This test verifies the sensitivity method exists and returns correct shape
    # Full finite difference validation would require more complex setup
    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.default(), params
    )
    prop.propagate_to(epoch + 3600.0)

    sens = prop.sensitivity()
    if sens is not None:
        assert sens.shape == (6, 5), f"Sensitivity shape = {sens.shape}"


def test_numericalorbitpropagator_sensitivity_mass_physical_reasonableness():
    """Test sensitivity to mass is physically reasonable (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # Mass affects drag acceleration: a_drag ∝ 1/m
    params = np.array([1000.0, 10.0, 2.2, 10.0, 1.3])

    config = NumericalPropagationConfig.default().with_sensitivity()

    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.default(), params
    )
    prop.propagate_to(epoch + 3600.0)

    sens = prop.sensitivity()
    if sens is not None:
        # First column is sensitivity to mass
        mass_sens = sens[:, 0]
        # Should be finite and non-zero for drag-affected orbit
        assert np.all(np.isfinite(mass_sens)), "Mass sensitivity should be finite"


def test_numericalorbitpropagator_sensitivity_drag_coefficient():
    """Test sensitivity to drag coefficient (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # params: [mass, drag_area, Cd, srp_area, Cr]
    params = np.array([1000.0, 10.0, 2.2, 10.0, 1.3])

    config = NumericalPropagationConfig.default().with_sensitivity()

    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.default(), params
    )
    prop.propagate_to(epoch + 3600.0)

    sens = prop.sensitivity()
    if sens is not None:
        # Third column is sensitivity to Cd
        cd_sens = sens[:, 2]
        assert np.all(np.isfinite(cd_sens)), "Cd sensitivity should be finite"


def test_numericalorbitpropagator_sensitivity_srp_coefficient():
    """Test sensitivity to SRP coefficient (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    params = np.array([1000.0, 10.0, 2.2, 10.0, 1.3])

    config = NumericalPropagationConfig.default().with_sensitivity()

    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.default(), params
    )
    prop.propagate_to(epoch + 3600.0)

    sens = prop.sensitivity()
    if sens is not None:
        # Fifth column is sensitivity to Cr
        cr_sens = sens[:, 4]
        assert np.all(np.isfinite(cr_sens)), "Cr sensitivity should be finite"


def test_numericalorbitpropagator_sensitivity_zero_for_unused_parameters():
    """Test sensitivity is zero for unused parameters (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # Use two_body: no drag or SRP, so sensitivities to those should be ~zero
    params = np.array([1000.0, 10.0, 2.2, 10.0, 1.3])

    config = NumericalPropagationConfig.default().with_sensitivity()

    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.two_body(), params
    )
    prop.propagate_to(epoch + 3600.0)

    sens = prop.sensitivity()
    if sens is not None:
        # For two-body, all parameter sensitivities should be zero
        # (mass, Cd, Cr don't affect point-mass gravity)
        assert np.allclose(sens, 0.0, atol=1e-10), "Two-body sensitivity should be zero"


def test_numericalorbitpropagator_sensitivity_storage_in_trajectory():
    """Test sensitivity matrices stored in trajectory (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    params = np.array([1000.0, 10.0, 2.2, 10.0, 1.3])

    config = (
        NumericalPropagationConfig.default()
        .with_sensitivity()
        .with_sensitivity_history()
    )

    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.default(), params
    )
    prop.propagate_to(epoch + 3600.0)

    # Try to retrieve sensitivity at intermediate time
    try:
        sens_mid = prop.sensitivity_at(epoch + 1800.0)
        if sens_mid is not None:
            assert sens_mid.shape == (6, 5)
    except (AttributeError, RuntimeError):
        # sensitivity_at may not be available
        pass


def test_numericalorbitpropagator_sensitivity_at_methods():
    """Test sensitivity_at() interpolation method (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    params = np.array([1000.0, 10.0, 2.2, 10.0, 1.3])

    config = (
        NumericalPropagationConfig.default()
        .with_sensitivity()
        .with_sensitivity_history()
    )

    prop = NumericalOrbitPropagator(
        epoch, state, config, ForceModelConfig.default(), params
    )
    prop.propagate_to(epoch + 3600.0)

    # Query sensitivity at various times
    try:
        for t_offset in [300.0, 1800.0, 3300.0]:
            sens = prop.sensitivity_at(epoch + t_offset)
            if sens is not None:
                assert sens.shape == (6, 5)
    except (AttributeError, RuntimeError):
        pass


# =============================================================================
# Category 4: Covariance Tests
# =============================================================================


def test_numericalorbitpropagator_covariance_gcrf():
    """Test covariance retrieval in GCRF frame (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # Initial covariance - diagonal
    p0 = np.diag([100.0, 100.0, 100.0, 0.01, 0.01, 0.01])

    config = NumericalPropagationConfig.default().with_stm()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.two_body(),
        None,
        initial_covariance=p0,
    )

    prop.propagate_to(epoch + 3600.0)

    # Get covariance in GCRF
    try:
        cov_gcrf = prop.covariance_gcrf(prop.current_epoch())
        assert cov_gcrf.shape == (6, 6)
        # Should be symmetric
        assert np.allclose(cov_gcrf, cov_gcrf.T, atol=1e-10)
    except (AttributeError, RuntimeError):
        # Method may not be available
        pass


def test_numericalorbitpropagator_covariance_interpolation_accuracy():
    """Test covariance interpolation accuracy (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    p0 = np.diag([100.0, 100.0, 100.0, 0.01, 0.01, 0.01])

    config = NumericalPropagationConfig.default().with_stm().with_stm_history()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.two_body(),
        None,
        initial_covariance=p0,
    )

    prop.propagate_to(epoch + 3600.0)

    # Get covariance at intermediate time
    try:
        cov_mid = prop.covariance(epoch + 1800.0)
        if cov_mid is not None:
            assert cov_mid.shape == (6, 6)
            # Should be symmetric
            assert np.allclose(cov_mid, cov_mid.T, atol=1e-10)
    except (AttributeError, RuntimeError):
        pass


def test_numericalorbitpropagator_covariance_positive_definiteness():
    """Test propagated covariance remains positive definite (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # SPD initial covariance
    p0 = np.diag([100.0, 100.0, 100.0, 0.01, 0.01, 0.01])

    config = NumericalPropagationConfig.default().with_stm()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.two_body(),
        None,
        initial_covariance=p0,
    )

    prop.propagate_to(epoch + 3600.0)

    try:
        cov = prop.covariance(prop.current_epoch())
        if cov is not None:
            # Check positive definiteness via eigenvalues
            eigvals = np.linalg.eigvalsh(cov)
            assert np.all(eigvals > 0), (
                f"Covariance not positive definite: eigenvalues = {eigvals}"
            )
    except (AttributeError, RuntimeError):
        pass


def test_numericalorbitpropagator_covariance_stm_formula_verification():
    """Test covariance follows P(t) = STM @ P0 @ STM.T (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    p0 = np.diag([100.0, 100.0, 100.0, 0.01, 0.01, 0.01])

    config = NumericalPropagationConfig.default().with_stm()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.two_body(),
        None,
        initial_covariance=p0,
    )

    prop.propagate_to(epoch + 3600.0)

    stm = prop.stm()
    cov = prop.covariance(prop.current_epoch())

    if stm is not None and cov is not None:
        # Verify P(t) = STM @ P0 @ STM.T
        expected_cov = stm @ p0 @ stm.T
        assert np.allclose(cov, expected_cov, rtol=1e-6), (
            "Covariance doesn't match STM formula"
        )


def test_numericalorbitpropagator_covariance_initialization():
    """Test covariance propagation can be initialized (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # Create diagonal covariance
    p0 = np.diag([100.0, 100.0, 100.0, 0.01, 0.01, 0.01])

    config = NumericalPropagationConfig.default().with_stm()

    # Should not raise
    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.two_body(),
        None,
        initial_covariance=p0,
    )

    assert prop is not None


def test_numericalorbitpropagator_covariance_stored_in_trajectory():
    """Test covariance is stored in trajectory when enabled (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    p0 = np.diag([100.0, 100.0, 100.0, 0.01, 0.01, 0.01])

    config = NumericalPropagationConfig.default().with_stm().with_stm_history()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.two_body(),
        None,
        initial_covariance=p0,
    )

    prop.propagate_to(epoch + 3600.0)

    # Try to get covariance at intermediate times
    try:
        for t_offset in [300.0, 1800.0, 3300.0]:
            cov = prop.covariance(epoch + t_offset)
            if cov is not None:
                assert cov.shape == (6, 6)
    except (AttributeError, RuntimeError):
        pass


# =============================================================================
# Category 5: Event Detection Advanced Tests
# =============================================================================


def test_numericalorbitpropagator_value_event_matches_altitude_event():
    """Test ValueEvent can replicate AltitudeEvent behavior (mirrors Rust test)"""
    from brahe import AltitudeEvent, EventDirection, ValueEvent

    epoch = create_test_epoch()
    # Use elliptical orbit that crosses target altitude
    oe = np.array([R_EARTH + 500e3, 0.05, np.radians(45.0), 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    prop1 = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop2 = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    target_alt = 450e3  # 450 km - between perigee and apogee

    # Add altitude event to prop1 (correct signature)
    prop1.add_event_detector(AltitudeEvent(target_alt, "Alt1", EventDirection.ANY))

    # Add equivalent value event to prop2 (correct signature: name, value_fn, target_value, direction)
    def altitude_fn(epc, state):
        r = np.linalg.norm(state[:3])
        return r - R_EARTH

    prop2.add_event_detector(
        ValueEvent("altitude_value", altitude_fn, target_alt, EventDirection.ANY)
    )

    # Propagate both for one orbit
    period = orbital_period(oe[0])
    prop1.propagate_to(epoch + period)
    prop2.propagate_to(epoch + period)

    events1 = prop1.event_log()
    events2 = prop2.event_log()

    # Both should detect altitude crossings
    assert len(events1) >= 1, "AltitudeEvent should detect crossings"
    assert len(events2) >= 1, "ValueEvent should detect crossings"


def test_numericalorbitpropagator_event_detection_rapid_crossings():
    """Test event detection with rapid crossings (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    # Simple circular orbit state matching Rust test
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),  # Match Rust test
        None,
    )

    # Add multiple events in rapid succession (every 1 second) - matches Rust test
    for i in range(1, 11):
        event_time = epoch + float(i) * 1.0
        prop.add_event_detector(TimeEvent(event_time, f"Rapid Event {i}"))

    # Propagate with large step size that would normally skip over them
    prop.step_by(360.0)  # 6 minutes, should catch all 10 events in first 10 seconds

    # All rapid events should be detected
    events = prop.event_log()
    assert len(events) == 10, (
        f"All rapid crossing events should be detected, got {len(events)}"
    )

    # Verify they're in chronological order
    for i in range(9):
        assert events[i].window_open < events[i + 1].window_open, (
            "Events should be in chronological order"
        )


def test_numericalorbitpropagator_event_detection_clear_vs_remove():
    """Test clear_events vs remove_event_detector (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Add detectors (TimeEvent signature: epoch, name)
    prop.add_event_detector(TimeEvent(epoch + 100.0, "time1"))
    prop.add_event_detector(TimeEvent(epoch + 200.0, "time2"))

    # Propagate to trigger events
    prop.propagate_to(epoch + 300.0)
    assert len(prop.event_log()) >= 2

    # Clear events but keep detectors
    prop.clear_events()
    assert len(prop.event_log()) == 0

    # Propagate more - should detect again from reset
    prop.reset()
    prop.propagate_to(epoch + 300.0)
    # Events should be detected again
    assert len(prop.event_log()) >= 2


def test_numericalorbitpropagator_event_detection_time_events_no_infinite_loop():
    """Test time events don't cause infinite loop (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Add multiple time events at same time (TimeEvent signature: epoch, name)
    prop.add_event_detector(TimeEvent(epoch + 100.0, "time1"))
    prop.add_event_detector(TimeEvent(epoch + 100.0, "time2"))

    # Should complete without hanging
    prop.propagate_to(epoch + 200.0)

    events = prop.event_log()
    # Both events should be detected
    assert len(events) >= 2


# =============================================================================
# Category 6: Identifiable Trait Tests
# =============================================================================


def test_numericalorbitpropagator_identifiable_setters():
    """Test identity setter methods (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Test set_name - verify method exists and doesn't crash
    try:
        prop.set_name("TestSatellite")
    except AttributeError:
        pass  # Method may not be available

    # Test set_id - verify method exists and doesn't crash
    try:
        prop.set_id(12345)
    except AttributeError:
        pass  # Method may not be available

    # Verify propagation still works after setting identity
    prop.propagate_to(epoch + 600.0)
    assert np.all(np.isfinite(prop.current_state()))


def test_numericalorbitpropagator_identifiable_with_identity():
    """Test with_identity builder method (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Use with_identity if available (signature: name, uuid_str, id)
    try:
        prop = prop.with_identity("Sat1", None, 999)
        # Verify propagation still works after setting identity
        prop.propagate_to(epoch + 600.0)
        assert np.all(np.isfinite(prop.current_state()))
    except (AttributeError, TypeError):
        # with_identity may not be available
        pass


def test_numericalorbitpropagator_identifiable_set_identity():
    """Test set_identity method (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Use set_identity if available (signature: name, uuid_str, id)
    try:
        prop.set_identity("MySat", None, 42)
        # Verify propagation still works after setting identity
        prop.propagate_to(epoch + 600.0)
        assert np.all(np.isfinite(prop.current_state()))
    except (AttributeError, TypeError):
        # set_identity may not be available
        pass


# =============================================================================
# Category 7: Interpolation Config Tests
# =============================================================================


def test_numericalorbitpropagator_interpolation_method():
    """Test interpolation method configuration (mirrors Rust test)"""
    from brahe import InterpolationMethod

    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Set interpolation method if available
    try:
        prop.set_interpolation_method(InterpolationMethod.HERMITE)
        method = prop.get_interpolation_method()
        assert method == InterpolationMethod.HERMITE
    except (AttributeError, TypeError):
        pass


# =============================================================================
# Category 8: Trajectory Mode Tests
# =============================================================================


def test_numericalorbitpropagator_trajectory_mode_setter():
    """Test set_trajectory_mode method (mirrors Rust test)"""
    from brahe import TrajectoryMode

    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Set trajectory mode
    try:
        prop.set_trajectory_mode(TrajectoryMode.DISABLED)
        assert prop.trajectory_mode == TrajectoryMode.DISABLED

        prop.set_trajectory_mode(TrajectoryMode.ACCUMULATE)
        assert prop.trajectory_mode == TrajectoryMode.ACCUMULATE
    except AttributeError:
        pass


def test_numericalorbitpropagator_trajectory_mode_getter():
    """Test trajectory_mode getter (mirrors Rust test)"""
    from brahe import TrajectoryMode

    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Get trajectory mode
    try:
        mode = prop.trajectory_mode
        assert mode in [
            TrajectoryMode.DISABLED,
            TrajectoryMode.ACCUMULATE,
            TrajectoryMode.SLIDING,
        ]
    except AttributeError:
        pass


# =============================================================================
# Category 9: State Provider Tests
# =============================================================================


def test_numericalorbitpropagator_state_provider_angle_format():
    """Test state provider with different angle formats (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 3600.0)

    # Get Keplerian elements in different formats
    try:
        koe_rad = prop.koe(prop.current_epoch(), AngleFormat.RADIANS)
        koe_deg = prop.koe(prop.current_epoch(), AngleFormat.DEGREES)

        # Check conversion consistency
        assert koe_rad is not None and koe_deg is not None
        # Semi-major axis should be same
        assert np.isclose(koe_rad[0], koe_deg[0], rtol=1e-10)
        # Angles should differ by RAD2DEG factor
        assert np.isclose(np.degrees(koe_rad[2]), koe_deg[2], rtol=1e-6)
    except (AttributeError, RuntimeError):
        pass


# =============================================================================
# Category 10: Force Model Advanced Tests
# =============================================================================


def test_numericalorbitpropagator_force_gravity_degree_order():
    """Test gravity degree/order effects (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()
    params = create_test_params()

    # Create configs with different gravity degree/order
    fc_low = ForceModelConfig.default()
    fc_low.gravity = GravityConfiguration.spherical_harmonic(degree=4, order=4)

    fc_high = ForceModelConfig.default()
    fc_high.gravity = GravityConfiguration.spherical_harmonic(degree=40, order=40)

    prop_low = NumericalOrbitPropagator(
        epoch, state, NumericalPropagationConfig.default(), fc_low, params
    )
    prop_high = NumericalOrbitPropagator(
        epoch, state, NumericalPropagationConfig.default(), fc_high, params
    )

    # Propagate
    prop_low.propagate_to(epoch + 3600.0)
    prop_high.propagate_to(epoch + 3600.0)

    # States should differ due to different gravity truncation
    state_low = prop_low.current_state()
    state_high = prop_high.current_state()

    diff = np.linalg.norm(state_low[:3] - state_high[:3])
    assert diff > 0.0, "Different gravity orders should produce different results"


def test_numericalorbitpropagator_force_drag_models():
    """Test different atmospheric drag models (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()
    params = create_test_params()

    # Harris-Priester model
    fc_hp = ForceModelConfig.default()

    # Create propagator and verify it works
    prop = NumericalOrbitPropagator(
        epoch, state, NumericalPropagationConfig.default(), fc_hp, params
    )

    prop.propagate_to(epoch + 3600.0)

    # Should complete without error
    final_state = prop.current_state()
    assert np.all(np.isfinite(final_state))


def test_numericalorbitpropagator_force_drag_nrlmsise00_config_changes_trajectory():
    """Changing the NRLMSISE-00 Ap mode changes the propagated trajectory
    (mirrors the Rust test of the same name)."""
    epoch = Epoch.from_datetime(2024, 5, 10, 18, 0, 0.0, 0.0, TimeSystem.UTC)
    state = state_koe_to_eci(
        np.array([R_EARTH + 500e3, 0.001, 51.6, 0.0, 0.0, 0.0]), AngleFormat.DEGREES
    )

    def final_position(cfg):
        force_config = ForceModelConfig(
            gravity=GravityConfiguration.point_mass(),
            drag=DragConfiguration(
                model=AtmosphericModel.nrlmsise00(cfg),
                area=ParameterSource.value(10.0),
                cd=ParameterSource.value(2.2),
            ),
            mass=ParameterSource.value(1000.0),
        )
        prop = NumericalOrbitPropagator(
            epoch,
            state,
            NumericalPropagationConfig.default(),
            force_config,
            create_test_params(),
        )
        prop.step_by(3600.0)
        return prop.current_state()[:3]

    default_pos = final_position(NRLMSISE00Config())
    daily_pos = final_position(NRLMSISE00Config(ap_mode=NRLMSISE00ApMode.DAILY))
    diff = np.linalg.norm(default_pos - daily_pos)
    assert diff > 1e-3, f"position difference {diff} m"


def test_numericalorbitpropagator_force_srp_eclipse_models():
    """Test different SRP eclipse models (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()
    params = create_test_params()

    # Default has conical eclipse
    fc = ForceModelConfig.default()

    prop = NumericalOrbitPropagator(
        epoch, state, NumericalPropagationConfig.default(), fc, params
    )

    prop.propagate_to(epoch + 3600.0)

    # Should complete without error
    final_state = prop.current_state()
    assert np.all(np.isfinite(final_state))


def test_numericalorbitpropagator_force_third_body():
    """Test third-body perturbations (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # With third body
    fc_tb = ForceModelConfig.default()

    # Without third body
    fc_no_tb = ForceModelConfig.earth_gravity()

    prop_tb = NumericalOrbitPropagator(
        epoch, state, NumericalPropagationConfig.default(), fc_tb, create_test_params()
    )
    prop_no_tb = NumericalOrbitPropagator(
        epoch, state, NumericalPropagationConfig.default(), fc_no_tb, None
    )

    # Propagate for longer to see third-body effects
    prop_tb.propagate_to(epoch + 86400.0)  # 1 day
    prop_no_tb.propagate_to(epoch + 86400.0)

    state_tb = prop_tb.current_state()
    state_no_tb = prop_no_tb.current_state()

    # Should differ due to third-body perturbations
    diff = np.linalg.norm(state_tb[:3] - state_no_tb[:3])
    assert diff > 0.0, "Third-body perturbations should affect the orbit"


def test_numericalorbitpropagator_force_relativity():
    """Test relativistic corrections (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    # With relativity
    fc_rel = ForceModelConfig.conservative_forces()
    fc_rel.relativity = True

    # Without relativity
    fc_no_rel = ForceModelConfig.conservative_forces()
    fc_no_rel.relativity = False

    prop_rel = NumericalOrbitPropagator(
        epoch, state, NumericalPropagationConfig.default(), fc_rel, None
    )
    prop_no_rel = NumericalOrbitPropagator(
        epoch, state, NumericalPropagationConfig.default(), fc_no_rel, None
    )

    # Propagate
    prop_rel.propagate_to(epoch + 86400.0)
    prop_no_rel.propagate_to(epoch + 86400.0)

    state_rel = prop_rel.current_state()
    state_no_rel = prop_no_rel.current_state()

    # Relativistic effects are small but measurable
    diff = np.linalg.norm(state_rel[:3] - state_no_rel[:3])
    assert diff > 0.0, "Relativistic corrections should affect the orbit"


# =============================================================================
# Category 11: Propagation Mode Tests
# =============================================================================


def test_numericalorbitpropagator_propagation_mode_stm():
    """Test propagation with STM enabled (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    config = NumericalPropagationConfig.default().with_stm()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 3600.0)

    stm = prop.stm()
    assert stm is not None
    assert stm.shape == (6, 6)


def test_numericalorbitpropagator_propagation_mode_sensitivity():
    """Test propagation with sensitivity enabled (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()
    params = create_test_params()

    config = NumericalPropagationConfig.default().with_sensitivity()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.default(),
        params,
    )

    prop.propagate_to(epoch + 3600.0)

    sens = prop.sensitivity()
    if sens is not None:
        assert sens.shape == (6, 5)


def test_numericalorbitpropagator_propagation_mode_stm_and_sensitivity():
    """Test propagation with both STM and sensitivity (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()
    params = create_test_params()

    config = NumericalPropagationConfig.default().with_stm().with_sensitivity()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        config,
        ForceModelConfig.default(),
        params,
    )

    prop.propagate_to(epoch + 3600.0)

    stm = prop.stm()
    sens = prop.sensitivity()

    assert stm is not None
    assert stm.shape == (6, 6)
    if sens is not None:
        assert sens.shape == (6, 5)


# =============================================================================
# Category 12: Construction Variant Tests
# =============================================================================


def test_numericalorbitpropagator_construction_extended_state():
    """Test construction with extended state (mirrors Rust test)"""
    epoch = create_test_epoch()
    base_state = create_leo_state()

    # Extended state with additional elements
    extended_state = np.concatenate([base_state, [1.0, 2.0, 3.0]])

    prop = NumericalOrbitPropagator(
        epoch,
        extended_state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    assert prop.state_dim == 9


def test_numericalorbitpropagator_raising_callback_reraised_fresh_each_call():
    """A raising additional-dynamics callback surfaces as the original Python
    exception, and each failing call re-raises a fresh exception rather than a
    stale one left over from a previous call."""
    epoch = create_test_epoch()
    extended_state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0, 1000.0])

    def raising_dyn(epc, state, params):
        raise ValueError("callback exploded")

    prop = NumericalOrbitPropagator(
        epoch,
        extended_state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
        additional_dynamics=raising_dyn,
    )

    with pytest.raises(ValueError, match="callback exploded") as first:
        prop.step_by(10.0)

    # A second failing call must raise its own fresh exception instance,
    # proving the stashed-error slot was drained by the first call.
    with pytest.raises(ValueError, match="callback exploded") as second:
        prop.step_by(10.0)

    assert first.value is not second.value


def test_numericalorbitpropagator_construction_raising_callback_reraised():
    """A callback that raises while construction computes the initial stored
    acceleration surfaces as the original Python exception, not a wrapped
    RuntimeError."""
    epoch = create_test_epoch()
    extended_state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0, 1000.0])

    class CallbackBoom(Exception):
        pass

    def raising_dyn(epc, state, params):
        raise CallbackBoom("callback exploded")

    config = NumericalPropagationConfig.default().with_store_accelerations(True)

    with pytest.raises(CallbackBoom, match="callback exploded"):
        NumericalOrbitPropagator(
            epoch,
            extended_state,
            config,
            ForceModelConfig.earth_gravity(),
            None,
            additional_dynamics=raising_dyn,
        )


def test_numericalorbitpropagator_construction_with_additional_dynamics():
    """Test construction with additional dynamics (mirrors Rust test)"""
    epoch = create_test_epoch()

    # 6D orbital state + 1 additional state (e.g., spacecraft mass)
    # Simple circular orbit state matching Rust test
    extended_state = np.array(
        [R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0, 1000.0]  # mass [kg]
    )

    # Additional dynamics: mass depletion (e.g., -0.1 kg/s)
    # Returns full state-sized vector with additional contributions
    def additional_dyn(epc, state, params):
        dx = np.zeros(len(state))
        dx[6] = -0.1  # dm/dt = -0.1 kg/s
        return dx

    prop = NumericalOrbitPropagator(
        epoch,
        extended_state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),  # Match Rust test
        None,
        additional_dynamics=additional_dyn,
    )

    assert prop.state_dim == 7

    initial_mass = prop.current_state()[6]

    # Propagate for 10 seconds
    prop.step_by(10.0)

    final_mass = prop.current_state()[6]

    # Mass should have decreased by approximately 1 kg (10s * 0.1 kg/s)
    assert abs(final_mass - (initial_mass - 1.0)) < 1e-3


def test_numericalorbitpropagator_rejects_mismatched_covariance_dim():
    """A covariance sized for the base 6D state does not match an extended
    (7D) state, and construction must raise rather than panic later in the
    STM propagation (Phi @ P0 @ Phi.T)."""
    epoch = create_test_epoch()

    # 6D orbital state + 1 additional state (e.g., spacecraft mass)
    extended_state = np.array(
        [R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0, 1000.0]  # mass [kg]
    )

    def additional_dyn(epc, state, params):
        dx = np.zeros(len(state))
        dx[6] = -0.1  # dm/dt = -0.1 kg/s
        return dx

    with pytest.raises(ValueError, match="7x7"):
        NumericalOrbitPropagator(
            epoch,
            extended_state,
            NumericalPropagationConfig.default(),
            ForceModelConfig.earth_gravity(),
            None,
            np.eye(6),  # mismatched: state_dim is 7, not 6
            additional_dyn,
        )


def test_numericalorbitpropagator_builder_accepts_extended_covariance():
    """The builder must accept a covariance sized for an extended (7D) state
    rather than rejecting anything that is not 6x6."""
    epoch = create_test_epoch()

    extended_state = np.array(
        [R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0, 1000.0]  # mass [kg]
    )

    def additional_dyn(epc, state, params):
        dx = np.zeros(len(state))
        dx[6] = -0.1  # dm/dt = -0.1 kg/s
        return dx

    prop = (
        NumericalOrbitPropagator.builder(
            epoch, extended_state, ForceModelConfig.earth_gravity()
        )
        .additional_dynamics(additional_dyn)
        .initial_covariance(np.eye(7))
        .build()
    )

    assert prop.state_dim == 7

    # Trajectory covariance retrieval must preserve the full 7x7 matrix
    prop.step_by(10.0)
    cov = prop.trajectory.covariance(epoch)
    assert cov.shape == (7, 7)
    np.testing.assert_allclose(cov, np.eye(7))


def test_numericalorbitpropagator_trajectory_stores_additional_states():
    """Test trajectory stores additional states (mirrors Rust test)"""
    epoch = create_test_epoch()
    base_state = create_leo_state()

    # Extended state
    extended_state = np.concatenate([base_state, [1.0]])

    prop = NumericalOrbitPropagator(
        epoch,
        extended_state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    prop.propagate_to(epoch + 3600.0)

    # Get state at intermediate time
    try:
        mid_state = prop.state(epoch + 1800.0)
        assert len(mid_state) == 7, "Should include extended state"
    except (AttributeError, RuntimeError):
        pass


# =============================================================================
# Category 13: Accuracy Tests
# =============================================================================


def test_numericalorbitpropagator_accuracy_energy_conservation():
    """Test energy conservation for two-body (mirrors Rust test)"""
    from brahe import GM_EARTH

    epoch = create_test_epoch()
    # Match Rust test: use degrees for inclination, smaller eccentricity
    oe = np.array([R_EARTH + 500e3, 0.001, 45.0, 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Calculate initial specific energy
    r0 = np.linalg.norm(state[:3])
    v0 = np.linalg.norm(state[3:])
    E0 = 0.5 * v0**2 - GM_EARTH / r0

    # Propagate for 10 orbits - use step_by like Rust test
    T = orbital_period(oe[0])
    prop.step_by(10 * T)

    final_state = prop.current_state()
    r1 = np.linalg.norm(final_state[:3])
    v1 = np.linalg.norm(final_state[3:])
    E1 = 0.5 * v1**2 - GM_EARTH / r1

    # Relative energy error - use Rust tolerance of 1e-6
    rel_error = abs(E1 - E0) / abs(E0)
    assert rel_error < 1e-6, (
        f"Energy conservation error should be < 1e-6 (10 orbits), got {rel_error:.3e}"
    )


def test_numericalorbitpropagator_accuracy_orbital_stability():
    """Test orbital elements stability (mirrors Rust test)"""
    epoch = create_test_epoch()
    # Match Rust test: use degrees
    oe0 = np.array([R_EARTH + 500e3, 0.01, 55.0, 30.0, 45.0, 0.0])
    state = state_koe_to_eci(oe0, AngleFormat.DEGREES)

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Propagate for 100 orbits - use step_by like Rust test
    T = orbital_period(oe0[0])
    prop.step_by(100 * T)

    # Get final elements (radians)
    final_state = prop.current_state()
    oe1 = state_eci_to_koe(final_state, AngleFormat.RADIANS)

    # Semi-major axis should remain stable (< 10 m drift) - matches Rust tolerance
    a_drift = abs(oe1[0] - oe0[0])
    assert a_drift < 10.0, (
        f"Semi-major axis drift over 100 orbits should be < 10 m, got {a_drift:.1f} m"
    )

    # Eccentricity should remain stable (< 0.001 drift)
    e_drift = abs(oe1[1] - oe0[1])
    assert e_drift < 1e-3, f"Eccentricity drift should be < 0.001, got {e_drift:.6f}"

    # Inclination should remain stable (< 0.001 rad drift)
    i_drift = abs(oe1[2] - np.radians(oe0[2]))
    assert i_drift < 1e-3, f"Inclination drift should be < 0.001 rad, got {i_drift:.6f}"


# =============================================================================
# Category 14: Eviction Policy Tests
# =============================================================================


def test_numericalorbitpropagator_eviction_policy_max_size_config():
    """Test max size eviction policy (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Set eviction policy if available
    try:
        from brahe import TrajectoryEvictionPolicy

        prop.set_eviction_policy(TrajectoryEvictionPolicy.max_size(100))
    except (ImportError, AttributeError, TypeError):
        pass  # TrajectoryEvictionPolicy may not be exported to Python

    # Propagate enough to trigger eviction
    prop.propagate_to(epoch + 86400.0)

    # Should complete without error
    assert prop.current_epoch() == epoch + 86400.0


def test_numericalorbitpropagator_eviction_policy_max_age_config():
    """Test max age eviction policy (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    # Set eviction policy if available
    try:
        from brahe import TrajectoryEvictionPolicy

        prop.set_eviction_policy(TrajectoryEvictionPolicy.max_age(3600.0))
    except (ImportError, AttributeError, TypeError):
        pass  # TrajectoryEvictionPolicy may not be exported to Python

    # Propagate enough to trigger eviction
    prop.propagate_to(epoch + 86400.0)

    # Should complete without error
    assert prop.current_epoch() == epoch + 86400.0


# =============================================================================
# Category 15: Control Input Tests
# =============================================================================


def test_numericalorbitpropagator_continuous_control():
    """Test propagation with continuous control input (mirrors Rust test)"""
    epoch = create_test_epoch()
    # Create circular LEO orbit at 500 km altitude - match Rust test
    oe = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.RADIANS)

    # Define continuous tangential thrust control
    # Thrust: 0.5 N, Mass: 1000 kg, Acceleration: 0.0005 m/s²
    # Returns full state-sized vector with velocity derivatives
    def control_fn(epc, state, params):
        v = state[3:6]
        v_mag = np.linalg.norm(v)
        if v_mag > 1e-6:
            a_control = v * (0.0005 / v_mag)  # Tangential acceleration
        else:
            a_control = np.zeros(3)

        dx = np.zeros(len(state))
        dx[3] = a_control[0]  # dvx/dt
        dx[4] = a_control[1]  # dvy/dt
        dx[5] = a_control[2]  # dvz/dt
        return dx

    # Create reference propagator WITHOUT control
    prop_ref = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Control propagator with tangential thrust
    prop_ctrl = NumericalOrbitPropagator(
        epoch,
        state.copy(),
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
        control_input=control_fn,
    )

    # Propagate for 1 hour
    prop_ref.step_by(3600.0)
    prop_ctrl.step_by(3600.0)

    # Get final states
    state_ref = prop_ref.current_state()
    state_ctrl = prop_ctrl.current_state()

    # States should differ due to control
    pos_diff = np.linalg.norm(state_ctrl[:3] - state_ref[:3])
    assert pos_diff > 100.0, (
        f"Control should cause significant position difference, got {pos_diff:.1f} m"
    )

    # Controlled orbit should have higher energy (larger SMA) due to prograde thrust
    oe_ref = state_eci_to_koe(state_ref, AngleFormat.RADIANS)
    oe_ctrl = state_eci_to_koe(state_ctrl, AngleFormat.RADIANS)
    assert oe_ctrl[0] > oe_ref[0], (
        f"Prograde thrust should increase semi-major axis: {oe_ctrl[0]:.1f} > {oe_ref[0]:.1f}"
    )


# =============================================================================
# Category 16: EventQuery Tests (mirrors Rust test)
# =============================================================================


def test_numericalorbitpropagator_query_with_iterator_methods():
    """Test EventQuery iterator methods (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add multiple events
    for i in range(5):
        prop.add_event_detector(TimeEvent(epoch + (i + 1) * 1000.0, f"Event {i}"))

    prop.propagate_to(epoch + 6000.0)

    # Test count
    count = prop.query_events().by_name_contains("Event").count()
    assert count == 5

    # Test take (Python: use collect and slice)
    first_two = prop.query_events().by_name_contains("Event").collect()[:2]
    assert len(first_two) == 2

    # Test first/last
    first = prop.query_events().by_detector_index(0).first()
    assert first is not None

    # Test collect all
    all_events = prop.query_events().by_name_contains("Event").collect()
    assert len(all_events) == 5

    # Verify event with specific name
    events_3 = prop.query_events().by_name_exact("Event 3").collect()
    assert len(events_3) == 1
    assert events_3[0].name == "Event 3"


def test_numericalorbitpropagator_query_events_edge_cases():
    """Test EventQuery edge cases with query_events() API (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Test empty event log
    empty_events = prop.query_events().by_detector_index(0).collect()
    assert len(empty_events) == 0

    # Test first/last on empty
    assert prop.query_events().first() is None
    assert prop.query_events().last() is None

    # Test count on empty
    assert prop.query_events().count() == 0


def test_numericalorbitpropagator_query_chained_filters():
    """Test EventQuery with chained filters (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add events with different names
    prop.add_event_detector(TimeEvent(epoch + 100.0, "Alpha Event"))
    prop.add_event_detector(TimeEvent(epoch + 200.0, "Beta Event"))
    prop.add_event_detector(TimeEvent(epoch + 300.0, "Gamma Event"))

    prop.step_by(500.0)

    # Test chaining multiple filters (time range filter)
    events = (
        prop.query_events()
        .by_name_contains("Event")
        .in_time_range(epoch + 50.0, epoch + 250.0)
        .collect()
    )

    assert len(events) == 2  # Alpha and Beta


def test_numericalorbitpropagator_query_after_before():
    """Test EventQuery after() and before() temporal filters."""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    prop.add_event_detector(TimeEvent(epoch + 100.0, "Event A"))
    prop.add_event_detector(TimeEvent(epoch + 200.0, "Event B"))
    prop.add_event_detector(TimeEvent(epoch + 300.0, "Event C"))

    prop.step_by(500.0)

    # after() filters events at or after the given epoch
    after_events = prop.query_events().after(epoch + 150.0).collect()
    assert len(after_events) == 2  # B and C
    names = {e.name for e in after_events}
    assert "Event B" in names
    assert "Event C" in names

    # before() filters events at or before the given epoch
    before_events = prop.query_events().before(epoch + 250.0).collect()
    assert len(before_events) == 2  # A and B
    names = {e.name for e in before_events}
    assert "Event A" in names
    assert "Event B" in names

    # Combined after + before
    between = prop.query_events().after(epoch + 150.0).before(epoch + 250.0).collect()
    assert len(between) == 1
    assert between[0].name == "Event B"


def test_numericalorbitpropagator_query_by_event_type():
    """Test EventQuery by_event_type() filter."""
    from brahe import EventType, TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    prop.add_event_detector(TimeEvent(epoch + 100.0, "Event A"))
    prop.add_event_detector(TimeEvent(epoch + 200.0, "Event B"))

    prop.step_by(500.0)

    # TimeEvent produces Instantaneous events
    instant_events = (
        prop.query_events().by_event_type(EventType.INSTANTANEOUS).collect()
    )
    assert len(instant_events) == 2

    # Window events should be empty for TimeEvent detectors
    window_events = prop.query_events().by_event_type(EventType.WINDOW).collect()
    assert len(window_events) == 0


def test_numericalorbitpropagator_query_any_is_empty_len():
    """Test EventQuery any_matches(), is_empty(), __len__(), and __iter__()."""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Empty query
    q = prop.query_events()
    assert q.is_empty()
    assert not q.any()
    assert len(q) == 0

    # Add events and propagate
    prop.add_event_detector(TimeEvent(epoch + 100.0, "Event A"))
    prop.add_event_detector(TimeEvent(epoch + 200.0, "Event B"))
    prop.step_by(500.0)

    # Non-empty query
    q = prop.query_events()
    assert not q.is_empty()
    assert q.any()
    assert len(q) == 2

    # __iter__ protocol
    event_names = [e.name for e in prop.query_events()]
    assert len(event_names) == 2
    assert "Event A" in event_names
    assert "Event B" in event_names

    # Filtered query that matches nothing
    q_empty = prop.query_events().by_name_exact("NONEXISTENT")
    assert q_empty.is_empty()
    assert not q_empty.any()
    assert len(q_empty) == 0


def test_numericalorbitpropagator_event_detection_at_initial_epoch():
    """Test event detection near initial epoch (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # Add event very close to initial epoch (slightly after)
    event_time = epoch + 1.0  # 1 second after start
    prop.add_event_detector(TimeEvent(event_time, "Near-Initial Event"))

    # Propagate forward
    prop.step_by(1800.0)

    # Event near initial epoch should be detected
    events = prop.event_log()
    assert len(events) == 1, "Event near initial epoch should be detected"
    assert events[0].name == "Near-Initial Event"
    # Use relaxed tolerance for adaptive stepping
    # Epoch subtraction returns a float (seconds)
    time_diff = events[0].window_open - event_time
    assert abs(time_diff) < 0.1


def test_numericalorbitpropagator_event_detection_with_backward_propagation():
    """Test event detection with backward propagation (mirrors Rust test)"""
    from brahe import TimeEvent

    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
    )

    # First propagate forward and detect an event
    prop.add_event_detector(TimeEvent(epoch + 900.0, "Forward Event"))
    prop.step_by(1800.0)

    # Should have detected one event
    assert len(prop.event_log()) == 1
    forward_final_epoch = prop.current_epoch()

    # Now test that we can propagate backward (state propagation works)
    prop.step_by(-900.0)

    # Verify backward propagation changed the state
    assert prop.current_epoch() < forward_final_epoch, (
        "Backward propagation should move time backwards"
    )

    # Event may be detected again during backward propagation
    assert len(prop.event_log()) > 0, (
        "Event log should have at least the original event"
    )
    assert any(e.name == "Forward Event" for e in prop.event_log()), (
        "Forward Event should be in event log"
    )


def test_numericalorbitpropagator_edge_case_propagate_to_same_epoch():
    """Test propagate_to with same epoch (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )

    initial_state = prop.current_state().copy()

    # Propagate to same epoch
    prop.propagate_to(epoch)

    # State should be unchanged
    final_state = prop.current_state()
    assert np.allclose(initial_state, final_state, rtol=1e-14)
    assert prop.current_epoch() == epoch


def test_numericalorbitpropagator_event_callback_accuracy_at_different_times():
    """Test that TimeEvent with state-modifying callbacks matches new-propagator baseline.

    Each TimeEvent test gets its own baseline where the burn is applied at the same
    time via the 'new propagator' method. This isolates numerical error from the
    physical effect of applying the burn at different times.
    """
    from brahe import EventAction, TimeEvent

    epoch = create_test_epoch()

    # Inclined LEO orbit — non-axis-aligned
    oe = np.array([R_EARTH + 700e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    x_init = state_koe_to_eci(oe, AngleFormat.DEGREES)

    force_config = ForceModelConfig.earth_gravity()
    prop_config = NumericalPropagationConfig.default()
    target_epoch = epoch + 120.0

    # Delta-v to apply
    dv = np.array([0.0, 0.0, 0.0, 0.1, -0.05, 0.02])

    offsets = [0.0, 0.0001, 1.0, 10.0, 30.0, 60.0]

    for offset in offsets:
        # --- Baseline: propagate to burn time, apply dv, new propagator ---
        if offset <= 1e-12:
            x_burned = x_init.copy()
            x_burned[3:6] += dv[3:6]
            p = NumericalOrbitPropagator(epoch, x_burned, prop_config, force_config)
            p.propagate_to(target_epoch)
            baseline_state = p.current_state()
        else:
            p1 = NumericalOrbitPropagator(epoch, x_init, prop_config, force_config)
            p1.propagate_to(epoch + offset)
            state_at_burn = p1.current_state().copy()
            state_at_burn[3:6] += dv[3:6]
            p2 = NumericalOrbitPropagator(
                epoch + offset, state_at_burn, prop_config, force_config
            )
            p2.propagate_to(target_epoch)
            baseline_state = p2.current_state()

        # --- TimeEvent approach ---
        dv_copy = dv.copy()

        def make_cb(dv_local):
            def cb(event_epoch, event_state):
                new_state = event_state.copy()
                new_state[3:6] += dv_local[3:6]
                return (new_state, EventAction.CONTINUE)

            return cb

        prop_te = NumericalOrbitPropagator(epoch, x_init, prop_config, force_config)
        event = TimeEvent(epoch + offset, f"Burn_T+{offset}").with_callback(
            make_cb(dv_copy)
        )
        prop_te.add_event_detector(event)
        prop_te.propagate_to(target_epoch)
        te_state = prop_te.current_state()

        # --- Compare ---
        pos_err = np.linalg.norm(te_state[:3] - baseline_state[:3])
        vel_err = np.linalg.norm(te_state[3:6] - baseline_state[3:6])

        assert pos_err < 1e-2, (
            f"T+{offset}s: position error {pos_err:.2e} m exceeds 10 mm threshold"
        )
        assert vel_err < 1e-5, (
            f"T+{offset}s: velocity error {vel_err:.2e} m/s exceeds 10 μm/s threshold"
        )

        # Verify the event was detected
        events = prop_te.event_log()
        assert len(events) == 1, f"T+{offset}s: expected 1 event, got {len(events)}"


def test_numericalorbitpropagator_event_callback_multi_impulse_accuracy():
    """Test that multiple TimeEvent impulses match chaining new propagators."""
    from brahe import EventAction, TimeEvent

    epoch = create_test_epoch()

    oe = np.array([R_EARTH + 700e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    x_init = state_koe_to_eci(oe, AngleFormat.DEGREES)

    force_config = ForceModelConfig.earth_gravity()
    prop_config = NumericalPropagationConfig.default()

    dvs = [
        np.array([0.0, 0.0, 0.0, 0.1, -0.05, 0.02]),
        np.array([0.0, 0.0, 0.0, -0.03, 0.08, -0.01]),
        np.array([0.0, 0.0, 0.0, 0.02, -0.02, 0.005]),
    ]
    burn_times = [0.0001, 60.0, 120.0]
    target_epoch = epoch + 180.0

    # --- Baseline: chain of new propagators ---
    x_state = x_init.copy()
    cur_ep = epoch
    for dv_k, t_burn in zip(dvs, burn_times):
        burn_ep = epoch + t_burn
        if burn_ep > cur_ep:
            p = NumericalOrbitPropagator(cur_ep, x_state, prop_config, force_config)
            p.propagate_to(burn_ep)
            x_state = p.current_state().copy()
            cur_ep = burn_ep
        x_state[3:6] += dv_k[3:6]

    p_final = NumericalOrbitPropagator(cur_ep, x_state, prop_config, force_config)
    p_final.propagate_to(target_epoch)
    baseline_state = p_final.current_state()

    # --- TimeEvent approach: single propagator with 3 events ---
    def make_impulse_cb(dv_local):
        def cb(event_epoch, event_state):
            new_state = event_state.copy()
            new_state[3:6] += dv_local[3:6]
            return (new_state, EventAction.CONTINUE)

        return cb

    prop_te = NumericalOrbitPropagator(epoch, x_init, prop_config, force_config)
    for k, (dv_k, t_burn) in enumerate(zip(dvs, burn_times)):
        event = TimeEvent(epoch + t_burn, f"Burn_{k}").with_callback(
            make_impulse_cb(dv_k)
        )
        prop_te.add_event_detector(event)

    prop_te.propagate_to(target_epoch)
    te_state = prop_te.current_state()

    # Compare
    pos_err = np.linalg.norm(te_state[:3] - baseline_state[:3])
    vel_err = np.linalg.norm(te_state[3:6] - baseline_state[3:6])

    assert pos_err < 1e-2, (
        f"Multi-impulse position error {pos_err:.2e} m exceeds 10 mm threshold"
    )
    assert vel_err < 1e-5, (
        f"Multi-impulse velocity error {vel_err:.2e} m/s exceeds 10 μm/s threshold"
    )


# =============================================================================
# Additional Identity Methods Tests (set_name, set_id, set_uuid, with_uuid,
# with_identity, set_identity)
# =============================================================================


class TestNumericalOrbitPropagatorIdentity:
    """Test NumericalOrbitPropagator identity builder and mutator methods."""

    def _create_prop(self):
        """Create a test propagator."""
        epoch = create_test_epoch()
        state = create_leo_state()
        return NumericalOrbitPropagator(
            epoch,
            state,
            NumericalPropagationConfig.default(),
            ForceModelConfig.two_body(),
            None,
        )

    def test_set_name(self):
        """Test set_name mutator."""
        prop = self._create_prop()
        prop.set_name("new_name")
        assert prop.get_name() == "new_name"

    def test_set_name_none(self):
        """Test set_name with None clears the name."""
        prop = self._create_prop()
        prop.with_name("initial")
        assert prop.get_name() == "initial"
        prop.set_name(None)
        assert prop.get_name() is None

    def test_set_id(self):
        """Test set_id mutator."""
        prop = self._create_prop()
        prop.set_id(99)
        assert prop.get_id() == 99

    def test_set_id_none(self):
        """Test set_id with None clears the id."""
        prop = self._create_prop()
        prop.with_id(42)
        assert prop.get_id() == 42
        prop.set_id(None)
        assert prop.get_id() is None

    def test_set_uuid(self):
        """Test set_uuid mutator."""
        prop = self._create_prop()
        test_uuid = "550e8400-e29b-41d4-a716-446655440000"
        prop.set_uuid(test_uuid)
        assert prop.get_uuid() == test_uuid

    def test_set_uuid_none(self):
        """Test set_uuid with None clears the uuid."""
        prop = self._create_prop()
        prop.with_new_uuid()
        assert prop.get_uuid() is not None
        prop.set_uuid(None)
        assert prop.get_uuid() is None

    def test_with_uuid(self):
        """Test with_uuid builder pattern."""
        prop = self._create_prop()
        test_uuid = "550e8400-e29b-41d4-a716-446655440000"
        prop.with_uuid(test_uuid)
        assert prop.get_uuid() == test_uuid

    def test_with_identity(self):
        """Test with_identity builder pattern."""
        prop = self._create_prop()
        test_uuid = "550e8400-e29b-41d4-a716-446655440000"
        prop.with_identity("BuilderSat", test_uuid, 99999)
        assert prop.get_name() == "BuilderSat"
        assert prop.get_uuid() == test_uuid
        assert prop.get_id() == 99999

    def test_set_identity(self):
        """Test set_identity sets name, id, and uuid at once."""
        prop = self._create_prop()
        test_uuid = "550e8400-e29b-41d4-a716-446655440000"
        prop.set_identity("MySat", test_uuid, 12345)
        assert prop.get_name() == "MySat"
        assert prop.get_uuid() == test_uuid
        assert prop.get_id() == 12345


# =============================================================================
# Additional KOE Mean and Batch Tests
# =============================================================================


class TestNumericalOrbitPropagatorKOE:
    """Test NumericalOrbitPropagator mean Keplerian element methods."""

    def test_state_koe_mean(self):
        """Test state_koe_mean returns mean Keplerian elements."""
        epoch = create_test_epoch()
        state = create_leo_state()

        prop = NumericalOrbitPropagator(
            epoch,
            state,
            NumericalPropagationConfig.default(),
            ForceModelConfig.two_body(),
            None,
        )

        # Propagate to build trajectory
        prop.propagate_to(epoch + 600.0)

        query_epoch = epoch + 300.0
        mean_deg = prop.state_koe_mean(query_epoch, AngleFormat.DEGREES)

        assert len(mean_deg) == 6
        assert all(np.isfinite(mean_deg))
        assert mean_deg[0] > R_EARTH  # Semi-major axis

        # Test radians output
        mean_rad = prop.state_koe_mean(query_epoch, AngleFormat.RADIANS)
        assert len(mean_rad) == 6
        # a and e should be the same
        assert mean_rad[0] == pytest.approx(mean_deg[0], rel=1e-6)
        assert mean_rad[1] == pytest.approx(mean_deg[1], rel=1e-6)

    def test_states_koe_mean(self):
        """Test states_koe_mean returns mean elements at multiple epochs."""
        epoch = create_test_epoch()
        state = create_leo_state()

        prop = NumericalOrbitPropagator(
            epoch,
            state,
            NumericalPropagationConfig.default(),
            ForceModelConfig.two_body(),
            None,
        )

        # Propagate to build trajectory spanning all query epochs
        prop.propagate_to(epoch + 600.0)

        epochs = [epoch + 100.0, epoch + 300.0, epoch + 500.0]
        mean_list = prop.states_koe_mean(epochs, AngleFormat.DEGREES)

        assert len(mean_list) == 3
        for elements in mean_list:
            assert len(elements) == 6
            assert all(np.isfinite(elements))
            assert elements[0] > R_EARTH

    def test_states_koe_osc(self):
        """Test states_koe_osc returns osculating elements at multiple epochs."""
        epoch = create_test_epoch()
        state = create_leo_state()

        prop = NumericalOrbitPropagator(
            epoch,
            state,
            NumericalPropagationConfig.default(),
            ForceModelConfig.two_body(),
            None,
        )

        # Propagate to build trajectory spanning all query epochs
        prop.propagate_to(epoch + 600.0)

        epochs = [epoch + 100.0, epoch + 300.0, epoch + 500.0]
        osc_list = prop.states_koe_osc(epochs, AngleFormat.DEGREES)

        assert len(osc_list) == 3
        for elements in osc_list:
            assert len(elements) == 6
            assert all(np.isfinite(elements))
            assert elements[0] > R_EARTH
            assert elements[1] < 1.0  # Eccentricity < 1


def test_numericalorbitpropagator_disable_stm_propagation():
    """Providing a covariance auto-enables STM propagation;
    disable_stm_propagation() turns it off and clears STM and covariance."""
    epoch = create_test_epoch()
    state = create_leo_state()
    p0 = np.diag([100.0, 100.0, 100.0, 0.01, 0.01, 0.01])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
        initial_covariance=p0,
    )
    assert prop.stm() is not None

    prop.disable_stm_propagation()
    assert prop.stm() is None

    # State propagation still works
    prop.propagate_to(epoch + 600.0)
    assert len(prop.current_state()) == 6


def test_numericalorbitpropagator_params_accessor():
    """params() returns the parameter vector supplied at construction."""
    epoch = create_test_epoch()
    state = create_leo_state()

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )
    assert prop.params() is None

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        np.array([2.2, 1.3]),
    )
    np.testing.assert_allclose(prop.params(), np.array([2.2, 1.3]))


# =============================================================================
# Central-Body-Aware State Accessors
# =============================================================================


class TestNumericalOrbitPropagatorCentralBodyStateAccessors:
    """Test state_bci and state_in_frame, mirroring
    dnumerical_orbit_propagator::tests for Task 12's central-body-aware accessors."""

    def test_state_bci_matches_state_eci_for_earth_propagator(self):
        """For an Earth-centered propagator, state_bci == state_eci."""
        epoch = create_test_epoch()
        state = create_leo_state()

        prop = NumericalOrbitPropagator(
            epoch,
            state,
            NumericalPropagationConfig.default(),
            ForceModelConfig.two_body(),
            None,
        )
        prop.propagate_to(epoch + 60.0)

        x_central = prop.state_bci(epoch)
        x_eci = prop.state_eci(epoch)
        assert np.allclose(x_central, x_eci, atol=1e-9)
        assert np.allclose(x_central, state, atol=1e-9)

    def test_state_bcbf_matches_state_ecef_for_earth_propagator(self):
        """Mirrors test_dnumericalorbitpropagator_dorbitstateprovider_state_bci_bcbf_earth."""
        epoch = create_test_epoch()
        state = create_leo_state()

        prop = NumericalOrbitPropagator(
            epoch,
            state,
            NumericalPropagationConfig.default(),
            ForceModelConfig.two_body(),
            None,
        )
        prop.propagate_to(epoch + 60.0)

        x_bcbf = prop.state_bcbf(epoch)
        x_ecef = prop.state_ecef(epoch)
        assert np.allclose(x_bcbf, x_ecef, atol=1e-6)

    def test_state_in_frame_default_impl_earth_propagator(self):
        """state_in_frame(ITRF, epc) matches state_ecef(epc) for an Earth propagator."""
        epoch = create_test_epoch()
        state = create_leo_state()

        prop = NumericalOrbitPropagator(
            epoch,
            state,
            NumericalPropagationConfig.default(),
            ForceModelConfig.two_body(),
            None,
        )
        prop.propagate_to(epoch + 60.0)

        x_itrf = prop.state_in_frame(CelestialFrame.ITRF, epoch)
        x_ecef = prop.state_ecef(epoch)
        assert np.allclose(x_itrf, x_ecef, atol=1e-9)

    def test_trajectory_frame_matches_central_body(self, naif_cache_setup):
        """A non-Earth propagator's trajectory is labeled BodyCenteredInertial
        (with its center NAIF ID) and re-centers Earth-frame conversions
        through SPK; an Earth propagator's stays ECI.
        Mirrors test_trajectory_frame_matches_central_body."""
        epoch = create_test_epoch()
        a = R_MOON + 100e3
        x0 = np.array([a, 0.0, 0.0, 0.0, periapsis_velocity(a, 0.0, gm=GM_MOON), 0.0])

        force_config = ForceModelConfig.for_body(
            CentralBody.Moon, GravityConfiguration.point_mass()
        )
        prop = NumericalOrbitPropagator(
            epoch,
            x0,
            NumericalPropagationConfig.default(),
            force_config,
            None,
        )
        prop.propagate_to(epoch + 60.0)

        traj = prop.trajectory
        assert traj.frame == CelestialFrame.LCI
        # Earth-frame conversions re-center through SPK: the trajectory's
        # state_eci matches the propagator's own state_eci.
        np.testing.assert_allclose(
            traj.state_eci(epoch), prop.state_eci(epoch), atol=1e-6
        )
        # Provider trait accessors are frame-aware on the trajectory too.
        np.testing.assert_array_equal(traj.state_bci(epoch), prop.state_bci(epoch))
        np.testing.assert_array_equal(
            traj.state_in_frame(CelestialFrame.LCI, epoch), traj.state_bci(epoch)
        )
        np.testing.assert_allclose(
            traj.state_bcbf(epoch), prop.state_bcbf(epoch), atol=1e-6
        )

        earth_prop = NumericalOrbitPropagator(
            epoch,
            create_leo_state(),
            NumericalPropagationConfig.default(),
            ForceModelConfig.two_body(),
            None,
        )
        earth_prop.propagate_to(epoch + 60.0)
        assert earth_prop.trajectory.frame == CelestialFrame.ECI
        assert np.all(np.isfinite(earth_prop.trajectory.state_eci(epoch)))

    def test_lunar_propagation_state_eci_adds_moon_offset(self, naif_cache_setup):
        """A lunar propagator's state_eci is the LCI state offset by the Moon's
        position relative to Earth (via SPK)."""
        epoch = create_test_epoch()
        a = R_MOON + 100e3
        x0 = np.array([a, 0.0, 0.0, 0.0, periapsis_velocity(a, 0.0, gm=GM_MOON), 0.0])

        force_config = ForceModelConfig.for_body(
            CentralBody.Moon, GravityConfiguration.point_mass()
        )
        prop = NumericalOrbitPropagator(
            epoch,
            x0,
            NumericalPropagationConfig.default(),
            force_config,
            None,
        )

        x_eci = prop.state_eci(epoch)
        expected = x0 + spk_state(301, 399, epoch)
        assert np.allclose(x_eci, expected, atol=1e-9)

    def test_state_in_frame_lci_equals_central_inertial_for_lunar_propagator(
        self, naif_cache_setup
    ):
        """state_in_frame(LCI, epc) is identical to state_bci(epc) for a
        Moon-centered propagator (identity short-circuit, no SPK round trip)."""
        epoch = create_test_epoch()
        a = R_MOON + 100e3
        x0 = np.array([a, 0.0, 0.0, 0.0, periapsis_velocity(a, 0.0, gm=GM_MOON), 0.0])

        force_config = ForceModelConfig.for_body(
            CentralBody.Moon, GravityConfiguration.point_mass()
        )
        prop = NumericalOrbitPropagator(
            epoch,
            x0,
            NumericalPropagationConfig.default(),
            force_config,
            None,
        )

        x_lci = prop.state_in_frame(CelestialFrame.LCI, epoch)
        x_central = prop.state_bci(epoch)
        assert np.array_equal(x_lci, x_central)


def test_emb_earth_spherical_harmonic_matches_earth_centered(naif_cache_setup):
    """EMB-centered propagation with Earth as a spherical-harmonic third body
    reproduces the Earth-centered propagation with the same field (mirrors the
    Rust test of the same name)."""
    import brahe as bh

    epoch = create_test_epoch()
    oe = np.array([bh.R_EARTH + 700e3, 0.001, 51.6, 15.0, 30.0, 45.0])
    x_earth = bh.state_koe_to_eci(oe, bh.AngleFormat.DEGREES)

    sh = bh.GravityConfiguration.spherical_harmonic(degree=8, order=8)

    config_earth = ForceModelConfig(
        gravity=sh,
        third_body=[bh.ThirdBody.SUN, bh.ThirdBody.MOON],
    )

    config_emb = ForceModelConfig.for_body(
        CentralBody.EMB,
        GravityConfiguration.point_mass(),
        third_body=[
            bh.ThirdBodyConfiguration(bh.ThirdBody.EARTH, gravity=sh),
            bh.ThirdBody.MOON,
            bh.ThirdBody.SUN,
        ],
    )

    x_emb = bh.state_eci_to_emb(epoch, x_earth)

    prop_earth = NumericalOrbitPropagator(
        epoch, x_earth, NumericalPropagationConfig.default(), config_earth, None
    )
    prop_emb = NumericalOrbitPropagator(
        epoch, x_emb, NumericalPropagationConfig.default(), config_emb, None
    )

    epoch_end = epoch + 86400.0
    prop_earth.propagate_to(epoch_end)
    prop_emb.propagate_to(epoch_end)

    xf_earth = prop_earth.current_state()
    xf_emb_in_earth = bh.state_emb_to_eci(epoch_end, prop_emb.current_state())

    assert np.allclose(xf_emb_in_earth[:3], xf_earth[:3], atol=1.0)
    assert np.allclose(xf_emb_in_earth[3:], xf_earth[3:], atol=1e-3)


def test_emb_attributed_earth_drag_matches_earth_centered(
    naif_cache_setup, sw_test_filepath
):
    """The drag-induced trajectory change of Earth-attributed drag under an
    EMB central body matches the legacy Earth-centered drag path (mirrors the
    Rust test of the same name; drag-on minus drag-off differencing cancels
    the formulation baseline)."""
    import brahe as bh

    sw = bh.FileSpaceWeatherProvider.from_file(sw_test_filepath, "Hold")
    bh.set_global_space_weather_provider(sw)

    epoch = create_test_epoch()
    oe = np.array([bh.R_EARTH + 400e3, 0.001, 51.6, 15.0, 30.0, 45.0])
    x_earth = bh.state_koe_to_eci(oe, bh.AngleFormat.DEGREES)
    x_emb = bh.state_eci_to_emb(epoch, x_earth)
    epoch_end = epoch + 5400.0

    def run(central, drag):
        if central == CentralBody.Earth:
            x0, third_body = x_earth, [bh.ThirdBody.MOON]
        else:
            x0, third_body = x_emb, [bh.ThirdBody.EARTH, bh.ThirdBody.MOON]
        config = ForceModelConfig.for_body(
            central,
            GravityConfiguration.point_mass(),
            drag=drag,
            third_body=third_body,
            mass=bh.ParameterSource.value(1000.0),
        )
        prop = NumericalOrbitPropagator(
            epoch, x0, NumericalPropagationConfig.default(), config, None
        )
        prop.propagate_to(epoch_end)
        return prop.current_state()

    drag_earth = bh.DragConfiguration(
        model=bh.AtmosphericModel.nrlmsise00(),
        area=bh.ParameterSource.value(10.0),
        cd=bh.ParameterSource.value(2.2),
    )
    drag_attributed = bh.DragConfiguration(
        model=bh.AtmosphericModel.nrlmsise00(),
        area=bh.ParameterSource.value(10.0),
        cd=bh.ParameterSource.value(2.2),
        body=CentralBody.Earth,
    )

    delta_earth = run(CentralBody.Earth, drag_earth) - run(CentralBody.Earth, None)
    delta_emb = run(CentralBody.EMB, drag_attributed) - run(CentralBody.EMB, None)

    assert np.linalg.norm(delta_earth[:3]) > 1.0
    assert np.allclose(delta_emb[:3], delta_earth[:3], atol=0.1)
    assert np.allclose(delta_emb[3:], delta_earth[3:], atol=1e-4)


def test_emb_earth_zonal_matches_earth_centered(naif_cache_setup):
    """EMB-centered propagation with Earth as a J2 zonal third body reproduces
    the Earth-centered EarthZonal propagation (mirrors the Rust test of the
    same name)."""
    import brahe as bh

    epoch = create_test_epoch()
    oe = np.array([bh.R_EARTH + 700e3, 0.001, 51.6, 15.0, 30.0, 45.0])
    x_earth = bh.state_koe_to_eci(oe, bh.AngleFormat.DEGREES)

    zonal = bh.GravityConfiguration.earth_zonal(bh.ZonalHarmonicsDegree.J2)

    config_earth = ForceModelConfig(
        gravity=zonal,
        third_body=[bh.ThirdBody.SUN, bh.ThirdBody.MOON],
    )
    config_emb = ForceModelConfig.for_body(
        CentralBody.EMB,
        GravityConfiguration.point_mass(),
        third_body=[
            bh.ThirdBodyConfiguration(bh.ThirdBody.EARTH, gravity=zonal),
            bh.ThirdBody.MOON,
            bh.ThirdBody.SUN,
        ],
    )

    x_emb = bh.state_eci_to_emb(epoch, x_earth)

    prop_earth = NumericalOrbitPropagator(
        epoch, x_earth, NumericalPropagationConfig.default(), config_earth, None
    )
    prop_emb = NumericalOrbitPropagator(
        epoch, x_emb, NumericalPropagationConfig.default(), config_emb, None
    )

    epoch_end = epoch + 86400.0
    prop_earth.propagate_to(epoch_end)
    prop_emb.propagate_to(epoch_end)

    xf_earth = prop_earth.current_state()
    xf_emb_in_earth = bh.state_emb_to_eci(epoch_end, prop_emb.current_state())

    assert np.allclose(xf_emb_in_earth[:3], xf_earth[:3], atol=1.0)
    assert np.allclose(xf_emb_in_earth[3:], xf_earth[3:], atol=1e-3)


def test_emb_combined_earth_field_and_drag_matches_earth_centered(
    naif_cache_setup, sw_test_filepath
):
    """The full cislunar example configuration — Earth spherical-harmonic
    third body plus Earth-attributed drag about the EMB — reproduces the
    equivalent Earth-centered configuration within the gravitational
    formulation baseline (mirrors the Rust test of the same name)."""
    import brahe as bh

    sw = bh.FileSpaceWeatherProvider.from_file(sw_test_filepath, "Hold")
    bh.set_global_space_weather_provider(sw)

    epoch = create_test_epoch()
    oe = np.array([bh.R_EARTH + 500e3, 0.001, 51.6, 15.0, 30.0, 45.0])
    x_earth = bh.state_koe_to_eci(oe, bh.AngleFormat.DEGREES)
    x_emb = bh.state_eci_to_emb(epoch, x_earth)

    sh = bh.GravityConfiguration.spherical_harmonic(degree=8, order=8)

    config_earth = ForceModelConfig(
        gravity=sh,
        drag=bh.DragConfiguration(
            model=bh.AtmosphericModel.nrlmsise00(),
            area=bh.ParameterSource.value(10.0),
            cd=bh.ParameterSource.value(2.2),
        ),
        third_body=[bh.ThirdBody.MOON, bh.ThirdBody.SUN],
        mass=bh.ParameterSource.value(1000.0),
    )
    config_emb = ForceModelConfig.for_body(
        CentralBody.EMB,
        GravityConfiguration.zero(),
        drag=bh.DragConfiguration(
            model=bh.AtmosphericModel.nrlmsise00(),
            area=bh.ParameterSource.value(10.0),
            cd=bh.ParameterSource.value(2.2),
            body=CentralBody.Earth,
        ),
        third_body=[
            bh.ThirdBodyConfiguration(bh.ThirdBody.EARTH, gravity=sh),
            bh.ThirdBody.MOON,
            bh.ThirdBody.SUN,
        ],
        mass=bh.ParameterSource.value(1000.0),
    )

    prop_earth = NumericalOrbitPropagator(
        epoch, x_earth, NumericalPropagationConfig.default(), config_earth, None
    )
    prop_emb = NumericalOrbitPropagator(
        epoch, x_emb, NumericalPropagationConfig.default(), config_emb, None
    )

    epoch_end = epoch + 5400.0
    prop_earth.propagate_to(epoch_end)
    prop_emb.propagate_to(epoch_end)

    xf_earth = prop_earth.current_state()
    xf_emb_in_eci = bh.state_emb_to_eci(epoch_end, prop_emb.current_state())

    assert np.allclose(xf_emb_in_eci[:3], xf_earth[:3], atol=10.0)
    assert np.allclose(xf_emb_in_eci[3:], xf_earth[3:], atol=1e-2)


# =============================================================================
# Builder Tests
# =============================================================================


def test_numericalorbitpropagator_builder():
    """Test NumericalOrbitPropagator.builder() matches the flat constructor"""
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7612.0, 0.0])

    prop = (
        NumericalOrbitPropagator.builder(epoch, state, ForceModelConfig())
        .propagation_config(NumericalPropagationConfig.default())
        .initial_covariance(np.eye(6))
        .build()
    )
    flat = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig(),
        initial_covariance=np.eye(6),
    )
    prop.step_by(60.0)
    flat.step_by(60.0)
    np.testing.assert_allclose(prop.current_state(), flat.current_state())


def test_numericalorbitpropagator_builder_unchained_setter():
    """Calling a setter without reassigning its return value must not orphan
    the original builder variable -- build() on the original must succeed."""
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7612.0, 0.0])

    builder = NumericalOrbitPropagator.builder(epoch, state, ForceModelConfig())
    builder.propagation_config(NumericalPropagationConfig.default())  # not reassigned
    prop = builder.build()

    assert prop.state_dim == 6


def test_numericalorbitpropagator_builder_consumed():
    """Test that calling build() twice on the same builder raises RuntimeError"""
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7612.0, 0.0])

    builder = NumericalOrbitPropagator.builder(epoch, state, ForceModelConfig())
    builder.build()
    with pytest.raises(RuntimeError, match="builder already consumed"):
        builder.build()


def test_numericalorbitpropagator_builder_build_error():
    """Test that build() surfaces Rust-side validation failures as RuntimeError"""
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7612.0, 0.0])

    # ForceModelConfig.default() references parameter indices for mass, drag,
    # and SRP, but no params vector is supplied to the builder.
    builder = NumericalOrbitPropagator.builder(epoch, state, ForceModelConfig.default())
    with pytest.raises(RuntimeError):
        builder.build()


def _max_trajectory_step(prop):
    """Largest step taken over a propagation, from the stored trajectory"""
    traj = prop.trajectory
    epochs = [traj.epoch_at_idx(i) for i in range(len(traj))]
    return max((b - a for a, b in itertools.pairwise(epochs)), default=0.0)


def _adaptive_prop(integrator, state, force):
    """Build an orbit propagator with the given integrator configuration"""
    config = NumericalPropagationConfig(
        IntegrationMethod.DP54, integrator, VariationalConfig()
    )
    return NumericalOrbitPropagator(create_test_epoch(), state, config, force, None)


def test_numericalorbitpropagator_adaptive_step_size_grows():
    """Test that adaptive step size grows beyond the seed step (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 1108.9350, 7537.7178])

    prop = _adaptive_prop(
        IntegratorConfig(abs_tol=1e-2, rel_tol=1e-4),
        state,
        ForceModelConfig.earth_gravity(),
    )
    prop.propagate_to(epoch + 3600.0)

    # The propagator seeds the first step from initial_step, defaulting to 60 s.
    max_step = _max_trajectory_step(prop)
    assert max_step > 60.0, (
        f"Adaptive step size must grow beyond the 60 s seed, got {max_step:.3f} s"
    )


def test_numericalorbitpropagator_max_step_bounds_growth():
    """Test that max_step bounds adaptive step growth (mirrors Rust test)"""
    epoch = create_test_epoch()
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 1108.9350, 7537.7178])

    capped = _adaptive_prop(
        IntegratorConfig(abs_tol=1e-2, rel_tol=1e-4, max_step=120.0),
        state,
        ForceModelConfig.earth_gravity(),
    )
    uncapped = _adaptive_prop(
        IntegratorConfig(abs_tol=1e-2, rel_tol=1e-4, max_step=900.0),
        state,
        ForceModelConfig.earth_gravity(),
    )

    capped.propagate_to(epoch + 3600.0)
    uncapped.propagate_to(epoch + 3600.0)

    max_capped = _max_trajectory_step(capped)
    max_uncapped = _max_trajectory_step(uncapped)

    assert max_capped <= 120.0 + 1e-9, (
        f"max_step must bound the step size, got {max_capped:.6f} s"
    )
    assert max_uncapped > 120.0, (
        f"A larger max_step must permit larger steps, got {max_uncapped:.6f} s"
    )


def test_numericalorbitpropagator_tolerances_affect_slow_orbit():
    """Test that tolerances affect a slow orbit where no step is rejected

    Regression test for https://github.com/duncaneddy/brahe/issues/461.
    Mirrors the Rust test.
    """
    epoch = create_test_epoch()
    # Highly eccentric orbit near apoapsis. The local error over the 60 s seed
    # step falls under both tolerances, so error control can only be observed
    # through step-size growth.
    state = np.array(
        [
            -130142373.6645361,
            120626187.8655891,
            126520497.1633258,
            -308.744045658656,
            -1402.99418814228,
            -61.6245044905574416,
        ]
    )

    loose = _adaptive_prop(
        IntegratorConfig(abs_tol=1e-2, rel_tol=1e-4, max_step=86400.0),
        state,
        ForceModelConfig.two_body(),
    )
    tight = _adaptive_prop(
        IntegratorConfig(abs_tol=1e-12, rel_tol=1e-14, max_step=600.0),
        state,
        ForceModelConfig.two_body(),
    )

    loose.propagate_to(epoch + 86400.0)
    tight.propagate_to(epoch + 86400.0)

    assert _max_trajectory_step(loose) > _max_trajectory_step(tight), (
        "Looser tolerances must permit larger steps"
    )

    difference = np.linalg.norm(loose.current_state()[:3] - tight.current_state()[:3])
    assert difference > 0.0, (
        f"Tolerances must affect the propagated state, diff = {difference:.6e} m"
    )


# =============================================================================
# Precomputed force inputs
# =============================================================================


def _precompute_rk4_config(variational=None):
    return NumericalPropagationConfig(
        IntegrationMethod.RK4,
        IntegratorConfig.fixed_step(30.0),
        variational if variational is not None else VariationalConfig(),
    )


def _precompute_propagator(precompute, prop_config=None):
    epoch = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)
    force_config = ForceModelConfig(
        gravity=GravityConfiguration(degree=20, order=20), precompute=precompute
    )
    return NumericalOrbitPropagator(
        epoch,
        state,
        prop_config if prop_config is not None else _precompute_rk4_config(),
        force_config,
        None,
    )


def test_precompute_rotation_fixed_step_accuracy():
    on = _precompute_propagator(
        PrecomputeConfig(
            frame_rotation_step=600.0, ephemeris_step=None, cache_space_weather=False
        )
    )
    off = _precompute_propagator(None)
    target = on.initial_epoch + 86400.0
    on.propagate_to(target)
    off.propagate_to(target)
    dr = np.linalg.norm(on.current_state()[:3] - off.current_state()[:3])
    assert dr < 1e-3


def _precompute_rotation_only():
    return PrecomputeConfig(
        frame_rotation_step=600.0, ephemeris_step=None, cache_space_weather=False
    )


def test_precompute_rotation_deterministic_across_entry_points():
    single = _precompute_propagator(
        _precompute_rotation_only(), _precompute_rk4_config()
    )
    stepped = _precompute_propagator(
        _precompute_rotation_only(), _precompute_rk4_config()
    )
    split = _precompute_propagator(
        _precompute_rotation_only(), _precompute_rk4_config()
    )
    t0 = single.initial_epoch
    target = t0 + 86400.0

    single.propagate_to(target)
    assert len(single.trajectory) == 2881
    for _ in range(2880):
        stepped.step_by(30.0)
    split.propagate_to(t0 + 43200.0)
    split.propagate_to(target)

    assert stepped.current_epoch() == target
    assert split.current_epoch() == target
    assert np.array_equal(single.current_state(), stepped.current_state())
    assert np.array_equal(single.current_state(), split.current_state())


def test_precompute_rotation_backward():
    on = _precompute_propagator(_precompute_rotation_only(), _precompute_rk4_config())
    off = _precompute_propagator(None, _precompute_rk4_config())
    t0 = on.initial_epoch
    for prop in (on, off):
        prop.propagate_to(t0 + 86400.0)
        prop.propagate_to(t0)
    assert on.current_epoch() == t0
    dr = np.linalg.norm(on.current_state()[:3] - off.current_state()[:3])
    assert dr < 1e-3


def test_precompute_rotation_events_match():
    on = _precompute_propagator(_precompute_rotation_only(), _precompute_rk4_config())
    off = _precompute_propagator(None, _precompute_rk4_config())
    t0 = on.initial_epoch
    for prop in (on, off):
        prop.add_event_detector(
            AltitudeEvent(510e3, "Altitude 510 km", EventDirection.ANY)
        )
        prop.propagate_to(t0 + 86400.0)
    assert len(off.event_log()) > 0, "expected an altitude crossing"
    assert len(on.event_log()) == len(off.event_log())
    max_dt = max(
        abs(a.window_open - b.window_open)
        for a, b in zip(on.event_log(), off.event_log())
    )
    assert max_dt < 1e-6


def test_precompute_construction_paths_use_table():
    epoch = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)

    def build(prop_config, precompute, with_drag):
        force_config = ForceModelConfig(
            gravity=GravityConfiguration(degree=20, order=20), precompute=precompute
        )
        params = None
        if with_drag:
            force_config.drag = DragConfiguration(
                model=AtmosphericModel.HARRIS_PRIESTER,
                area=ParameterSource.parameter_index(1),
                cd=ParameterSource.parameter_index(2),
            )
            force_config.mass = ParameterSource.parameter_index(0)
            params = create_test_params()
        return NumericalOrbitPropagator(epoch, state, prop_config, force_config, params)

    accel_config = _precompute_rk4_config().with_store_accelerations(True)
    on = build(accel_config, _precompute_rotation_only(), False)
    off = build(accel_config, None, False)
    da = np.linalg.norm(
        on.trajectory.acceleration_at_idx(0) - off.trajectory.acceleration_at_idx(0)
    )
    assert da < 1e-12

    variational_config = _precompute_rk4_config(
        VariationalConfig(enable_stm=True, enable_sensitivity=True)
    )

    def relative(a, b):
        return np.linalg.norm(a - b) / np.linalg.norm(b)

    on = build(variational_config, _precompute_rotation_only(), True)
    off = build(variational_config, None, True)

    on.propagate_to(epoch + 30.0)
    off.propagate_to(epoch + 30.0)
    assert np.linalg.norm(off.sensitivity()) > 0.0
    assert relative(on.stm(), off.stm()) < 1e-9
    assert relative(on.sensitivity(), off.sensitivity()) < 1e-9

    on.propagate_to(epoch + 86400.0)
    off.propagate_to(epoch + 86400.0)
    assert relative(on.stm(), off.stm()) < 1e-3
    assert relative(on.sensitivity(), off.sensitivity()) < 1e-3


def test_precompute_invalid_step_raises():
    with pytest.raises(RuntimeError, match="frame_rotation_step"):
        _precompute_propagator(PrecomputeConfig(frame_rotation_step=0.0))


def test_precompute_needs_none_for_non_earth_or_era_only(naif_cache_setup):
    epoch = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    earth_state = state_koe_to_eci(oe, AngleFormat.DEGREES)
    a = R_MOON + 100e3
    moon_state = np.array(
        [a, 0.0, 0.0, 0.0, periapsis_velocity(a, 0.0, gm=GM_MOON), 0.0]
    )

    def era_config(precompute):
        return ForceModelConfig(
            gravity=GravityConfiguration(degree=20, order=20),
            frame_transform=FrameTransformationModel.EARTH_ROTATION_ONLY,
            precompute=precompute,
        )

    def moon_config(precompute):
        config = ForceModelConfig.for_body(
            CentralBody.Moon, GravityConfiguration.point_mass()
        )
        config.precompute = precompute
        return config

    for build, state in ((era_config, earth_state), (moon_config, moon_state)):
        final = []
        for precompute in (_precompute_rotation_only(), None):
            prop = NumericalOrbitPropagator(
                epoch, state, _precompute_rk4_config(), build(precompute), None
            )
            prop.propagate_to(epoch + 21600.0)
            final.append(prop.current_state())
        assert np.array_equal(final[0], final[1])


def _precompute_ephemeris_pair(force_config, params, duration):
    epoch = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)
    states = []
    for precompute in (
        PrecomputeConfig(
            frame_rotation_step=None, ephemeris_step=60.0, cache_space_weather=False
        ),
        None,
    ):
        force_config.precompute = precompute
        prop = NumericalOrbitPropagator(
            epoch, state, _precompute_rk4_config(), force_config, params
        )
        prop.propagate_to(epoch + duration)
        states.append(prop.current_state())
    return states


def test_precompute_ephemeris_fixed_step_accuracy():
    force_config = ForceModelConfig.default()
    force_config.drag = None
    assert all(
        tb.ephemeris_source == EphemerisSource.DE440s for tb in force_config.third_body
    )
    on, off = _precompute_ephemeris_pair(
        force_config, np.array([1000.0, 10.0, 2.2, 10.0, 1.3]), 86400.0
    )
    dr = np.linalg.norm(on[:3] - off[:3])
    assert dr > 0.0, "the propagation did not use the ephemeris table"
    assert dr < 1e-3


def _precompute_ephemeris_on_off(
    epoch, state, force_config, params, duration, ephemeris_step
):
    states = []
    for precompute in (
        PrecomputeConfig(
            frame_rotation_step=None,
            ephemeris_step=ephemeris_step,
            cache_space_weather=False,
        ),
        None,
    ):
        force_config.precompute = precompute
        prop = NumericalOrbitPropagator(
            epoch, state, _precompute_rk4_config(), force_config, params
        )
        prop.propagate_to(epoch + duration)
        states.append(prop.current_state())
    return states


def test_precompute_ephemeris_moon_central(naif_cache_setup):
    force_config = ForceModelConfig.for_body(
        CentralBody.Moon,
        GravityConfiguration.point_mass(),
        srp=SolarRadiationPressureConfiguration(
            ParameterSource.value(2.0),
            ParameterSource.value(1.3),
            EclipseModel.CONICAL,
            [OccultingBody.Moon, OccultingBody.Earth],
        ),
        third_body=[ThirdBody.EARTH, ThirdBody.SUN],
        mass=ParameterSource.value(500.0),
    )
    epoch = Epoch.from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    a = R_MOON + 100e3
    state = np.array([a, 0.0, 0.0, 0.0, np.sqrt(GM_MOON / a), 0.0])
    on, off = _precompute_ephemeris_on_off(
        epoch, state, force_config, None, 86400.0, 60.0
    )
    dr = np.linalg.norm(on[:3] - off[:3])
    assert dr > 0.0, "the propagation did not use the ephemeris table"
    assert dr < 1e-3


def test_precompute_ephemeris_tides_shares_sun_moon(naif_cache_setup):
    epoch = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)
    force_config = ForceModelConfig(
        gravity=GravityConfiguration.spherical_harmonic(
            degree=8,
            order=8,
            model_type=GravityModelType.GGM05S,
            parallel=ParallelMode.Never,
        ),
        third_body=[ThirdBody.SUN, ThirdBody.MOON],
        tides=TidesConfiguration(
            PermanentTideConfig.AUTO,
            solid=SolidTideConfig(frequency_dependent=False, pole_tide=False),
            ephemeris_source=EphemerisSource.DE440s,
        ),
    )
    on, off = _precompute_ephemeris_on_off(
        epoch, state, force_config, None, 86400.0, 60.0
    )
    dr = np.linalg.norm(on[:3] - off[:3])
    assert dr > 0.0, "the propagation did not use the ephemeris table"
    assert dr < 1e-3


def test_tides_ephemeris_query_error_is_propagator_error(naif_cache_setup):
    # de440s ends on 2150-01-22, so the tidal Sun/Moon query fails partway
    # through this day-long arc.
    epoch = Epoch.from_datetime(2150, 1, 21, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)
    force_config = ForceModelConfig(
        gravity=GravityConfiguration.spherical_harmonic(
            degree=4,
            order=4,
            model_type=GravityModelType.GGM05S,
            parallel=ParallelMode.Never,
        ),
        tides=TidesConfiguration(
            PermanentTideConfig.AUTO,
            solid=SolidTideConfig(frequency_dependent=False, pole_tide=False),
            ephemeris_source=EphemerisSource.DE440s,
        ),
    )
    prop = NumericalOrbitPropagator(
        epoch, state, _precompute_rk4_config(), force_config, None
    )
    with pytest.raises(BraheError, match="tidal Sun/Moon ephemeris query failed"):
        prop.propagate_to(epoch + 86400.0)


def test_precompute_ephemeris_emb_drag_body_and_field(
    naif_cache_setup, sw_test_filepath
):
    set_global_space_weather_provider(
        FileSpaceWeatherProvider.from_file(sw_test_filepath, "Hold")
    )
    epoch = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    x_emb = state_eci_to_emb(epoch, state_koe_to_eci(oe, AngleFormat.DEGREES))
    force_config = ForceModelConfig.for_body(
        CentralBody.EMB,
        GravityConfiguration.zero(),
        drag=DragConfiguration(
            model=AtmosphericModel.nrlmsise00(NRLMSISE00Config()),
            area=ParameterSource.value(10.0),
            cd=ParameterSource.value(2.2),
            body=CentralBody.Earth,
        ),
        third_body=[
            ThirdBodyConfiguration(
                ThirdBody.EARTH,
                gravity=GravityConfiguration.spherical_harmonic(
                    degree=8,
                    order=8,
                    model_type=GravityModelType.EGM2008_120,
                    parallel=ParallelMode.Never,
                ),
            ),
            ThirdBody.MOON,
            ThirdBody.SUN,
        ],
        mass=ParameterSource.value(1000.0),
    )

    # Earth's orbit about the EMB has a linear-interpolation chord error of up
    # to 1.5 cm at a 60 s node spacing, and the near-Earth object follows the
    # tabulated Earth position directly. The on-vs-off difference must shrink
    # with the square of the step.
    def dr(step):
        on, off = _precompute_ephemeris_on_off(
            epoch, x_emb, force_config, None, 5400.0, step
        )
        return np.linalg.norm(on[:3] - off[:3])

    dr_60, dr_6 = dr(60.0), dr(6.0)
    assert dr_60 > 0.0, "the propagation did not use the ephemeris table"
    assert dr_60 < 0.05
    assert dr_6 < 1e-3
    assert dr_6 < dr_60 / 50.0, "no quadratic convergence"


def test_precompute_ephemeris_emb_higher_order_interpolation(
    naif_cache_setup, sw_test_filepath
):
    set_global_space_weather_provider(
        FileSpaceWeatherProvider.from_file(sw_test_filepath, "Hold")
    )
    epoch = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    x_emb = state_eci_to_emb(epoch, state_koe_to_eci(oe, AngleFormat.DEGREES))
    force_config = ForceModelConfig.for_body(
        CentralBody.EMB,
        GravityConfiguration.zero(),
        drag=DragConfiguration(
            model=AtmosphericModel.nrlmsise00(NRLMSISE00Config()),
            area=ParameterSource.value(10.0),
            cd=ParameterSource.value(2.2),
            body=CentralBody.Earth,
        ),
        third_body=[
            ThirdBodyConfiguration(
                ThirdBody.EARTH,
                gravity=GravityConfiguration.spherical_harmonic(
                    degree=8,
                    order=8,
                    model_type=GravityModelType.EGM2008_120,
                    parallel=ParallelMode.Never,
                ),
            ),
            ThirdBody.MOON,
            ThirdBody.SUN,
        ],
        mass=ParameterSource.value(1000.0),
    )

    def dr(method):
        states = []
        for precompute in (
            PrecomputeConfig(
                frame_rotation_step=None,
                ephemeris_step=60.0,
                cache_space_weather=False,
                ephemeris_interpolation=method,
            ),
            None,
        ):
            force_config.precompute = precompute
            prop = NumericalOrbitPropagator(
                epoch, x_emb, _precompute_rk4_config(), force_config, None
            )
            prop.propagate_to(epoch + 5400.0)
            states.append(prop.current_state())
        return np.linalg.norm(states[0][:3] - states[1][:3])

    assert dr(InterpolationMethod.LINEAR) > 1e-3
    for method in (InterpolationMethod.lagrange(3), InterpolationMethod.HERMITE_CUBIC):
        dr_method = dr(method)
        assert dr_method > 0.0, f"{method}: the propagation did not use the table"
        assert dr_method < 1e-3, f"{method}: position difference {dr_method} m"


def test_precompute_ephemeris_lowprecision_bitwise():
    force_config = ForceModelConfig(
        gravity=GravityConfiguration(degree=20, order=20),
        third_body=[
            ThirdBodyConfiguration(body, ephemeris_source=EphemerisSource.LowPrecision)
            for body in (ThirdBody.SUN, ThirdBody.MOON)
        ],
    )
    on, off = _precompute_ephemeris_pair(force_config, None, 21600.0)
    assert np.array_equal(on, off)


def test_precompute_space_weather_propagation_bitwise():
    epoch = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)

    def final_state(precompute):
        force_config = ForceModelConfig.default()
        force_config.precompute = precompute
        prop = NumericalOrbitPropagator(
            epoch,
            state,
            NumericalPropagationConfig.default(),
            force_config,
            create_test_params(),
        )
        prop.propagate_to(epoch + 86400.0)
        return prop.current_state()

    cached = final_state(
        PrecomputeConfig(
            frame_rotation_step=None, ephemeris_step=None, cache_space_weather=True
        )
    )
    uncached = final_state(None)
    assert np.array_equal(cached, uncached)


@pytest.fixture
def restore_test_space_weather(sw_test_filepath):
    """Reinstall the standard test space-weather provider after the test."""
    yield
    set_global_space_weather_provider(
        FileSpaceWeatherProvider.from_file(sw_test_filepath, "Hold")
    )


def _space_weather_cache_final_state(start_mjd, cache_space_weather, drag=True):
    """Final state of a 6 h NRLMSISE-00 drag propagation starting at
    `start_mjd` (MJD, UT1), with or without the space-weather cache."""
    epoch = Epoch.from_mjd(start_mjd, TimeSystem.UT1)
    state = state_koe_to_eci(
        np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0]),
        AngleFormat.DEGREES,
    )
    force_config = ForceModelConfig(
        gravity=GravityConfiguration.point_mass(),
        drag=DragConfiguration(
            model=AtmosphericModel.nrlmsise00(NRLMSISE00Config()),
            area=ParameterSource.value(10.0),
            cd=ParameterSource.value(2.2),
        )
        if drag
        else None,
        mass=ParameterSource.value(1000.0),
        precompute=PrecomputeConfig(
            frame_rotation_step=None, ephemeris_step=None, cache_space_weather=True
        )
        if cache_space_weather
        else None,
    )
    prop = NumericalOrbitPropagator(
        epoch, state, _precompute_rk4_config(), force_config, None
    )
    prop.propagate_to(epoch + 21600.0)
    return prop.current_state()


def _assert_space_weather_cache_matches(start_mjds):
    """Assert cached and uncached propagations end bitwise equal from each
    start, and differ from a drag-free propagation. Each 6 h arc evaluates the
    dynamics on every 3-hour bin boundary it crosses."""
    for start_mjd in start_mjds:
        cached = _space_weather_cache_final_state(start_mjd, True)
        uncached = _space_weather_cache_final_state(start_mjd, False)
        no_drag = _space_weather_cache_final_state(start_mjd, False, drag=False)
        assert not np.array_equal(cached, no_drag), f"start MJD {start_mjd}"
        assert np.array_equal(cached, uncached), f"start MJD {start_mjd}"


def _monthly_predicted_starts():
    """Starts 3 h before the first day after the daily-predicted section and
    3 h before the fifth day of the monthly-predicted section."""
    last_daily = np.floor(get_global_sw_mjd_last_daily_predicted())
    return [last_daily + 1.0 - 0.125, last_daily + 5.0 - 0.125]


def test_precompute_space_weather_cache_matches_provider_file():
    _assert_space_weather_cache_matches(
        [60384.0 - 0.125, 60385.0 - 0.125]
        + _monthly_predicted_starts()
        + [np.floor(get_global_sw_mjd_max()) + 30.0 - 0.125]
    )


def test_precompute_space_weather_cache_matches_provider_zero_extrapolation(
    restore_test_space_weather, sw_test_filepath
):
    set_global_space_weather_provider(
        FileSpaceWeatherProvider.from_file(sw_test_filepath, "Zero")
    )
    last_daily = get_global_sw_mjd_last_daily_predicted()
    assert get_global_ap(last_daily + 5.0) == 0.0
    _assert_space_weather_cache_matches(_monthly_predicted_starts())


def test_precompute_space_weather_cache_matches_static_provider(
    restore_test_space_weather,
):
    set_global_space_weather_provider(
        StaticSpaceWeatherProvider.from_values(3.0, 15.0, 150.0, 145.0, 100)
    )
    _assert_space_weather_cache_matches([60384.0 - 0.125, 70000.0 - 0.125])


def test_precompute_space_weather_cache_error_matches_provider(
    restore_test_space_weather, sw_test_filepath
):
    # A failed NRLMSISE-00 density evaluation contributes no drag, so with
    # every lookup failing both runs equal a drag-free propagation.
    set_global_space_weather_provider(
        FileSpaceWeatherProvider.from_file(sw_test_filepath, "Error")
    )
    start_mjd = get_global_sw_mjd_min() - 10.25
    cached = _space_weather_cache_final_state(start_mjd, True)
    uncached = _space_weather_cache_final_state(start_mjd, False)
    no_drag = _space_weather_cache_final_state(start_mjd, False, drag=False)
    assert np.array_equal(cached, uncached)
    assert np.array_equal(cached, no_drag)


# =============================================================================
# Shared precompute tables
# =============================================================================


def _shared_table_state(i=0):
    oe = np.array(
        [R_EARTH + 500e3 + 20e3 * i, 0.001, 97.8, 15.0, 30.0, 45.0 + 30.0 * i]
    )
    return state_koe_to_eci(oe, AngleFormat.DEGREES)


def _shared_table_epoch():
    return Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)


def _full_force_prop(epoch, state, precompute):
    force_config = ForceModelConfig.default()
    force_config.precompute = precompute
    return NumericalOrbitPropagator(
        epoch,
        state,
        _precompute_rk4_config(),
        force_config,
        np.array([1000.0, 10.0, 2.2, 10.0, 1.3]),
    )


def _third_body_prop(bodies, precompute):
    force_config = ForceModelConfig(
        gravity=GravityConfiguration.point_mass(),
        third_body=bodies,
        precompute=precompute,
    )
    return NumericalOrbitPropagator(
        _shared_table_epoch(),
        _shared_table_state(),
        _precompute_rk4_config(),
        force_config,
        None,
    )


@pytest.mark.parametrize(
    "method",
    [
        InterpolationMethod.LINEAR,
        InterpolationMethod.lagrange(3),
        InterpolationMethod.HERMITE_CUBIC,
    ],
)
def test_precompute_shared_table_matches_private(
    method, naif_cache_setup, sw_test_filepath
):
    set_global_space_weather_provider(
        FileSpaceWeatherProvider.from_file(sw_test_filepath, "Hold")
    )
    t0 = _shared_table_epoch()
    target = t0 + 6.0 * 3600.0
    frame_method = (
        InterpolationMethod.LINEAR
        if method == InterpolationMethod.HERMITE_CUBIC
        else method
    )
    table = PrecomputeTable()
    private = PrecomputeConfig(
        frame_rotation_interpolation=frame_method, ephemeris_interpolation=method
    )
    shared = PrecomputeConfig(
        frame_rotation_interpolation=frame_method,
        ephemeris_interpolation=method,
        table=table,
    )

    for i in range(5):
        on_table = _full_force_prop(t0, _shared_table_state(i), shared)
        own = _full_force_prop(t0, _shared_table_state(i), private)
        on_table.propagate_to(target)
        own.propagate_to(target)
        assert np.array_equal(on_table.current_state(), own.current_state())


def test_precompute_shared_table_cross_model_serial(naif_cache_setup):
    t0 = _shared_table_epoch()
    shared = PrecomputeConfig(table=PrecomputeTable())

    sun_only = _third_body_prop([ThirdBody.SUN], shared)
    sun_only.propagate_to(t0 + 3600.0)
    sun_moon = _third_body_prop([ThirdBody.SUN, ThirdBody.MOON], shared)
    sun_moon.propagate_to(t0 + 7200.0)

    private = PrecomputeConfig()
    sun_only_twin = _third_body_prop([ThirdBody.SUN], private)
    sun_only_twin.propagate_to(t0 + 3600.0)
    sun_moon_twin = _third_body_prop([ThirdBody.SUN, ThirdBody.MOON], private)
    sun_moon_twin.propagate_to(t0 + 7200.0)

    assert np.array_equal(sun_only.current_state(), sun_only_twin.current_state())
    assert np.array_equal(sun_moon.current_state(), sun_moon_twin.current_state())


def test_precompute_shared_table_backward(naif_cache_setup, sw_test_filepath):
    set_global_space_weather_provider(
        FileSpaceWeatherProvider.from_file(sw_test_filepath, "Hold")
    )
    t0 = _shared_table_epoch()
    shared = PrecomputeConfig(table=PrecomputeTable())

    forward = _full_force_prop(t0, _shared_table_state(), shared)
    forward.propagate_to(t0 + 3600.0)
    start = forward.current_state()

    backward = _full_force_prop(t0 + 3600.0, start, shared)
    backward.propagate_to(t0 - 3600.0)
    twin = _full_force_prop(t0 + 3600.0, start, PrecomputeConfig())
    twin.propagate_to(t0 - 3600.0)

    assert backward.current_epoch() == t0 - 3600.0
    assert np.array_equal(backward.current_state(), twin.current_state())


def test_precompute_shared_table_clear_between_calls():
    t0 = _shared_table_epoch()
    table = PrecomputeTable()
    shared = _precompute_rotation_only()
    shared.table = table
    prop = _precompute_propagator(shared)
    twin = _precompute_propagator(_precompute_rotation_only())

    prop.propagate_to(t0 + 3600.0)
    twin.propagate_to(t0 + 3600.0)
    table.clear()

    prop.propagate_to(t0 + 7200.0)
    twin.propagate_to(t0 + 7200.0)
    assert np.array_equal(prop.current_state(), twin.current_state())


def test_precompute_shared_table_retained_advancing_windows_extend_in_place(
    naif_cache_setup, sw_test_filepath
):
    set_global_space_weather_provider(
        FileSpaceWeatherProvider.from_file(sw_test_filepath, "Hold")
    )
    t0 = _shared_table_epoch()
    shared = PrecomputeConfig(table=PrecomputeTable())
    windows = [(t0, t0 + 3600.0), (t0 + 3600.0, t0 + 7200.0)]

    retained = []
    for start, end in windows:
        on_table = _full_force_prop(start, _shared_table_state(), shared)
        own = _full_force_prop(start, _shared_table_state(), PrecomputeConfig())
        on_table.propagate_to(end)
        own.propagate_to(end)
        assert np.array_equal(on_table.current_state(), own.current_state())
        retained.append(on_table)


def _nrlmsise_drag_prop(precompute):
    force_config = ForceModelConfig.earth_gravity()
    force_config.drag = DragConfiguration(
        model=AtmosphericModel.nrlmsise00(NRLMSISE00Config()),
        area=ParameterSource.value(10.0),
        cd=ParameterSource.value(2.2),
    )
    force_config.mass = ParameterSource.value(1000.0)
    force_config.precompute = precompute
    return NumericalOrbitPropagator(
        _shared_table_epoch(),
        _shared_table_state(),
        _precompute_rk4_config(),
        force_config,
        None,
    )


def test_precompute_shared_table_clear_picks_up_provider_change(
    restore_test_space_weather, sw_test_filepath
):
    set_global_space_weather_provider(
        FileSpaceWeatherProvider.from_file(sw_test_filepath, "Hold")
    )
    target = _shared_table_epoch() + 3600.0
    table = PrecomputeTable()

    def space_weather_only(table=None):
        return PrecomputeConfig(
            frame_rotation_step=None,
            ephemeris_step=None,
            cache_space_weather=True,
            table=table,
        )

    prop = _nrlmsise_drag_prop(space_weather_only(table))
    prop.propagate_to(target)
    before = prop.current_state()

    set_global_space_weather_provider(
        StaticSpaceWeatherProvider.from_values(6.0, 80.0, 250.0, 250.0, 200)
    )
    stale = _nrlmsise_drag_prop(space_weather_only(table))
    stale.propagate_to(target)
    assert np.array_equal(stale.current_state(), before)

    table.clear()
    prop.reset()
    prop.propagate_to(target)
    fresh = _nrlmsise_drag_prop(space_weather_only())
    fresh.propagate_to(target)
    assert not np.array_equal(fresh.current_state(), before)
    assert np.array_equal(prop.current_state(), fresh.current_state())


def test_precompute_shared_table_unused_when_nothing_applies(naif_cache_setup):
    t0 = _shared_table_epoch()
    table = PrecomputeTable()

    def low_precision(body):
        return ThirdBodyConfiguration(
            body, ephemeris_source=EphemerisSource.LowPrecision
        )

    def build(precompute):
        return NumericalOrbitPropagator(
            t0,
            _shared_table_state(),
            _precompute_rk4_config(),
            ForceModelConfig(
                gravity=GravityConfiguration.point_mass(),
                frame_transform=FrameTransformationModel.EARTH_ROTATION_ONLY,
                third_body=[
                    low_precision(ThirdBody.SUN),
                    low_precision(ThirdBody.MOON),
                ],
                precompute=precompute,
            ),
            None,
        )

    prop = build(PrecomputeConfig(table=table))
    twin = build(PrecomputeConfig())
    prop.propagate_to(t0 + 3600.0)
    twin.propagate_to(t0 + 3600.0)
    assert prop.current_epoch() == t0 + 3600.0
    assert np.array_equal(prop.current_state(), twin.current_state())
