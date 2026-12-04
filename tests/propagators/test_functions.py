"""
Tests for propagator utility functions Python bindings

These tests mirror the Rust tests from src/propagators/functions.rs
"""

import numpy as np
import pytest

from brahe import (
    R_EARTH,
    AngleFormat,
    BraheError,
    Epoch,
    EventDirection,
    ForceModelConfig,
    IntegrationMethod,
    IntegratorConfig,
    KeplerianPropagator,
    NumericalOrbitPropagator,
    NumericalPropagationConfig,
    NumericalPropagator,
    PrecomputeConfig,
    PrecomputeTable,
    SGPPropagator,
    ThirdBody,
    TimeEvent,
    TimeSystem,
    ValueEvent,
    VariationalConfig,
    par_propagate_to,
    state_koe_to_eci,
)


def test_par_propagate_to_keplerian():
    """Test parallel propagation of Keplerian propagators"""
    epoch = Epoch.from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    target = epoch + 3600.0  # 1 hour later

    # Create multiple Keplerian propagators with different initial conditions
    propagators = []

    oe1 = np.array([7000e3, 0.001, 98.0, 0.0, 0.0, 0.0])
    state1 = state_koe_to_eci(oe1, AngleFormat.DEGREES)
    prop1 = KeplerianPropagator.from_eci(epoch, state1, 60.0)
    propagators.append(prop1)

    oe2 = np.array([7200e3, 0.002, 97.0, 10.0, 20.0, 30.0])
    state2 = state_koe_to_eci(oe2, AngleFormat.DEGREES)
    prop2 = KeplerianPropagator.from_eci(epoch, state2, 60.0)
    propagators.append(prop2)

    oe3 = np.array([6800e3, 0.0005, 51.6, 45.0, 90.0, 120.0])
    state3 = state_koe_to_eci(oe3, AngleFormat.DEGREES)
    prop3 = KeplerianPropagator.from_eci(epoch, state3, 60.0)
    propagators.append(prop3)

    # Propagate in parallel
    par_propagate_to(propagators, target)

    # Verify all propagators reached target epoch
    for prop in propagators:
        assert prop.current_epoch() == target

    # Verify states are different (they had different initial conditions)
    state0 = prop1.current_state()
    state1_result = prop2.current_state()
    state2_result = prop3.current_state()

    assert state0[0] != state1_result[0]
    assert state0[0] != state2_result[0]
    assert state1_result[0] != state2_result[0]


def test_par_propagate_to_sgp():
    """Test parallel propagation of SGP propagators"""
    # ISS TLE data (using same TLE multiple times to test parallel execution)
    line1_iss = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
    line2_iss = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"

    epoch_iss = SGPPropagator.from_tle(line1_iss, line2_iss, 60.0).epoch

    # Create multiple propagators from same TLE
    propagators = [
        SGPPropagator.from_tle(line1_iss, line2_iss, 60.0),
        SGPPropagator.from_tle(line1_iss, line2_iss, 60.0),
        SGPPropagator.from_tle(line1_iss, line2_iss, 60.0),
    ]

    # Propagate all forward 1 hour from TLE epoch
    target = epoch_iss + 3600.0
    par_propagate_to(propagators, target)

    # Verify all reached target epoch
    for prop in propagators:
        assert prop.current_epoch() == target

    # Verify states are the same (same TLE, same propagation)
    state0 = propagators[0].current_state()
    state1 = propagators[1].current_state()
    state2 = propagators[2].current_state()

    for i in range(6):
        assert abs(state0[i] - state1[i]) < 1e-9
        assert abs(state0[i] - state2[i]) < 1e-9


def test_par_propagate_to_matches_sequential():
    """Test that parallel propagation gives same results as sequential"""
    epoch = Epoch.from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    target = epoch + 7200.0  # 2 hours

    # Create identical propagators for parallel test
    oe1 = np.array([7000e3, 0.001, 98.0, 0.0, 0.0, 0.0])
    state1 = state_koe_to_eci(oe1, AngleFormat.DEGREES)

    oe2 = np.array([7200e3, 0.002, 97.0, 10.0, 20.0, 30.0])
    state2 = state_koe_to_eci(oe2, AngleFormat.DEGREES)

    parallel_props = [
        KeplerianPropagator.from_eci(epoch, state1, 60.0),
        KeplerianPropagator.from_eci(epoch, state2, 60.0),
    ]

    sequential_props = [
        KeplerianPropagator.from_eci(epoch, state1, 60.0),
        KeplerianPropagator.from_eci(epoch, state2, 60.0),
    ]

    # Propagate in parallel
    par_propagate_to(parallel_props, target)

    # Propagate sequentially
    for prop in sequential_props:
        prop.propagate_to(target)

    # Results should be identical
    for i in range(len(parallel_props)):
        assert parallel_props[i].current_epoch() == sequential_props[i].current_epoch()

        parallel_state = parallel_props[i].current_state()
        sequential_state = sequential_props[i].current_state()

        for j in range(6):
            assert abs(parallel_state[j] - sequential_state[j]) < 1e-9


def test_par_propagate_to_empty_list():
    """Test that empty list doesn't cause errors"""
    epoch = Epoch.from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    target = epoch + 3600.0

    propagators = []

    # Should not raise an error with empty list
    par_propagate_to(propagators, target)


def test_par_propagate_to_single_propagator():
    """Test parallel propagation with single propagator"""
    epoch = Epoch.from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    target = epoch + 3600.0

    oe = np.array([7000e3, 0.001, 98.0, 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)

    propagators = [KeplerianPropagator.from_eci(epoch, state, 60.0)]

    par_propagate_to(propagators, target)

    assert propagators[0].current_epoch() == target


def test_par_propagate_to_mixed_types():
    """Test that a list mixing propagator types is propagated correctly"""
    line1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
    line2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"

    # Anchor both propagators to the SGP epoch so the single shared target is a
    # short, well-behaved propagation for both types.
    epoch = SGPPropagator.from_tle(line1, line2, 60.0).epoch
    target = epoch + 3600.0  # 1 hour later

    oe = np.array([7000e3, 0.001, 98.0, 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)
    kep_prop = KeplerianPropagator.from_eci(epoch, state, 60.0)
    sgp_prop = SGPPropagator.from_tle(line1, line2, 60.0)

    # Independent references propagated sequentially to compare against.
    kep_ref = KeplerianPropagator.from_eci(epoch, state, 60.0)
    kep_ref.propagate_to(target)
    sgp_ref = SGPPropagator.from_tle(line1, line2, 60.0)
    sgp_ref.propagate_to(target)

    # Mixed list with a Keplerian propagator first and an SGP propagator second.
    propagators = [kep_prop, sgp_prop]
    par_propagate_to(propagators, target)

    # Each propagator reaches the target and matches its sequential reference,
    # regardless of position in the list or type ordering.
    assert kep_prop.current_epoch() == target
    assert sgp_prop.current_epoch() == target

    for i in range(6):
        assert abs(kep_prop.current_state()[i] - kep_ref.current_state()[i]) < 1e-9
        assert abs(sgp_prop.current_state()[i] - sgp_ref.current_state()[i]) < 1e-9


def test_par_propagate_to_not_a_list_raises_error():
    """Test that passing non-list raises an error"""
    epoch = Epoch.from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    target = epoch + 3600.0

    oe = np.array([7000e3, 0.001, 98.0, 0.0, 0.0, 0.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)
    prop = KeplerianPropagator.from_eci(epoch, state, 60.0)

    # Pass a single propagator instead of a list
    with pytest.raises(TypeError):
        par_propagate_to(prop, target)


def test_par_propagate_to_sgp_with_events():
    """Test that parallel propagation detects events correctly for SGP propagators"""

    line1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
    line2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"

    # Create multiple SGP propagators from the same TLE
    propagators = [SGPPropagator.from_tle(line1, line2, 60.0) for _ in range(3)]
    epoch = propagators[0].epoch

    # Add time events to each propagator at different times
    for i, prop in enumerate(propagators):
        event = TimeEvent(epoch + 100.0 * (i + 1), f"Event_{i}")
        prop.add_event_detector(event)

    # Propagate in parallel
    target = epoch + 400.0
    par_propagate_to(propagators, target)

    # Verify all events were detected
    for i, prop in enumerate(propagators):
        event_log = prop.event_log()
        assert len(event_log) == 1, (
            f"Propagator {i} should have 1 event, got {len(event_log)}"
        )
        assert f"Event_{i}" in event_log[0].name, f"Event name should contain Event_{i}"


def test_par_propagate_to_numerical_propagator_raises_error():
    """Test that NumericalPropagator raises a clear error due to GIL limitations"""

    epoch = Epoch.from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    target = epoch + 6.0
    state = np.array([1.0, 0.0])

    # Simple harmonic oscillator dynamics
    omega = 1.0

    def sho_dynamics(t, state, params):
        return np.array([state[1], -(omega**2) * state[0]])

    config = NumericalPropagationConfig.default()

    propagators = [
        NumericalPropagator(epoch, state.copy(), sho_dynamics, config),
        NumericalPropagator(epoch, state.copy(), sho_dynamics, config),
    ]

    # Should raise TypeError with helpful message about GIL
    with pytest.raises(TypeError, match="GIL"):
        par_propagate_to(propagators, target)


# =============================================================================
# NumericalOrbitPropagator Parallel Propagation Tests
# =============================================================================


def test_par_propagate_to_numerical_orbit_with_callbacks_raises_error():
    """Orbit propagators carrying Python callbacks are rejected by
    par_propagate_to: the callbacks cannot run on worker threads (GIL)."""
    epoch = Epoch.from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    extended_state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0, 1000.0])

    def additional_dyn(epc, state, params):
        dx = np.zeros(len(state))
        dx[6] = -0.1
        return dx

    prop = NumericalOrbitPropagator(
        epoch,
        extended_state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.earth_gravity(),
        None,
        additional_dynamics=additional_dyn,
    )

    with pytest.raises(TypeError, match="GIL"):
        par_propagate_to([prop], epoch + 60.0)


def test_par_propagate_to_numerical_orbit_with_python_event_raises_error():
    """Python-backed event detectors (ValueEvent) added after construction
    must also be rejected by par_propagate_to (GIL deadlock hazard)."""
    epoch = Epoch.from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7600.0, 0.0])

    prop = NumericalOrbitPropagator(
        epoch,
        state,
        NumericalPropagationConfig.default(),
        ForceModelConfig.two_body(),
        None,
    )
    event = ValueEvent(
        "radial crossing", lambda epc, s, params: s[0], 0.0, EventDirection.ANY
    )
    prop.add_event_detector(event)

    with pytest.raises(TypeError, match="GIL"):
        par_propagate_to([prop], epoch + 60.0)


def test_par_propagate_to_sgp_with_python_event_raises_error():
    """SGP propagators carrying Python-backed event detectors are rejected by
    par_propagate_to; plain Rust-native events remain allowed."""
    line1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
    line2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"

    prop = SGPPropagator.from_tle(line1, line2, 60.0)
    event = ValueEvent(
        "radial crossing", lambda epc, s, params: s[0], 0.0, EventDirection.ANY
    )
    prop.add_event_detector(event)

    with pytest.raises(TypeError, match="GIL"):
        par_propagate_to([prop], prop.epoch + 60.0)

    # A Rust-native event without a Python callback does not trigger the gate.
    prop2 = SGPPropagator.from_tle(line1, line2, 60.0)
    prop2.add_event_detector(TimeEvent(prop2.epoch + 30.0, "halfway"))
    par_propagate_to([prop2], prop2.epoch + 60.0)


def test_par_propagate_to_numerical_orbit():
    """Test parallel propagation of NumericalOrbitPropagator"""
    epoch = Epoch.from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    target = epoch + 3600.0  # 1 hour later

    # Create multiple orbit propagators with different initial conditions
    states = [
        np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7600.0, 0.0]),
        np.array([R_EARTH + 600e3, 0.0, 0.0, 0.0, 7400.0, 0.0]),
        np.array([R_EARTH + 400e3, 0.0, 0.0, 0.0, 7800.0, 0.0]),
    ]

    propagators = [
        NumericalOrbitPropagator(
            epoch,
            state,
            NumericalPropagationConfig.default(),
            ForceModelConfig.earth_gravity(),
        )
        for state in states
    ]

    # Propagate in parallel
    par_propagate_to(propagators, target)

    # Verify all propagators reached target epoch
    for prop in propagators:
        assert prop.current_epoch() == target

    # Verify states are different (they had different initial conditions)
    state0 = propagators[0].current_state()
    state1 = propagators[1].current_state()
    state2 = propagators[2].current_state()

    assert abs(state0[0] - state1[0]) > 1e-3
    assert abs(state0[0] - state2[0]) > 1e-3
    assert abs(state1[0] - state2[0]) > 1e-3


def test_par_propagate_to_numerical_orbit_matches_sequential():
    """Test that parallel propagation gives same results as sequential for orbit propagators"""
    epoch = Epoch.from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    target = epoch + 1800.0  # 30 minutes

    states = [
        np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7600.0, 0.0]),
        np.array([R_EARTH + 600e3, 0.0, 0.0, 0.0, 7400.0, 0.0]),
    ]

    # Create propagators for parallel test
    parallel_props = [
        NumericalOrbitPropagator(
            epoch,
            state.copy(),
            NumericalPropagationConfig.default(),
            ForceModelConfig.earth_gravity(),
        )
        for state in states
    ]

    # Create propagators for sequential test
    sequential_props = [
        NumericalOrbitPropagator(
            epoch,
            state.copy(),
            NumericalPropagationConfig.default(),
            ForceModelConfig.earth_gravity(),
        )
        for state in states
    ]

    # Propagate in parallel
    par_propagate_to(parallel_props, target)

    # Propagate sequentially
    for prop in sequential_props:
        prop.propagate_to(target)

    # Results should be identical
    for i in range(len(parallel_props)):
        assert parallel_props[i].current_epoch() == sequential_props[i].current_epoch()

        parallel_state = parallel_props[i].current_state()
        sequential_state = sequential_props[i].current_state()

        for j in range(6):
            assert abs(parallel_state[j] - sequential_state[j]) < 1e-6, (
                f"State element {j} differs: parallel={parallel_state[j]}, "
                f"sequential={sequential_state[j]}"
            )


def test_par_propagate_to_numerical_orbit_with_events():
    """Test event detection in parallel NumericalOrbitPropagator propagation"""
    epoch = Epoch.from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    state = np.array([R_EARTH + 500e3, 0.0, 0.0, 0.0, 7600.0, 0.0])

    # Create multiple orbit propagators
    propagators = [
        NumericalOrbitPropagator(
            epoch,
            state.copy(),
            NumericalPropagationConfig.default(),
            ForceModelConfig.earth_gravity(),
        )
        for _ in range(3)
    ]

    # Add time events to each propagator at different times
    for i, prop in enumerate(propagators):
        event = TimeEvent(epoch + 600.0 * (i + 1), f"OrbitEvent_{i}")
        prop.add_event_detector(event)

    # Propagate in parallel
    target = epoch + 2400.0
    par_propagate_to(propagators, target)

    # Verify all events were detected
    for i, prop in enumerate(propagators):
        event_log = prop.event_log()
        assert len(event_log) == 1, (
            f"Propagator {i} should have 1 event, got {len(event_log)}"
        )
        assert f"OrbitEvent_{i}" in event_log[0].name, (
            f"Event name should contain OrbitEvent_{i}"
        )


def _precompute_propagator(epoch, table=None):
    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)
    force_config = ForceModelConfig.earth_gravity()
    force_config.precompute = PrecomputeConfig(frame_rotation_step=600.0, table=table)
    config = NumericalPropagationConfig(
        IntegrationMethod.RK4,
        IntegratorConfig.fixed_step(30.0),
        VariationalConfig(),
    )
    return NumericalOrbitPropagator(epoch, state, config, force_config, None)


def test_par_propagate_to_user_table_shared_outside_call():
    """A propagator built on a user table outside the call reads the table the
    member on that table extended, and every propagator matches a private
    serial twin"""
    t0 = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    target = t0 + 3600.0
    table = PrecomputeTable()
    outside = _precompute_propagator(t0, table)
    props = [_precompute_propagator(t0), _precompute_propagator(t0, table)]
    serial = _precompute_propagator(t0)

    par_propagate_to(props, target)
    outside.propagate_to(target)
    serial.propagate_to(target)

    for prop in [*props, outside]:
        assert prop.current_epoch() == target
        assert np.array_equal(prop.current_state(), serial.current_state())


def test_par_propagate_to_precompute_matches_serial():
    """Shared precomputed inputs give the same states as serial propagation"""
    t0 = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    target = t0 + 43200.0
    parallel_props = [_precompute_propagator(t0 + 3600.0 * i) for i in range(8)]
    serial_props = [_precompute_propagator(t0 + 3600.0 * i) for i in range(8)]

    par_propagate_to(parallel_props, target)
    for prop in serial_props:
        prop.propagate_to(target)

    for par, ser in zip(parallel_props, serial_props):
        assert par.current_epoch() == target
        assert ser.current_epoch() == target
        assert np.array_equal(par.current_state(), ser.current_state())


def test_par_propagate_to_terminated_propagator_not_shared():
    """A propagator stopped by a terminal event stays where it stopped while
    the others share tables and match serial propagation"""
    t0 = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    target = t0 + 7200.0

    stopped = _precompute_propagator(t0)
    stopped.add_event_detector(TimeEvent(t0 + 600.0, "Stop").set_terminal())
    stopped.propagate_to(t0 + 1200.0)
    assert stopped.terminated()
    stopped_epoch = stopped.current_epoch()
    stopped_state = stopped.current_state()

    props = [
        stopped,
        _precompute_propagator(t0 + 3600.0),
        _precompute_propagator(t0 + 3600.0),
    ]
    serial = _precompute_propagator(t0 + 3600.0)

    par_propagate_to(props, target)
    serial.propagate_to(target)

    assert props[0].current_epoch() == stopped_epoch
    assert np.array_equal(props[0].current_state(), stopped_state)
    for prop in props[1:]:
        assert prop.current_epoch() == target
        assert np.array_equal(prop.current_state(), serial.current_state())


def test_par_propagate_to_precompute_mixed_directions_matches_serial():
    """Members that start before the first one or propagate backward widen the
    shared span and match serial propagation"""
    t0 = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    target = t0 + 3600.0
    offsets = [1800.0, 0.0, 7200.0]
    parallel_props = [_precompute_propagator(t0 + dt) for dt in offsets]
    serial_props = [_precompute_propagator(t0 + dt) for dt in offsets]

    par_propagate_to(parallel_props, target)
    for prop in serial_props:
        prop.propagate_to(target)

    for par, ser in zip(parallel_props, serial_props):
        assert par.current_epoch() == target
        assert np.array_equal(par.current_state(), ser.current_state())


def test_par_propagate_to_short_cadence_matches_serial():
    """Repeated parallel propagation in 1 s increments, shorter than the
    table step, matches serial propagation"""
    t0 = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    first = t0 + 1000.0
    parallel_props = [_precompute_propagator(t0 + 60.0 * i) for i in range(3)]
    serial_props = [_precompute_propagator(t0 + 60.0 * i) for i in range(3)]
    targets = [first + float(i) for i in range(61)]

    for target in targets:
        par_propagate_to(parallel_props, target)
    for prop in serial_props:
        for target in targets:
            prop.propagate_to(target)

    for par, ser in zip(parallel_props, serial_props):
        assert par.current_epoch() == targets[-1]
        assert np.array_equal(par.current_state(), ser.current_state())


def _third_body_propagator(epoch, bodies):
    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)
    force_config = ForceModelConfig.earth_gravity()
    force_config.third_body = bodies
    force_config.precompute = PrecomputeConfig()
    config = NumericalPropagationConfig(
        IntegrationMethod.RK4,
        IntegratorConfig.fixed_step(30.0),
        VariationalConfig(),
    )
    return NumericalOrbitPropagator(epoch, state, config, force_config, None)


def test_par_propagate_to_precompute_distinct_models_matches_serial(naif_cache_setup):
    """Sun-only and Sun+Moon propagators sharing tables in parallel match
    serial propagation exactly"""
    t0 = Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem.UTC)
    target = t0 + 7200.0
    members = [
        (0.0, [ThirdBody.SUN]),
        (600.0, [ThirdBody.SUN, ThirdBody.MOON]),
        (1200.0, [ThirdBody.SUN]),
        (1800.0, [ThirdBody.SUN, ThirdBody.MOON]),
    ]
    parallel_props = [_third_body_propagator(t0 + dt, b) for dt, b in members]
    serial_props = [_third_body_propagator(t0 + dt, b) for dt, b in members]

    par_propagate_to(parallel_props, target)
    for prop in serial_props:
        prop.propagate_to(target)

    for par, ser in zip(parallel_props, serial_props):
        assert par.current_epoch() == target
        assert ser.current_epoch() == target
        assert np.array_equal(par.current_state(), ser.current_state())


def test_par_propagate_to_precompute_spans_per_needs(naif_cache_setup):
    """A Sun member inside de440s coverage and a rotation-only member whose
    span reaches past it (de440s ends on 2150-01-22) share one table, and the
    Sun store covers only the Sun member's span"""
    target = Epoch.from_datetime(2150, 1, 21, 0, 0, 0.0, 0.0, TimeSystem.UTC)

    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)
    force_config = ForceModelConfig.earth_gravity()
    force_config.third_body = [ThirdBody.SUN]
    force_config.precompute = PrecomputeConfig(frame_rotation_step=None)
    config = NumericalPropagationConfig(
        IntegrationMethod.RK4,
        IntegratorConfig.fixed_step(30.0),
        VariationalConfig(),
    )

    def build():
        sun = NumericalOrbitPropagator(
            target - 3600.0, state, config, force_config, None
        )
        return [sun, _precompute_propagator(target + 3.0 * 86400.0)]

    parallel_props = build()
    serial_props = build()

    par_propagate_to(parallel_props, target)
    for prop in serial_props:
        prop.propagate_to(target)

    for par, ser in zip(parallel_props, serial_props):
        assert par.current_epoch() == target
        assert np.array_equal(par.current_state(), ser.current_state())


def test_par_propagate_to_precompute_table_error_propagates(naif_cache_setup):
    """A shared table that cannot be built raises before any propagator
    advances (de440s ends on 2150-01-22)"""
    t0 = Epoch.from_datetime(2150, 1, 21, 0, 0, 0.0, 0.0, TimeSystem.UTC)
    oe = np.array([R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0])
    state = state_koe_to_eci(oe, AngleFormat.DEGREES)
    force_config = ForceModelConfig.earth_gravity()
    force_config.third_body = [ThirdBody.SUN]
    force_config.precompute = PrecomputeConfig()
    config = NumericalPropagationConfig(
        IntegrationMethod.RK4,
        IntegratorConfig.fixed_step(30.0),
        VariationalConfig(),
    )
    props = [
        NumericalOrbitPropagator(t0, state, config, force_config, None)
        for _ in range(2)
    ]

    with pytest.raises(BraheError):
        par_propagate_to(props, t0 + 2.0 * 86400.0)
    for prop in props:
        assert prop.current_epoch() == t0
