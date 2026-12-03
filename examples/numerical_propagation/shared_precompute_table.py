# /// script
# dependencies = ["brahe", "numpy"]
# ///
"""
Share one precomputed table across propagators and across force models.
"""

import numpy as np

import brahe as bh

bh.initialize_eop()

epoch = bh.Epoch.from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, bh.TimeSystem.UTC)
target = epoch + 6 * 3600.0
prop_config = bh.NumericalPropagationConfig(
    bh.IntegrationMethod.RK4,
    bh.IntegratorConfig.fixed_step(30.0),
    bh.VariationalConfig(),
)
gravity = bh.GravityConfiguration(
    degree=20, order=20, model_type=bh.GravityModelType.EGM2008_120
)


def force_model(third_body, precompute):
    return bh.ForceModelConfig(
        gravity=gravity, third_body=third_body, precompute=precompute
    )


def propagator(altitude, force_config):
    oe = np.array([bh.R_EARTH + altitude, 0.001, 97.8, 15.0, 30.0, 45.0])
    state = bh.state_koe_to_eci(oe, bh.AngleFormat.DEGREES)
    return bh.NumericalOrbitPropagator(epoch, state, prop_config, force_config, None)


def table_config(table=None):
    return bh.PrecomputeConfig(
        frame_rotation_step=600.0,
        ephemeris_step=60.0,
        cache_space_weather=False,
        table=table,
    )


def position_difference(a, b):
    return np.linalg.norm(a.current_state()[:3] - b.current_state()[:3])


# Every propagator built from this configuration reads and extends one table
table = bh.PrecomputeTable()
shared = table_config(table)

altitudes = [500e3, 550e3, 600e3]
sun_only = [propagator(h, force_model([bh.ThirdBody.SUN], shared)) for h in altitudes]
sun_only_private = [
    propagator(h, force_model([bh.ThirdBody.SUN], table_config())) for h in altitudes
]
for shared_prop, private_prop in zip(sun_only, sun_only_private):
    shared_prop.propagate_to(target)
    private_prop.propagate_to(target)
    difference = position_difference(shared_prop, private_prop)
    print(f"Shared vs private table, Sun only: {difference:.1e} m")
    assert difference == 0.0

# A Sun and Moon model reuses the Sun nodes already in the table and adds the Moon
sun_moon_third_body = [bh.ThirdBody.SUN, bh.ThirdBody.MOON]
sun_moon = propagator(500e3, force_model(sun_moon_third_body, shared))
sun_moon_private = propagator(500e3, force_model(sun_moon_third_body, table_config()))
sun_moon.propagate_to(target)
sun_moon_private.propagate_to(target)
difference = position_difference(sun_moon, sun_moon_private)
print(f"Shared vs private table, Sun and Moon: {difference:.1e} m")
assert difference == 0.0

# par_propagate_to makes members without a shared table adopt one common table
constellation = [
    propagator(h, force_model(sun_moon_third_body, table_config())) for h in altitudes
]
bh.par_propagate_to(constellation, target)
for prop in constellation:
    assert prop.current_epoch() == target
print(f"Propagated {len(constellation)} propagators with an adopted table")

# After changing EOP data, space-weather data, or loaded kernels, drop every node
# so the next propagation recomputes them
table.clear()
rerun = propagator(500e3, force_model(sun_moon_third_body, shared))
rerun.propagate_to(target)
difference = position_difference(rerun, sun_moon_private)
print(f"After clear(): {difference:.1e} m")
assert difference == 0.0
