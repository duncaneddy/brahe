/*!
 * Precomputed time-only inputs for the numerical orbit propagator.
 *
 * Tables are sampled on an absolute-epoch grid anchored at J2000 TT, so the
 * node at index `k` is always at `anchor + k * step` regardless of the
 * propagation start epoch. Tables hold only the nodes their interpolation
 * method reads for requested spans and extend contiguously in place.
 */

use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nalgebra::{SVector, Vector3};
use rayon::prelude::*;

use crate::earth_models::SpaceWeatherLookup;
use crate::frames::{bias_precession_nutation, earth_rotation, polar_motion};
use crate::math::SMatrix3;
use crate::math::interpolation::{InterpolationMethod, interpolate_hermite_cubic_svector6};
use crate::orbit_dynamics::ephemerides::{moon_position, sun_position};
use crate::orbit_dynamics::third_body::{
    third_body_position, third_body_position_geocentric, third_body_position_velocity,
    third_body_velocity_geocentric,
};
use crate::propagators::{
    AtmosphericModel, CentralBody, EclipseModel, EphemerisSource, ForceModelConfig,
    FrameTransformationModel, GravityConfiguration, ThirdBody,
};
use crate::space_weather::{
    FileSpaceWeatherProvider, get_global_ap_all, get_global_ap_daily, get_global_f107_obs_avg81,
    get_global_f107_observed,
};
use crate::spice::registry::ensure_bodies_loadable;
use crate::spice::{
    SPICEKernel, moon_position_spice, moon_velocity_spice, spk_acceleration, spk_position,
    spk_state, spk_velocity, sun_position_spice, sun_velocity_spice,
};
use crate::time::{Epoch, TimeSystem};
use crate::utils::errors::BraheError;
use crate::utils::threading::get_thread_pool;

/// Epoch of node index zero for every precomputed grid (J2000, TT).
pub(crate) fn grid_anchor() -> Epoch {
    Epoch::from_jd(2451545.0, TimeSystem::TT)
}

/// Next [`RotationStore::lineage`].
static NEXT_ROTATION_LINEAGE: AtomicU64 = AtomicU64::new(0);

/// Tolerance, in grid steps, within which an epoch offset snaps to the nearest node.
const NODE_SNAP_TOLERANCE: f64 = 1e-9;

/// Inclusive range of grid node indices on a uniform step.
///
/// The range is empty when `k_min > k_max`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct NodeRange {
    /// Grid spacing in seconds.
    pub(crate) step: f64,
    /// First node index.
    pub(crate) k_min: i64,
    /// Last node index (inclusive).
    pub(crate) k_max: i64,
}

impl NodeRange {
    /// Node range whose nodes bracket the span between two epochs.
    ///
    /// The epochs may be given in either order.
    ///
    /// # Arguments
    /// - `step`: Grid spacing in seconds
    /// - `start`: One end of the span
    /// - `end`: The other end of the span
    ///
    /// # Returns
    /// - `NodeRange`: Nodes `floor(x_first)` through `floor(x_last) + 1`, where `x` is the
    ///   epoch offset from the grid anchor in units of `step`
    pub(crate) fn bracketing(step: f64, start: Epoch, end: Epoch) -> NodeRange {
        let (first, last) = if end < start {
            (end, start)
        } else {
            (start, end)
        };
        let (k_first, _) = Self::locate(step, first);
        let (k_last, _) = Self::locate(step, last);
        NodeRange {
            step,
            k_min: k_first,
            k_max: k_last + 1,
        }
    }

    /// Epoch of node `k`.
    ///
    /// # Arguments
    /// - `k`: Node index
    ///
    /// # Returns
    /// - `Epoch`: `anchor + k * step`
    pub(crate) fn epoch(&self, k: i64) -> Epoch {
        grid_anchor() + k as f64 * self.step
    }

    /// Interval index and fractional position of an epoch.
    ///
    /// # Arguments
    /// - `step`: Grid spacing in seconds
    /// - `epoch`: Epoch to locate
    ///
    /// # Returns
    /// - `(i64, f64)`: Index `k = floor(x)` and fraction `s = x - k` in `[0, 1)`, where `x` is
    ///   the epoch offset from the grid anchor in steps, snapped to the nearest integer when
    ///   within `1e-9` steps so node epochs return `s = 0` exactly
    pub(crate) fn locate(step: f64, epoch: Epoch) -> (i64, f64) {
        let mut x = (epoch - grid_anchor()) / step;
        let nearest = x.round();
        if (x - nearest).abs() <= NODE_SNAP_TOLERANCE {
            x = nearest;
        }
        let k = x.floor();
        (k as i64, x - k)
    }

    fn contains(&self, other: &NodeRange) -> bool {
        self.k_min <= other.k_min && other.k_max <= self.k_max
    }
}

fn lerp(a: &SMatrix3, b: &SMatrix3, s: f64) -> SMatrix3 {
    a + (b - a) * s
}

/// Interpolation method of a table and the grid nodes it reads around a
/// query epoch.
///
/// A query at grid offset `x = k + s` (`k = floor(x)`, `s` in `[0, 1)`)
/// reads nodes `k` and `k + 1` for `Linear`, `HermiteCubic` and
/// `HermiteQuintic`. `Lagrange { degree: d }` reads the `d + 1` nodes centred
/// on the query: `k - (d - 1) / 2 ..= k + (d + 1) / 2` for odd `d`, and for
/// even `d` the `d + 1` nodes centred on the nearest node, `k` when
/// `s <= 0.5` and `k + 1` otherwise.
///
/// Lagrange values use the barycentric formula on the uniform node offsets
/// `0..=d`, whose weights `(-1)^j * C(d, j)` depend only on the degree. They
/// are computed once here, so a lookup costs `d + 1` divisions and no
/// allocation, where the general
/// [`interpolate_lagrange_svector`](crate::math::interpolation::interpolate_lagrange_svector)
/// allocates and recomputes the weights on every call.
#[derive(Debug, Clone)]
pub(crate) struct GridInterpolator {
    method: InterpolationMethod,
    weights: Vec<f64>,
}

impl GridInterpolator {
    /// Create an interpolator.
    ///
    /// # Arguments
    /// - `method`: Interpolation method
    ///
    /// # Returns
    /// - `GridInterpolator`: Interpolator reading nodes as `method` prescribes
    pub(crate) fn new(method: InterpolationMethod) -> Self {
        let weights = match method {
            InterpolationMethod::Lagrange { degree } => {
                let mut weights = Vec::with_capacity(degree + 1);
                let mut w = 1.0;
                for j in 0..=degree {
                    if j > 0 {
                        w = -w * (degree - j + 1) as f64 / j as f64;
                    }
                    weights.push(w);
                }
                weights
            }
            _ => Vec::new(),
        };
        GridInterpolator { method, weights }
    }

    /// Interpolation method.
    pub(crate) fn method(&self) -> InterpolationMethod {
        self.method
    }

    /// Node offsets `(lo, hi)` from `k = floor(x)` that a query anywhere in
    /// `[k, k + 1)` may read.
    fn reach(&self) -> (i64, i64) {
        match self.method {
            InterpolationMethod::Lagrange { degree } => {
                let d = degree as i64;
                if d % 2 == 1 {
                    (-(d - 1) / 2, (d + 1) / 2)
                } else {
                    (-d / 2, d / 2 + 1)
                }
            }
            _ => (0, 1),
        }
    }

    /// First of the `degree + 1` nodes a `Lagrange { degree }` query at
    /// `k + s` reads.
    fn lagrange_first(degree: usize, k: i64, s: f64) -> i64 {
        let d = degree as i64;
        if d % 2 == 1 {
            k - (d - 1) / 2
        } else if s > 0.5 {
            k + 1 - d / 2
        } else {
            k - d / 2
        }
    }

    /// Nodes every query between two epochs reads.
    ///
    /// # Arguments
    /// - `step`: Grid spacing in seconds
    /// - `start`: One end of the span
    /// - `end`: The other end of the span
    ///
    /// # Returns
    /// - `NodeRange`: [`NodeRange::bracketing`] widened by the interpolator's reach
    pub(crate) fn span(&self, step: f64, start: Epoch, end: Epoch) -> NodeRange {
        let (lo, hi) = self.reach();
        let bracket = NodeRange::bracketing(step, start, end);
        NodeRange {
            step,
            k_min: bracket.k_min + lo,
            k_max: bracket.k_max - 1 + hi,
        }
    }

    /// Barycentric Lagrange terms `w_j / (u - j)` for a query at offset `u`
    /// from the first node, with `u` not a node offset.
    fn lagrange_terms(&self, u: f64) -> impl Iterator<Item = f64> + '_ {
        self.weights
            .iter()
            .enumerate()
            .map(move |(j, w)| w / (u - j as f64))
    }
}

/// Evaluate `f` at every node of `range` in parallel on the brahe thread pool.
///
/// # Arguments
/// - `range`: Nodes to evaluate
/// - `f`: Function of the node epoch
///
/// # Returns
/// - `Vec<T>`: Values in node index order
///
/// # Examples
///
/// ```ignore
/// let range = NodeRange::bracketing(60.0, epoch, epoch + 3600.0);
/// let bpn: Vec<SMatrix3> = compute_parallel(range, bias_precession_nutation);
/// ```
fn compute_parallel<T: Send>(range: NodeRange, f: impl Fn(Epoch) -> T + Sync) -> Vec<T> {
    get_thread_pool().install(|| {
        (range.k_min..=range.k_max)
            .into_par_iter()
            .map(|k| f(range.epoch(k)))
            .collect()
    })
}

/// Contiguous run of node values on a uniform grid, from node `k_min` to
/// `k_min + nodes.len() - 1`.
#[derive(Debug, Clone)]
struct NodeStore<T> {
    step: f64,
    k_min: i64,
    nodes: VecDeque<T>,
}

impl<T> NodeStore<T> {
    fn new(step: f64) -> Self {
        NodeStore {
            step,
            k_min: 0,
            nodes: VecDeque::new(),
        }
    }

    /// Node range currently held, or `None` when empty.
    fn coverage(&self) -> Option<NodeRange> {
        if self.nodes.is_empty() {
            None
        } else {
            Some(NodeRange {
                step: self.step,
                k_min: self.k_min,
                k_max: self.k_min + self.nodes.len() as i64 - 1,
            })
        }
    }

    /// Whether the store holds every node of a range.
    ///
    /// # Arguments
    /// - `need`: Node range to check
    ///
    /// # Returns
    /// - `bool`: `true` when every node of `need` is held
    fn holds(&self, need: NodeRange) -> bool {
        self.coverage().is_some_and(|cov| cov.contains(&need))
    }

    /// Whether the store holds every node another store holds.
    ///
    /// # Arguments
    /// - `other`: Store on the same grid
    ///
    /// # Returns
    /// - `bool`: `true` when `other` holds no node outside this store's coverage
    fn contains(&self, other: &NodeStore<T>) -> bool {
        other.coverage().is_none_or(|cov| self.holds(cov))
    }

    /// Whether the coverages of two stores overlap or are adjacent.
    ///
    /// # Arguments
    /// - `other`: Store on the same grid
    ///
    /// # Returns
    /// - `bool`: `true` when both hold nodes and their union is contiguous
    fn touches(&self, other: &NodeStore<T>) -> bool {
        match (self.coverage(), other.coverage()) {
            (Some(a), Some(b)) => b.k_min <= a.k_max + 1 && a.k_min <= b.k_max + 1,
            _ => false,
        }
    }

    /// Position in the store of node `first`, when nodes `first` through
    /// `first + n - 1` are all held.
    ///
    /// # Arguments
    /// - `first`: Index of the first node
    /// - `n`: Number of nodes
    ///
    /// # Returns
    /// - `Option<usize>`: Position of node `first` in `nodes`, or `None` when any of the nodes
    ///   is not held
    fn window(&self, first: i64, n: usize) -> Option<usize> {
        let i = first.checked_sub(self.k_min)?;
        if i < 0 || i as usize + n > self.nodes.len() {
            return None;
        }
        Some(i as usize)
    }

    /// Extend the store to cover `need`, computing only missing nodes.
    ///
    /// Missing nodes are appended or prepended in place. When `need` is disjoint
    /// from the current coverage, the nodes in the gap are computed too and the
    /// store stays contiguous, provided the gap is no longer than the current
    /// coverage (both in nodes). A larger gap replaces the contents.
    ///
    /// # Arguments
    /// - `need`: Node range that must be held after the call
    /// - `compute`: Values of the nodes of a range, in node index order
    ///
    /// # Returns
    /// - `Result<(), E>`: The first error from `compute`; the store then holds the nodes
    ///   computed before it
    fn ensure<E>(
        &mut self,
        need: NodeRange,
        mut compute: impl FnMut(NodeRange) -> Result<Vec<T>, E>,
    ) -> Result<(), E> {
        let Some(cov) = self.coverage() else {
            return self.replace(need, compute);
        };
        let len = self.nodes.len() as i64;
        if need.k_min - cov.k_max - 1 > len || cov.k_min - need.k_max - 1 > len {
            return self.replace(need, compute);
        }
        if need.k_max > cov.k_max {
            let new = compute(NodeRange {
                step: self.step,
                k_min: cov.k_max + 1,
                k_max: need.k_max,
            })?;
            self.nodes.extend(new);
        }
        if need.k_min < cov.k_min {
            let new = compute(NodeRange {
                step: self.step,
                k_min: need.k_min,
                k_max: cov.k_min - 1,
            })?;
            for node in new.into_iter().rev() {
                self.nodes.push_front(node);
            }
            self.k_min = need.k_min;
        }
        Ok(())
    }

    fn replace<E>(
        &mut self,
        need: NodeRange,
        compute: impl FnOnce(NodeRange) -> Result<Vec<T>, E>,
    ) -> Result<(), E> {
        let new = compute(need)?;
        self.nodes = new.into();
        self.k_min = need.k_min;
        Ok(())
    }

    /// Nodes `k` and `k + 1` bracketing an epoch and its fraction `s` between them.
    ///
    /// # Arguments
    /// - `epoch`: Epoch to locate
    ///
    /// # Returns
    /// - `Option<(&T, &T, f64)>`: Node `k`, node `k + 1` and `s` in `[0, 1)`, or `None` when
    ///   either node is not held
    fn bracket(&self, epoch: Epoch) -> Option<(&T, &T, f64)> {
        let (k, s) = NodeRange::locate(self.step, epoch);
        let i = k.checked_sub(self.k_min)?;
        if i < 0 {
            return None;
        }
        let i = i as usize;
        Some((self.nodes.get(i)?, self.nodes.get(i + 1)?, s))
    }
}

impl<T: Clone> NodeStore<T> {
    /// Add the nodes of another store on the same grid that this store lacks.
    ///
    /// The coverages must overlap or be adjacent ([`NodeStore::touches`]), so
    /// the store stays contiguous.
    ///
    /// # Arguments
    /// - `other`: Store on the same grid
    fn merge(&mut self, other: &NodeStore<T>) {
        let (Some(cov), Some(other_cov)) = (self.coverage(), other.coverage()) else {
            return;
        };
        if other_cov.k_max > cov.k_max {
            let skip = (cov.k_max + 1 - other_cov.k_min) as usize;
            self.nodes.extend(other.nodes.iter().skip(skip).cloned());
        }
        if other_cov.k_min < cov.k_min {
            let n = (cov.k_min - other_cov.k_min) as usize;
            for node in other.nodes.iter().take(n).rev() {
                self.nodes.push_front(node.clone());
            }
            self.k_min = other_cov.k_min;
        }
    }
}

/// Bias-precession-nutation and polar-motion matrices at nodes of the absolute
/// grid. Earth rotation angle is always evaluated exactly at the query epoch.
///
/// The store holds node values only. A reader supplies the [`GridInterpolator`]
/// and so decides how the matrices are interpolated: elementwise with `Linear`
/// or `Lagrange { degree }`.
#[derive(Debug, Clone)]
pub(crate) struct RotationStore {
    store: NodeStore<(SMatrix3, SMatrix3)>,
    lineage: u64,
    #[cfg(test)]
    pub(crate) nodes_computed: usize,
}

impl RotationStore {
    /// Create an empty store.
    ///
    /// # Arguments
    /// - `step`: Grid spacing in seconds
    pub(crate) fn new(step: f64) -> Self {
        RotationStore {
            store: NodeStore::new(step),
            lineage: NEXT_ROTATION_LINEAGE.fetch_add(1, Ordering::Relaxed),
            #[cfg(test)]
            nodes_computed: 0,
        }
    }

    /// Grid spacing in seconds.
    pub(crate) fn step(&self) -> f64 {
        self.store.step
    }

    /// Identity shared by a store and its copies.
    ///
    /// Each [`RotationStore::new`] store gets a new lineage; clones keep it.
    /// Stores of one lineage hold equal values at every node they share.
    pub(crate) fn lineage(&self) -> u64 {
        self.lineage
    }

    /// Node range currently held, or `None` when empty.
    #[cfg(test)]
    pub(crate) fn coverage(&self) -> Option<NodeRange> {
        self.store.coverage()
    }

    /// Whether the store holds every node of a range.
    ///
    /// # Arguments
    /// - `need`: Node range to check
    ///
    /// # Returns
    /// - `bool`: `true` when every node of `need` is held
    pub(crate) fn holds(&self, need: NodeRange) -> bool {
        self.store.holds(need)
    }

    /// Extend the store to cover `need`, computing only missing nodes.
    ///
    /// Missing nodes are appended or prepended in place. When `need` is disjoint
    /// from the current coverage, the nodes in the gap are computed too and the
    /// store stays contiguous, provided the gap is no longer than the current
    /// coverage (both in nodes). A larger gap replaces the contents.
    ///
    /// # Arguments
    /// - `need`: Node range that must be held after the call
    pub(crate) fn ensure(&mut self, need: NodeRange) {
        let Ok(()) = self.store.ensure(need, |range| {
            #[cfg(test)]
            {
                self.nodes_computed += (range.k_max - range.k_min + 1) as usize;
            }
            Ok::<_, Infallible>(compute_parallel(range, |e| {
                (bias_precession_nutation(e), polar_motion(e))
            }))
        });
    }

    /// GCRF to ITRF rotation at an epoch.
    ///
    /// # Arguments
    /// - `interp`: Interpolation of the node matrices; `Linear` or `Lagrange { degree }`, any
    ///   other method interpolates linearly
    /// - `epoch`: Epoch to evaluate
    ///
    /// # Returns
    /// - `Option<SMatrix3>`: `PM * ERA(epoch) * BPN`, with `PM` and `BPN` interpolated, or
    ///   `None` when a node the interpolation reads is not held
    pub(crate) fn rotation(&self, interp: &GridInterpolator, epoch: Epoch) -> Option<SMatrix3> {
        let InterpolationMethod::Lagrange { degree } = interp.method else {
            let ((bpn0, pm0), (bpn1, pm1), s) = self.store.bracket(epoch)?;
            return Some(lerp(pm0, pm1, s) * earth_rotation(epoch) * lerp(bpn0, bpn1, s));
        };
        let (k, s) = NodeRange::locate(self.store.step, epoch);
        let first = GridInterpolator::lagrange_first(degree, k, s);
        let i = self.store.window(first, degree + 1)?;
        let nodes = &self.store.nodes;
        if s == 0.0 {
            let (bpn, pm) = &nodes[i + (k - first) as usize];
            return Some(pm * earth_rotation(epoch) * bpn);
        }
        let u = (k - first) as f64 + s;
        let mut bpn = SMatrix3::zeros();
        let mut pm = SMatrix3::zeros();
        let mut den = 0.0;
        for (j, c) in interp.lagrange_terms(u).enumerate() {
            let (bpn_j, pm_j) = &nodes[i + j];
            bpn += bpn_j * c;
            pm += pm_j * c;
            den += c;
        }
        Some((pm / den) * earth_rotation(epoch) * (bpn / den))
    }
}

/// Resolve the Sun and Moon ECI positions from an ephemeris source.
///
/// Mirrors the third-body block's resolution: [`EphemerisSource::LowPrecision`]
/// uses the analytic geocentric ephemerides; a SPICE source resolves through
/// the kernel it names (`sun_position_spice`/`moon_position_spice`, which
/// auto-load the kernel).
///
/// # Arguments
/// - `source`: Ephemeris source for both bodies
/// - `epoch`: Epoch to evaluate
///
/// # Returns
/// - `Result<(Vector3<f64>, Vector3<f64>), BraheError>`: `(r_sun_eci, r_moon_eci)` in meters
///
/// # Examples
///
/// ```ignore
/// let (r_sun, r_moon) = resolve_sun_moon_eci(EphemerisSource::DE440s, epoch)?;
/// ```
pub(crate) fn resolve_sun_moon_eci(
    source: EphemerisSource,
    epoch: Epoch,
) -> Result<(Vector3<f64>, Vector3<f64>), BraheError> {
    match source {
        EphemerisSource::LowPrecision => Ok((sun_position(epoch), moon_position(epoch))),
        spice_source => {
            let kernel = SPICEKernel::try_from(spice_source)?;
            Ok((
                sun_position_spice(epoch, kernel)?,
                moon_position_spice(epoch, kernel)?,
            ))
        }
    }
}

/// Force-model site an ephemeris channel feeds.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ChannelRole {
    /// Third-body entry at this index of [`ForceModelConfig::third_body`].
    ThirdBody(usize),
    /// Sun and Moon positions for the tidal corrections.
    TideSunMoon,
    /// Sun position for solar radiation pressure about a non-Earth central body.
    SrpSun,
    /// Solar-radiation-pressure occulter at this index of `occulting_bodies`.
    Occulter(usize),
    /// State of the attributed drag body relative to the central body.
    DragBody,
}

/// Ephemeris query whose values an ephemeris channel tabulates.
///
/// Each variant evaluates the function the dynamics call when no table is
/// present, so node values equal the untabulated values bit for bit.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ChannelQuery {
    /// Geocentric position of the Sun, the Moon, a planet or a planetary-system
    /// barycenter, as resolved by `accel_third_body`.
    GeocentricThirdBody {
        body: ThirdBody,
        source: EphemerisSource,
    },
    /// Position of a perturber relative to a central body, as resolved by
    /// `accel_third_body_for_body`.
    ThirdBodyPosition {
        central: CentralBody,
        body: ThirdBody,
        source: EphemerisSource,
    },
    /// Geocentric Sun position followed by the geocentric Moon position.
    SunMoon { source: EphemerisSource },
    /// Position of NAIF body `target` relative to `center` across the loaded kernels.
    SpkPosition { target: i32, center: i32 },
    /// State of NAIF body `target` relative to `center` across the loaded kernels.
    SpkState { target: i32, center: i32 },
}

impl ChannelQuery {
    /// Number of values the query returns.
    ///
    /// # Returns
    /// - `usize`: 6 for `SunMoon` and `SpkState`, 3 otherwise
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let query = ChannelQuery::SunMoon { source: EphemerisSource::DE440s };
    /// assert_eq!(query.dim(), 6);
    /// ```
    pub(crate) fn dim(&self) -> usize {
        match self {
            ChannelQuery::SunMoon { .. } | ChannelQuery::SpkState { .. } => 6,
            ChannelQuery::GeocentricThirdBody { .. }
            | ChannelQuery::ThirdBodyPosition { .. }
            | ChannelQuery::SpkPosition { .. } => 3,
        }
    }

    /// Load the kernels an SPK query's bodies need, as the dynamics do before
    /// querying the registry.
    ///
    /// Does nothing for the other queries, whose ephemeris functions load
    /// their kernels themselves.
    ///
    /// # Returns
    /// - `Result<(), BraheError>`: The kernel load error, if any
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let query = ChannelQuery::SpkPosition { target: 499, center: 399 };
    /// query.load_kernels()?;
    /// ```
    pub(crate) fn load_kernels(&self) -> Result<(), BraheError> {
        match self {
            ChannelQuery::SpkPosition { target, center }
            | ChannelQuery::SpkState { target, center } => {
                ensure_bodies_loadable(&[*target, *center])
            }
            ChannelQuery::GeocentricThirdBody { .. }
            | ChannelQuery::ThirdBodyPosition { .. }
            | ChannelQuery::SunMoon { .. } => Ok(()),
        }
    }

    /// Evaluate the query at an epoch.
    ///
    /// SPK queries expect [`ChannelQuery::load_kernels`] to have run.
    ///
    /// # Arguments
    /// - `epoch`: Epoch to evaluate
    ///
    /// # Returns
    /// - `Result<Vec<f64>, BraheError>`: [`ChannelQuery::dim`] values; positions in meters,
    ///   velocities in meters per second
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let query = ChannelQuery::GeocentricThirdBody {
    ///     body: ThirdBody::Moon,
    ///     source: EphemerisSource::DE440s,
    /// };
    /// let r_moon = query.evaluate(epoch)?;
    /// assert_eq!(r_moon.len(), query.dim());
    /// ```
    pub(crate) fn evaluate(&self, epoch: Epoch) -> Result<Vec<f64>, BraheError> {
        Ok(match self {
            ChannelQuery::GeocentricThirdBody { body, source } => {
                let (r, _) = third_body_position_geocentric(body, *source, epoch)?;
                r.iter().copied().collect()
            }
            ChannelQuery::ThirdBodyPosition {
                central,
                body,
                source,
            } => third_body_position(central, body, *source, epoch)?
                .iter()
                .copied()
                .collect(),
            ChannelQuery::SunMoon { source } => {
                let (r_sun, r_moon) = resolve_sun_moon_eci(*source, epoch)?;
                r_sun.iter().chain(r_moon.iter()).copied().collect()
            }
            ChannelQuery::SpkPosition { target, center } => spk_position(*target, *center, epoch)?
                .iter()
                .copied()
                .collect(),
            ChannelQuery::SpkState { target, center } => spk_state(*target, *center, epoch)?
                .iter()
                .copied()
                .collect(),
        })
    }

    /// Evaluate the query and its time derivative at an epoch.
    ///
    /// The values equal those of [`ChannelQuery::evaluate`] bit for bit. The
    /// derivatives come from the same ephemeris source: velocities for
    /// position queries, and velocity followed by acceleration for
    /// `SpkState`. SPK queries expect [`ChannelQuery::load_kernels`] to have
    /// run.
    ///
    /// # Arguments
    /// - `epoch`: Epoch to evaluate
    ///
    /// # Returns
    /// - `Result<Vec<f64>, BraheError>`: [`ChannelQuery::dim`] values followed by their
    ///   [`ChannelQuery::dim`] time derivatives; positions in meters, velocities in meters per
    ///   second, accelerations in meters per second squared. Queries with an
    ///   [`EphemerisSource::LowPrecision`] source return an error, as they provide no velocity
    pub(crate) fn evaluate_with_derivative(&self, epoch: Epoch) -> Result<Vec<f64>, BraheError> {
        let (value, derivative): (Vec<f64>, Vec<f64>) = match self {
            ChannelQuery::GeocentricThirdBody { body, source } => {
                let (r, _) = third_body_position_geocentric(body, *source, epoch)?;
                let v = third_body_velocity_geocentric(body, *source, epoch)?;
                (r.iter().copied().collect(), v.iter().copied().collect())
            }
            ChannelQuery::ThirdBodyPosition {
                central,
                body,
                source,
            } => {
                let (r, v) = third_body_position_velocity(central, body, *source, epoch)?;
                (r.iter().copied().collect(), v.iter().copied().collect())
            }
            ChannelQuery::SunMoon { source } => {
                let (r_sun, r_moon) = resolve_sun_moon_eci(*source, epoch)?;
                let kernel = SPICEKernel::try_from(*source)?;
                let v_sun = sun_velocity_spice(epoch, kernel)?;
                let v_moon = moon_velocity_spice(epoch, kernel)?;
                (
                    r_sun.iter().chain(r_moon.iter()).copied().collect(),
                    v_sun.iter().chain(v_moon.iter()).copied().collect(),
                )
            }
            ChannelQuery::SpkPosition { target, center } => (
                spk_position(*target, *center, epoch)?
                    .iter()
                    .copied()
                    .collect(),
                spk_velocity(*target, *center, epoch)?
                    .iter()
                    .copied()
                    .collect(),
            ),
            ChannelQuery::SpkState { target, center } => {
                let x = spk_state(*target, *center, epoch)?;
                let a = spk_acceleration(*target, *center, epoch)?;
                (
                    x.iter().copied().collect(),
                    x.iter().skip(3).chain(a.iter()).copied().collect(),
                )
            }
        };
        let mut node = value;
        node.extend(derivative);
        Ok(node)
    }
}

/// SPICE-backed ephemeris queries a force model makes, in a fixed order.
///
/// Lists the third-body entries in configuration order, then the tidal
/// Sun/Moon positions, the SRP Sun position for a non-Earth central body, the
/// SRP occulters not co-located with the central body (when an eclipse model
/// is set), and the attributed drag-body state when it differs from the
/// central body. Queries with an [`EphemerisSource::LowPrecision`] source are
/// left out. Earth-central point-mass entries for the Sun, the Moon, the
/// planets and the planetary-system barycenters use
/// [`ChannelQuery::GeocentricThirdBody`]; every other third-body entry uses
/// [`ChannelQuery::ThirdBodyPosition`].
///
/// # Arguments
/// - `cfg`: Force model configuration
///
/// # Returns
/// - `Vec<(ChannelRole, ChannelQuery)>`: One entry per tabulated query
///
/// # Examples
///
/// ```ignore
/// let channels = ephemeris_channels(&ForceModelConfig::default());
/// assert_eq!(channels[0].0, ChannelRole::ThirdBody(0));
/// ```
pub(crate) fn ephemeris_channels(cfg: &ForceModelConfig) -> Vec<(ChannelRole, ChannelQuery)> {
    let central = &cfg.central_body;
    let mut channels = Vec::new();

    for (idx, entry) in cfg.third_body.iter().flatten().enumerate() {
        if entry.ephemeris_source == EphemerisSource::LowPrecision {
            continue;
        }
        let geocentric = matches!(central, CentralBody::Earth)
            && matches!(entry.gravity, GravityConfiguration::PointMass)
            && matches!(
                entry.body,
                ThirdBody::Sun
                    | ThirdBody::Moon
                    | ThirdBody::Mercury
                    | ThirdBody::Venus
                    | ThirdBody::Mars
                    | ThirdBody::MarsBarycenter
                    | ThirdBody::Jupiter
                    | ThirdBody::JupiterBarycenter
                    | ThirdBody::Saturn
                    | ThirdBody::SaturnBarycenter
                    | ThirdBody::Uranus
                    | ThirdBody::UranusBarycenter
                    | ThirdBody::Neptune
                    | ThirdBody::NeptuneBarycenter
            );
        let query = if geocentric {
            ChannelQuery::GeocentricThirdBody {
                body: entry.body.clone(),
                source: entry.ephemeris_source,
            }
        } else {
            ChannelQuery::ThirdBodyPosition {
                central: central.clone(),
                body: entry.body.clone(),
                source: entry.ephemeris_source,
            }
        };
        channels.push((ChannelRole::ThirdBody(idx), query));
    }

    if let Some(tides) = &cfg.tides
        && (tides.solid.is_some() || tides.ocean.is_some())
        && tides.ephemeris_source != EphemerisSource::LowPrecision
    {
        channels.push((
            ChannelRole::TideSunMoon,
            ChannelQuery::SunMoon {
                source: tides.ephemeris_source,
            },
        ));
    }

    if let Some(srp) = &cfg.srp {
        if !matches!(central, CentralBody::Earth) {
            channels.push((
                ChannelRole::SrpSun,
                ChannelQuery::SpkPosition {
                    target: 10,
                    center: central.naif_id(),
                },
            ));
        }
        if srp.eclipse_model != EclipseModel::None {
            for (idx, occ) in srp.occulting_bodies.iter().enumerate() {
                if occ.naif_position_id() != central.naif_id() {
                    channels.push((
                        ChannelRole::Occulter(idx),
                        ChannelQuery::SpkPosition {
                            target: occ.naif_position_id(),
                            center: central.naif_id(),
                        },
                    ));
                }
            }
        }
    }

    if let Some(drag) = &cfg.drag
        && let Some(body) = &drag.body
        && body.naif_id() != central.naif_id()
    {
        channels.push((
            ChannelRole::DragBody,
            ChannelQuery::SpkState {
                target: body.naif_id(),
                center: central.naif_id(),
            },
        ));
    }

    channels
}

/// Values of one ephemeris query at nodes of the absolute grid.
///
/// Each node holds the query's [`ChannelQuery::dim`] values, followed by their
/// time derivatives when the store was created with `derivatives`, which a
/// `HermiteCubic` reader needs. The store holds node values only; a reader
/// supplies the [`GridInterpolator`].
#[derive(Debug, Clone)]
pub(crate) struct EphemerisStore {
    store: NodeStore<Box<[f64]>>,
    query: ChannelQuery,
    derivatives: bool,
    #[cfg(test)]
    pub(crate) nodes_computed: usize,
}

impl EphemerisStore {
    /// Create an empty store.
    ///
    /// # Arguments
    /// - `query`: Query whose values the nodes hold
    /// - `step`: Grid spacing in seconds
    /// - `derivatives`: Whether nodes also hold the query's time derivatives; `true` exactly
    ///   when the readers interpolate with `HermiteCubic`
    ///
    /// # Returns
    /// - `EphemerisStore`: Store holding no nodes
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let store = EphemerisStore::new(query, 60.0, false);
    /// ```
    pub(crate) fn new(query: ChannelQuery, step: f64, derivatives: bool) -> Self {
        EphemerisStore {
            store: NodeStore::new(step),
            query,
            derivatives,
            #[cfg(test)]
            nodes_computed: 0,
        }
    }

    /// Query whose values the store holds.
    pub(crate) fn query(&self) -> &ChannelQuery {
        &self.query
    }

    /// Grid spacing in seconds.
    pub(crate) fn step(&self) -> f64 {
        self.store.step
    }

    /// Whether nodes hold the query's time derivatives after its values.
    pub(crate) fn derivatives(&self) -> bool {
        self.derivatives
    }

    /// Whether the store is the one for a query, grid step and derivative flag.
    ///
    /// # Arguments
    /// - `query`: Query whose values the nodes hold
    /// - `step`: Grid spacing in seconds
    /// - `derivatives`: Whether nodes hold the query's time derivatives
    ///
    /// # Returns
    /// - `bool`: `true` when all three match the store's
    pub(crate) fn has_key(&self, query: &ChannelQuery, step: f64, derivatives: bool) -> bool {
        self.query == *query && self.store.step == step && self.derivatives == derivatives
    }

    /// Node range currently held, or `None` when empty.
    #[cfg(test)]
    pub(crate) fn coverage(&self) -> Option<NodeRange> {
        self.store.coverage()
    }

    /// Whether the store holds every node of a range.
    ///
    /// # Arguments
    /// - `need`: Node range to check
    ///
    /// # Returns
    /// - `bool`: `true` when every node of `need` is held
    pub(crate) fn holds(&self, need: NodeRange) -> bool {
        self.store.holds(need)
    }

    /// Extend the store to cover `need`, computing only missing nodes.
    ///
    /// Follows the extension rules of [`RotationStore::ensure`]. Each batch of
    /// missing nodes first loads the query's kernels once, then computes the
    /// nodes in parallel on the brahe thread pool.
    ///
    /// # Arguments
    /// - `need`: Node range that must be held after the call
    ///
    /// # Returns
    /// - `Result<(), BraheError>`: The kernel load error, else the error of the lowest-index
    ///   failing node; the nodes of a failing batch are not stored
    ///
    /// # Examples
    ///
    /// ```ignore
    /// store.ensure(interp.span(store.step(), epoch, epoch + 3600.0))?;
    /// ```
    pub(crate) fn ensure(&mut self, need: NodeRange) -> Result<(), BraheError> {
        let query = &self.query;
        let derivatives = self.derivatives;
        #[cfg(test)]
        let computed = &mut self.nodes_computed;
        self.store.ensure(need, |range| {
            query.load_kernels()?;
            #[cfg(test)]
            {
                *computed += (range.k_max - range.k_min + 1) as usize;
            }
            compute_parallel(range, |e| {
                let node = if derivatives {
                    query.evaluate_with_derivative(e)?
                } else {
                    query.evaluate(e)?
                };
                Ok(node.into_boxed_slice())
            })
            .into_iter()
            .collect()
        })
    }

    /// Interpolated value of the query.
    ///
    /// # Arguments
    /// - `interp`: Interpolation of the node values; `HermiteCubic` requires a store created
    ///   with derivatives, and `HermiteQuintic` interpolates linearly
    /// - `epoch`: Epoch to evaluate
    ///
    /// # Returns
    /// - `Option<[f64; 6]>`: The interpolated values in the first [`ChannelQuery::dim`]
    ///   entries and zeros after them, or `None` when a node the interpolation reads is not
    ///   held
    ///
    /// # Examples
    ///
    /// ```ignore
    /// store.ensure(interp.span(store.step(), epoch, epoch + 3600.0))?;
    /// let r_moon = store.value(&interp, epoch + 90.0).unwrap();
    /// ```
    pub(crate) fn value(&self, interp: &GridInterpolator, epoch: Epoch) -> Option<[f64; 6]> {
        let dim = self.query().dim();
        let mut out = [0.0; 6];
        match interp.method() {
            InterpolationMethod::Linear | InterpolationMethod::HermiteQuintic => {
                let (a, b, s) = self.store.bracket(epoch)?;
                for (o, (a, b)) in out.iter_mut().zip(a[..dim].iter().zip(&b[..dim])) {
                    *o = a + (b - a) * s;
                }
            }
            InterpolationMethod::Lagrange { degree } => {
                let (k, s) = NodeRange::locate(self.store.step, epoch);
                let first = GridInterpolator::lagrange_first(degree, k, s);
                let i = self.store.window(first, degree + 1)?;
                let nodes = &self.store.nodes;
                if s == 0.0 {
                    let node = &nodes[i + (k - first) as usize];
                    out[..dim].copy_from_slice(&node[..dim]);
                    return Some(out);
                }
                let u = (k - first) as f64 + s;
                let mut den = 0.0;
                for (j, c) in interp.lagrange_terms(u).enumerate() {
                    for (o, y) in out.iter_mut().zip(&nodes[i + j][..dim]) {
                        *o += c * y;
                    }
                    den += c;
                }
                for o in &mut out[..dim] {
                    *o /= den;
                }
            }
            InterpolationMethod::HermiteCubic => {
                debug_assert!(self.derivatives());
                let (a, b, s) = self.store.bracket(epoch)?;
                if s == 0.0 {
                    out[..dim].copy_from_slice(&a[..dim]);
                    return Some(out);
                }
                let h = self.store.step;
                for c in (0..dim).step_by(3) {
                    let node_state = |node: &[f64]| {
                        let value = &node[c..c + 3];
                        let derivative = &node[dim + c..dim + c + 3];
                        SVector::<f64, 6>::from_iterator(value.iter().chain(derivative).copied())
                    };
                    let x = interpolate_hermite_cubic_svector6(
                        0.0,
                        h,
                        node_state(a),
                        node_state(b),
                        s * h,
                    );
                    out[c..c + 3].copy_from_slice(&x.as_slice()[..3]);
                }
            }
        }
        Some(out)
    }
}

/// Ordered ephemeris channels of a force model, each with the site it feeds.
type EphemerisChannels = Vec<(ChannelRole, ChannelQuery)>;

/// Precomputed inputs a force model reads.
///
/// Derived from [`ForceModelConfig::precompute`] and the parts of the force
/// model that decide which tables apply. A frame-rotation table applies only to
/// an Earth central body with [`FrameTransformationModel::FullEarthRotation`].
/// An ephemeris table applies when the force model queries SPICE ephemerides;
/// the needs hold the ordered list of those queries together with the
/// force-model site each one feeds. Each table's step and interpolation method
/// are part of the needs. A space-weather store applies when
/// `cache_space_weather` is set and drag uses NRLMSISE-00.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PrecomputeNeeds {
    rotation: Option<(f64, InterpolationMethod)>,
    ephemeris: Option<(f64, InterpolationMethod, EphemerisChannels)>,
    space_weather: bool,
}

impl PrecomputeNeeds {
    /// Precomputed inputs a force model reads.
    ///
    /// # Arguments
    /// - `cfg`: Force model configuration
    ///
    /// # Returns
    /// - `Option<PrecomputeNeeds>`: `None` when `cfg.precompute` is `None` or no table applies
    pub(crate) fn from_force_config(cfg: &ForceModelConfig) -> Option<PrecomputeNeeds> {
        let pre = cfg.precompute.as_ref()?;
        let rotation = match (&cfg.central_body, &cfg.frame_transform) {
            (CentralBody::Earth, FrameTransformationModel::FullEarthRotation) => pre
                .frame_rotation_step
                .map(|step| (step, pre.frame_rotation_interpolation)),
            _ => None,
        };
        let ephemeris = pre.ephemeris_step.and_then(|step| {
            let channels = ephemeris_channels(cfg);
            (!channels.is_empty()).then_some((step, pre.ephemeris_interpolation, channels))
        });
        let space_weather = SpaceWeatherStore::applies(cfg);
        if rotation.is_none() && ephemeris.is_none() && !space_weather {
            return None;
        }
        Some(PrecomputeNeeds {
            rotation,
            ephemeris,
            space_weather,
        })
    }
}

/// Stores of a [`PrecomputeTable`].
///
/// Rotation stores are distinct by grid step and ephemeris stores by query,
/// grid step and whether they hold derivatives. Each store sits behind its own
/// `Arc` and is copied on write.
#[derive(Default)]
struct TableStores {
    /// Number of times the table was cleared.
    generation: u64,
    rotation: Vec<Arc<RotationStore>>,
    ephemeris: Vec<Arc<EphemerisStore>>,
    space_weather: Option<Arc<SpaceWeatherStore>>,
}

impl TableStores {
    /// Rotation store for a grid step, inserting an empty one when absent.
    fn rotation_slot(&mut self, step: f64) -> &mut Arc<RotationStore> {
        let i = match self.rotation.iter().position(|s| s.step() == step) {
            Some(i) => i,
            None => {
                self.rotation.push(Arc::new(RotationStore::new(step)));
                self.rotation.len() - 1
            }
        };
        &mut self.rotation[i]
    }

    /// Ephemeris store for a query, grid step and derivative flag, inserting an
    /// empty one when absent.
    fn ephemeris_slot(
        &mut self,
        query: &ChannelQuery,
        step: f64,
        derivatives: bool,
    ) -> &mut Arc<EphemerisStore> {
        let i = match self
            .ephemeris
            .iter()
            .position(|s| s.has_key(query, step, derivatives))
        {
            Some(i) => i,
            None => {
                self.ephemeris.push(Arc::new(EphemerisStore::new(
                    query.clone(),
                    step,
                    derivatives,
                )));
                self.ephemeris.len() - 1
            }
        };
        &mut self.ephemeris[i]
    }

    /// Space-weather store, inserting an empty one when absent.
    fn space_weather_slot(&mut self) -> &mut Arc<SpaceWeatherStore> {
        self.space_weather
            .get_or_insert_with(|| Arc::new(SpaceWeatherStore::new()))
    }

    /// View of the stores a force model reads, inserting empty stores for
    /// those not yet present.
    ///
    /// # Arguments
    /// - `needs`: Inputs the force model reads
    ///
    /// # Returns
    /// - `PrecomputeView`: View sharing the stores' current snapshots
    fn snapshot(&mut self, needs: &PrecomputeNeeds) -> PrecomputeView {
        let rotation = needs.rotation.map(|(step, method)| {
            (
                Arc::clone(self.rotation_slot(step)),
                GridInterpolator::new(method),
            )
        });
        let mut ephemeris: Vec<Arc<EphemerisStore>> = Vec::new();
        let mut roles = Vec::new();
        let mut ephemeris_method = InterpolationMethod::Linear;
        if let Some((step, method, channels)) = &needs.ephemeris {
            ephemeris_method = *method;
            let derivatives = *method == InterpolationMethod::HermiteCubic;
            for (role, query) in channels {
                let i = match ephemeris
                    .iter()
                    .position(|s| s.has_key(query, *step, derivatives))
                {
                    Some(i) => i,
                    None => {
                        ephemeris.push(Arc::clone(self.ephemeris_slot(query, *step, derivatives)));
                        ephemeris.len() - 1
                    }
                };
                roles.push((role.clone(), i));
            }
        }
        let space_weather = needs
            .space_weather
            .then(|| Arc::clone(self.space_weather_slot()));
        PrecomputeView {
            rotation,
            ephemeris,
            ephemeris_interpolator: GridInterpolator::new(ephemeris_method),
            roles,
            space_weather,
        }
    }
}

/// Remove a store from a table list.
///
/// # Arguments
/// - `stores`: The table's stores of one kind
/// - `same`: Whether a store has the wanted key
///
/// # Returns
/// - `Option<Arc<S>>`: The removed store, or `None` when no store has the key
fn take_store<S>(stores: &mut Vec<Arc<S>>, same: impl Fn(&S) -> bool) -> Option<Arc<S>> {
    let i = stores.iter().position(|s| same(s))?;
    Some(stores.swap_remove(i))
}

/// Stores of one key that can be combined.
///
/// Two stores with the same key hold equal values wherever both hold a node,
/// so combining them never conflicts.
trait MergeStore: Clone {
    /// Whether the store holds every node `other` holds.
    fn contains(&self, other: &Self) -> bool;

    /// Whether [`MergeStore::merge`] can combine the two stores.
    fn touches(&self, other: &Self) -> bool;

    /// Add the nodes of `other` this store lacks; requires
    /// [`MergeStore::touches`].
    fn merge(&mut self, other: &Self);
}

impl MergeStore for RotationStore {
    fn contains(&self, other: &Self) -> bool {
        self.store.contains(&other.store)
    }

    fn touches(&self, other: &Self) -> bool {
        self.store.touches(&other.store)
    }

    fn merge(&mut self, other: &Self) {
        self.store.merge(&other.store);
    }
}

impl MergeStore for EphemerisStore {
    fn contains(&self, other: &Self) -> bool {
        self.store.contains(&other.store)
    }

    fn touches(&self, other: &Self) -> bool {
        self.store.touches(&other.store)
    }

    fn merge(&mut self, other: &Self) {
        self.store.merge(&other.store);
    }
}

impl MergeStore for SpaceWeatherStore {
    fn contains(&self, other: &Self) -> bool {
        other.days.keys().all(|day| self.days.contains_key(day))
    }

    fn touches(&self, _other: &Self) -> bool {
        true
    }

    fn merge(&mut self, other: &Self) {
        for (day, values) in &other.days {
            self.days.entry(*day).or_insert(*values);
        }
    }
}

/// Store to keep when a store taken out of a table returns to a slot that
/// meanwhile holds another store with the same key.
///
/// A store holding every node of the other is kept. Stores whose coverages
/// overlap or are adjacent are merged into `ours`. Of two disjoint stores,
/// `ours` is kept unless only `current` holds the span.
///
/// # Arguments
/// - `current`: The slot's store
/// - `ours`: The returning store; extended in place when merged
/// - `holds_need`: Whether a store holds the span the view needs
///
/// # Returns
/// - `Arc<S>`: The store the slot holds afterwards
fn resolve_store<S: MergeStore>(
    current: &Arc<S>,
    ours: &mut Arc<S>,
    holds_need: impl Fn(&S) -> bool,
) -> Arc<S> {
    if current.contains(ours) {
        return Arc::clone(current);
    }
    if !ours.contains(current) {
        if ours.touches(current) {
            Arc::make_mut(ours).merge(current);
        } else if !holds_need(ours) && holds_need(current) {
            return Arc::clone(current);
        }
    }
    Arc::clone(ours)
}

/// Return a store taken out of a table list.
///
/// A store the list meanwhile gained for the same key is combined with the
/// returning one by [`resolve_store`]; otherwise `store` is installed.
///
/// # Arguments
/// - `stores`: The table's stores of one kind
/// - `store`: Store to return; set to the store the list holds afterwards
/// - `same`: Whether a store has the same key as `store`
/// - `holds_need`: Whether a store holds the span the view needs
fn reinstall_store<S: MergeStore>(
    stores: &mut Vec<Arc<S>>,
    store: &mut Arc<S>,
    same: impl Fn(&S) -> bool,
    holds_need: impl Fn(&S) -> bool,
) {
    match stores.iter().position(|s| same(s)) {
        Some(i) => {
            let kept = resolve_store(&stores[i], store, holds_need);
            stores[i] = Arc::clone(&kept);
            *store = kept;
        }
        None => stores.push(Arc::clone(store)),
    }
}

/// Stores a [`PrecomputeTable::view`] took out of its table to extend.
///
/// The taken stores live in `view` at the recorded positions. They are
/// returned to the table by [`Checkout::finish`], or on drop when node
/// computation panics, so no store is lost. Stores taken before the table was
/// cleared are not returned; the view keeps them.
struct Checkout<'a> {
    table: &'a PrecomputeTable,
    /// Table generation the stores were taken from.
    generation: u64,
    view: Option<PrecomputeView>,
    /// Position in the view and span to hold of each taken ephemeris store.
    ephemeris: Vec<(usize, NodeRange)>,
    /// Span the taken rotation store must hold.
    rotation: Option<NodeRange>,
    /// Days the taken space-weather store must hold.
    space_weather: Option<(i64, i64)>,
}

impl<'a> Checkout<'a> {
    /// Snapshot the stores a force model needs, taking out of the table each
    /// store that does not hold its span.
    ///
    /// # Arguments
    /// - `table`: Table to read
    /// - `needs`: Inputs the force model reads
    /// - `start`: One end of the span
    /// - `end`: The other end of the span
    ///
    /// # Returns
    /// - `Checkout`: The view and the stores taken for extension
    fn begin(
        table: &'a PrecomputeTable,
        needs: &PrecomputeNeeds,
        start: Epoch,
        end: Epoch,
    ) -> Self {
        let days = needs
            .space_weather
            .then(|| SpaceWeatherStore::day_range(start, end));
        let mut stores = table.stores();
        let mut checkout = Checkout {
            table,
            generation: stores.generation,
            view: None,
            ephemeris: Vec::new(),
            rotation: None,
            space_weather: None,
        };
        let mut view = stores.snapshot(needs);
        for (i, store) in view.ephemeris.iter_mut().enumerate() {
            let need = view.ephemeris_interpolator.span(store.step(), start, end);
            if !store.holds(need) {
                let (query, step, derivatives) =
                    (store.query().clone(), store.step(), store.derivatives());
                if let Some(owned) = take_store(&mut stores.ephemeris, |s| {
                    s.has_key(&query, step, derivatives)
                }) {
                    *store = owned;
                }
                checkout.ephemeris.push((i, need));
            }
        }
        if let Some((store, interp)) = view.rotation.as_mut() {
            let need = interp.span(store.step(), start, end);
            if !store.holds(need) {
                let step = store.step();
                if let Some(owned) = take_store(&mut stores.rotation, |s| s.step() == step) {
                    *store = owned;
                }
                checkout.rotation = Some(need);
            }
        }
        if let (Some(store), Some((first, last))) = (view.space_weather.as_mut(), days)
            && !store.holds(first, last)
        {
            if let Some(owned) = stores.space_weather.take() {
                *store = owned;
            }
            checkout.space_weather = Some((first, last));
        }
        checkout.view = Some(view);
        checkout
    }

    /// Compute the missing nodes of the taken stores.
    ///
    /// Called without the table lock held.
    ///
    /// # Returns
    /// - `Result<(), BraheError>`: The first ephemeris query error; the remaining stores are
    ///   then left unextended
    fn extend(&mut self) -> Result<(), BraheError> {
        let Some(view) = self.view.as_mut() else {
            return Ok(());
        };
        for &(i, need) in &self.ephemeris {
            Arc::make_mut(&mut view.ephemeris[i]).ensure(need)?;
        }
        if let (Some(need), Some((store, _))) = (self.rotation, view.rotation.as_mut()) {
            Arc::make_mut(store).ensure(need);
        }
        if let (Some((first, last)), Some(store)) =
            (self.space_weather, view.space_weather.as_mut())
        {
            Arc::make_mut(store).ensure(first, last);
        }
        Ok(())
    }

    /// Return the taken stores to the table.
    ///
    /// Each view slot is set to the store the table holds afterwards. Nothing
    /// is returned when the table was cleared since [`Checkout::begin`].
    fn reinstall(&mut self) {
        let Some(view) = self.view.as_mut() else {
            return;
        };
        if self.ephemeris.is_empty() && self.rotation.is_none() && self.space_weather.is_none() {
            return;
        }
        let mut stores = self.table.stores();
        if stores.generation != self.generation {
            return;
        }
        for &(i, need) in &self.ephemeris {
            let store = &mut view.ephemeris[i];
            let (query, step, derivatives) =
                (store.query().clone(), store.step(), store.derivatives());
            reinstall_store(
                &mut stores.ephemeris,
                store,
                |s| s.has_key(&query, step, derivatives),
                |s| s.holds(need),
            );
        }
        if let (Some(need), Some((store, _))) = (self.rotation, view.rotation.as_mut()) {
            let step = store.step();
            reinstall_store(
                &mut stores.rotation,
                store,
                |s| s.step() == step,
                |s| s.holds(need),
            );
        }
        if let (Some((first, last)), Some(store)) =
            (self.space_weather, view.space_weather.as_mut())
        {
            let kept = match &stores.space_weather {
                Some(current) => resolve_store(current, store, |s| s.holds(first, last)),
                None => Arc::clone(store),
            };
            stores.space_weather = Some(Arc::clone(&kept));
            *store = kept;
        }
    }

    /// Return the taken stores to the table and hand out the view.
    ///
    /// # Returns
    /// - `PrecomputeView`: The view, sharing the stores the table holds afterwards
    fn finish(mut self) -> PrecomputeView {
        self.reinstall();
        self.view
            .take()
            .expect("checkout view is set before finishing")
    }
}

impl Drop for Checkout<'_> {
    fn drop(&mut self) {
        self.reinstall();
    }
}

/// Table of precomputed force-model inputs that depend only on time, shared
/// by the propagators that read it.
///
/// Holds frame-rotation, ephemeris and space-weather nodes on an absolute time
/// grid. Propagators built from a [`PrecomputeConfig`](crate::propagators::PrecomputeConfig)
/// whose `table` holds clones of one table read and extend the same nodes: a
/// propagator reuses the nodes the table holds for its span and computes the
/// missing ones, and its results are bit-identical to those of a propagator
/// with a table of its own. Each store holds one contiguous span of nodes, so
/// a request far outside that span replaces it, and propagators extending the
/// same store concurrently can compute the same nodes more than once.
/// Frame-rotation nodes are held per time step and shared by every
/// interpolation method; ephemeris nodes are held per query (body, center and
/// ephemeris source), time step and whether derivatives are stored
/// (`HermiteCubic`); space-weather values are held per UT1 day.
/// Propagators with different force models can therefore share one table and
/// reuse the nodes their models have in common.
///
/// Clones refer to the same table. The table can be shared across threads,
/// for example by propagators run with
/// [`par_propagate_to_d`](crate::propagators::par_propagate_to_d).
///
/// Node values come from the global EOP provider, the global space-weather
/// provider and the loaded SPICE kernels at the time each node is computed.
/// The table does not detect changes to them: call [`PrecomputeTable::clear`]
/// after changing any of them.
///
/// # Examples
///
/// ```rust
/// use brahe::constants::R_EARTH;
/// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
/// use brahe::propagators::{
///     DNumericalOrbitPropagator, ForceModelConfig, PrecomputeConfig, PrecomputeTable,
/// };
/// use brahe::time::{Epoch, TimeSystem};
/// use brahe::traits::DStatePropagator;
/// use nalgebra::DVector;
///
/// set_global_eop_provider(StaticEOPProvider::from_zero());
///
/// let table = PrecomputeTable::new();
/// let force_config = ForceModelConfig {
///     precompute: Some(PrecomputeConfig {
///         table: Some(table.clone()),
///         ..PrecomputeConfig::default()
///     }),
///     ..ForceModelConfig::earth_gravity()
/// };
///
/// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
/// let target = epoch + 3600.0;
/// let mut propagators: Vec<DNumericalOrbitPropagator> = [500e3, 600e3]
///     .iter()
///     .map(|altitude| {
///         let state = DVector::from_vec(vec![R_EARTH + altitude, 0.0, 0.0, 0.0, 7500.0, 0.0]);
///         DNumericalOrbitPropagator::builder(epoch, state, force_config.clone())
///             .build()
///             .unwrap()
///     })
///     .collect();
///
/// // The second propagator reads the frame-rotation nodes the first computed.
/// for prop in &mut propagators {
///     prop.propagate_to(target).unwrap();
/// }
/// assert_eq!(propagators[1].current_epoch(), target);
/// ```
#[derive(Clone, Default)]
pub struct PrecomputeTable {
    inner: Arc<Mutex<TableStores>>,
}

impl PrecomputeTable {
    /// Create a table holding no nodes.
    ///
    /// # Returns
    ///
    /// `PrecomputeTable`: Empty table. Clones of it refer to the same table.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use brahe::propagators::{PrecomputeConfig, PrecomputeTable};
    ///
    /// let table = PrecomputeTable::new();
    /// let config = PrecomputeConfig {
    ///     table: Some(table.clone()),
    ///     ..PrecomputeConfig::default()
    /// };
    /// assert!(config.table.is_some());
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Drop every node the table holds.
    ///
    /// Propagators reading the table keep evaluating from the nodes they
    /// already read, which remain valid. On their next propagation they
    /// recompute and store the nodes they need, from the global EOP provider,
    /// space-weather provider and SPICE kernels current at that time. Call this
    /// after changing any of them. Nodes a propagator is computing during the
    /// call are not stored in the table. Memory is released once no
    /// propagator reads the dropped nodes.
    ///
    /// Clearing the table replaces only its nodes. A propagator that continues
    /// from its current state also keeps integrator and tide-model state
    /// computed from the previous providers; build new propagators to
    /// propagate entirely from the new data.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use brahe::constants::R_EARTH;
    /// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// use brahe::propagators::{
    ///     DNumericalOrbitPropagator, ForceModelConfig, PrecomputeConfig, PrecomputeTable,
    /// };
    /// use brahe::time::{Epoch, TimeSystem};
    /// use brahe::traits::DStatePropagator;
    /// use nalgebra::DVector;
    ///
    /// set_global_eop_provider(StaticEOPProvider::from_zero());
    ///
    /// let table = PrecomputeTable::new();
    /// let force_config = ForceModelConfig {
    ///     precompute: Some(PrecomputeConfig {
    ///         table: Some(table.clone()),
    ///         ..PrecomputeConfig::default()
    ///     }),
    ///     ..ForceModelConfig::earth_gravity()
    /// };
    /// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7600.0, 0.0]);
    /// let mut prop = DNumericalOrbitPropagator::builder(epoch, state, force_config.clone())
    ///     .build()
    ///     .unwrap();
    /// prop.propagate_to(epoch + 3600.0).unwrap();
    ///
    /// // New EOP data: drop the nodes computed from the previous provider and
    /// // continue from a new propagator built on the same table.
    /// set_global_eop_provider(StaticEOPProvider::from_values((1e-6, 2e-6, 0.1, 0.0, 0.0, 0.0)));
    /// table.clear();
    /// let mut prop = DNumericalOrbitPropagator::builder(
    ///     prop.current_epoch(),
    ///     prop.current_state(),
    ///     force_config,
    /// )
    /// .build()
    /// .unwrap();
    /// prop.propagate_to(epoch + 7200.0).unwrap();
    /// ```
    pub fn clear(&self) {
        let mut stores = self.stores();
        let generation = stores.generation + 1;
        *stores = TableStores {
            generation,
            ..TableStores::default()
        };
    }

    /// Whether two handles share the same stores.
    ///
    /// # Arguments
    /// - `other`: Table to compare with
    ///
    /// # Returns
    /// - `bool`: `true` when `other` is a clone of this table
    pub(crate) fn ptr_eq(&self, other: &PrecomputeTable) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// View of the stores a force model needs, extended over the span between
    /// two epochs.
    ///
    /// Stores that hold the span are shared with the table. Each store that
    /// does not is taken out of the table, extended without holding the table
    /// lock, and returned: in place when no other view holds it, otherwise as
    /// an extended copy. When the table meanwhile regained a store for the same
    /// key, the two are combined as [`MergeStore`] stores are resolved: the
    /// wider is kept, overlapping or adjacent stores are merged, and of two
    /// disjoint stores the one holding the span is kept. Stores taken out are
    /// returned to the table on error and when node computation panics, in
    /// whatever state they reached, unless the table was cleared meanwhile; no
    /// node is computed while the lock is held.
    ///
    /// # Arguments
    /// - `needs`: Inputs the force model reads
    /// - `start`: One end of the span
    /// - `end`: The other end of the span
    ///
    /// # Returns
    /// - `Result<PrecomputeView, BraheError>`: View covering the span, or the first ephemeris
    ///   query error
    pub(crate) fn view(
        &self,
        needs: &PrecomputeNeeds,
        start: Epoch,
        end: Epoch,
    ) -> Result<PrecomputeView, BraheError> {
        let mut checkout = Checkout::begin(self, needs, start, end);
        let result = checkout.extend();
        let view = checkout.finish();
        result.map(|()| view)
    }

    /// View of the stores a force model needs as the table currently holds
    /// them, without extending any.
    ///
    /// # Arguments
    /// - `needs`: Inputs the force model reads
    ///
    /// # Returns
    /// - `PrecomputeView`: View sharing the table's current stores; empty stores are inserted
    ///   for needs the table has no store for
    pub(crate) fn snapshot(&self, needs: &PrecomputeNeeds) -> PrecomputeView {
        self.stores().snapshot(needs)
    }

    /// Lock the stores.
    ///
    /// A panic never leaves the stores half-updated while the lock is held,
    /// so a poisoned lock is recovered rather than propagated.
    ///
    /// # Returns
    /// - `MutexGuard<TableStores>`: Guard on the table's stores
    fn stores(&self) -> MutexGuard<'_, TableStores> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Number of rotation and ephemeris stores, and whether a space-weather
    /// store is present.
    #[cfg(test)]
    pub(crate) fn store_counts(&self) -> (usize, usize, bool) {
        let stores = self.stores();
        (
            stores.rotation.len(),
            stores.ephemeris.len(),
            stores.space_weather.is_some(),
        )
    }
}

impl fmt::Debug for PrecomputeTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stores = self.stores();
        f.debug_struct("PrecomputeTable")
            .field("rotation_stores", &stores.rotation.len())
            .field("ephemeris_stores", &stores.ephemeris.len())
            .field("space_weather", &stores.space_weather.is_some())
            .finish()
    }
}

/// Snapshot of the [`PrecomputeTable`] stores one force model reads.
///
/// Holds an `Arc` of each store paired with the interpolation its reader uses,
/// and maps each ephemeris channel's force-model site to its store. A view never
/// changes; extending a table produces new store snapshots that later views
/// pick up.
pub(crate) struct PrecomputeView {
    rotation: Option<(Arc<RotationStore>, GridInterpolator)>,
    ephemeris: Vec<Arc<EphemerisStore>>,
    ephemeris_interpolator: GridInterpolator,
    roles: Vec<(ChannelRole, usize)>,
    space_weather: Option<Arc<SpaceWeatherStore>>,
}

impl PrecomputeView {
    /// View whose stores hold nothing.
    ///
    /// # Arguments
    /// - `needs`: Inputs the force model reads
    ///
    /// # Returns
    /// - `PrecomputeView`: View with an empty store for each need, which covers no epoch
    ///   unless `needs` has no tables
    pub(crate) fn empty(needs: &PrecomputeNeeds) -> Self {
        TableStores::default().snapshot(needs)
    }

    /// Whether every store holds the nodes its interpolation method reads for
    /// queries in the span between two epochs.
    ///
    /// # Arguments
    /// - `start`: One end of the span
    /// - `end`: The other end of the span
    ///
    /// # Returns
    /// - `bool`: `true` when no store needs extending to cover the span
    #[cfg(test)]
    pub(crate) fn covers_span(&self, start: Epoch, end: Epoch) -> bool {
        self.covers_nodes(start, end)
            && self.space_weather.as_ref().is_none_or(|store| {
                let (first, last) = SpaceWeatherStore::day_range(start, end);
                store.holds(first, last)
            })
    }

    /// Whether every store holds the nodes its interpolation method reads at an epoch.
    ///
    /// # Arguments
    /// - `epoch`: Epoch to check
    ///
    /// # Returns
    /// - `bool`: `true` when each store holds the nodes its interpolation method reads for
    ///   queries in the grid interval containing `epoch`
    pub(crate) fn covers(&self, epoch: Epoch) -> bool {
        self.covers_nodes(epoch, epoch)
            && self.space_weather.as_ref().is_none_or(|store| {
                let (first, last) = SpaceWeatherStore::day_range_at(epoch);
                store.holds(first, last)
            })
    }

    /// Whether the frame-rotation and ephemeris stores hold the nodes their
    /// interpolation methods read for queries in the span between two epochs.
    fn covers_nodes(&self, start: Epoch, end: Epoch) -> bool {
        self.rotation
            .as_ref()
            .is_none_or(|(store, interp)| store.holds(interp.span(store.step(), start, end)))
            && self.ephemeris.iter().all(|store| {
                store.holds(self.ephemeris_interpolator.span(store.step(), start, end))
            })
    }

    /// GCRF to ITRF rotation from the frame-rotation store.
    ///
    /// # Arguments
    /// - `epoch`: Epoch to evaluate
    ///
    /// # Returns
    /// - `Option<SMatrix3>`: Interpolated rotation, or `None` when the view has no
    ///   frame-rotation store or the store lacks a node the interpolation reads
    pub(crate) fn rotation(&self, epoch: Epoch) -> Option<SMatrix3> {
        let (store, interp) = self.rotation.as_ref()?;
        store.rotation(interp, epoch)
    }

    /// Ephemeris channel value for a force-model site.
    ///
    /// # Arguments
    /// - `role`: Force-model site the channel feeds
    /// - `epoch`: Epoch to evaluate
    ///
    /// # Returns
    /// - `Option<[f64; 6]>`: The channel's interpolated values in the first
    ///   [`ChannelQuery::dim`] entries and zeros after them, or `None` when no channel feeds
    ///   `role` or the store lacks a node the interpolation reads
    pub(crate) fn ephemeris(&self, role: &ChannelRole, epoch: Epoch) -> Option<[f64; 6]> {
        let (_, i) = self.roles.iter().find(|(r, _)| r == role)?;
        self.ephemeris[*i].value(&self.ephemeris_interpolator, epoch)
    }

    /// Space-weather store.
    ///
    /// # Returns
    /// - `Option<&SpaceWeatherStore>`: The store, or `None` when the force model does not read
    ///   space weather through a store
    pub(crate) fn space_weather(&self) -> Option<&SpaceWeatherStore> {
        self.space_weather.as_deref()
    }

    /// Lineage of the frame-rotation store.
    ///
    /// # Returns
    /// - `Option<u64>`: [`RotationStore::lineage`] of the store, or `None` when the view has no
    ///   frame-rotation store
    pub(crate) fn rotation_lineage(&self) -> Option<u64> {
        self.rotation.as_ref().map(|(store, _)| store.lineage())
    }

    /// Frame-rotation store.
    #[cfg(test)]
    pub(crate) fn rotation_store(&self) -> Option<&Arc<RotationStore>> {
        self.rotation.as_ref().map(|(store, _)| store)
    }

    /// Ephemeris store feeding a force-model site.
    #[cfg(test)]
    pub(crate) fn ephemeris_store(&self, role: &ChannelRole) -> Option<&Arc<EphemerisStore>> {
        let (_, i) = self.roles.iter().find(|(r, _)| r == role)?;
        self.ephemeris.get(*i)
    }

    /// Number of frame-rotation nodes the store has computed over its lifetime.
    #[cfg(test)]
    pub(crate) fn rotation_nodes_computed(&self) -> usize {
        self.rotation_store()
            .map_or(0, |store| store.nodes_computed)
    }

    /// Node range held by the frame-rotation store.
    #[cfg(test)]
    pub(crate) fn rotation_coverage(&self) -> Option<NodeRange> {
        self.rotation_store()?.coverage()
    }
}

/// Space-weather values NRLMSISE-00 reads for one UT1 day.
///
/// A field is `None` when the global provider returned an error for it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct SpaceWeatherDay {
    /// Daily Ap.
    pub(crate) ap_daily: Option<f64>,
    /// The eight 3-hourly Ap values, starting at 00:00 UT1.
    pub(crate) ap: Option<[f64; 8]>,
    /// Observed F10.7 [sfu].
    pub(crate) f107_observed: Option<f64>,
    /// 81-day centered average of observed F10.7 [sfu].
    pub(crate) f107_obs_avg81: Option<f64>,
}

/// Number of UT1 days of Ap history NRLMSISE-00 reads before the evaluation day.
const SPACE_WEATHER_HISTORY_DAYS: i64 = 3;

/// Space-weather values of the global provider for a span of UT1 days.
///
/// Values are the ones the provider returns for each day; nothing is
/// interpolated. Read through [`TabulatedSpaceWeather`].
#[derive(Debug, Clone, Default)]
pub(crate) struct SpaceWeatherStore {
    days: BTreeMap<i64, SpaceWeatherDay>,
    #[cfg(test)]
    days_filled: usize,
}

impl SpaceWeatherStore {
    /// Create a store holding no days.
    ///
    /// # Returns
    /// - `SpaceWeatherStore`: Store holding no days
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Whether a force model reads space weather through the store.
    ///
    /// # Arguments
    /// - `cfg`: Force model configuration
    ///
    /// # Returns
    /// - `bool`: `true` when `cfg.precompute` sets `cache_space_weather` and drag uses
    ///   NRLMSISE-00
    pub(crate) fn applies(cfg: &ForceModelConfig) -> bool {
        cfg.precompute
            .as_ref()
            .is_some_and(|p| p.cache_space_weather)
            && cfg
                .drag
                .as_ref()
                .is_some_and(|d| matches!(d.model, AtmosphericModel::NRLMSISE00(_)))
    }

    /// UT1 days NRLMSISE-00 reads for evaluations in the span between two epochs.
    ///
    /// The range starts three days before the earlier end because the model
    /// reads Ap up to 57 hours back and F10.7 one day back.
    ///
    /// # Arguments
    /// - `start`: One end of the span
    /// - `end`: The other end of the span
    ///
    /// # Returns
    /// - `(i64, i64)`: First and last UT1 day (MJD floor), inclusive
    pub(crate) fn day_range(start: Epoch, end: Epoch) -> (i64, i64) {
        let a = Self::ut1_day(start);
        let b = Self::ut1_day(end);
        (a.min(b) - SPACE_WEATHER_HISTORY_DAYS, a.max(b))
    }

    /// UT1 days NRLMSISE-00 reads for evaluations at an epoch.
    ///
    /// Equal to [`SpaceWeatherStore::day_range`] with both ends at `epoch`,
    /// with one UT1 conversion.
    ///
    /// # Arguments
    /// - `epoch`: Epoch of the evaluation
    ///
    /// # Returns
    /// - `(i64, i64)`: First and last UT1 day (MJD floor), inclusive
    pub(crate) fn day_range_at(epoch: Epoch) -> (i64, i64) {
        let day = Self::ut1_day(epoch);
        (day - SPACE_WEATHER_HISTORY_DAYS, day)
    }

    /// UT1 day (MJD floor) containing an epoch.
    fn ut1_day(epoch: Epoch) -> i64 {
        epoch.mjd_as_time_system(TimeSystem::UT1).floor() as i64
    }

    /// Whether every day in a range is stored.
    ///
    /// # Arguments
    /// - `first`: First UT1 day (MJD floor)
    /// - `last`: Last UT1 day (MJD floor), inclusive
    ///
    /// # Returns
    /// - `bool`: `true` when no day in `first..=last` is missing
    pub(crate) fn holds(&self, first: i64, last: i64) -> bool {
        (first..=last).all(|day| self.days.contains_key(&day))
    }

    /// Number of days read from the global provider into this store and the
    /// stores it was copied from.
    #[cfg(test)]
    pub(crate) fn days_filled(&self) -> usize {
        self.days_filled
    }

    /// Read the global provider for every day in a range not yet stored.
    ///
    /// A field the provider rejects is left `None`.
    ///
    /// # Arguments
    /// - `first`: First UT1 day (MJD floor)
    /// - `last`: Last UT1 day (MJD floor), inclusive
    pub(crate) fn ensure(&mut self, first: i64, last: i64) {
        for day in first..=last {
            if self.days.contains_key(&day) {
                continue;
            }
            let mjd = day as f64;
            self.days.insert(
                day,
                SpaceWeatherDay {
                    ap_daily: get_global_ap_daily(mjd).ok(),
                    ap: get_global_ap_all(mjd).ok(),
                    f107_observed: get_global_f107_observed(mjd).ok(),
                    f107_obs_avg81: get_global_f107_obs_avg81(mjd).ok(),
                },
            );
            #[cfg(test)]
            {
                self.days_filled += 1;
            }
        }
    }

    /// Stored values for a UT1 day.
    #[cfg(test)]
    pub(crate) fn day(&self, day: i64) -> Option<&SpaceWeatherDay> {
        self.days.get(&day)
    }
}

/// [`SpaceWeatherLookup`] reading through a [`SpaceWeatherStore`].
///
/// A day or field the store does not hold is read from the global provider.
pub(crate) struct TabulatedSpaceWeather<'a>(&'a SpaceWeatherStore);

impl<'a> TabulatedSpaceWeather<'a> {
    /// Lookup reading through `store`.
    ///
    /// # Arguments
    /// - `store`: Store to read
    ///
    /// # Returns
    /// - `TabulatedSpaceWeather`: Lookup borrowing the store
    pub(crate) fn new(store: &'a SpaceWeatherStore) -> Self {
        TabulatedSpaceWeather(store)
    }

    /// Stored field of the UT1 day containing `mjd_ut1`, or the provider's
    /// answer when the store lacks it.
    ///
    /// Providers resolve these fields by `floor(mjd_ut1)`, so the stored value
    /// equals a direct call anywhere in the day, and the fallback returns the
    /// same value or error a direct call does.
    ///
    /// # Arguments
    /// - `mjd_ut1`: Modified Julian Date in UT1 [days]
    /// - `slot`: Selects the field of a [`SpaceWeatherDay`]
    /// - `fetch`: Provider call returning the field's value at an MJD in UT1
    ///
    /// # Returns
    /// - `Result<T, BraheError>`: The stored value, or the result of `fetch`
    fn field<T: Copy>(
        &self,
        mjd_ut1: f64,
        slot: impl Fn(&SpaceWeatherDay) -> Option<T>,
        fetch: impl FnOnce(f64) -> Result<T, BraheError>,
    ) -> Result<T, BraheError> {
        match self.0.days.get(&(mjd_ut1.floor() as i64)).and_then(slot) {
            Some(value) => Ok(value),
            None => fetch(mjd_ut1),
        }
    }
}

impl SpaceWeatherLookup for TabulatedSpaceWeather<'_> {
    fn ap_daily(&self, mjd_ut1: f64) -> Result<f64, BraheError> {
        self.field(mjd_ut1, |d| d.ap_daily, get_global_ap_daily)
    }

    fn ap(&self, mjd_ut1: f64) -> Result<f64, BraheError> {
        let ap = self.field(mjd_ut1, |d| d.ap, get_global_ap_all)?;
        Ok(ap[FileSpaceWeatherProvider::get_interval_index(mjd_ut1)])
    }

    fn f107_observed(&self, mjd_ut1: f64) -> Result<f64, BraheError> {
        self.field(mjd_ut1, |d| d.f107_observed, get_global_f107_observed)
    }

    fn f107_obs_avg81(&self, mjd_ut1: f64) -> Result<f64, BraheError> {
        self.field(mjd_ut1, |d| d.f107_obs_avg81, get_global_f107_obs_avg81)
    }
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::*;
    use crate::constants::R_EARTH;
    use crate::earth_models::{
        NRLMSISE00Config, density_nrlmsise00, density_nrlmsise00_geod,
        density_nrlmsise00_geod_with, density_nrlmsise00_with,
    };
    use crate::frames::rotation_eci_to_ecef;
    use crate::orbit_dynamics::tides::SolidTideConfig;
    use crate::propagators::{
        AtmosphericModel, DragConfiguration, EclipseModel, GravityConfiguration, OccultingBody,
        ParameterSource, PrecomputeConfig, SolarRadiationPressureConfiguration,
        ThirdBodyConfiguration, TidesConfiguration, ZonalHarmonicsDegree,
    };
    use crate::space_weather::{
        FileSpaceWeatherProvider, SpaceWeatherExtrapolation, StaticSpaceWeatherProvider,
        get_global_ap, get_global_ap_daily, get_global_f107_obs_avg81, get_global_f107_observed,
        get_global_sw_mjd_last_daily_predicted, get_global_sw_mjd_max,
        set_global_space_weather_provider,
    };
    use crate::utils::testing::{
        get_test_space_weather_filepath, setup_global_test_eop, setup_global_test_space_weather,
        setup_global_test_spice,
    };
    use approx::assert_abs_diff_eq;
    use serial_test::{parallel, serial};

    fn third_body_entry(body: ThirdBody, source: EphemerisSource) -> ThirdBodyConfiguration {
        ThirdBodyConfiguration {
            ephemeris_source: source,
            ..body.into()
        }
    }

    #[test]
    #[parallel]
    fn test_ephemeris_channels_default_config() {
        assert_eq!(
            ephemeris_channels(&ForceModelConfig::default()),
            vec![
                (
                    ChannelRole::ThirdBody(0),
                    ChannelQuery::GeocentricThirdBody {
                        body: ThirdBody::Sun,
                        source: EphemerisSource::DE440s,
                    },
                ),
                (
                    ChannelRole::ThirdBody(1),
                    ChannelQuery::GeocentricThirdBody {
                        body: ThirdBody::Moon,
                        source: EphemerisSource::DE440s,
                    },
                ),
            ]
        );
    }

    #[test]
    #[parallel]
    fn test_ephemeris_channels_lowprecision_empty() {
        let cfg = ForceModelConfig {
            third_body: Some(vec![
                third_body_entry(ThirdBody::Sun, EphemerisSource::LowPrecision),
                third_body_entry(ThirdBody::Moon, EphemerisSource::LowPrecision),
            ]),
            tides: Some(TidesConfiguration {
                solid: Some(SolidTideConfig {
                    frequency_dependent: true,
                    pole_tide: false,
                }),
                ..TidesConfiguration::default()
            }),
            ..ForceModelConfig::default()
        };
        assert!(ephemeris_channels(&cfg).is_empty());
    }

    #[test]
    #[parallel]
    fn test_PrecomputeNeeds_from_force_config_roles_and_interpolation() {
        let config = |entries: Vec<ThirdBodyConfiguration>| ForceModelConfig {
            third_body: Some(entries),
            precompute: Some(PrecomputeConfig::default()),
            ..ForceModelConfig::earth_gravity()
        };
        let short = config(vec![
            third_body_entry(ThirdBody::Moon, EphemerisSource::DE440s),
            third_body_entry(ThirdBody::Venus, EphemerisSource::DE440s),
        ]);
        let long = config(vec![
            third_body_entry(ThirdBody::Sun, EphemerisSource::LowPrecision),
            third_body_entry(ThirdBody::Moon, EphemerisSource::DE440s),
            third_body_entry(ThirdBody::Venus, EphemerisSource::DE440s),
        ]);
        let moon = ChannelQuery::GeocentricThirdBody {
            body: ThirdBody::Moon,
            source: EphemerisSource::DE440s,
        };
        let venus = ChannelQuery::GeocentricThirdBody {
            body: ThirdBody::Venus,
            source: EphemerisSource::DE440s,
        };
        let short_needs = PrecomputeNeeds::from_force_config(&short).unwrap();
        let long_needs = PrecomputeNeeds::from_force_config(&long).unwrap();
        let (_, _, short_channels) = short_needs.ephemeris.as_ref().unwrap();
        let (_, _, long_channels) = long_needs.ephemeris.as_ref().unwrap();
        assert_eq!(
            short_channels,
            &vec![
                (ChannelRole::ThirdBody(0), moon.clone()),
                (ChannelRole::ThirdBody(1), venus.clone()),
            ]
        );
        assert_eq!(
            long_channels,
            &vec![
                (ChannelRole::ThirdBody(1), moon),
                (ChannelRole::ThirdBody(2), venus),
            ]
        );
        assert_ne!(short_needs, long_needs);
        assert_eq!(
            short_needs,
            PrecomputeNeeds::from_force_config(&short.clone()).unwrap()
        );

        let methods = |frame_rotation_interpolation, ephemeris_interpolation| {
            let needs = PrecomputeNeeds::from_force_config(&ForceModelConfig {
                precompute: Some(PrecomputeConfig {
                    frame_rotation_interpolation,
                    ephemeris_interpolation,
                    ..PrecomputeConfig::default()
                }),
                ..ForceModelConfig::default()
            })
            .unwrap();
            let (rotation_step, rotation) = needs.rotation.unwrap();
            let (ephemeris_step, ephemeris, _) = needs.ephemeris.unwrap();
            assert_eq!(
                rotation_step,
                PrecomputeConfig::default().frame_rotation_step.unwrap()
            );
            assert_eq!(
                ephemeris_step,
                PrecomputeConfig::default().ephemeris_step.unwrap()
            );
            (rotation, ephemeris)
        };
        for (rotation, ephemeris) in [
            (InterpolationMethod::Linear, InterpolationMethod::Linear),
            (
                InterpolationMethod::Lagrange { degree: 3 },
                InterpolationMethod::Linear,
            ),
            (
                InterpolationMethod::Lagrange { degree: 5 },
                InterpolationMethod::Linear,
            ),
            (
                InterpolationMethod::Linear,
                InterpolationMethod::HermiteCubic,
            ),
            (
                InterpolationMethod::Linear,
                InterpolationMethod::Lagrange { degree: 3 },
            ),
        ] {
            assert_eq!(methods(rotation, ephemeris), (rotation, ephemeris));
        }
    }

    #[test]
    #[parallel]
    fn test_PrecomputeNeeds_ephemeris_only_for_non_earth_central() {
        let cfg = ForceModelConfig {
            precompute: Some(PrecomputeConfig::default()),
            ..ForceModelConfig::for_body(
                CentralBody::Moon,
                GravityConfiguration::PointMass,
                None,
                None,
                Some(vec![ThirdBody::Earth.into()]),
                false,
                None,
            )
        };
        let needs = PrecomputeNeeds::from_force_config(&cfg).unwrap();
        assert!(needs.rotation.is_none());
        assert!(!needs.ephemeris.as_ref().unwrap().2.is_empty());
        let view = PrecomputeView::empty(&needs);
        assert!(view.rotation.is_none());
        assert!(!view.ephemeris.is_empty());

        let no_ephemeris = ForceModelConfig {
            precompute: Some(PrecomputeConfig {
                ephemeris_step: None,
                ..PrecomputeConfig::default()
            }),
            ..cfg
        };
        assert_eq!(PrecomputeNeeds::from_force_config(&no_ephemeris), None);
    }

    #[test]
    #[parallel]
    fn test_ephemeris_channels_moon_central_srp_occulter() {
        let cfg = ForceModelConfig::for_body(
            CentralBody::Moon,
            GravityConfiguration::PointMass,
            None,
            Some(SolarRadiationPressureConfiguration {
                area: ParameterSource::Value(1.0),
                cr: ParameterSource::Value(1.3),
                eclipse_model: EclipseModel::Conical,
                occulting_bodies: vec![OccultingBody::Earth, OccultingBody::Moon],
            }),
            None,
            false,
            Some(ParameterSource::Value(100.0)),
        );
        assert_eq!(
            ephemeris_channels(&cfg),
            vec![
                (
                    ChannelRole::SrpSun,
                    ChannelQuery::SpkPosition {
                        target: 10,
                        center: 301,
                    },
                ),
                (
                    ChannelRole::Occulter(0),
                    ChannelQuery::SpkPosition {
                        target: 399,
                        center: 301,
                    },
                ),
            ]
        );

        let no_eclipse = ForceModelConfig {
            srp: cfg
                .srp
                .clone()
                .map(|srp| SolarRadiationPressureConfiguration {
                    eclipse_model: EclipseModel::None,
                    ..srp
                }),
            ..cfg
        };
        assert_eq!(
            ephemeris_channels(&no_eclipse),
            vec![(
                ChannelRole::SrpSun,
                ChannelQuery::SpkPosition {
                    target: 10,
                    center: 301,
                },
            )]
        );
    }

    #[test]
    #[parallel]
    fn test_ephemeris_channels_roles_and_queries() {
        let cfg = ForceModelConfig {
            third_body: Some(vec![
                ThirdBodyConfiguration {
                    gravity: GravityConfiguration::EarthZonal {
                        degree: ZonalHarmonicsDegree::J2,
                    },
                    ..ThirdBody::Moon.into()
                },
                ThirdBody::Phobos.into(),
                ThirdBody::Venus.into(),
            ]),
            tides: Some(TidesConfiguration {
                solid: Some(SolidTideConfig {
                    frequency_dependent: true,
                    pole_tide: false,
                }),
                ephemeris_source: EphemerisSource::DE440,
                ..TidesConfiguration::default()
            }),
            ..ForceModelConfig::default()
        };
        assert_eq!(
            ephemeris_channels(&cfg),
            vec![
                (
                    ChannelRole::ThirdBody(0),
                    ChannelQuery::ThirdBodyPosition {
                        central: CentralBody::Earth,
                        body: ThirdBody::Moon,
                        source: EphemerisSource::DE440s,
                    },
                ),
                (
                    ChannelRole::ThirdBody(1),
                    ChannelQuery::ThirdBodyPosition {
                        central: CentralBody::Earth,
                        body: ThirdBody::Phobos,
                        source: EphemerisSource::DE440s,
                    },
                ),
                (
                    ChannelRole::ThirdBody(2),
                    ChannelQuery::GeocentricThirdBody {
                        body: ThirdBody::Venus,
                        source: EphemerisSource::DE440s,
                    },
                ),
                (
                    ChannelRole::TideSunMoon,
                    ChannelQuery::SunMoon {
                        source: EphemerisSource::DE440,
                    },
                ),
            ]
        );

        let drag = ForceModelConfig::for_body(
            CentralBody::EMB,
            GravityConfiguration::PointMass,
            Some(DragConfiguration {
                model: AtmosphericModel::Exponential {
                    scale_height: 60e3,
                    rho0: 1e-12,
                    h0: 400e3,
                },
                area: ParameterSource::Value(1.0),
                cd: ParameterSource::Value(2.2),
                body: Some(CentralBody::Earth),
            }),
            None,
            Some(vec![ThirdBody::Sun.into()]),
            false,
            Some(ParameterSource::Value(100.0)),
        );
        assert_eq!(
            ephemeris_channels(&drag),
            vec![
                (
                    ChannelRole::ThirdBody(0),
                    ChannelQuery::ThirdBodyPosition {
                        central: CentralBody::EMB,
                        body: ThirdBody::Sun,
                        source: EphemerisSource::DE440s,
                    },
                ),
                (
                    ChannelRole::DragBody,
                    ChannelQuery::SpkState {
                        target: 399,
                        center: 3,
                    },
                ),
            ]
        );
    }

    fn all_query_kinds() -> Vec<ChannelQuery> {
        vec![
            ChannelQuery::GeocentricThirdBody {
                body: ThirdBody::Moon,
                source: EphemerisSource::DE440s,
            },
            ChannelQuery::SunMoon {
                source: EphemerisSource::DE440s,
            },
            ChannelQuery::ThirdBodyPosition {
                central: CentralBody::Moon,
                body: ThirdBody::Venus,
                source: EphemerisSource::DE440s,
            },
            ChannelQuery::SpkState {
                target: 301,
                center: 399,
            },
            ChannelQuery::SpkPosition {
                target: 10,
                center: 301,
            },
        ]
    }

    /// One store per query, holding derivatives when `method` is `HermiteCubic`.
    fn ephemeris_stores(
        step: f64,
        queries: &[ChannelQuery],
        method: InterpolationMethod,
    ) -> Vec<EphemerisStore> {
        queries
            .iter()
            .map(|q| {
                EphemerisStore::new(q.clone(), step, method == InterpolationMethod::HermiteCubic)
            })
            .collect()
    }

    /// Extends every store over the span between two epochs.
    fn ensure_ephemeris_stores(
        stores: &mut [EphemerisStore],
        interp: &GridInterpolator,
        start: Epoch,
        end: Epoch,
    ) -> Result<(), BraheError> {
        for store in stores {
            store.ensure(interp.span(store.step(), start, end))?;
        }
        Ok(())
    }

    #[test]
    #[serial]
    fn test_EphemerisStore_node_exact() {
        setup_global_test_eop();
        setup_global_test_spice();
        let queries = all_query_kinds();
        let interp = GridInterpolator::new(InterpolationMethod::Linear);
        let mut stores = ephemeris_stores(60.0, &queries, InterpolationMethod::Linear);
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 13.0, 0.0, TimeSystem::UTC);
        let need = NodeRange::bracketing(60.0, t0, t0 + 300.0);
        for store in &mut stores {
            store.ensure(need).unwrap();
        }
        for k in need.k_min..need.k_max {
            let e = need.epoch(k);
            for (i, query) in queries.iter().enumerate() {
                let exact = query.evaluate(e).unwrap();
                assert_eq!(exact.len(), query.dim());
                let value = stores[i].value(&interp, e).unwrap();
                assert_eq!(&value[..query.dim()], exact.as_slice());
                assert!(value[query.dim()..].iter().all(|v| *v == 0.0));
            }
        }
        assert!(stores[0].value(&interp, t0 - 3600.0).is_none());
    }

    #[test]
    #[serial]
    fn test_EphemerisStore_moon_offgrid_error() {
        setup_global_test_eop();
        setup_global_test_spice();
        let queries = vec![
            ChannelQuery::GeocentricThirdBody {
                body: ThirdBody::Moon,
                source: EphemerisSource::DE440s,
            },
            ChannelQuery::GeocentricThirdBody {
                body: ThirdBody::Sun,
                source: EphemerisSource::DE440s,
            },
        ];
        let interp = GridInterpolator::new(InterpolationMethod::Linear);
        let mut stores = ephemeris_stores(60.0, &queries, InterpolationMethod::Linear);
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        for store in &mut stores {
            store
                .ensure(NodeRange::bracketing(60.0, t0, t0 + 86400.0))
                .unwrap();
        }
        let mut max_err = [0.0_f64; 2];
        let mut t = 0.0;
        while t < 86400.0 {
            let e = t0 + t;
            for (i, query) in queries.iter().enumerate() {
                let exact = query.evaluate(e).unwrap();
                let value = stores[i].value(&interp, e).unwrap();
                let err = (0..3)
                    .map(|j| (value[j] - exact[j]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                max_err[i] = max_err[i].max(err);
            }
            t += 7.3;
        }
        println!(
            "max off-grid error: Moon {:.4} m, Sun {:.4} m",
            max_err[0], max_err[1]
        );
        assert!(max_err[0] < 1.5, "Moon max error {}", max_err[0]);
        assert!(max_err[1] < 3.5, "Sun max error {}", max_err[1]);
    }

    #[test]
    #[parallel]
    fn test_EphemerisStore_ensure_returns_first_query_error() {
        let queries = vec![
            ChannelQuery::GeocentricThirdBody {
                body: ThirdBody::Mercury,
                source: EphemerisSource::LowPrecision,
            },
            ChannelQuery::GeocentricThirdBody {
                body: ThirdBody::Venus,
                source: EphemerisSource::LowPrecision,
            },
        ];
        let interp = GridInterpolator::new(InterpolationMethod::Linear);
        let mut stores = ephemeris_stores(60.0, &queries, InterpolationMethod::Linear);
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let err = ensure_ephemeris_stores(&mut stores, &interp, t0, t0 + 600.0).unwrap_err();
        assert!(err.to_string().contains("Mercury"), "{err}");
        assert!(stores[0].coverage().is_none());
    }

    #[test]
    #[serial]
    fn test_PrecomputeView_ephemeris_by_role() {
        setup_global_test_eop();
        setup_global_test_spice();
        let cfg = ForceModelConfig {
            third_body: Some(vec![
                third_body_entry(ThirdBody::Sun, EphemerisSource::LowPrecision),
                third_body_entry(ThirdBody::Moon, EphemerisSource::DE440s),
            ]),
            precompute: Some(PrecomputeConfig::default()),
            ..ForceModelConfig::earth_gravity()
        };
        let needs = PrecomputeNeeds::from_force_config(&cfg).unwrap();
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        assert!(!PrecomputeView::empty(&needs).covers(t0));
        let view = PrecomputeTable::new().view(&needs, t0, t0 + 900.0).unwrap();
        assert!(view.covers_span(t0, t0 + 900.0));
        assert!(!view.covers(t0 + 86400.0));

        let (k, _) = NodeRange::locate(60.0, t0 + 300.0);
        let node = grid_anchor() + k as f64 * 60.0;
        let moon = ChannelQuery::GeocentricThirdBody {
            body: ThirdBody::Moon,
            source: EphemerisSource::DE440s,
        }
        .evaluate(node)
        .unwrap();
        let value = view.ephemeris(&ChannelRole::ThirdBody(1), node).unwrap();
        assert_eq!(&value[..3], moon.as_slice());
        assert!(view.ephemeris(&ChannelRole::ThirdBody(0), node).is_none());
        assert!(view.ephemeris(&ChannelRole::TideSunMoon, node).is_none());
    }

    #[test]
    #[parallel]
    fn test_NodeRange_locate_negative_index() {
        let (k, s) = NodeRange::locate(60.0, grid_anchor() - 90.0);
        assert_eq!(k, -2);
        assert_abs_diff_eq!(s, 0.5, epsilon = 1e-9);
    }

    #[test]
    #[parallel]
    fn test_NodeRange_bracketing_reversed_span() {
        let earlier = grid_anchor() + 1000.0 * 60.0 + 10.0;
        let later = earlier + 20.0;
        assert_eq!(
            NodeRange::bracketing(60.0, later, earlier),
            NodeRange::bracketing(60.0, earlier, later)
        );
        let r = NodeRange::bracketing(60.0, earlier, later);
        assert_eq!(r.k_max - r.k_min + 1, 2);
    }

    #[test]
    #[parallel]
    fn test_RotationStore_node_exact() {
        setup_global_test_eop();
        let mut store = RotationStore::new(600.0);
        let interp = GridInterpolator::new(InterpolationMethod::Linear);
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let need = NodeRange::bracketing(600.0, t0, t0 + 3000.0);
        store.ensure(need);
        for k in need.k_min..need.k_max {
            let e = need.epoch(k);
            let exact = polar_motion(e) * earth_rotation(e) * bias_precession_nutation(e);
            assert_eq!(store.rotation(&interp, e).unwrap(), exact);
        }
    }

    #[test]
    #[parallel]
    fn test_RotationStore_offgrid_error() {
        setup_global_test_eop();
        let mut store = RotationStore::new(600.0);
        let interp = GridInterpolator::new(InterpolationMethod::Linear);
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        store.ensure(NodeRange::bracketing(600.0, t0, t0 + 86400.0));
        let mut max_err: f64 = 0.0;
        let mut t = 0.0;
        while t < 86400.0 {
            let e = t0 + t;
            let exact = rotation_eci_to_ecef(e);
            let approx = store.rotation(&interp, e).unwrap();
            let err = (exact.transpose() * approx - SMatrix3::identity()).norm() / 2f64.sqrt();
            max_err = max_err.max(err);
            t += 7.3;
        }
        assert!(max_err < 1e-11, "max error {max_err}");
    }

    #[test]
    #[parallel]
    fn test_NodeRange_locate_roundtrip() {
        for step in [30.0, 60.0, 600.0, 3600.0] {
            let range = NodeRange {
                step,
                k_min: 0,
                k_max: 0,
            };
            for k in [-1_000_000, -12345, -1, 0, 1, 777, 12345, 1_000_000] {
                assert_eq!(NodeRange::locate(step, range.epoch(k)), (k, 0.0));
            }
        }
    }

    #[test]
    #[parallel]
    fn test_RotationStore_ensure_fills_small_gap() {
        setup_global_test_eop();
        let mut store = RotationStore::new(600.0);
        let interp = GridInterpolator::new(InterpolationMethod::Linear);
        let base = NodeRange {
            step: 600.0,
            k_min: 40000,
            k_max: 40002,
        };
        store.ensure(base);
        assert_eq!(store.nodes_computed, 3);
        let need = NodeRange {
            step: 600.0,
            k_min: base.k_max + 3,
            k_max: base.k_max + 4,
        };
        store.ensure(need);
        assert_eq!(store.nodes_computed, 3 + 2 + 2);
        let cov = store.coverage().unwrap();
        assert_eq!((cov.k_min, cov.k_max), (base.k_min, need.k_max));
        let e = base.epoch(base.k_max) + 700.0;
        assert!(store.rotation(&interp, e).is_some());

        let below = NodeRange {
            step: 600.0,
            k_min: base.k_min - 5,
            k_max: base.k_min - 4,
        };
        store.ensure(below);
        let cov = store.coverage().unwrap();
        assert_eq!((cov.k_min, cov.k_max), (below.k_min, need.k_max));
    }

    #[test]
    #[parallel]
    fn test_RotationStore_outside_range_none() {
        setup_global_test_eop();
        let mut store = RotationStore::new(600.0);
        let interp = GridInterpolator::new(InterpolationMethod::Linear);
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        assert!(store.rotation(&interp, t0).is_none());
        store.ensure(NodeRange::bracketing(600.0, t0, t0 + 100.0));
        assert!(store.rotation(&interp, t0 + 50.0).is_some());
        assert!(store.rotation(&interp, t0 - 3600.0).is_none());
        assert!(store.rotation(&interp, t0 + 3600.0).is_none());
    }

    #[test]
    #[parallel]
    fn test_RotationStore_ensure_appends_only_missing() {
        setup_global_test_eop();
        let mut store = RotationStore::new(600.0);
        let interp = GridInterpolator::new(InterpolationMethod::Linear);
        let t0 = grid_anchor() + 600.0 * 40000.0 + 300.0;
        store.ensure(NodeRange::bracketing(600.0, t0, t0 + 600.0));
        let first = store.coverage().unwrap();
        assert_eq!(first.k_max - first.k_min + 1, 3);
        assert_eq!(store.nodes_computed, 3);

        store.ensure(NodeRange::bracketing(600.0, t0 + 600.0, t0 + 1200.0));
        assert_eq!(store.nodes_computed, 4);
        let cov = store.coverage().unwrap();
        assert_eq!((cov.k_min, cov.k_max), (first.k_min, first.k_max + 1));

        store.ensure(NodeRange::bracketing(600.0, t0 - 600.0, t0));
        assert_eq!(store.nodes_computed, 5);
        let cov = store.coverage().unwrap();
        assert_eq!((cov.k_min, cov.k_max), (first.k_min - 1, first.k_max + 1));
        let e = t0 - 300.0;
        assert_abs_diff_eq!(
            (store.rotation(&interp, e).unwrap() - rotation_eci_to_ecef(e)).norm(),
            0.0,
            epsilon = 1e-9
        );

        let far = NodeRange::bracketing(600.0, t0 + 864000.0, t0 + 864100.0);
        store.ensure(far);
        assert_eq!(store.coverage().unwrap(), far);
    }

    #[test]
    #[parallel]
    fn test_RotationStore_shared_between_interpolators() {
        setup_global_test_eop();
        let t0 = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let linear = GridInterpolator::new(InterpolationMethod::Linear);
        let lagrange = GridInterpolator::new(InterpolationMethod::Lagrange { degree: 3 });
        let mut store = RotationStore::new(600.0);
        store.ensure(lagrange.span(600.0, t0, t0 + 3600.0));
        let before = store.nodes_computed;
        store.ensure(linear.span(600.0, t0, t0 + 3600.0));
        assert_eq!(store.nodes_computed, before);
        let e = t0 + 1234.5;
        assert!(store.rotation(&linear, e).is_some());
        assert!(store.rotation(&lagrange, e).is_some());
    }

    #[test]
    #[serial]
    fn test_EphemerisStore_node_values_match_direct_evaluation() {
        setup_global_test_eop();
        setup_global_test_spice();
        let queries = all_query_kinds();
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 13.0, 0.0, TimeSystem::UTC);
        let mut methods = table_methods();
        methods.push(InterpolationMethod::HermiteCubic);
        for method in methods {
            let interp = GridInterpolator::new(method);
            let mut stores = ephemeris_stores(60.0, &queries, method);
            ensure_ephemeris_stores(&mut stores, &interp, t0, t0 + 300.0).unwrap();
            let linear = NodeRange::bracketing(60.0, t0, t0 + 300.0);
            for k in linear.k_min..linear.k_max {
                let e = linear.epoch(k);
                for (store, query) in stores.iter().zip(&queries) {
                    let exact = query.evaluate(e).unwrap();
                    let value = store.value(&interp, e).unwrap();
                    for (v, x) in value.iter().zip(&exact) {
                        assert_eq!(v.to_bits(), x.to_bits(), "{method:?} {query:?}");
                    }
                    assert!(value[query.dim()..].iter().all(|v| *v == 0.0));
                }
            }
        }

        let moon = ChannelQuery::GeocentricThirdBody {
            body: ThirdBody::Moon,
            source: EphemerisSource::DE440s,
        };
        let sun = ChannelQuery::GeocentricThirdBody {
            body: ThirdBody::Sun,
            source: EphemerisSource::DE440s,
        };
        let queries = vec![moon, sun];
        for (method, limits) in [
            (InterpolationMethod::Linear, [1.5, 3.5]),
            (
                InterpolationMethod::Lagrange { degree: 3 },
                [0.01, f64::INFINITY],
            ),
            (InterpolationMethod::HermiteCubic, [0.01, f64::INFINITY]),
        ] {
            let interp = GridInterpolator::new(method);
            let mut stores = ephemeris_stores(60.0, &queries, method);
            ensure_ephemeris_stores(&mut stores, &interp, t0, t0 + 3600.0).unwrap();
            let mut t = 0.0;
            while t < 3600.0 {
                let e = t0 + t;
                for (i, query) in queries.iter().enumerate() {
                    let exact = query.evaluate(e).unwrap();
                    let value = stores[i].value(&interp, e).unwrap();
                    let err = (0..3)
                        .map(|j| (value[j] - exact[j]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    assert!(err < limits[i], "{method:?} {query:?} error {err}");
                }
                t += 7.3;
            }
        }
    }

    #[test]
    #[parallel]
    fn test_PrecomputeTable_view_without_tables() {
        let needs = PrecomputeNeeds {
            rotation: None,
            ephemeris: None,
            space_weather: false,
        };
        let table = PrecomputeTable::new();
        let t0 = grid_anchor() + 600.0 * 40000.0 + 300.0;
        let view = table.view(&needs, t0, t0 + 3600.0).unwrap();
        assert!(view.covers_span(t0, t0 + 3600.0));
        assert!(view.rotation(t0).is_none());
        assert_eq!(view.rotation_nodes_computed(), 0);
        assert_eq!(table.store_counts(), (0, 0, false));
    }

    #[test]
    #[parallel]
    fn test_PrecomputeTable_debug_reports_store_counts() {
        setup_global_test_eop();
        let table = PrecomputeTable::new();
        assert_eq!(
            format!("{table:?}"),
            "PrecomputeTable { rotation_stores: 0, ephemeris_stores: 0, space_weather: false }"
        );

        let needs = PrecomputeNeeds {
            rotation: Some((600.0, InterpolationMethod::Linear)),
            ephemeris: None,
            space_weather: false,
        };
        let t0 = grid_anchor() + 600.0 * 40000.0 + 300.0;
        table.view(&needs, t0, t0 + 3600.0).unwrap();
        let clone = table.clone();
        assert_eq!(
            format!("{clone:?}"),
            "PrecomputeTable { rotation_stores: 1, ephemeris_stores: 0, space_weather: false }"
        );

        table.clear();
        assert_eq!(
            format!("{clone:?}"),
            "PrecomputeTable { rotation_stores: 0, ephemeris_stores: 0, space_weather: false }"
        );
    }

    #[test]
    #[parallel]
    fn test_PrecomputeTable_view_covered_span_computes_nothing() {
        setup_global_test_eop();
        let cfg = ForceModelConfig {
            precompute: Some(PrecomputeConfig {
                frame_rotation_step: Some(600.0),
                ..PrecomputeConfig::default()
            }),
            ..ForceModelConfig::earth_gravity()
        };
        let needs = PrecomputeNeeds::from_force_config(&cfg).unwrap();
        let table = PrecomputeTable::new();
        let t0 = grid_anchor() + 600.0 * 40000.0 + 300.0;
        let first = table.view(&needs, t0, t0 + 3600.0).unwrap();
        let computed = first.rotation_nodes_computed();
        assert!(computed > 0);

        let second = table.view(&needs, t0 + 600.0, t0 + 1200.0).unwrap();
        assert_eq!(second.rotation_nodes_computed(), computed);
        assert!(second.covers_span(t0, t0 + 3600.0));
        assert!(Arc::ptr_eq(
            second.rotation_store().unwrap(),
            first.rotation_store().unwrap()
        ));
    }

    fn table_methods() -> Vec<InterpolationMethod> {
        vec![
            InterpolationMethod::Linear,
            InterpolationMethod::Lagrange { degree: 1 },
            InterpolationMethod::Lagrange { degree: 3 },
            InterpolationMethod::Lagrange { degree: 4 },
            InterpolationMethod::Lagrange { degree: 5 },
        ]
    }

    #[test]
    #[parallel]
    fn test_RotationStore_node_exact_all_methods() {
        setup_global_test_eop();
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        for method in table_methods() {
            let interp = GridInterpolator::new(method);
            let mut store = RotationStore::new(600.0);
            let need = interp.span(600.0, t0, t0 + 3000.0);
            store.ensure(need);
            let linear = NodeRange::bracketing(600.0, t0, t0 + 3000.0);
            for k in linear.k_min..linear.k_max {
                let e = linear.epoch(k);
                let exact = polar_motion(e) * earth_rotation(e) * bias_precession_nutation(e);
                assert_eq!(
                    store.rotation(&interp, e).unwrap(),
                    exact,
                    "{method:?} node {k}"
                );
            }
        }
    }

    /// Maximum rotation error, in radians, of a frame-rotation table over one
    /// day sampled every 7.3 s.
    fn rotation_offgrid_error(step: f64, method: InterpolationMethod) -> f64 {
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let interp = GridInterpolator::new(method);
        let mut store = RotationStore::new(step);
        store.ensure(interp.span(step, t0, t0 + 86400.0));
        let mut max_err: f64 = 0.0;
        let mut t = 0.0;
        while t < 86400.0 {
            let e = t0 + t;
            let exact = rotation_eci_to_ecef(e);
            let approx = store.rotation(&interp, e).unwrap();
            let err = (exact.transpose() * approx - SMatrix3::identity()).norm() / 2f64.sqrt();
            max_err = max_err.max(err);
            t += 7.3;
        }
        max_err
    }

    #[test]
    #[parallel]
    fn test_RotationStore_lagrange_offgrid_error() {
        setup_global_test_eop();
        let linear = rotation_offgrid_error(600.0, InterpolationMethod::Linear);
        let lagrange = rotation_offgrid_error(600.0, InterpolationMethod::Lagrange { degree: 3 });
        println!(
            "rotation off-grid error at 600 s: linear {linear:.3e}, Lagrange 3 {lagrange:.3e}"
        );
        assert!(
            lagrange < linear,
            "Lagrange 3 {lagrange} vs linear {linear}"
        );
    }

    #[test]
    #[parallel]
    fn test_RotationStore_lagrange_coverage_padding() {
        setup_global_test_eop();
        let t0 = grid_anchor() + 600.0 * 40000.0 + 100.0;
        let t1 = t0 + 1750.0;
        let linear = NodeRange::bracketing(600.0, t0, t1);
        for (degree, below, above) in [(5, 2, 2), (4, 2, 2)] {
            let method = InterpolationMethod::Lagrange { degree };
            let interp = GridInterpolator::new(method);
            let mut store = RotationStore::new(600.0);
            let need = interp.span(600.0, t0, t1);
            assert_eq!(
                (need.k_min, need.k_max),
                (linear.k_min - below, linear.k_max + above),
                "{method:?}"
            );
            store.ensure(need);
            assert!(store.holds(need));
            let mut t = 0.0;
            while t <= t1 - t0 {
                assert!(
                    store.rotation(&interp, t0 + t).is_some(),
                    "{method:?} at {t}"
                );
                t += 10.0;
            }
            assert!(store.rotation(&interp, t1).is_some());
            let last = linear.epoch(linear.k_max - 1) + 599.0;
            assert!(store.rotation(&interp, last).is_some(), "{method:?}");

            let mut short = RotationStore::new(600.0);
            short.ensure(NodeRange {
                step: 600.0,
                k_min: need.k_min + 1,
                k_max: need.k_max,
            });
            assert!(short.rotation(&interp, t0).is_none(), "{method:?}");
            let mut short = RotationStore::new(600.0);
            short.ensure(NodeRange {
                step: 600.0,
                k_min: need.k_min,
                k_max: need.k_max - 1,
            });
            assert!(short.rotation(&interp, last).is_none(), "{method:?}");
        }
    }

    #[test]
    #[parallel]
    fn test_PrecomputeView_lagrange_covers_matches_lookup() {
        setup_global_test_eop();
        let cfg = ForceModelConfig {
            precompute: Some(PrecomputeConfig {
                ephemeris_step: None,
                frame_rotation_interpolation: InterpolationMethod::Lagrange { degree: 5 },
                ..PrecomputeConfig::default()
            }),
            ..ForceModelConfig::earth_gravity()
        };
        let needs = PrecomputeNeeds::from_force_config(&cfg).unwrap();
        let table = PrecomputeTable::new();
        let t0 = grid_anchor() + 600.0 * 40000.0 + 100.0;
        let view = table.view(&needs, t0, t0 + 1700.0).unwrap();
        assert!(view.covers_span(t0, t0 + 1700.0));
        let mut t = -1200.0;
        while t <= 3000.0 {
            let e = t0 + t;
            assert_eq!(view.covers(e), view.rotation(e).is_some(), "offset {t}");
            t += 50.0;
        }
        assert!(!view.covers(t0 + 3000.0));
        let view = table.view(&needs, t0 + 3000.0, t0 + 3000.0).unwrap();
        assert!(view.covers(t0 + 3000.0));
        assert!(view.rotation(t0 + 3000.0).is_some());
    }

    /// Needs reading only geocentric third-body ephemeris channels on a 60 s grid.
    fn third_body_needs(
        bodies: &[(ThirdBody, EphemerisSource)],
        method: InterpolationMethod,
    ) -> PrecomputeNeeds {
        PrecomputeNeeds {
            rotation: None,
            ephemeris: Some((
                60.0,
                method,
                bodies
                    .iter()
                    .enumerate()
                    .map(|(i, (body, source))| {
                        (
                            ChannelRole::ThirdBody(i),
                            ChannelQuery::GeocentricThirdBody {
                                body: body.clone(),
                                source: *source,
                            },
                        )
                    })
                    .collect(),
            )),
            space_weather: false,
        }
    }

    #[test]
    #[serial]
    fn test_PrecomputeTable_cross_model_reuses_common_store() {
        setup_global_test_eop();
        setup_global_test_spice();
        let linear = InterpolationMethod::Linear;
        let needs_sun = third_body_needs(&[(ThirdBody::Sun, EphemerisSource::DE440s)], linear);
        let needs_sun_moon = third_body_needs(
            &[
                (ThirdBody::Sun, EphemerisSource::DE440s),
                (ThirdBody::Moon, EphemerisSource::DE440s),
            ],
            linear,
        );
        let table = PrecomputeTable::new();
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 13.0, 0.0, TimeSystem::UTC);
        let sun_only = table.view(&needs_sun, t0, t0 + 3600.0).unwrap();
        let sun_computed = sun_only
            .ephemeris_store(&ChannelRole::ThirdBody(0))
            .unwrap()
            .nodes_computed;

        let both = table.view(&needs_sun_moon, t0, t0 + 7200.0).unwrap();
        let interp = GridInterpolator::new(linear);
        let first_span = interp.span(60.0, t0, t0 + 3600.0);
        let full_span = interp.span(60.0, t0, t0 + 7200.0);
        let sun = both.ephemeris_store(&ChannelRole::ThirdBody(0)).unwrap();
        assert_eq!(
            sun.nodes_computed - sun_computed,
            (full_span.k_max - first_span.k_max) as usize
        );
        let moon = both.ephemeris_store(&ChannelRole::ThirdBody(1)).unwrap();
        assert!(moon.holds(full_span));
        assert!(both.covers_span(t0, t0 + 7200.0));
        assert_eq!(table.store_counts(), (0, 2, false));
    }

    #[test]
    #[serial]
    fn test_PrecomputeTable_distinct_sources_distinct_stores() {
        setup_global_test_eop();
        setup_global_test_spice();
        let linear = InterpolationMethod::Linear;
        let sources = [
            EphemerisSource::DE440s,
            EphemerisSource::SPK(SPICEKernel::DE440s),
        ];
        let table = PrecomputeTable::new();
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 13.0, 0.0, TimeSystem::UTC);
        let (k, _) = NodeRange::locate(60.0, t0 + 300.0);
        let node = grid_anchor() + k as f64 * 60.0;
        let mut stores = Vec::new();
        for source in sources {
            let view = table
                .view(
                    &third_body_needs(&[(ThirdBody::Sun, source)], linear),
                    t0,
                    t0 + 900.0,
                )
                .unwrap();
            let exact = ChannelQuery::GeocentricThirdBody {
                body: ThirdBody::Sun,
                source,
            }
            .evaluate(node)
            .unwrap();
            let value = view.ephemeris(&ChannelRole::ThirdBody(0), node).unwrap();
            for (v, x) in value.iter().zip(&exact) {
                assert_eq!(v.to_bits(), x.to_bits(), "{source:?}");
            }
            stores.push(Arc::clone(
                view.ephemeris_store(&ChannelRole::ThirdBody(0)).unwrap(),
            ));
        }
        assert!(!Arc::ptr_eq(&stores[0], &stores[1]));
        assert_eq!(table.store_counts(), (0, 2, false));
    }

    #[test]
    #[serial]
    fn test_PrecomputeTable_hermite_and_linear_use_separate_stores() {
        setup_global_test_eop();
        setup_global_test_spice();
        let bodies = [(ThirdBody::Moon, EphemerisSource::DE440s)];
        let table = PrecomputeTable::new();
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 13.0, 0.0, TimeSystem::UTC);
        let linear = table
            .view(
                &third_body_needs(&bodies, InterpolationMethod::Linear),
                t0,
                t0 + 900.0,
            )
            .unwrap();
        let hermite = table
            .view(
                &third_body_needs(&bodies, InterpolationMethod::HermiteCubic),
                t0,
                t0 + 900.0,
            )
            .unwrap();
        let role = ChannelRole::ThirdBody(0);
        assert!(!linear.ephemeris_store(&role).unwrap().derivatives());
        assert!(hermite.ephemeris_store(&role).unwrap().derivatives());
        assert!(!Arc::ptr_eq(
            linear.ephemeris_store(&role).unwrap(),
            hermite.ephemeris_store(&role).unwrap()
        ));
        assert_eq!(table.store_counts(), (0, 2, false));
    }

    #[test]
    #[serial]
    fn test_PrecomputeTable_view_error_keeps_stores() {
        // de440s ends on 2150-01-22, so the Sun store cannot extend two days
        // past this epoch.
        setup_global_test_eop();
        setup_global_test_spice();
        let mut needs = third_body_needs(
            &[(ThirdBody::Sun, EphemerisSource::DE440s)],
            InterpolationMethod::Linear,
        );
        needs.rotation = Some((600.0, InterpolationMethod::Linear));
        let table = PrecomputeTable::new();
        let t0 = Epoch::from_datetime(2150, 1, 20, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let first = table.view(&needs, t0, t0 + 3600.0).unwrap();
        let rotation_nodes = first.rotation_nodes_computed();
        let sun = ChannelRole::ThirdBody(0);
        let sun_coverage = first.ephemeris_store(&sun).unwrap().coverage();
        assert!(sun_coverage.is_some());
        drop(first);

        assert!(table.view(&needs, t0, t0 + 2.0 * 86400.0).is_err());
        assert_eq!(table.store_counts(), (1, 1, false));

        let again = table.view(&needs, t0, t0 + 3600.0).unwrap();
        assert_eq!(again.rotation_nodes_computed(), rotation_nodes);
        assert_eq!(
            again.ephemeris_store(&sun).unwrap().coverage(),
            sun_coverage
        );
        assert!(again.covers_span(t0, t0 + 3600.0));
    }

    /// Rotation store on the 600 s grid holding nodes `k_min..=k_max`.
    fn rotation_store_over(k_min: i64, k_max: i64) -> RotationStore {
        let mut store = RotationStore::new(600.0);
        store.ensure(NodeRange {
            step: 600.0,
            k_min,
            k_max,
        });
        store
    }

    #[test]
    #[parallel]
    fn test_reinstall_store_merges_touching_stores() {
        setup_global_test_eop();
        let range = |k_min, k_max| NodeRange {
            step: 600.0,
            k_min,
            k_max,
        };
        let same = |s: &RotationStore| s.step() == 600.0;
        let direct = rotation_store_over(0, 30);
        let interp = GridInterpolator::new(InterpolationMethod::Linear);

        let mut extended = rotation_store_over(0, 10);
        extended.ensure(range(0, 20));
        let extended = Arc::new(extended);
        let late = Arc::new(rotation_store_over(10, 30));
        for (current, returning, need) in [
            (&extended, &late, range(10, 30)),
            (&late, &extended, range(0, 20)),
        ] {
            let mut stores = vec![Arc::clone(current)];
            let mut ours = Arc::clone(returning);
            reinstall_store(&mut stores, &mut ours, same, |s| s.holds(need));
            assert_eq!(stores.len(), 1);
            assert_eq!(stores[0].coverage(), Some(range(0, 30)));
            assert!(Arc::ptr_eq(&stores[0], &ours));
            for k in 0..30 {
                let e = range(0, 30).epoch(k);
                assert_eq!(
                    stores[0].rotation(&interp, e).unwrap(),
                    direct.rotation(&interp, e).unwrap()
                );
            }
        }

        let adjacent = Arc::new(rotation_store_over(21, 25));
        let mut stores = vec![Arc::clone(&adjacent)];
        let mut ours = Arc::clone(&extended);
        reinstall_store(&mut stores, &mut ours, same, |s| s.holds(range(0, 20)));
        assert_eq!(stores[0].coverage(), Some(range(0, 25)));

        let wide = Arc::new(rotation_store_over(0, 30));
        let narrow = Arc::new(rotation_store_over(5, 8));
        let mut stores = vec![Arc::clone(&wide)];
        let mut ours = Arc::clone(&narrow);
        reinstall_store(&mut stores, &mut ours, same, |s| s.holds(range(5, 8)));
        assert!(Arc::ptr_eq(&stores[0], &wide));
        assert!(Arc::ptr_eq(&ours, &wide));
        let mut stores = vec![Arc::clone(&narrow)];
        let mut ours = Arc::clone(&wide);
        reinstall_store(&mut stores, &mut ours, same, |s| s.holds(range(0, 30)));
        assert!(Arc::ptr_eq(&stores[0], &wide));

        let far = Arc::new(rotation_store_over(40, 45));
        let mut stores = vec![Arc::clone(&narrow)];
        let mut ours = Arc::clone(&far);
        reinstall_store(&mut stores, &mut ours, same, |s| s.holds(range(40, 45)));
        assert!(Arc::ptr_eq(&stores[0], &far));
        let mut stores = vec![Arc::clone(&narrow)];
        let mut ours = Arc::clone(&far);
        reinstall_store(&mut stores, &mut ours, same, |s| s.holds(range(5, 8)));
        assert!(Arc::ptr_eq(&stores[0], &narrow));
        assert!(Arc::ptr_eq(&ours, &narrow));

        let mut stores = Vec::new();
        let mut ours = Arc::clone(&narrow);
        reinstall_store(&mut stores, &mut ours, same, |s| s.holds(range(5, 8)));
        assert_eq!(stores.len(), 1);
        assert!(Arc::ptr_eq(&stores[0], &narrow));
    }

    #[test]
    #[parallel]
    fn test_resolve_store_space_weather_union() {
        setup_global_test_space_weather();
        let mut early = SpaceWeatherStore::new();
        early.ensure(60381, 60383);
        let mut late = SpaceWeatherStore::new();
        late.ensure(60390, 60392);
        let current = Arc::new(early);
        let mut ours = Arc::new(late);
        let kept = resolve_store(&current, &mut ours, |s| s.holds(60390, 60392));
        assert!(kept.holds(60381, 60383));
        assert!(kept.holds(60390, 60392));
        assert!(!kept.holds(60384, 60389));
        assert_eq!(kept.day(60381), current.day(60381));
    }

    #[test]
    #[parallel]
    fn test_Checkout_from_before_clear_not_reinstalled() {
        setup_global_test_eop();
        let needs = PrecomputeNeeds {
            rotation: Some((600.0, InterpolationMethod::Linear)),
            ephemeris: None,
            space_weather: false,
        };
        let table = PrecomputeTable::new();
        let t0 = grid_anchor() + 600.0 * 40000.0 + 300.0;
        table.view(&needs, t0, t0 + 3600.0).unwrap();

        let mut checkout = Checkout::begin(&table, &needs, t0, t0 + 7200.0);
        assert_eq!(table.store_counts(), (0, 0, false));
        table.clear();
        checkout.extend().unwrap();
        let view = checkout.finish();
        assert!(view.covers_span(t0, t0 + 7200.0));
        assert_eq!(table.store_counts(), (0, 0, false));

        let stale = Checkout::begin(&table, &needs, t0, t0 + 7200.0);
        let taken = Arc::clone(
            stale
                .view
                .as_ref()
                .and_then(|v| v.rotation_store())
                .unwrap(),
        );
        table.clear();
        let fresh = table.view(&needs, t0, t0 + 600.0).unwrap();
        drop(stale);
        let current = table.snapshot(&needs);
        assert!(Arc::ptr_eq(
            current.rotation_store().unwrap(),
            fresh.rotation_store().unwrap()
        ));
        assert!(!Arc::ptr_eq(current.rotation_store().unwrap(), &taken));
        assert_eq!(current.rotation_coverage(), fresh.rotation_coverage());
    }

    #[test]
    #[parallel]
    fn test_PrecomputeTable_clear_keeps_old_view_valid() {
        setup_global_test_eop();
        let needs = PrecomputeNeeds {
            rotation: Some((600.0, InterpolationMethod::Linear)),
            ephemeris: None,
            space_weather: false,
        };
        let table = PrecomputeTable::new();
        let t0 = grid_anchor() + 600.0 * 40000.0 + 300.0;
        let e = t0 + 1234.5;
        let v1 = table.view(&needs, t0, t0 + 3600.0).unwrap();
        let r1 = v1.rotation(e).unwrap();

        table.clear();
        assert_eq!(table.store_counts(), (0, 0, false));
        assert_eq!(v1.rotation(e).unwrap(), r1);

        let v2 = table.view(&needs, t0, t0 + 3600.0).unwrap();
        assert!(!Arc::ptr_eq(
            v1.rotation_store().unwrap(),
            v2.rotation_store().unwrap()
        ));
        assert_eq!(
            v2.rotation_nodes_computed(),
            v1.rotation_store()
                .unwrap()
                .coverage()
                .map_or(0, |c| { (c.k_max - c.k_min + 1) as usize })
        );
        assert!(v2.rotation_nodes_computed() > 0);
        let r2 = v2.rotation(e).unwrap();
        for (a, b) in r1.iter().zip(r2.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    #[serial]
    fn test_EphemerisStore_node_exact_all_methods() {
        setup_global_test_eop();
        setup_global_test_spice();
        let queries = all_query_kinds();
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 13.0, 0.0, TimeSystem::UTC);
        let mut methods = table_methods();
        methods.push(InterpolationMethod::HermiteCubic);
        for method in methods {
            let interp = GridInterpolator::new(method);
            let mut stores = ephemeris_stores(60.0, &queries, method);
            ensure_ephemeris_stores(&mut stores, &interp, t0, t0 + 300.0).unwrap();
            let linear = NodeRange::bracketing(60.0, t0, t0 + 300.0);
            for k in linear.k_min..linear.k_max {
                let e = linear.epoch(k);
                for (i, query) in queries.iter().enumerate() {
                    let exact = query.evaluate(e).unwrap();
                    let value = stores[i].value(&interp, e).unwrap();
                    assert_eq!(
                        &value[..query.dim()],
                        exact.as_slice(),
                        "{method:?} {query:?}"
                    );
                    assert!(value[query.dim()..].iter().all(|v| *v == 0.0));
                }
            }
        }
    }

    #[test]
    #[serial]
    fn test_ChannelQuery_derivative_matches_finite_difference() {
        setup_global_test_eop();
        setup_global_test_spice();
        let e = Epoch::from_datetime(2024, 3, 1, 0, 0, 13.0, 0.0, TimeSystem::UTC);
        let mut queries = all_query_kinds();
        queries.push(ChannelQuery::ThirdBodyPosition {
            central: CentralBody::EMB,
            body: ThirdBody::Earth,
            source: EphemerisSource::DE440s,
        });
        queries.push(ChannelQuery::GeocentricThirdBody {
            body: ThirdBody::JupiterBarycenter,
            source: EphemerisSource::DE440s,
        });
        // Planet centres resolve through a satellite-system kernel (mar099s)
        // leg: Mars as target and as centre on the kernel-scoped path, and
        // the geocentric planet-centre ephemeris.
        queries.push(ChannelQuery::ThirdBodyPosition {
            central: CentralBody::Earth,
            body: ThirdBody::Mars,
            source: EphemerisSource::DE440s,
        });
        queries.push(ChannelQuery::ThirdBodyPosition {
            central: CentralBody::Mars,
            body: ThirdBody::Sun,
            source: EphemerisSource::DE440s,
        });
        queries.push(ChannelQuery::GeocentricThirdBody {
            body: ThirdBody::Mars,
            source: EphemerisSource::DE440s,
        });
        for query in queries {
            query.load_kernels().unwrap();
            let dim = query.dim();
            let node = query.evaluate_with_derivative(e).unwrap();
            assert_eq!(node.len(), 2 * dim);
            assert_eq!(
                &node[..dim],
                query.evaluate(e).unwrap().as_slice(),
                "{query:?}"
            );
            let h = 1.0;
            let plus = query.evaluate(e + h).unwrap();
            let minus = query.evaluate(e - h).unwrap();
            for j in 0..dim {
                let fd = (plus[j] - minus[j]) / (2.0 * h);
                let derivative = node[dim + j];
                assert!(
                    (derivative - fd).abs() <= 1e-6 * fd.abs().max(1e-3),
                    "{query:?} component {j}: {derivative} vs {fd}"
                );
            }
        }
    }

    /// Maximum Moon and Sun position errors, in meters, of an ephemeris table
    /// over one day sampled every 7.3 s.
    fn sun_moon_offgrid_error(step: f64, method: InterpolationMethod) -> [f64; 2] {
        let queries = vec![
            ChannelQuery::GeocentricThirdBody {
                body: ThirdBody::Moon,
                source: EphemerisSource::DE440s,
            },
            ChannelQuery::GeocentricThirdBody {
                body: ThirdBody::Sun,
                source: EphemerisSource::DE440s,
            },
        ];
        let t0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let interp = GridInterpolator::new(method);
        let mut stores = ephemeris_stores(step, &queries, method);
        ensure_ephemeris_stores(&mut stores, &interp, t0, t0 + 86400.0).unwrap();
        let mut max_err = [0.0_f64; 2];
        let mut t = 0.0;
        while t < 86400.0 {
            let e = t0 + t;
            for (i, query) in queries.iter().enumerate() {
                let exact = query.evaluate(e).unwrap();
                let value = stores[i].value(&interp, e).unwrap();
                let err = (0..3)
                    .map(|j| (value[j] - exact[j]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                max_err[i] = max_err[i].max(err);
            }
            t += 7.3;
        }
        max_err
    }

    #[test]
    #[serial]
    fn test_EphemerisStore_higher_order_moon_offgrid_error() {
        setup_global_test_eop();
        setup_global_test_spice();
        for method in [
            InterpolationMethod::Lagrange { degree: 3 },
            InterpolationMethod::HermiteCubic,
        ] {
            let [moon, sun] = sun_moon_offgrid_error(60.0, method);
            println!("{method:?} off-grid error at 60 s: Moon {moon:.3e} m, Sun {sun:.3e} m");
            assert!(moon < 0.01, "{method:?} Moon max error {moon}");
        }
    }

    /// Reinstalls the standard test space-weather provider when dropped, so a
    /// test that installs another provider restores it even when an assertion
    /// fails.
    struct RestoreTestSpaceWeather;

    impl Drop for RestoreTestSpaceWeather {
        fn drop(&mut self) {
            setup_global_test_space_weather();
        }
    }

    /// Epochs at each 3-hour bin boundary of a UT1 day, offset by -1 ms, 0
    /// and +1 ms.
    fn space_weather_bin_epochs(day_mjd: f64) -> Vec<Epoch> {
        let midnight = Epoch::from_mjd(day_mjd, TimeSystem::UT1);
        (0..8)
            .flat_map(|bin| {
                let boundary = midnight + bin as f64 * 10800.0;
                [boundary - 1e-3, boundary, boundary + 1e-3]
            })
            .collect()
    }

    /// Asserts that every lookup and the NRLMSISE-00 density read through one
    /// filled store equal the global-provider path bitwise at each epoch.
    fn assert_space_weather_store_matches_global(epochs: &[Epoch]) {
        let config = NRLMSISE00Config::default();
        let geod = [-74.0, 40.7, 400e3];
        let x_ecef = Vector3::new(R_EARTH + 400e3, 0.0, 0.0);
        let mut store = SpaceWeatherStore::new();
        for epoch in epochs {
            let (first, last) = SpaceWeatherStore::day_range(*epoch, *epoch);
            store.ensure(first, last);
            let sw = TabulatedSpaceWeather::new(&store);
            let mjd = epoch.mjd_as_time_system(TimeSystem::UT1);
            for offset in [0.0, -0.125, -1.0, -57.0 / 24.0] {
                let m = mjd + offset;
                assert_eq!(
                    sw.ap_daily(m).unwrap().to_bits(),
                    get_global_ap_daily(m).unwrap().to_bits()
                );
                assert_eq!(
                    sw.ap(m).unwrap().to_bits(),
                    get_global_ap(m).unwrap().to_bits()
                );
                assert_eq!(
                    sw.f107_observed(m).unwrap().to_bits(),
                    get_global_f107_observed(m).unwrap().to_bits()
                );
                assert_eq!(
                    sw.f107_obs_avg81(m).unwrap().to_bits(),
                    get_global_f107_obs_avg81(m).unwrap().to_bits()
                );
            }
            let cached = density_nrlmsise00_geod_with(epoch, &geod, &config, &sw).unwrap();
            let global = density_nrlmsise00_geod(epoch, &geod, &config).unwrap();
            assert_eq!(cached.to_bits(), global.to_bits(), "epoch {epoch}");
            let cached = density_nrlmsise00_with(epoch, x_ecef, &config, &sw).unwrap();
            let global = density_nrlmsise00(epoch, x_ecef, &config).unwrap();
            assert_eq!(cached.to_bits(), global.to_bits(), "epoch {epoch}");
        }
    }

    /// Epochs on the first day after the daily-predicted section and five
    /// days into the monthly-predicted section.
    fn monthly_predicted_epochs() -> Vec<Epoch> {
        let last_daily = get_global_sw_mjd_last_daily_predicted().floor();
        let mut epochs = space_weather_bin_epochs(last_daily + 1.0);
        epochs.extend(space_weather_bin_epochs(last_daily + 5.0));
        epochs
    }

    #[test]
    #[parallel]
    fn test_SpaceWeatherStore_matches_provider_file() {
        setup_global_test_eop();
        setup_global_test_space_weather();
        let mut epochs = space_weather_bin_epochs(60384.0);
        epochs.extend(space_weather_bin_epochs(60385.0));
        epochs.extend(monthly_predicted_epochs());
        epochs.extend(space_weather_bin_epochs(
            get_global_sw_mjd_max().floor() + 30.0,
        ));
        assert_space_weather_store_matches_global(&epochs);
    }

    #[test]
    #[serial]
    fn test_SpaceWeatherStore_matches_provider_zero_extrapolation() {
        setup_global_test_eop();
        let _restore = RestoreTestSpaceWeather;
        set_global_space_weather_provider(
            FileSpaceWeatherProvider::from_file(
                &get_test_space_weather_filepath(),
                SpaceWeatherExtrapolation::Zero,
            )
            .unwrap(),
        );
        let epochs = monthly_predicted_epochs();
        let last_daily = get_global_sw_mjd_last_daily_predicted();
        assert_eq!(get_global_ap(last_daily + 5.0).unwrap(), 0.0);
        assert_space_weather_store_matches_global(&epochs);
    }

    #[test]
    #[serial]
    fn test_SpaceWeatherStore_matches_static_provider() {
        setup_global_test_eop();
        let _restore = RestoreTestSpaceWeather;
        set_global_space_weather_provider(StaticSpaceWeatherProvider::from_values(
            3.0, 15.0, 150.0, 145.0, 100,
        ));
        let mut epochs = space_weather_bin_epochs(60384.0);
        epochs.extend(space_weather_bin_epochs(70000.0));
        assert_space_weather_store_matches_global(&epochs);
    }

    #[test]
    #[serial]
    fn test_SpaceWeatherStore_missing_day_falls_back_to_provider() {
        setup_global_test_eop();
        let _restore = RestoreTestSpaceWeather;
        set_global_space_weather_provider(
            FileSpaceWeatherProvider::from_file(
                &get_test_space_weather_filepath(),
                SpaceWeatherExtrapolation::Error,
            )
            .unwrap(),
        );
        let last = get_global_sw_mjd_last_daily_predicted().floor() as i64;
        let mut store = SpaceWeatherStore::new();
        store.ensure(last - 1, last + 2);
        assert!(store.day(last).unwrap().ap.is_some());
        for day in [last + 1, last + 2] {
            assert!(store.day(day).unwrap().ap.is_none());
        }

        let sw = TabulatedSpaceWeather::new(&store);
        for day in [last, last + 1, last + 2] {
            let mjd = day as f64 + 0.25;
            assert_eq!(
                sw.ap_daily(mjd).map_err(|e| e.to_string()),
                get_global_ap_daily(mjd).map_err(|e| e.to_string())
            );
            assert_eq!(
                sw.ap(mjd).map_err(|e| e.to_string()),
                get_global_ap(mjd).map_err(|e| e.to_string())
            );
            assert_eq!(
                sw.f107_observed(mjd).map_err(|e| e.to_string()),
                get_global_f107_observed(mjd).map_err(|e| e.to_string())
            );
            assert_eq!(
                sw.f107_obs_avg81(mjd).map_err(|e| e.to_string()),
                get_global_f107_obs_avg81(mjd).map_err(|e| e.to_string())
            );
        }
        assert!(sw.ap(last as f64 + 1.25).is_err());

        let config = NRLMSISE00Config::default();
        let x_ecef = Vector3::new(R_EARTH + 400e3, 0.0, 0.0);
        for day in [last, last + 1, last + 2] {
            let epoch = Epoch::from_mjd(day as f64 + 0.25, TimeSystem::UT1);
            let tabulated = density_nrlmsise00_with(&epoch, x_ecef, &config, &sw);
            let direct = density_nrlmsise00(&epoch, x_ecef, &config);
            match (tabulated, direct) {
                (Ok(a), Ok(b)) => assert_eq!(a.to_bits(), b.to_bits()),
                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
                (a, b) => panic!("mismatch: {a:?} vs {b:?}"),
            }
        }
    }

    #[test]
    #[parallel]
    fn test_SpaceWeatherStore_day_range_includes_history() {
        setup_global_test_eop();
        let e = Epoch::from_mjd(60384.25, TimeSystem::UT1);
        assert_eq!(SpaceWeatherStore::day_range(e, e + 86400.0), (60381, 60385));
        assert_eq!(SpaceWeatherStore::day_range(e + 86400.0, e), (60381, 60385));
    }

    #[test]
    #[parallel]
    fn test_SpaceWeatherStore_day_range_at_matches_day_range() {
        setup_global_test_eop();
        for epoch in space_weather_bin_epochs(60384.0) {
            assert_eq!(
                SpaceWeatherStore::day_range_at(epoch),
                SpaceWeatherStore::day_range(epoch, epoch)
            );
        }
    }

    #[test]
    #[parallel]
    fn test_SpaceWeatherStore_ensure_fills_only_missing_days() {
        setup_global_test_space_weather();
        let mut store = SpaceWeatherStore::new();
        assert!(!store.holds(60381, 60385));
        store.ensure(60381, 60385);
        assert!(store.holds(60381, 60385));
        assert!(!store.holds(60383, 60387));
        store.ensure(60383, 60387);
        assert!(store.holds(60383, 60387));
        assert_eq!(store.days_filled, 5 + 2);
    }
}
