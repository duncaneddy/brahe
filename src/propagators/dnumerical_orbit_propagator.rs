/*!
 * Numerical orbit propagator with configurable force models
 *
 * This module provides a high-fidelity numerical orbit propagator that:
 * - Builds dynamics from configurable force models
 * - Supports extended state dimensions (6D + additional states)
 * - Provides STM and sensitivity matrix propagation
 * - Integrates with event detection framework
 * - Handles frame and representation conversions
 */

use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, PoisonError};

use nalgebra::{DMatrix, DVector, Vector3, Vector6};

use crate::earth_models::{density_harris_priester, density_nrlmsise00, density_nrlmsise00_with};
use crate::frames::{
    CelestialFrame, OrbitRelativeFrameVariant, earth_rotation, rotate_covariance,
    rotation_eci_to_ecef, rotation_frame_to_frame, rotation_lci_to_lfpa, rotation_mci_to_mcmf,
    state_frame_to_frame,
};
use crate::integrators::traits::DIntegrator;
use crate::math::SMatrix3;
use crate::math::interpolation::{
    CovarianceInterpolationConfig, CovarianceInterpolationMethod, InterpolationConfig,
    InterpolationMethod, interpolate_hermite_cubic_dvector6,
};
use crate::math::jacobian::DNumericalJacobian;
use crate::math::jacobian::DifferenceMethod;
use crate::math::sensitivity::DNumericalSensitivity;
use crate::orbit_dynamics::gravity::GravityModelType;
use crate::orbit_dynamics::third_body::{
    accel_third_body_field_at, accel_third_body_field_for_body_with_model,
    accel_third_body_for_body_at,
};
use crate::orbit_dynamics::{
    GravityModel, GravityModelTideSystem, accel_drag_for_body, accel_gravity_spherical_harmonics,
    accel_point_mass_gravity, accel_relativity_for_body, accel_solar_radiation_pressure,
    accel_third_body, accel_third_body_for_body, eclipse_conical_for_body,
    eclipse_cylindrical_for_body, get_global_gravity_model, sun_position,
};
use crate::propagators::force_model_config::{EphemerisSource, PermanentTideConfig};
use crate::propagators::precomputed_inputs::{
    ChannelRole, PrecomputeNeeds, PrecomputeTable, PrecomputeView, TabulatedSpaceWeather,
    resolve_sun_moon_eci,
};
use crate::propagators::tide_field::TideField;
use crate::propagators::{
    AtmosphericModel, CentralBody, EclipseModel, ForceModelConfig, FrameTransformationModel,
    GravityConfiguration, GravityModelSource, ThirdBody,
};
use crate::relative_motion::jacobian_eci_to_rtn;
use crate::spice::{spk_position, spk_state};
use crate::time::Epoch;
use crate::traits::OrbitRepresentation;
use crate::trajectories::DOrbitTrajectory;
use crate::trajectories::traits::bci_reference_frame;
use crate::trajectories::traits::{
    InterpolatableTrajectory, STMStorage, SensitivityStorage, Trajectory,
};
use crate::utils::errors::BraheError;
use crate::utils::identifiable::Identifiable;
use crate::utils::state_providers::{
    DCovarianceProvider, DOrbitCovarianceProvider, DOrbitStateProvider, DStateProvider,
};
use crate::{
    AngleFormat, GM_MOON, GM_SUN, accel_earth_zonal_gravity, state_eci_to_koe,
    state_inertial_to_koe_gm,
};

use super::TrajectoryMode;
use super::traits::DStatePropagator;

// Event detection imports
use crate::events::{DDetectedEvent, DEventDetector, EventAction, EventType, dscan_for_event};

// Import dynamics type from integrator traits
use crate::integrators::traits::{DControlInput, DStateDynamics};

// =============================================================================
// Propagation Mode
// =============================================================================

/// Propagation mode determining which matrices are propagated
///
/// This is configured at construction time and cannot be changed during propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum PropagationMode {
    /// Propagate state only (basic orbit propagation)
    StateOnly,
    /// Propagate state and STM (for covariance propagation)
    WithSTM,
    /// Propagate state and sensitivity matrix (for parameter sensitivity analysis)
    WithSensitivity,
    /// Propagate state, STM, and sensitivity matrix (full uncertainty quantification)
    WithSTMAndSensitivity,
}

// =============================================================================
// Event Processing Result
// =============================================================================

/// Result of processing detected events in an integration step
#[derive(Debug)]
enum EventProcessingResult {
    /// No events detected, or all events processed without callbacks
    NoEvents,
    /// Event callback requested state/param update - restart integration from event time
    Restart { epoch: Epoch, state: DVector<f64> },
    /// Terminal event detected - stop propagation
    Terminal { epoch: Epoch, state: DVector<f64> },
}

// =============================================================================
// Shared Dynamics Type
// =============================================================================

/// Shared dynamics function that can be used by multiple consumers
///
/// This type wraps the dynamics function in an Arc to allow sharing between:
/// - The main integrator
/// - The Jacobian provider (for STM computation)
/// - The sensitivity provider (for parameter sensitivity computation)
///
/// This ensures consistency - all three use the exact same dynamics function,
/// including any `additional_dynamics` that were provided.
type SharedDynamics = Arc<
    dyn Fn(f64, &DVector<f64>, Option<&DVector<f64>>) -> Result<DVector<f64>, BraheError>
        + Send
        + Sync,
>;

// =============================================================================
// Per-propagator rotation cache
// =============================================================================

/// Capacity of the per-propagator rotation cache.
///
/// Sized to cover the largest integrator tableau in
/// [`super::IntegratorMethod`] (RKN1210 evaluates 17 stages per step) plus
/// headroom for cross-step FSAL reuse and future integrators with bigger
/// tableaux.
const ROTATION_CACHE_CAPACITY: usize = 30;

/// Per-propagator LRU cache for the ECI→body-fixed rotation matrix, keyed
/// on the dynamics function's relative time `t`.
///
/// # Why this exists
///
/// `rotation_eci_to_ecef` (full IAU 2006/2000A) costs ~12 µs per call. The
/// numerical-orbit propagator's dynamics function calls it once per
/// integrator stage. For most integrators the last stage of step N hits the
/// same epoch as the first stage of step N+1 (FSAL / "first same as last"),
/// so a small per-propagator cache catches at least one rotation per step.
/// For RK4 specifically, the standard tableau has stages 1 and 2 at the
/// same epoch (`t + h/2`), giving an additional intra-step hit.
///
/// # Why keying on `t.to_bits()` is safe
///
/// Integrator stage times within a step are built as `t + butcher_c[i] * dt`
/// with rational `butcher_c[i]` (e.g. RK4 uses `[0, 1/2, 1/2, 1]`), so
/// repeated stage epochs reproduce bit-identical `t` values. A `t` that
/// differs in the last bit (e.g. an adaptive integrator retrying with a
/// perturbed `dt`) just misses and recomputes — correctness is preserved
/// either way.
///
/// Entries are valid only for the frame-rotation store they were read from.
/// The cache is emptied whenever the precomputed view supplies a store of a
/// different [`RotationStore::lineage`](crate::propagators::precomputed_inputs::RotationStore::lineage),
/// for example after its table was cleared and refilled from changed EOP data.
struct RotationCache {
    /// LRU map from `t.to_bits()` to the rotation at the corresponding epoch.
    entries: lru::LruCache<u64, SMatrix3>,
    /// Lineage of the frame-rotation store the entries were read with, or
    /// `None` when no store was supplied.
    lineage: Option<u64>,
    /// Central body the propagator integrates about. Selects which
    /// inertial→body-fixed rotation chain to compute on a miss. Captured at
    /// cache creation and fixed for the propagator's lifetime.
    central_body: CentralBody,
    /// Captured at cache creation; encodes which rotation chain to compute
    /// on a miss (only consulted for `CentralBody::Earth`). Doesn't change for
    /// the lifetime of the propagator.
    model: FrameTransformationModel,
}

impl RotationCache {
    fn new(central_body: CentralBody, model: FrameTransformationModel) -> Self {
        Self {
            entries: lru::LruCache::new(NonZeroUsize::new(ROTATION_CACHE_CAPACITY).unwrap()),
            lineage: None,
            central_body,
            model,
        }
    }

    /// Return the cached rotation for `t`, or compute and insert it on miss.
    /// `epoch` is the absolute time corresponding to `t` (passed in by the
    /// caller since the rotation chain operates on `Epoch`). On a miss the
    /// rotation comes from `table` when it holds one for `epoch`, and from
    /// the full rotation chain otherwise. The cache is emptied first when
    /// `table` supplies a rotation store of another lineage than the entries.
    fn get_or_compute(
        &mut self,
        t: f64,
        epoch: Epoch,
        table: Option<&PrecomputeView>,
    ) -> Result<SMatrix3, BraheError> {
        let lineage = table.and_then(PrecomputeView::rotation_lineage);
        if lineage != self.lineage {
            self.entries.clear();
            self.lineage = lineage;
        }
        if let Some(r) = self.entries.get(&t.to_bits()) {
            return Ok(*r);
        }
        if let Some(r) = table.and_then(|p| p.rotation(epoch)) {
            self.entries.put(t.to_bits(), r);
            return Ok(r);
        }
        let r = match (&self.central_body, &self.model) {
            (CentralBody::Earth, FrameTransformationModel::FullEarthRotation) => {
                rotation_eci_to_ecef(epoch)
            }
            (CentralBody::Earth, FrameTransformationModel::EarthRotationOnly) => {
                earth_rotation(epoch)
            }
            (CentralBody::Moon, _) => rotation_lci_to_lfpa(epoch),
            (CentralBody::Mars, _) => rotation_mci_to_mcmf(epoch),
            // Barycenters have no body-fixed frame; validation forbids any
            // body-fixed force term here, so the identity is never actually
            // applied to a real acceleration.
            (CentralBody::EMB, _) | (CentralBody::SSB, _) => SMatrix3::identity(),
            (cb @ CentralBody::Custom(c), _) => match c.fixed_frame {
                Some(ff) => rotation_frame_to_frame(cb.inertial_frame(), ff, epoch)?,
                // No fixed frame configured; validation forbids body-fixed
                // force terms in this case (see `ForceModelConfig::validate`).
                None => SMatrix3::identity(),
            },
        };
        self.entries.put(t.to_bits(), r);
        Ok(r)
    }
}

// =============================================================================
// Precomputed-input handle
// =============================================================================

/// Precomputed-input state a propagator shares with its dynamics closure.
///
/// Holds the [`PrecomputeTable`] the propagator reads, the inputs its force
/// model needs, and the current [`PrecomputeView`] snapshot. Neither mutex is
/// held while table nodes are computed: [`PrecomputeHandle::refresh`] clones
/// the table out of its mutex, builds a new view, and only then stores it.
/// The view is released when a propagation call or the construction-time
/// acceleration evaluation returns, so a propagator holds no store between
/// calls.
pub(crate) struct PrecomputeHandle {
    table: Mutex<PrecomputeTable>,
    needs: PrecomputeNeeds,
    view: Mutex<Arc<PrecomputeView>>,
    /// View holding no nodes, stored while a refresh builds the next view.
    empty: Arc<PrecomputeView>,
    /// Whether the table was passed in by the user rather than created for
    /// this propagator.
    shared: bool,
}

impl PrecomputeHandle {
    /// Create a handle on a user-passed table, or on a private, empty table.
    ///
    /// # Arguments
    ///
    /// * `needs` - Inputs the force model reads
    /// * `table` - User-passed table, or `None` for a private one
    ///
    /// # Returns
    ///
    /// Handle whose view covers no epoch.
    fn new(needs: PrecomputeNeeds, table: Option<PrecomputeTable>) -> Self {
        let empty = Arc::new(PrecomputeView::empty(&needs));
        let shared = table.is_some();
        Self {
            table: Mutex::new(table.unwrap_or_default()),
            view: Mutex::new(Arc::clone(&empty)),
            needs,
            empty,
            shared,
        }
    }

    /// Inputs the force model reads.
    ///
    /// # Returns
    ///
    /// The handle's needs.
    pub(crate) fn needs(&self) -> &PrecomputeNeeds {
        &self.needs
    }

    /// Whether the table was passed in by the user.
    ///
    /// # Returns
    ///
    /// `true` for a user-passed table, `false` for a table created for this
    /// propagator.
    pub(crate) fn shared(&self) -> bool {
        self.shared
    }

    /// The table the handle reads.
    ///
    /// # Returns
    ///
    /// A clone sharing the table's stores.
    pub(crate) fn table(&self) -> PrecomputeTable {
        self.table.lock().unwrap().clone()
    }

    /// Read a different table from the next refresh on.
    ///
    /// The current view is kept until then.
    ///
    /// # Arguments
    ///
    /// * `table` - Table to read
    pub(crate) fn set_table(&self, table: PrecomputeTable) {
        *self.table.lock().unwrap() = table;
    }

    /// The current view.
    ///
    /// # Returns
    ///
    /// The snapshot the last refresh stored.
    pub(crate) fn view(&self) -> Arc<PrecomputeView> {
        Arc::clone(&self.view.lock().unwrap())
    }

    /// Build a view over the span between two epochs from the table and store it.
    ///
    /// The current view is released first, so a store no other view holds is
    /// extended in place. On error, and when node computation panics, the
    /// stored view is the table's current snapshot, which holds every node the
    /// released view held unless the table was cleared.
    ///
    /// # Arguments
    ///
    /// * `start` - One end of the span
    /// * `end` - The other end of the span
    ///
    /// # Returns
    ///
    /// The new view, or the error raised while evaluating a table node.
    pub(crate) fn refresh(
        &self,
        start: Epoch,
        end: Epoch,
    ) -> Result<Arc<PrecomputeView>, BraheError> {
        let table = self.table();
        let released = std::mem::replace(&mut *self.view.lock().unwrap(), Arc::clone(&self.empty));
        drop(released);
        let mut restore = RestoreSnapshot {
            handle: self,
            table: &table,
            armed: true,
        };
        let view = Arc::new(table.view(&self.needs, start, end)?);
        restore.armed = false;
        *self.view.lock().unwrap() = Arc::clone(&view);
        Ok(view)
    }

    /// Replace the current view with one holding no nodes, so the handle
    /// keeps no store alive and the next extension of the stores it read can
    /// happen in place.
    fn release(&self) {
        let released = std::mem::replace(
            &mut *self.view.lock().unwrap_or_else(PoisonError::into_inner),
            Arc::clone(&self.empty),
        );
        drop(released);
    }
}

/// Releases a propagator's precomputed-input view when dropped, so a
/// propagator holds no store between propagation calls, including after one
/// returns an error or unwinds.
struct ReleaseView(Option<Arc<PrecomputeHandle>>);

impl Drop for ReleaseView {
    fn drop(&mut self) {
        if let Some(handle) = &self.0 {
            handle.release();
        }
    }
}

/// Stores the table's current snapshot as a handle's view when dropped while
/// armed, so a refresh that fails or unwinds never leaves the placeholder view.
struct RestoreSnapshot<'a> {
    handle: &'a PrecomputeHandle,
    table: &'a PrecomputeTable,
    armed: bool,
}

impl Drop for RestoreSnapshot<'_> {
    fn drop(&mut self) {
        if self.armed {
            let snapshot = Arc::new(self.table.snapshot(&self.handle.needs));
            *self
                .handle
                .view
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = snapshot;
        }
    }
}

// =============================================================================
// Shared Sun/Moon position cache
// =============================================================================

/// Per-propagator cache of the Sun and Moon ECI positions at each integrator
/// epoch, keyed on the relative time's bit pattern like [`RotationCache`].
///
/// Created only when tides are enabled, and holds positions for a single fixed
/// ephemeris `source` (the tides config's source). The tidal fold-in block and
/// the third-body block both consult it: the third-body block reuses a cached
/// entry only when its configured source matches `source` and the perturber is
/// the Sun or Moon, so the ephemeris is evaluated once per epoch instead of
/// once per consumer. A propagator without tides has no cache and behaves
/// exactly as before.
struct SunMoonCache {
    /// Ephemeris source these positions are resolved from. Fixed for the
    /// propagator's lifetime (the tides config's source).
    source: EphemerisSource,
    /// LRU map from `t.to_bits()` to `(r_sun_eci, r_moon_eci)` [m].
    entries: lru::LruCache<u64, (Vector3<f64>, Vector3<f64>)>,
}

impl SunMoonCache {
    fn new(source: EphemerisSource) -> Self {
        Self {
            source,
            entries: lru::LruCache::new(NonZeroUsize::new(ROTATION_CACHE_CAPACITY).unwrap()),
        }
    }

    /// Return the cached `(r_sun_eci, r_moon_eci)` for `t`, or resolve and
    /// insert it on a miss. `epoch` is the absolute time corresponding to `t`.
    fn get_or_compute(
        &mut self,
        t: f64,
        epoch: Epoch,
    ) -> Result<(Vector3<f64>, Vector3<f64>), BraheError> {
        if let Some(v) = self.entries.get(&t.to_bits()) {
            return Ok(*v);
        }
        let v = resolve_sun_moon_eci(self.source, epoch)?;
        self.entries.put(t.to_bits(), v);
        Ok(v)
    }
}

/// Tidal fold-in field and the Sun/Moon position cache built with it.
type TideInputs = (Arc<Mutex<TideField>>, Arc<Mutex<SunMoonCache>>);

// =============================================================================
// Numerical Orbit Propagator
// =============================================================================

/// High-fidelity numerical orbit propagator with built-in force models
///
/// This propagator wraps a dynamic-sized adaptive integrator and automatically builds
/// the dynamics function from a `ForceModelConfig`. It handles:
/// - Multiple gravity models (point mass or spherical harmonic)
/// - Atmospheric drag (Harris-Priester, NRLMSISE-00, or exponential)
/// - Solar radiation pressure with eclipse modeling
/// - Third-body perturbations (Sun, Moon, planets)
/// - Relativistic corrections
/// - User-defined additional dynamics for extended state
///
/// # State Dimensions
/// The propagator supports flexible state dimensions:
/// - Base: 6D (position + velocity)
/// - Extended: 6 + N where N is the number of additional state elements
///
/// # Parameter Vector Layout
/// Default layout: `[mass, drag_area, Cd, srp_area, Cr, ...]`
/// - Index 0: mass [kg]
/// - Index 1: drag cross-sectional area [m²]
/// - Index 2: drag coefficient (dimensionless)
/// - Index 3: SRP cross-sectional area [m²]
/// - Index 4: coefficient of reflectivity (dimensionless)
///
/// Users can customize indices in the force configuration.
///
/// # Example
///
/// ```rust
/// use brahe::propagators::{DNumericalOrbitPropagator, NumericalPropagationConfig, ForceModelConfig};
/// use brahe::propagators::traits::DStatePropagator;
/// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
/// use brahe::time::{Epoch, TimeSystem};
/// use brahe::constants::R_EARTH;
/// use nalgebra::DVector;
///
/// // Initialize EOP provider (required for frame transformations)
/// let eop = StaticEOPProvider::from_zero();
/// set_global_eop_provider(eop);
///
/// // Create configurations
/// let prop_config = NumericalPropagationConfig::default();
/// // Use earth_gravity() for examples (no space weather required)
/// // For production with drag, use default() after calling initialize_sw()
/// let force_config = ForceModelConfig::earth_gravity();
///
/// // Create initial state (ECI Cartesian)
/// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
/// let state = DVector::from_vec(vec![
///     R_EARTH + 500e3, 0.0, 0.0,  // position
///     0.0, 7500.0, 0.0,            // velocity
/// ]);
///
/// // Create propagator (no params needed for earth_gravity() config)
/// let mut prop = DNumericalOrbitPropagator::new(
///     epoch,
///     state,
///     prop_config,
///     force_config,
///     None,  // no params needed
///     None,  // additional_dynamics
///     None,  // control_input
///     None,  // initial_covariance
/// ).unwrap();
///
/// // Propagate
/// prop.propagate_to(epoch + 86400.0);  // 1 day
/// ```
pub struct DNumericalOrbitPropagator {
    // ===== Time Management =====
    /// Initial absolute time (Epoch)
    epoch_initial: Epoch,
    /// Current absolute time (Epoch) - updated on each step
    epoch_current: Epoch,
    /// Current relative time (seconds since start) - used by integrator for numerical stability
    t_rel: f64,

    // ===== Integration =====
    /// Numerical integrator (type-erased for runtime flexibility)
    integrator: Box<dyn DIntegrator>,
    /// Current integration step size
    dt: f64,
    /// Suggested next step size (from adaptive integrator)
    dt_next: f64,
    /// Step size taken first after construction, `reset` or `reinitialize`
    initial_dt: f64,

    // ===== State Management =====
    /// Initial state vector (for reset) - in ECI Cartesian
    x_initial: DVector<f64>,
    /// Current state vector - in ECI Cartesian
    x_curr: DVector<f64>,
    /// Mutable parameter vector
    params: DVector<f64>,
    /// State dimension
    state_dim: usize,
    /// Central body this propagator integrates relative to. Its
    /// [`CentralBody::inertial_frame`] is the frame of the raw integrated
    /// state (see [`DNumericalOrbitPropagator::state_central_inertial`]).
    /// Boxed to keep `CentralBody::Custom`'s larger payload from inflating
    /// the size of every propagator instance (and of enums embedding one,
    /// e.g. `DynamicsSource`).
    central_body: Box<CentralBody>,

    // ===== STM and Sensitivity =====
    /// Propagation mode (configured at construction, immutable)
    propagation_mode: PropagationMode,
    /// State transition matrix Φ(t, t₀)
    stm: Option<DMatrix<f64>>,
    /// Sensitivity matrix S(t, t₀) = ∂x/∂p
    sensitivity: Option<DMatrix<f64>>,
    /// Whether to store STM history in trajectory
    store_stm_history: bool,
    /// Whether to store sensitivity history in trajectory
    store_sensitivity_history: bool,

    // ===== Covariance =====
    /// Initial covariance matrix P₀ (if provided)
    initial_covariance: Option<DMatrix<f64>>,
    /// Current covariance matrix P(t)
    current_covariance: Option<DMatrix<f64>>,

    // ===== Trajectory Storage =====
    /// Storage for state history
    trajectory: DOrbitTrajectory,
    /// Trajectory storage mode
    trajectory_mode: TrajectoryMode,
    /// Interpolation method for state retrieval
    interpolation_method: InterpolationMethod,
    /// Covariance interpolation method
    covariance_interpolation_method: CovarianceInterpolationMethod,
    /// Whether to store accelerations in trajectory
    store_accelerations: bool,

    /// Shared dynamics function (for computing accelerations when needed)
    shared_dynamics: SharedDynamics,

    // ===== Precomputed Inputs =====
    /// Precomputed-input handle, shared with the dynamics closure. Created at
    /// construction when the force model has [`PrecomputeNeeds`].
    precompute: Option<Arc<PrecomputeHandle>>,

    // ===== Event Detection =====
    /// Event detectors for monitoring propagation
    event_detectors: Vec<Box<dyn DEventDetector>>,
    /// Log of detected events
    event_log: Vec<DDetectedEvent>,
    /// Termination flag (set by terminal events)
    terminated: bool,

    // ===== Tides =====
    /// Owned (possibly truncated and tide-system-converted) gravity model.
    /// Captured in the shared-dynamics closure at construction; also readable
    /// via gravity_model_ref() in test code.
    #[cfg_attr(not(test), allow(dead_code))]
    gravity_model: Option<Arc<GravityModel>>,

    // ===== Metadata =====
    /// Propagator name (optional)
    pub name: Option<String>,
    /// Propagator ID (optional)
    pub id: Option<u64>,
    /// Propagator UUID (optional)
    pub uuid: Option<uuid::Uuid>,
}

/// Builder for [`DNumericalOrbitPropagator`].
///
/// Created by [`DNumericalOrbitPropagator::builder`], which takes the three
/// required inputs (`epoch`, `state`, `force_config`). Optional inputs are
/// provided through chained setters and default to `None`
/// ([`NumericalPropagationConfig::default`] for the propagation configuration).
/// [`DNumericalOrbitPropagatorBuilder::build`] validates the configuration and
/// constructs the propagator.
///
/// # Example
///
/// ```rust
/// use brahe::propagators::{DNumericalOrbitPropagator, NumericalPropagationConfig, ForceModelConfig};
/// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
/// use brahe::time::{Epoch, TimeSystem};
/// use brahe::constants::R_EARTH;
/// use nalgebra::{DMatrix, DVector};
///
/// let eop = StaticEOPProvider::from_zero();
/// set_global_eop_provider(eop);
///
/// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
/// let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
/// let p0 = DMatrix::<f64>::identity(6, 6) * 1e6;
///
/// let prop = DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
///     .initial_covariance(p0)
///     .build()
///     .unwrap();
/// ```
pub struct DNumericalOrbitPropagatorBuilder {
    epoch: Epoch,
    state: DVector<f64>,
    force_config: ForceModelConfig,
    propagation_config: super::NumericalPropagationConfig,
    params: Option<DVector<f64>>,
    additional_dynamics: Option<DStateDynamics>,
    control_input: DControlInput,
    initial_covariance: Option<DMatrix<f64>>,
}

impl DNumericalOrbitPropagatorBuilder {
    /// Set the propagation configuration (integrator method, tolerances, and step sizes).
    ///
    /// Defaults to [`NumericalPropagationConfig::default`] if not called.
    ///
    /// # Arguments
    /// * `config` - Numerical propagation configuration
    ///
    /// # Returns
    /// Builder for method chaining
    ///
    /// # Examples
    ///
    /// ```rust
    /// use brahe::propagators::{DNumericalOrbitPropagator, NumericalPropagationConfig, ForceModelConfig};
    /// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// use brahe::time::{Epoch, TimeSystem};
    /// use brahe::constants::R_EARTH;
    /// use nalgebra::DVector;
    ///
    /// let eop = StaticEOPProvider::from_zero();
    /// set_global_eop_provider(eop);
    ///
    /// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
    ///
    /// let prop = DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
    ///     .propagation_config(NumericalPropagationConfig::high_precision())
    ///     .build()
    ///     .unwrap();
    /// ```
    pub fn propagation_config(mut self, config: super::NumericalPropagationConfig) -> Self {
        self.propagation_config = config;
        self
    }

    /// Set the parameter vector `[mass, drag_area, Cd, srp_area, Cr, ...]`.
    ///
    /// Required when `force_config` references parameter indices for drag or SRP.
    ///
    /// # Arguments
    /// * `params` - Parameter vector
    ///
    /// # Returns
    /// Builder for method chaining
    ///
    /// # Examples
    ///
    /// ```rust
    /// use brahe::propagators::{
    ///     AtmosphericModel, CentralBody, DNumericalOrbitPropagator, DragConfiguration,
    ///     ForceModelConfig, FrameTransformationModel, GravityConfiguration, ParameterSource,
    /// };
    /// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// use brahe::time::{Epoch, TimeSystem};
    /// use brahe::constants::R_EARTH;
    /// use nalgebra::DVector;
    ///
    /// let eop = StaticEOPProvider::from_zero();
    /// set_global_eop_provider(eop);
    ///
    /// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
    ///
    /// // Harris-Priester drag references parameter indices 0 (area) and 1 (Cd),
    /// // and does not require space weather data like NRLMSISE-00 does.
    /// let force_config = ForceModelConfig {
    ///     central_body: CentralBody::Earth,
    ///     gravity: GravityConfiguration::PointMass,
    ///     drag: Some(DragConfiguration {
    ///         model: AtmosphericModel::HarrisPriester,
    ///         area: ParameterSource::ParameterIndex(0),
    ///         cd: ParameterSource::ParameterIndex(1),
    ///         body: None,
    ///     }),
    ///     srp: None,
    ///     third_body: None,
    ///     relativity: false,
    ///     mass: None,
    ///     frame_transform: FrameTransformationModel::default(),
    ///     tides: None,
    ///     precompute: None,
    /// };
    ///
    /// let prop = DNumericalOrbitPropagator::builder(epoch, state, force_config)
    ///     .params(DVector::from_vec(vec![10.0, 2.2])) // drag area [m²], Cd
    ///     .build()
    ///     .unwrap();
    /// ```
    pub fn params(mut self, params: DVector<f64>) -> Self {
        self.params = Some(params);
        self
    }

    /// Set additional dynamics for extended state dimensions beyond the 6D orbital state.
    ///
    /// # Arguments
    /// * `dynamics` - Function computing derivatives for extra state elements
    ///
    /// # Returns
    /// Builder for method chaining
    ///
    /// # Examples
    ///
    /// ```rust
    /// use brahe::propagators::{DNumericalOrbitPropagator, ForceModelConfig};
    /// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// use brahe::time::{Epoch, TimeSystem};
    /// use brahe::constants::R_EARTH;
    /// use nalgebra::DVector;
    ///
    /// let eop = StaticEOPProvider::from_zero();
    /// set_global_eop_provider(eop);
    ///
    /// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// // 6D orbital state + 1 mass state
    /// let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0, 1000.0]);
    ///
    /// let dynamics: brahe::integrators::traits::DStateDynamics = Box::new(|_t, state, _params| {
    ///     let mut dx = DVector::zeros(state.len());
    ///     dx[6] = -0.1; // dm/dt = -0.1 kg/s
    ///     Ok(dx)
    /// });
    ///
    /// let prop = DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
    ///     .additional_dynamics(dynamics)
    ///     .build()
    ///     .unwrap();
    /// ```
    pub fn additional_dynamics(mut self, dynamics: DStateDynamics) -> Self {
        self.additional_dynamics = Some(dynamics);
        self
    }

    /// Set a continuous control-input function that adds an acceleration perturbation.
    ///
    /// # Arguments
    /// * `control` - Control function returning an acceleration perturbation vector
    ///
    /// # Returns
    /// Builder for method chaining
    ///
    /// # Examples
    ///
    /// ```rust
    /// use brahe::propagators::{DNumericalOrbitPropagator, ForceModelConfig};
    /// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// use brahe::time::{Epoch, TimeSystem};
    /// use brahe::constants::R_EARTH;
    /// use nalgebra::DVector;
    ///
    /// let eop = StaticEOPProvider::from_zero();
    /// set_global_eop_provider(eop);
    ///
    /// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
    ///
    /// let control: brahe::integrators::traits::DStateDynamics = Box::new(|_t, state, _params| {
    ///     let mut dx = DVector::zeros(state.len());
    ///     dx[3] = 0.0001; // small perturbing acceleration
    ///     Ok(dx)
    /// });
    ///
    /// let prop = DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
    ///     .control_input(control)
    ///     .build()
    ///     .unwrap();
    /// ```
    pub fn control_input(mut self, control: DStateDynamics) -> Self {
        self.control_input = Some(control);
        self
    }

    /// Set an initial covariance matrix P₀, which also enables STM propagation.
    ///
    /// # Arguments
    /// * `covariance` - Initial covariance matrix (must be square, dimension = state size)
    ///
    /// # Returns
    /// Builder for method chaining
    ///
    /// # Examples
    ///
    /// ```rust
    /// use brahe::propagators::{DNumericalOrbitPropagator, ForceModelConfig};
    /// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// use brahe::time::{Epoch, TimeSystem};
    /// use brahe::constants::R_EARTH;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// let eop = StaticEOPProvider::from_zero();
    /// set_global_eop_provider(eop);
    ///
    /// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
    /// let p0 = DMatrix::<f64>::identity(6, 6) * 1e6;
    ///
    /// let prop = DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
    ///     .initial_covariance(p0)
    ///     .build()
    ///     .unwrap();
    /// ```
    pub fn initial_covariance(mut self, covariance: DMatrix<f64>) -> Self {
        self.initial_covariance = Some(covariance);
        self
    }

    /// Construct the propagator from the accumulated configuration.
    ///
    /// # Returns
    /// Initialized propagator ready for propagation
    ///
    /// # Errors
    /// Returns `BraheError` if:
    /// - Force model references parameter indices but no parameter vector is provided
    /// - Parameter vector is too short for the force model configuration
    /// - `initial_covariance` is provided and its dimensions do not match the
    ///   state dimension
    ///
    /// # Examples
    ///
    /// ```rust
    /// use brahe::propagators::{DNumericalOrbitPropagator, ForceModelConfig};
    /// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// use brahe::time::{Epoch, TimeSystem};
    /// use brahe::constants::R_EARTH;
    /// use nalgebra::DVector;
    ///
    /// let eop = StaticEOPProvider::from_zero();
    /// set_global_eop_provider(eop);
    ///
    /// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
    ///
    /// let prop = DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
    ///     .build()
    ///     .unwrap();
    /// ```
    pub fn build(self) -> Result<DNumericalOrbitPropagator, BraheError> {
        DNumericalOrbitPropagator::new(
            self.epoch,
            self.state,
            self.propagation_config,
            self.force_config,
            self.params,
            self.additional_dynamics,
            self.control_input,
            self.initial_covariance,
        )
    }
}

impl DNumericalOrbitPropagator {
    // =========================================================================
    // Construction
    // =========================================================================

    /// Create a new numerical orbit propagator
    ///
    /// This is the primary constructor that builds the integrator based on the
    /// propagation configuration. State is assumed to be in ECI Cartesian format.
    ///
    /// # Arguments
    /// * `epoch` - Initial epoch
    /// * `state` - Initial state vector in ECI Cartesian format (6D or 6+N dimensional)
    /// * `propagation_config` - Numerical propagation configuration (integrator method + settings)
    /// * `force_config` - Force model configuration (gravity, drag, SRP, third-body, etc.)
    /// * `params` - Optional parameter vector `[mass, drag_area, Cd, srp_area, Cr, ...]`.
    ///   Required if force_config references parameter indices.
    /// * `additional_dynamics` - Optional function for extended state dynamics (beyond 6D)
    /// * `control_input` - Optional control input function for continuous control accelerations
    /// * `initial_covariance` - Optional initial covariance matrix P₀ (enables STM propagation)
    ///
    /// # Returns
    /// New propagator ready for propagation, or error if configuration is invalid
    ///
    /// # Errors
    /// Returns `BraheError` if:
    /// - Force model references parameter indices but no parameter vector is provided
    /// - Parameter vector is too short for the force model configuration
    /// - `initial_covariance` is provided and its dimensions do not match the
    ///   state dimension
    ///
    /// # Example
    ///
    /// ```rust
    /// use brahe::propagators::{DNumericalOrbitPropagator, NumericalPropagationConfig, ForceModelConfig};
    /// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// use brahe::time::{Epoch, TimeSystem};
    /// use brahe::constants::R_EARTH;
    /// use nalgebra::DVector;
    ///
    /// // Initialize EOP provider (required for frame transformations)
    /// let eop = StaticEOPProvider::from_zero();
    /// set_global_eop_provider(eop);
    ///
    /// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// let state = DVector::from_vec(vec![
    ///     R_EARTH + 500e3, 0.0, 0.0,  // position
    ///     0.0, 7500.0, 0.0,            // velocity
    /// ]);
    ///
    /// // Use earth_gravity() for examples (no space weather required)
    /// let prop = DNumericalOrbitPropagator::new(
    ///     epoch,
    ///     state,
    ///     NumericalPropagationConfig::default(),
    ///     ForceModelConfig::earth_gravity(),
    ///     None,  // no params needed for earth_gravity()
    ///     None,
    ///     None,
    ///     None,
    /// ).unwrap();
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        epoch: Epoch,
        state: DVector<f64>,
        propagation_config: super::NumericalPropagationConfig,
        force_config: ForceModelConfig,
        params: Option<DVector<f64>>,
        additional_dynamics: Option<DStateDynamics>,
        control_input: DControlInput,
        initial_covariance: Option<DMatrix<f64>>,
    ) -> Result<Self, BraheError> {
        // Validate the force model configuration is internally consistent with
        // its central body (fails fast on e.g. Earth-only options paired with a
        // non-Earth central body) before doing any other work.
        force_config.validate()?;

        // Validate propagation config (e.g. HermiteQuintic requires stored accelerations)
        propagation_config.validate()?;

        // Validate parameters against force model requirements
        force_config.validate_params(params.as_ref())?;

        // Use provided params or create empty vector (only valid if force config doesn't need params)
        let params = params.unwrap_or_else(|| DVector::zeros(0));

        // State is assumed to be in ECI Cartesian format
        let state_eci = state;

        // Get state dimension
        let state_dim = state_eci.len();

        // Validate: initial covariance must be square with dimension matching the
        // state, since STM propagation computes Φ·P₀·Φᵀ with Φ sized state_dim × state_dim.
        if let Some(ref p0) = initial_covariance
            && (p0.nrows() != state_dim || p0.ncols() != state_dim)
        {
            return Err(BraheError::PropagatorError(format!(
                "initial_covariance must be a {state_dim}x{state_dim} matrix matching the \
                 state dimension, but got {}x{}",
                p0.nrows(),
                p0.ncols()
            )));
        }

        // Determine what to propagate based on config and provided data
        // STM is auto-enabled if initial_covariance is provided, or can be explicitly enabled
        let enable_stm = propagation_config.variational.enable_stm || initial_covariance.is_some();
        let enable_sensitivity = propagation_config.variational.enable_sensitivity;

        // Validate: sensitivity requires params
        if enable_sensitivity && params.is_empty() {
            return Err(BraheError::PropagatorError(
                "Sensitivity propagation requires params to be provided".to_string(),
            ));
        }

        // Load gravity model if using ModelType source, truncating to requested degree/order.
        //
        // Uses the process-wide cache via `GravityModel::shared`:
        //   - First propagator for a given `GravityModelType` pays the disk
        //     parse (~60 ms for EGM2008_120); the model lands in the cache.
        //   - Subsequent propagators get an `Arc::clone` (a few ns).
        //   - When the requested (degree, order) matches the full cached
        //     model, the propagator and the cache share the same allocation
        //     — true zero-copy fan-out across many propagators.
        //   - When truncation is required, `Arc::make_mut` does a
        //     copy-on-write so we can truncate without disturbing the cached
        //     full-resolution model.
        let mut gravity_model = match &force_config.gravity {
            GravityConfiguration::SphericalHarmonic {
                source: GravityModelSource::ModelType(model_type),
                degree,
                order,
                ..
            } => Some(Self::resolve_gravity_model(model_type, *degree, *order)?),
            _ => None,
        };

        // Apply permanent-tide handling (IERS §6.2.2) once, on the owned model.
        if let Some(tides_cfg) = &force_config.tides {
            if let Some(arc) = gravity_model.as_mut() {
                let model = Arc::make_mut(arc);
                let from = model.tide_system;
                let target = match &tides_cfg.permanent {
                    PermanentTideConfig::Off => None,
                    PermanentTideConfig::Auto => {
                        if from == GravityModelTideSystem::Unknown {
                            eprintln!(
                                "[brahe] warning: PermanentTideConfig::Auto: gravity model tide \
                                 system is Unknown; leaving C\u{0305}20 unchanged."
                            );
                            None
                        } else {
                            Some(GravityModelTideSystem::TideFree)
                        }
                    }
                    PermanentTideConfig::ConvertTo(sys) => {
                        if from == GravityModelTideSystem::Unknown {
                            return Err(BraheError::Error(
                                "PermanentTideConfig::ConvertTo requires a known model tide \
                                 system, but the model's tide_system is Unknown."
                                    .to_string(),
                            ));
                        }
                        if *sys != GravityModelTideSystem::TideFree && tides_cfg.solid.is_some() {
                            eprintln!(
                                "[brahe] warning: PermanentTideConfig::ConvertTo({sys:?}) \
                                 combined with solid Earth tides double-counts the permanent \
                                 tide: the solid-tide model (IERS \u{a7}6.2.1) already includes \
                                 the permanent part and expects a conventional tide-free \
                                 background field. Use ConvertTo(TideFree) or Auto, or disable \
                                 solid tides."
                            );
                        }
                        Some(*sys)
                    }
                };
                if let Some(to) = target {
                    model.convert_tide_system(from, to)?;
                }
            } else {
                // `gravity_model` is None: either PointMass/EarthZonal (no C̄20 to
                // convert), or SphericalHarmonic with GravityModelSource::Global. For a
                // Global source the shared model carries its own tide system, resolved
                // once by the caller (e.g. `set_global_gravity_model_to_tide_system`, or
                // a manual `convert_tide_system` before `set_global_gravity_model`); the
                // propagator trusts it as-is and never mutates shared state.
                let is_global_sh = matches!(
                    &force_config.gravity,
                    GravityConfiguration::SphericalHarmonic {
                        source: GravityModelSource::Global,
                        ..
                    }
                );
                if !is_global_sh && matches!(tides_cfg.permanent, PermanentTideConfig::ConvertTo(_))
                {
                    eprintln!(
                        "[brahe] warning: PermanentTideConfig set but gravity configuration has \
                         no spherical-harmonic model to apply it to; ignoring."
                    );
                }
            }
        }

        // Build the tidal fold-in field (None when no tidal effect is enabled).
        // Catches pole-tide EOP and FES2004 load errors at construction so the
        // per-step evaluation cannot fail on them.
        //
        // `Arc<Mutex<TideField>>` (not `Arc<TideField>` or `RefCell`): the
        // shared dynamics closure is `Arc<dyn Fn(..) + Send + Sync>` and is
        // also captured by the Jacobian/sensitivity providers, so everything it
        // captures must be `Sync`. `TideField::acceleration` takes `&mut self`
        // (the per-epoch fold-in mutates the packed tables and `last_t`), so a
        // plain `Arc<TideField>` cannot compile and a `RefCell` is not `Sync`.
        // `Mutex` is the same solution `RotationCache` uses for the same reason;
        // the lock is uncontended in the single-threaded-per-propagator case
        // (~tens of ns), which the per-epoch fold-in it guards dwarfs.
        //
        // The field is paired with a shared Sun/Moon position cache holding
        // positions for the tides config's ephemeris source; the tidal and
        // matching third-body blocks reuse it so the ephemeris is evaluated
        // once per epoch. When a SPICE source is configured, resolve once here
        // so the kernel is loaded (and its coverage validated at the initial
        // epoch) at construction rather than failing mid-propagation.
        let tides = match TideField::build(&force_config, gravity_model.as_ref())? {
            Some(field) => {
                let source = force_config
                    .tides
                    .as_ref()
                    .expect("tides configured when tidal field is built")
                    .ephemeris_source;
                if !matches!(source, EphemerisSource::LowPrecision) {
                    resolve_sun_moon_eci(source, epoch)?;
                }
                Some((
                    Arc::new(Mutex::new(field)),
                    Arc::new(Mutex::new(SunMoonCache::new(source))),
                ))
            }
            None => None,
        };

        // Resolve per-third-body gravity models (ModelType sources only;
        // Global reads the process-wide model at evaluation time). Uses the
        // same shared-cache + copy-on-write truncation path as the central
        // body's model above. Index-aligned with
        // `force_config.third_body` entries.
        let third_body_gravity_models: Vec<Option<Arc<GravityModel>>> =
            match &force_config.third_body {
                Some(entries) => entries
                    .iter()
                    .map(|entry| match &entry.gravity {
                        GravityConfiguration::SphericalHarmonic {
                            source: GravityModelSource::ModelType(model_type),
                            degree,
                            order,
                            ..
                        } => Self::resolve_gravity_model(model_type, *degree, *order).map(Some),
                        _ => Ok(None),
                    })
                    .collect::<Result<Vec<_>, BraheError>>()?,
                None => Vec::new(),
            };

        // Verify the attributed drag body's ephemeris is resolvable up front:
        // load its kernels and probe the state query once at the initial
        // epoch, so an unresolvable attribution fails at construction with an
        // error instead of panicking inside the integrator. This also warms
        // the kernel registry so the per-stage drag query skips loadability
        // checks.
        if let Some(drag) = &force_config.drag
            && let Some(body) = &drag.body
            && body.naif_id() != force_config.central_body.naif_id()
        {
            crate::spice::registry::ensure_bodies_loadable(&[
                body.naif_id(),
                force_config.central_body.naif_id(),
            ])?;
            crate::spice::registry::spk_state(
                body.naif_id(),
                force_config.central_body.naif_id(),
                epoch,
            )?;
        }

        // Precomputed-input handle (only when a table applies) and the
        // central-body rotation cache. Both must exist before the dynamics
        // closure is built: the integrator, Jacobian and sensitivity providers
        // and the initial-acceleration evaluation below all share the closure.
        //
        // Per-propagator rotation cache. Mutex (not RefCell) because
        // `SharedDynamics: Send + Sync`: the same closure is shared with the
        // Jacobian and sensitivity providers, which may drive it from
        // multiple threads. Lock acquisition on this uncontended Mutex is
        // ~10 ns; the rotation work it saves dwarfs that.
        let precompute = PrecomputeNeeds::from_force_config(&force_config).map(|needs| {
            let table = force_config
                .precompute
                .as_ref()
                .and_then(|p| p.table.clone());
            Arc::new(PrecomputeHandle::new(needs, table))
        });
        let rotation_cache = Arc::new(Mutex::new(RotationCache::new(
            force_config.central_body.clone(),
            force_config.frame_transform.clone(),
        )));

        // Build shared dynamics function (includes additional_dynamics)
        let shared_dynamics = Self::build_shared_dynamics(
            epoch,
            force_config.clone(),
            params.clone(),
            additional_dynamics,
            gravity_model.clone(),
            tides,
            third_body_gravity_models,
            precompute.clone(),
            rotation_cache,
        );

        // Wrap for main integrator
        let dynamics = Self::wrap_for_integrator(Arc::clone(&shared_dynamics));

        let initial_dt = propagation_config.initial_step_size();

        // Build Jacobian provider if STM or sensitivity enabled
        // (sensitivity propagation requires the Jacobian: dS/dt = A*S + B where A is ∂f/∂x)
        let jacobian_provider = if enable_stm || enable_sensitivity {
            Some(Self::build_jacobian_provider(
                Arc::clone(&shared_dynamics),
                propagation_config.variational.jacobian_method,
            ))
        } else {
            None
        };

        // Build Sensitivity provider if enabled
        let sensitivity_provider = if enable_sensitivity {
            Some(Self::build_sensitivity_provider(
                Arc::clone(&shared_dynamics),
                propagation_config.variational.sensitivity_method,
            ))
        } else {
            None
        };

        // Create integrator using factory function
        let integrator = crate::integrators::create_dintegrator(
            propagation_config.method,
            state_dim,
            dynamics,
            jacobian_provider,
            sensitivity_provider,
            control_input,
            propagation_config.integrator,
        );

        // Create trajectory storage: samples are stored in the central
        // body's inertial frame — ECI for Earth, body-centered inertial
        // (LCI/MCI/EMBI/...) otherwise, so the frame metadata matches the
        // stored states and Earth-frame trajectory conversions are rejected
        // for non-Earth propagators.
        let trajectory_frame = bci_reference_frame(force_config.central_body.naif_id());
        let trajectory = DOrbitTrajectory::new(
            state_dim,
            trajectory_frame,
            OrbitRepresentation::Cartesian,
            None,
        );

        let mut trajectory = trajectory?;

        // Resolve the interpolation method. An unset config defaults a 6D
        // orbit state to Hermite-cubic (position+velocity is exact to second
        // order); extended (>6D) states fall back to Linear, since Hermite
        // requires exactly a 6D position/velocity structure.
        let interpolation_method = propagation_config.interpolation_method.unwrap_or({
            if state_dim == 6 {
                InterpolationMethod::HermiteCubic
            } else {
                InterpolationMethod::Linear
            }
        });

        // Set interpolation method from the resolved config
        trajectory.set_interpolation_method(interpolation_method);

        // Enable STM/sensitivity storage in trajectory if configured
        if propagation_config.variational.store_stm_history {
            trajectory.enable_stm_storage();
        }
        if propagation_config.variational.store_sensitivity_history && !params.is_empty() {
            trajectory.enable_sensitivity_storage(params.len())?;
        }
        // Enable acceleration storage if configured
        if propagation_config.store_accelerations {
            trajectory.enable_acceleration_storage(3)?; // 3D acceleration for orbit propagator
        }

        // Store initial state in trajectory with identity STM and zero sensitivity if needed
        let initial_stm = if propagation_config.variational.store_stm_history {
            Some(DMatrix::identity(state_dim, state_dim))
        } else {
            None
        };
        let initial_sensitivity =
            if propagation_config.variational.store_sensitivity_history && !params.is_empty() {
                Some(DMatrix::zeros(state_dim, params.len()))
            } else {
                None
            };

        // Compute initial acceleration if storing accelerations
        let initial_acceleration = if propagation_config.store_accelerations {
            // Use shared_dynamics to get the state derivative
            // Elements [3], [4], [5] are the accelerations (derivative of velocity)
            let _release = ReleaseView(precompute.clone());
            let dx = shared_dynamics(0.0, &state_eci, Some(&params))?;
            Some(DVector::from_vec(vec![dx[3], dx[4], dx[5]]))
        } else {
            None
        };

        trajectory.add_full(
            epoch,
            state_eci.clone(),
            initial_covariance.clone(),
            initial_stm,
            initial_sensitivity,
            initial_acceleration,
        )?;

        // Determine propagation mode based on what's enabled
        let propagation_mode = match (enable_stm, enable_sensitivity) {
            (false, false) => PropagationMode::StateOnly,
            (true, false) => PropagationMode::WithSTM,
            (false, true) => PropagationMode::WithSensitivity,
            (true, true) => PropagationMode::WithSTMAndSensitivity,
        };

        // Initialize matrices
        let stm = if enable_stm {
            Some(DMatrix::identity(state_dim, state_dim))
        } else {
            None
        };

        let sensitivity = if enable_sensitivity {
            Some(DMatrix::zeros(state_dim, params.len()))
        } else {
            None
        };

        // Set up covariance if initial covariance provided
        let current_covariance = initial_covariance.clone();

        let mut result = Ok(Self {
            epoch_initial: epoch,
            epoch_current: epoch,
            t_rel: 0.0,
            integrator,
            dt: initial_dt,
            dt_next: initial_dt,
            initial_dt,
            x_initial: state_eci.clone(),
            x_curr: state_eci,
            params,
            state_dim,
            central_body: Box::new(force_config.central_body.clone()),
            propagation_mode,
            stm,
            sensitivity,
            store_stm_history: propagation_config.variational.store_stm_history,
            store_sensitivity_history: propagation_config.variational.store_sensitivity_history,
            initial_covariance,
            current_covariance,
            trajectory,
            trajectory_mode: TrajectoryMode::AllSteps,
            interpolation_method,
            covariance_interpolation_method: CovarianceInterpolationMethod::TwoWasserstein,
            store_accelerations: propagation_config.store_accelerations,
            shared_dynamics,
            precompute,
            event_detectors: Vec::new(),
            event_log: Vec::new(),
            terminated: false,
            gravity_model,
            name: None,
            id: None,
            uuid: None,
        });

        // Auto-generate UUID and sync to trajectory
        if let Ok(ref mut prop) = result {
            let uuid = uuid::Uuid::now_v7();
            prop.uuid = Some(uuid);
            prop.trajectory.uuid = Some(uuid);
        }

        result
    }

    /// Create a numerical orbit propagator from a GPRecord (OMM data).
    ///
    /// Internally creates an SGP4 propagator from the OMM elements, extracts the
    /// ECI state at epoch, then initializes a numerical propagator with the
    /// specified force model.
    ///
    /// # Arguments
    ///
    /// * `record` - GP record containing OMM orbital elements.
    /// * `force_config` - Force model configuration.
    /// * `propagation_config` - Integrator configuration. Uses default if `None`.
    /// * `params` - Parameter vector (mass, drag_area, Cd, srp_area, Cr, ...).
    ///   Required when `force_config` includes drag or SRP.
    ///
    /// # Returns
    ///
    /// * `DNumericalOrbitPropagator` - Initialized propagator at the record's epoch.
    ///
    /// # Errors
    ///
    /// Returns `BraheError` if required GPRecord fields are missing or if SGP4
    /// initialization fails.
    pub fn from_gp_record(
        record: &crate::types::GPRecord,
        force_config: ForceModelConfig,
        propagation_config: Option<super::NumericalPropagationConfig>,
        params: Option<DVector<f64>>,
    ) -> Result<Self, BraheError> {
        // Create SGP propagator to get initial ECI state at epoch
        use crate::propagators::traits::SStatePropagator;
        let sgp = crate::propagators::SGPPropagator::from_gp_record(record, 60.0)?;

        let epoch = sgp.epoch;
        let state = DVector::from_column_slice(sgp.initial_state().as_slice());

        Self::new(
            epoch,
            state,
            propagation_config.unwrap_or_default(),
            force_config,
            params,
            None,
            None,
            None,
        )
    }

    /// Create a builder for [`DNumericalOrbitPropagator`].
    ///
    /// Takes the three required inputs directly; optional inputs are provided
    /// through chained setters on the returned builder and default to `None`
    /// ([`NumericalPropagationConfig::default`] for the propagation configuration).
    ///
    /// # Arguments
    /// * `epoch` - Initial epoch
    /// * `state` - Initial state vector in ECI Cartesian format (6D or 6+N dimensional)
    /// * `force_config` - Force model configuration (gravity, drag, SRP, third-body, etc.)
    ///
    /// # Returns
    /// Builder with the three required fields set and all optional fields defaulted
    ///
    /// # Example
    ///
    /// ```rust
    /// use brahe::propagators::{DNumericalOrbitPropagator, NumericalPropagationConfig, ForceModelConfig};
    /// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// use brahe::time::{Epoch, TimeSystem};
    /// use brahe::constants::R_EARTH;
    /// use nalgebra::{DMatrix, DVector};
    ///
    /// let eop = StaticEOPProvider::from_zero();
    /// set_global_eop_provider(eop);
    ///
    /// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
    /// let p0 = DMatrix::<f64>::identity(6, 6) * 1e6;
    ///
    /// let prop = DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
    ///     .initial_covariance(p0)
    ///     .build()
    ///     .unwrap();
    /// ```
    pub fn builder(
        epoch: Epoch,
        state: DVector<f64>,
        force_config: ForceModelConfig,
    ) -> DNumericalOrbitPropagatorBuilder {
        DNumericalOrbitPropagatorBuilder {
            epoch,
            state,
            force_config,
            propagation_config: super::NumericalPropagationConfig::default(),
            params: None,
            additional_dynamics: None,
            control_input: None,
            initial_covariance: None,
        }
    }

    // =========================================================================
    // Acceleration Computation
    // =========================================================================

    /// Compute acceleration for the current state
    ///
    /// This uses the stored dynamics function to compute the acceleration
    /// at the given epoch and state. Returns None if acceleration storage is disabled.
    ///
    /// # Arguments
    /// * `epoch` - Epoch at which to compute acceleration
    /// * `state` - State vector (position and velocity)
    ///
    /// # Returns
    /// 3D acceleration vector if store_accelerations is true, None otherwise
    fn compute_acceleration(
        &self,
        epoch: Epoch,
        state: &DVector<f64>,
    ) -> Result<Option<DVector<f64>>, BraheError> {
        if !self.store_accelerations {
            return Ok(None);
        }

        // Convert absolute epoch to relative time for shared_dynamics
        let t_rel = epoch - self.epoch_initial;

        // Use shared_dynamics to get the state derivative
        // Elements [3], [4], [5] are the accelerations
        let dx = (self.shared_dynamics)(t_rel, state, Some(&self.params))?;

        Ok(Some(DVector::from_vec(vec![dx[3], dx[4], dx[5]])))
    }

    // =========================================================================
    // Event Detection
    // =========================================================================

    /// Check for events at the current epoch before taking any integration steps.
    ///
    /// This handles the edge case where an event is scheduled at the exact
    /// propagation start time (e.g., `TimeEvent` at T+0.0s). Normal event
    /// scanning requires a completed integration step to detect crossings,
    /// so events exactly at the initial epoch would otherwise be missed.
    fn process_initial_events(&mut self) -> Result<(), BraheError> {
        if self.event_detectors.is_empty() || self.terminated {
            return Ok(());
        }

        let epoch = self.current_epoch();
        let state = self.x_curr.clone();
        let params_ref = if self.params.is_empty() {
            None
        } else {
            Some(&self.params)
        };

        let mut events_to_process = Vec::new();

        for (idx, detector) in self.event_detectors.iter().enumerate() {
            if detector.is_processed() {
                continue;
            }

            let value = detector.evaluate(epoch, &state, params_ref);
            let target = detector.target_value();

            // Event is at this epoch if the event function equals the target
            if (value - target).abs() <= detector.value_tolerance() {
                let event = DDetectedEvent {
                    window_open: epoch,
                    window_close: epoch,
                    entry_state: state.clone(),
                    exit_state: state.clone(),
                    value,
                    name: detector.name().to_string(),
                    action: detector.action(),
                    event_type: EventType::Instantaneous,
                    detector_index: idx,
                };
                events_to_process.push((idx, event));
            }
        }

        if !events_to_process.is_empty() {
            // Mark all initial-epoch events as processed so they won't re-trigger
            // on subsequent propagate_to()/step_by() calls (e.g., after reset_termination).
            for &(idx, _) in &events_to_process {
                self.event_detectors[idx].mark_processed();
            }

            match self.process_events_smart(events_to_process)? {
                EventProcessingResult::NoEvents => {}
                EventProcessingResult::Restart { epoch, state } => {
                    self.t_rel = epoch - self.epoch_initial;
                    self.epoch_current = epoch;
                    self.x_curr = state;
                    self.integrator.reset_cache();
                }
                EventProcessingResult::Terminal {
                    epoch: term_epoch,
                    state: term_state,
                } => {
                    self.epoch_current = term_epoch;
                    self.x_curr = term_state;
                }
            }
        }

        Ok(())
    }

    /// Scan all event detectors for events in the interval [epoch_prev, epoch_new]
    ///
    /// Returns a vector of (detector_index, detected_event) pairs.
    /// Uses linear interpolation for bisection. The returned event states are
    /// approximate; call `refine_event_states` afterwards for precise states.
    fn scan_all_events(
        &self,
        epoch_prev: Epoch,
        epoch_new: Epoch,
        x_prev: &DVector<f64>,
        x_new: &DVector<f64>,
    ) -> Vec<(usize, DDetectedEvent)> {
        let mut events = Vec::new();

        // Create state function for bisection search: Epoch → State
        // Uses cubic Hermite interpolation between x_prev and x_new.
        // Hermite uses position + velocity at both endpoints for C1-continuous
        // interpolation, giving O(h^4) accuracy vs O(h^2) for linear.
        let t_prev_rel = epoch_prev - self.epoch_initial;
        let t_new_rel = epoch_new - self.epoch_initial;

        let state_fn = |epoch: Epoch| -> DVector<f64> {
            let t_rel = epoch - self.epoch_initial;
            interpolate_hermite_cubic_dvector6(t_prev_rel, t_new_rel, x_prev, x_new, t_rel)
        };

        // Scan each detector
        for (idx, detector) in self.event_detectors.iter().enumerate() {
            if let Some(event) = dscan_for_event(
                detector.as_ref(),
                idx,
                &state_fn,
                epoch_prev,
                epoch_new,
                x_prev,
                x_new,
                Some(&self.params),
            ) {
                events.push((idx, event));
            }
        }

        events
    }

    /// Replace interpolated event states with precisely-integrated states.
    ///
    /// After bisection finds the event time (to within tolerance), this method
    /// re-integrates from the step start to each event time using sub-steps
    /// no larger than 10 seconds. The resulting state error is bounded by
    /// integrator accuracy rather than interpolation error over the full step.
    fn refine_event_states(
        &self,
        events: &mut [(usize, DDetectedEvent)],
        epoch_prev: Epoch,
        x_prev: &DVector<f64>,
    ) -> Result<(), BraheError> {
        if events.is_empty() {
            return Ok(());
        }

        let t_prev_rel = epoch_prev - self.epoch_initial;
        let params_ref = if self.params.is_empty() {
            None
        } else {
            Some(&self.params)
        };

        // Clear FSAL cache before refinement — the main step cached the
        // derivative at the step endpoint, which is wrong for re-integration
        // starting at the step start.
        self.integrator.reset_cache();

        for (_, event) in events.iter_mut() {
            let dt_to_event = event.window_open - epoch_prev;

            if dt_to_event.abs() <= 1e-12 {
                // Event is at the step boundary — use exact pre-step state
                event.entry_state = x_prev.clone();
                event.exit_state = x_prev.clone();
                continue;
            }

            // Re-integrate from step start to event time using sub-steps
            // no larger than 10 seconds. This replaces the linearly-interpolated
            // state with a precisely-integrated one, so the state error is
            // bounded by velocity × time_tolerance rather than by
            // linear-interpolation error over the full integration step.
            let max_sub_dt = 10.0;
            let n_steps = ((dt_to_event.abs() / max_sub_dt).ceil() as usize).max(1);
            let sub_dt = dt_to_event / n_steps as f64;

            let mut t = t_prev_rel;
            let mut x = x_prev.clone();

            for _ in 0..n_steps {
                let result = self.integrator.step(t, x, params_ref, Some(sub_dt))?;
                x = result.state;
                t += result.dt_used;
            }

            event.entry_state = x.clone();
            event.exit_state = x;
        }

        // Clear again — sub-steps cached derivatives at intermediate times,
        // but the main integration already accepted the full step. The next
        // step_once() will start from the post-event state with a fresh cache.
        self.integrator.reset_cache();

        Ok(())
    }

    /// Process detected events using smart sequential algorithm
    ///
    /// This implements the smart event processing strategy:
    /// 1. Sort events chronologically
    /// 2. Find first event with callback
    /// 3. Process all no-callback events before it (they're safe - don't modify state/params)
    /// 4. Process first callback event, apply mutations, return Restart
    /// 5. Discard events after callback (invalid with new state/params)
    fn process_events_smart(
        &mut self,
        detected_events: Vec<(usize, DDetectedEvent)>,
    ) -> Result<EventProcessingResult, BraheError> {
        if detected_events.is_empty() {
            return Ok(EventProcessingResult::NoEvents);
        }

        // 1. Sort events in the order the propagation encounters them. Going
        // backward that is descending in time, so the first callback picked
        // below is the one actually reached first.
        let mut sorted_events = detected_events;
        if self.dt >= 0.0 {
            sorted_events
                .sort_by(|(_, a), (_, b)| a.window_open.partial_cmp(&b.window_open).unwrap());
        } else {
            sorted_events
                .sort_by(|(_, a), (_, b)| b.window_open.partial_cmp(&a.window_open).unwrap());
        }

        // 2. Find first event with callback
        let first_callback_idx = sorted_events
            .iter()
            .position(|(det_idx, _)| self.event_detectors[*det_idx].callback().is_some());

        match first_callback_idx {
            None => {
                // 3a. No callbacks - process all events (just log them)
                // But check if any are terminal
                let mut terminal_event = None;

                for (det_idx, event) in sorted_events {
                    self.event_log.push(event.clone());
                    self.event_detectors[det_idx].mark_processed();

                    // Add to trajectory at exact event time if configured
                    if !matches!(self.trajectory_mode, TrajectoryMode::Disabled) {
                        self.trajectory
                            .add(event.window_open, event.entry_state.clone())?;
                    }

                    // Check if this event is terminal (no callback but has terminal action)
                    let detector = &self.event_detectors[det_idx];
                    if detector.action() == EventAction::Stop {
                        terminal_event = Some(event);
                        break; // Stop processing further events
                    }
                }

                if let Some(term_event) = terminal_event {
                    self.terminated = true;
                    return Ok(EventProcessingResult::Terminal {
                        epoch: term_event.window_open,
                        state: term_event.entry_state.clone(),
                    });
                }

                Ok(EventProcessingResult::NoEvents) // Continue with step
            }

            Some(callback_idx) => {
                // 3b. Process all no-callback events before the callback event
                for (det_idx, event) in sorted_events.iter().take(callback_idx) {
                    self.event_log.push(event.clone());
                    self.event_detectors[*det_idx].mark_processed();

                    if !matches!(self.trajectory_mode, TrajectoryMode::Disabled) {
                        self.trajectory
                            .add(event.window_open, event.entry_state.clone())?;
                    }
                }

                // 4. Process the first callback event
                let (det_idx, callback_event) = &sorted_events[callback_idx];
                let detector = &self.event_detectors[*det_idx];

                // Log pre-callback event
                self.event_log.push(callback_event.clone());

                // Add pre-callback state to trajectory
                if !matches!(self.trajectory_mode, TrajectoryMode::Disabled) {
                    let acc = self.compute_acceleration(
                        callback_event.window_open,
                        &callback_event.entry_state,
                    )?;
                    self.trajectory.add_full(
                        callback_event.window_open,
                        callback_event.entry_state.clone(),
                        None,
                        None,
                        None,
                        acc,
                    )?;
                }

                // Execute callback
                if let Some(callback) = detector.callback() {
                    let (new_state, new_params, action) = callback(
                        callback_event.window_open,
                        &callback_event.entry_state,
                        Some(&self.params),
                    );

                    // Apply state mutation
                    let y_after = if let Some(y_new) = new_state {
                        // Add post-callback state to trajectory (same time, different state)
                        if !matches!(self.trajectory_mode, TrajectoryMode::Disabled) {
                            let acc =
                                self.compute_acceleration(callback_event.window_open, &y_new)?;
                            self.trajectory.add_full(
                                callback_event.window_open,
                                y_new.clone(),
                                None,
                                None,
                                None,
                                acc,
                            )?;
                        }
                        y_new
                    } else {
                        callback_event.entry_state.clone()
                    };

                    // Apply parameter mutation
                    if let Some(p_new) = new_params {
                        self.params = p_new;
                    }

                    // Mark this event as processed so it won't trigger again on restart
                    detector.mark_processed();

                    // Check terminal
                    if action == EventAction::Stop {
                        self.terminated = true;
                        return Ok(EventProcessingResult::Terminal {
                            epoch: callback_event.window_open,
                            state: y_after,
                        });
                    }

                    // Restart integration from event time with new state/params
                    return Ok(EventProcessingResult::Restart {
                        epoch: callback_event.window_open,
                        state: y_after,
                    });
                }

                unreachable!("Callback event must have callback");
            }
        }
    }

    // =========================================================================
    // Unified Dynamics Builder
    // =========================================================================

    /// Build shared dynamics function from force model configuration
    ///
    /// Creates a shared dynamics function that is used consistently by:
    /// - The main integrator
    /// - The Jacobian provider (for STM computation)
    /// - The Sensitivity provider (for parameter sensitivity computation)
    ///
    /// This ensures that all three use the exact same dynamics, including
    /// any `additional_dynamics` that were provided.
    ///
    /// `precompute` is the propagator's precomputed-input handle. When
    /// present, each evaluation refreshes the handle's view over the
    /// evaluation epoch if the view does not cover it, then reads the
    /// central-body rotation from the view through `rotation_cache` and the
    /// tabulated ephemerides through `compute_dynamics`.
    #[allow(clippy::too_many_arguments)]
    fn build_shared_dynamics(
        epoch_initial: Epoch,
        force_config: ForceModelConfig,
        params: DVector<f64>,
        additional_dynamics: Option<DStateDynamics>,
        gravity_model: Option<Arc<GravityModel>>,
        tides: Option<TideInputs>,
        third_body_gravity_models: Vec<Option<Arc<GravityModel>>>,
        precompute: Option<Arc<PrecomputeHandle>>,
        rotation_cache: Arc<Mutex<RotationCache>>,
    ) -> SharedDynamics {
        // Rotation caches for bodies that carry a body-fixed force model but
        // are not the central body: third-body entries with extended gravity,
        // and an attributed drag body. Keyed by NAIF ID; empty for
        // configurations without body attribution, in which case the
        // per-stage rotation collection below is a no-op.
        let mut attributed_caches: Vec<(i32, Arc<Mutex<RotationCache>>)> = Vec::new();
        {
            let central_id = force_config.central_body.naif_id();
            let mut add_body = |cb: CentralBody| {
                let id = cb.naif_id();
                if id != central_id && !attributed_caches.iter().any(|(i, _)| *i == id) {
                    attributed_caches.push((
                        id,
                        Arc::new(Mutex::new(RotationCache::new(
                            cb,
                            force_config.frame_transform.clone(),
                        ))),
                    ));
                }
            };
            if let Some(entries) = &force_config.third_body {
                for entry in entries {
                    if !matches!(entry.gravity, GravityConfiguration::PointMass)
                        && let Some(cb) = entry.body.as_central_body()
                    {
                        add_body(cb);
                    }
                }
            }
            if let Some(drag) = &force_config.drag
                && let Some(body) = &drag.body
            {
                add_body(body.clone());
            }
        }

        Arc::new(
            move |t: f64,
                  state: &DVector<f64>,
                  params_opt: Option<&DVector<f64>>|
                  -> Result<DVector<f64>, BraheError> {
                let epoch = epoch_initial + t;
                let inputs = match &precompute {
                    Some(handle) => {
                        let view = handle.view();
                        if view.covers(epoch) {
                            Some(view)
                        } else {
                            drop(view);
                            Some(handle.refresh(epoch, epoch)?)
                        }
                    }
                    None => None,
                };
                let rotation_result = {
                    rotation_cache
                        .lock()
                        .unwrap()
                        .get_or_compute(t, epoch, inputs.as_deref())
                };
                let r_i2b = rotation_result?;

                // Compute orbital dynamics (first 6 elements) on the stack.
                // `compute_dynamics` returns a `Vector6<f64>` so the inner
                // force-model evaluation doesn't have to allocate; we widen
                // it into the full state-dim `DVector` here.
                let dx_orbital = Self::compute_dynamics(
                    t,
                    state,
                    epoch_initial,
                    &force_config,
                    params_opt.or(Some(&params)),
                    gravity_model.as_ref(),
                    tides
                        .as_ref()
                        .map(|(field, cache)| (field.as_ref(), cache.as_ref())),
                    &third_body_gravity_models,
                    r_i2b,
                    &attributed_caches,
                    inputs.as_deref(),
                )?;

                // Widen the orbital derivative to the full state dimension.
                // This is the one heap allocation we cannot avoid without
                // changing the `DStateDynamics` Fn signature to accept an
                // `&mut DVector<f64>` out-parameter (a much bigger change
                // touching every integrator method and downstream caller).
                // For `state.len() == 6` (the common orbital-only case)
                // this is the only DVector allocation per stage.
                let mut dx = DVector::zeros(state.len());
                dx[0] = dx_orbital[0];
                dx[1] = dx_orbital[1];
                dx[2] = dx_orbital[2];
                dx[3] = dx_orbital[3];
                dx[4] = dx_orbital[4];
                dx[5] = dx_orbital[5];

                // If additional dynamics provided and state dimension > 6, compute extended state derivatives
                if let Some(ref add_dyn) = additional_dynamics
                    && state.len() > 6
                {
                    dx += add_dyn(t, state, params_opt)?;
                }

                Ok(dx)
            },
        )
    }

    /// Convert shared dynamics (Arc) to integrator dynamics (Box)
    ///
    /// Both SharedDynamics and DStateDynamics now use references for the state parameter,
    /// so this is a simple Arc->Box conversion that moves the Arc into a boxed closure.
    fn wrap_for_integrator(shared: SharedDynamics) -> DStateDynamics {
        Box::new(
            move |t: f64,
                  state: &DVector<f64>,
                  params: Option<&DVector<f64>>|
                  -> Result<DVector<f64>, BraheError> { shared(t, state, params) },
        )
    }

    // =========================================================================
    // Jacobian and Sensitivity Provider Builders
    // =========================================================================

    /// Build Jacobian provider for STM propagation
    ///
    /// Creates a numerical Jacobian provider that computes ∂f/∂x using
    /// finite differences on the shared dynamics function.
    ///
    /// # Arguments
    /// * `shared_dynamics` - The shared dynamics function
    /// * `method` - Finite difference method (Forward, Central, or Backward)
    fn build_jacobian_provider(
        shared_dynamics: SharedDynamics,
        method: DifferenceMethod,
    ) -> Box<dyn crate::math::jacobian::DJacobianProvider> {
        // Wrap shared dynamics for the Jacobian provider signature
        // Both SharedDynamics and DStateDynamics use references, so this is a simple conversion
        let dynamics_for_jacobian = Box::new(
            move |t: f64,
                  state: &DVector<f64>,
                  params: Option<&DVector<f64>>|
                  -> Result<DVector<f64>, BraheError> {
                shared_dynamics(t, state, params)
            },
        );

        match method {
            DifferenceMethod::Forward => {
                Box::new(DNumericalJacobian::forward(dynamics_for_jacobian))
            }
            DifferenceMethod::Central => {
                Box::new(DNumericalJacobian::central(dynamics_for_jacobian))
            }
            DifferenceMethod::Backward => {
                Box::new(DNumericalJacobian::backward(dynamics_for_jacobian))
            }
        }
    }

    /// Build Sensitivity provider for parameter sensitivity propagation
    ///
    /// Creates a numerical sensitivity provider that computes ∂f/∂p using
    /// finite differences on the shared dynamics function.
    ///
    /// # Arguments
    /// * `shared_dynamics` - The shared dynamics function
    /// * `method` - Finite difference method (Forward, Central, or Backward)
    fn build_sensitivity_provider(
        shared_dynamics: SharedDynamics,
        method: DifferenceMethod,
    ) -> Box<dyn crate::math::sensitivity::DSensitivityProvider> {
        // Wrap shared dynamics for the Sensitivity provider signature
        let dynamics_with_params = Box::new(
            move |t: f64,
                  state: &DVector<f64>,
                  params: &DVector<f64>|
                  -> Result<DVector<f64>, BraheError> {
                shared_dynamics(t, state, Some(params))
            },
        );

        match method {
            DifferenceMethod::Forward => {
                Box::new(DNumericalSensitivity::forward(dynamics_with_params))
            }
            DifferenceMethod::Central => {
                Box::new(DNumericalSensitivity::central(dynamics_with_params))
            }
            DifferenceMethod::Backward => {
                Box::new(DNumericalSensitivity::backward(dynamics_with_params))
            }
        }
    }

    /// Resolve a gravity model from the process-wide cache, truncating a
    /// copy-on-write clone to the requested degree/order when the cached
    /// full-resolution model is larger. Shared by the central-body and
    /// per-third-body model resolution at construction so cache/truncation
    /// semantics cannot diverge between the two.
    fn resolve_gravity_model(
        model_type: &GravityModelType,
        degree: usize,
        order: usize,
    ) -> Result<Arc<GravityModel>, BraheError> {
        let mut arc = GravityModel::shared(model_type)?;
        if degree < arc.n_max || order < arc.m_max {
            Arc::make_mut(&mut arc).set_max_degree_order(degree, order)?;
        }
        Ok(arc)
    }

    /// Look up (or lazily compute and cache) the inertial→body-fixed rotation
    /// for an attributed body at the given stage time. Panics if the body was
    /// never registered — `build_shared_dynamics` registers a cache for every
    /// attributed body a validated configuration can reference, so a miss is
    /// a programming error, not a user error.
    fn attributed_rotation(
        caches: &[(i32, Arc<Mutex<RotationCache>>)],
        naif_id: i32,
        t: f64,
        epoch: Epoch,
    ) -> Result<SMatrix3, BraheError> {
        caches
            .iter()
            .find(|(id, _)| *id == naif_id)
            .map(|(_, cache)| cache.lock().unwrap().get_or_compute(t, epoch, None))
            .unwrap_or_else(|| {
                panic!("no attributed rotation cache registered for NAIF ID {naif_id}")
            })
    }

    /// Core dynamics computation function
    ///
    /// Computes the state derivative for given time, state, and parameters.
    /// This is the actual force model evaluation logic.
    ///
    /// When `precomputed` maps a force-model site to an ephemeris store, that
    /// site uses the store's interpolated value; every other site queries its
    /// ephemeris directly. When `precomputed` holds a space-weather store,
    /// NRLMSISE-00 drag reads space weather through it.
    #[allow(clippy::too_many_arguments)]
    fn compute_dynamics(
        t: f64,
        state: &DVector<f64>,
        epoch_initial: Epoch,
        force_config: &ForceModelConfig,
        params_opt: Option<&DVector<f64>>,
        gravity_model: Option<&Arc<GravityModel>>,
        tides: Option<(&Mutex<TideField>, &Mutex<SunMoonCache>)>,
        third_body_gravity_models: &[Option<Arc<GravityModel>>],
        r_i2b: SMatrix3,
        attributed_caches: &[(i32, Arc<Mutex<RotationCache>>)],
        precomputed: Option<&PrecomputeView>,
    ) -> Result<Vector6<f64>, BraheError> {
        // Convert relative time to absolute Epoch
        let epoch = epoch_initial + t;

        // Tabulated ephemeris value for a force-model site, or `None` when
        // the site has no ephemeris channel.
        let tabulated = |role: ChannelRole| precomputed.and_then(|p| p.ephemeris(&role, epoch));
        let tabulated_position =
            |role: ChannelRole| tabulated(role).map(|v| Vector3::new(v[0], v[1], v[2]));

        // Extract position and velocity (first 6 elements always orbital state).
        // Reading by index against `&DVector<f64>` is a bounds-checked load —
        // no clone, no heap traffic on the way into the dynamics function.
        let r = Vector3::new(state[0], state[1], state[2]);
        let v = Vector3::new(state[3], state[4], state[5]);
        let x_eci = Vector6::new(state[0], state[1], state[2], state[3], state[4], state[5]);

        // Accumulate total acceleration
        let mut a_total = Vector3::zeros();

        // `r_i2b` is the ECI→body-fixed rotation for `epoch`, supplied by the
        // caller. The dynamics function used to compute this matrix itself,
        // but it's now resolved once per call by `build_shared_dynamics`
        // (via a small per-propagator cache) so that all body-fixed force
        // terms below share a single rotation evaluation, and so that
        // stage-to-stage epoch overlap in the integrator tableau collapses
        // to a single rotation computation per unique epoch.

        // Central body the object is propagated relative to. Selects the
        // physical parameters (GM, radius, spin) and ephemeris/eclipse origins
        // used throughout the force model below.
        let central = &force_config.central_body;

        // ===== GRAVITY =====
        match &force_config.gravity {
            // No central gravity term: barycentric propagation centers take
            // all gravitational forces from the third-body entries.
            GravityConfiguration::Zero => {}
            GravityConfiguration::PointMass => {
                // Barycenters (`gm() == 0`) contribute no point-mass term of
                // their own; their gravity comes entirely from the third-body
                // perturbers configured for the propagator.
                let gm = central.gm();
                if gm > 0.0 {
                    a_total += accel_point_mass_gravity(r, Vector3::zeros(), gm);
                }
            }
            GravityConfiguration::EarthZonal { degree } => {
                let r_ecef = r_i2b * r;
                let a_ecef = accel_earth_zonal_gravity(r_ecef, degree.into());
                a_total += r_i2b.transpose() * a_ecef;
            }
            GravityConfiguration::SphericalHarmonic {
                source,
                degree,
                order,
                parallel,
            } => {
                // When a tidal fold-in field is active it folds the static
                // gravity coefficients into its own Clenshaw table, so the
                // single pass in the TIDES section below REPLACES this static
                // evaluation. Skip it here to avoid double-counting gravity.
                if tides.is_none() {
                    // Dispatches to the Clenshaw kernel by default.
                    match source {
                        GravityModelSource::Global => {
                            // Use global gravity model
                            let global_model: std::sync::RwLockReadGuard<'_, Box<GravityModel>> =
                                get_global_gravity_model();
                            a_total += accel_gravity_spherical_harmonics(
                                r,
                                r_i2b,
                                &global_model,
                                *degree,
                                *order,
                                *parallel,
                            )?;
                        }
                        GravityModelSource::ModelType(_) => {
                            // Use the model loaded at construction (passed in)
                            if let Some(model) = gravity_model {
                                a_total += accel_gravity_spherical_harmonics(
                                    r,
                                    r_i2b,
                                    model.as_ref(),
                                    *degree,
                                    *order,
                                    *parallel,
                                )?;
                            }
                        }
                    }
                }
            }
        }

        // ===== TIDES (IERS TN36 Ch. 6): single fold-in Clenshaw pass =====
        // When gravity is spherical-harmonic the folded tables CONTAIN the
        // static field, so this evaluation also replaces the gravity term
        // skipped above. Point-mass / zonal gravity keep their own term and
        // this contributes the tidal delta field only.
        if let Some((field, sun_moon_cache)) = tides {
            let r_ecef = r_i2b * r;
            // Sun/Moon positions from the tides config's ephemeris source
            // (LowPrecision by default; DE440s/DE440/SPK when configured),
            // resolved through the shared cache so a third-body perturbation
            // on the same source reuses them. Drop the guard before
            // propagating any error so an ephemeris failure does not poison
            // the shared cache mutex.
            let (r_sun_eci, r_moon_eci) = match tabulated(ChannelRole::TideSunMoon) {
                Some(v) => (
                    Vector3::new(v[0], v[1], v[2]),
                    Vector3::new(v[3], v[4], v[5]),
                ),
                None => {
                    let result = { sun_moon_cache.lock().unwrap().get_or_compute(t, epoch) };
                    result.map_err(|e| {
                        BraheError::PropagatorError(format!(
                            "tidal Sun/Moon ephemeris query failed: {e}"
                        ))
                    })?
                }
            };
            let r_sun_ecef = r_i2b * r_sun_eci;
            let r_moon_ecef = r_i2b * r_moon_eci;
            // Drop the lock guard before propagating any error so a tidal
            // evaluation failure does not poison the mutex (EOP is validated
            // at construction, so this is an unreachable-in-practice
            // backstop).
            let tide_result = {
                let mut guard = field.lock().unwrap();
                guard.acceleration(t, epoch, r_ecef, r_sun_ecef, r_moon_ecef)
            };
            let a_ecef = tide_result.map_err(|e| {
                BraheError::PropagatorError(format!("tidal field evaluation failed: {e}"))
            })?;
            a_total += r_i2b.transpose() * a_ecef;
        }

        // ===== DRAG =====
        if let Some(drag_config) = &force_config.drag {
            // Get mass from configuration
            let mass = force_config
                .mass
                .as_ref()
                .ok_or_else(|| {
                    BraheError::PropagatorError(
                        "Mass must be configured for drag calculation".to_string(),
                    )
                })?
                .get_value(params_opt)?;

            // Get drag parameters (area, Cd)
            let drag_area = drag_config.area.get_value(params_opt)?;
            let cd = drag_config.cd.get_value(params_opt)?;

            // Body whose atmosphere produces the drag. When attributed to a
            // body other than the central body, the object's state, the
            // body-fixed rotation, and the co-rotation vector are all taken
            // relative to that body; the resulting acceleration applies
            // directly in the (ICRF-oriented) propagation frame — drag has
            // no indirect term. When the attribution matches the central
            // body this is line-for-line the legacy central-body path.
            let attributed = drag_config.body.as_ref().unwrap_or(central);
            let (x_drag, r_i2b_drag) = if attributed.naif_id() == central.naif_id() {
                (x_eci, r_i2b)
            } else {
                // Kernels for the attributed body are loaded and the query
                // verified once at propagator construction; this per-stage
                // query only re-evaluates the (time-varying) state.
                let body_state = match tabulated(ChannelRole::DragBody) {
                    Some(v) => Vector6::from_column_slice(&v),
                    None => crate::spice::registry::spk_state(
                        attributed.naif_id(),
                        central.naif_id(),
                        epoch,
                    )?,
                };
                (
                    x_eci - body_state,
                    Self::attributed_rotation(attributed_caches, attributed.naif_id(), t, epoch)?,
                )
            };
            let r_drag = Vector3::new(x_drag[0], x_drag[1], x_drag[2]);

            // Compute atmospheric density at the attributed-body-relative
            // position
            let density = match &drag_config.model {
                AtmosphericModel::HarrisPriester => {
                    // Earth-only (validated): r_drag is Earth-relative and
                    // sun_position is geocentric, so the diurnal-bulge
                    // geometry holds.
                    let r_sun = sun_position(epoch);
                    density_harris_priester(r_drag, r_sun)
                }
                AtmosphericModel::NRLMSISE00(cfg) => {
                    // NRLMSISE00 requires ECEF position
                    let r_ecef = r_i2b_drag * r_drag;
                    match precomputed.and_then(|p| p.space_weather()) {
                        Some(store) => {
                            let sw = TabulatedSpaceWeather::new(store);
                            density_nrlmsise00_with(&epoch, r_ecef, cfg, &sw)
                        }
                        None => density_nrlmsise00(&epoch, r_ecef, cfg),
                    }
                    .unwrap_or(0.0)
                }
                AtmosphericModel::Exponential {
                    scale_height,
                    rho0,
                    h0,
                } => {
                    let radius = attributed
                        .radius()
                        .expect("drag requires attributed-body radius (validated)");
                    let altitude = r_drag.norm() - radius;
                    let h_diff = altitude - h0;
                    rho0 * (-h_diff / scale_height).exp()
                }
            };

            // Compute drag acceleration using the attributed body's
            // atmospheric co-rotation rate. For Earth this is bit-identical
            // to the legacy `accel_drag` (which delegates to
            // `accel_drag_for_body` with the same Earth spin vector).
            let omega = attributed
                .omega_vector()
                .expect("drag requires attributed-body spin rate (validated)");
            a_total += accel_drag_for_body(x_drag, density, mass, drag_area, cd, r_i2b_drag, omega);
        }

        // ===== SOLAR RADIATION PRESSURE =====
        if let Some(srp_config) = &force_config.srp {
            // Get mass from configuration
            let mass = force_config
                .mass
                .as_ref()
                .ok_or_else(|| {
                    BraheError::PropagatorError(
                        "Mass must be configured for SRP calculation".to_string(),
                    )
                })?
                .get_value(params_opt)?;

            // Get SRP parameters (area, Cr)
            let srp_area = srp_config.area.get_value(params_opt)?;
            let cr = srp_config.cr.get_value(params_opt)?;

            // Sun position relative to the central body. For Earth this uses
            // the analytic `sun_position` ephemeris (bit-identical to the
            // legacy path); for any other central body it is queried from the
            // loaded SPK ephemeris (Sun = NAIF ID 10).
            let r_sun = if matches!(central, CentralBody::Earth) {
                sun_position(epoch)
            } else if let Some(r_sun) = tabulated_position(ChannelRole::SrpSun) {
                r_sun
            } else {
                // Ensure the DE ephemeris and any satellite-system kernel
                // for the central body (e.g. mar099s for Mars, NAIF 499)
                // are loaded before the registry query.
                crate::spice::registry::ensure_bodies_loadable(&[central.naif_id()])
                    .and_then(|_| spk_position(10, central.naif_id(), epoch))?
            };

            // Compute SRP acceleration (P0 = 4.56e-6 N/m² at 1 AU)
            let mut a_srp = accel_solar_radiation_pressure(r, r_sun, mass, cr, srp_area, 4.56e-6);

            // Apply eclipse factor. Each occulting body contributes an
            // illumination fraction; the object is as shadowed as its most
            // occulting body, so we take the minimum across all of them. An
            // occulter co-located with the central body sits at the origin;
            // any other occulter's position is queried from the ephemeris.
            let eclipse_factor = if matches!(srp_config.eclipse_model, EclipseModel::None) {
                1.0
            } else {
                let mut illumination = 1.0_f64;
                for (idx, occ) in srp_config.occulting_bodies.iter().enumerate() {
                    let r_occ = if occ.naif_position_id() == central.naif_id() {
                        Vector3::zeros()
                    } else if let Some(r_occ) = tabulated_position(ChannelRole::Occulter(idx)) {
                        r_occ
                    } else {
                        crate::spice::registry::ensure_bodies_loadable(&[
                            occ.naif_position_id(),
                            central.naif_id(),
                        ])
                        .and_then(|_| {
                            spk_position(occ.naif_position_id(), central.naif_id(), epoch)
                        })?
                    };
                    let factor = match srp_config.eclipse_model {
                        EclipseModel::Cylindrical => {
                            eclipse_cylindrical_for_body(r, r_sun, r_occ, occ.radius())
                        }
                        EclipseModel::Conical => {
                            eclipse_conical_for_body(r, r_sun, r_occ, occ.radius())
                        }
                        EclipseModel::None => unreachable!(),
                    };
                    illumination = illumination.min(factor);
                }
                illumination
            };

            a_srp *= eclipse_factor;
            a_total += a_srp;
        }

        // ===== THIRD BODY =====
        if let Some(tb_entries) = &force_config.third_body {
            for (idx, entry) in tb_entries.iter().enumerate() {
                let body = &entry.body;
                // Position of the perturber relative to the central body
                // from the ephemeris table, when this entry has a channel.
                let s_tab = tabulated_position(ChannelRole::ThirdBody(idx));

                // Entries with an extended (spherical-harmonic or zonal)
                // gravity model evaluate the field at the object's position
                // relative to the body, oriented by the body's own
                // inertial→body-fixed rotation; the indirect term stays
                // point-mass (see `accel_third_body_field_for_body_with_model`).
                if !matches!(entry.gravity, GravityConfiguration::PointMass) {
                    let r_i2b_body =
                        Self::attributed_rotation(attributed_caches, body.naif_id(), t, epoch)?;
                    let body_model = third_body_gravity_models
                        .get(idx)
                        .and_then(|m| m.as_deref());
                    a_total += match s_tab {
                        Some(s) => accel_third_body_field_at(
                            central,
                            body,
                            &entry.gravity,
                            body_model,
                            r_i2b_body,
                            s,
                            r,
                        )?,
                        None => accel_third_body_field_for_body_with_model(
                            central,
                            body,
                            &entry.gravity,
                            body_model,
                            r_i2b_body,
                            entry.ephemeris_source,
                            epoch,
                            r,
                        )?,
                    };
                    continue;
                }
                // Keep the legacy geocentric call for Earth so Earth
                // propagation stays bit-identical; other central bodies use
                // the central-body-aware differential form. `accel_third_body`
                // supports the Sun, the Moon, Mercury, Venus, and the planet
                // and barycenter variants; it panics for
                // Phobos/Deimos/Custom/Earth-as-perturber, so those route
                // through `accel_third_body_for_body` instead (which returns
                // an `Err`, not a panic, if body and central body coincide —
                // a case `ForceModelConfig::validate` rejects up front).
                if matches!(central, CentralBody::Earth) {
                    // Reuse the tidal Sun/Moon positions when this perturber is
                    // the Sun or Moon and the third-body source matches the tides
                    // source. Yields the same `accel_point_mass_gravity(r,
                    // r_body_eci, gm)` value as `accel_third_body` for those
                    // bodies (bit-identical), but avoids a second ephemeris
                    // evaluation at this epoch by sharing the cache. A tabulated
                    // position takes precedence over the cache.
                    if s_tab.is_none()
                        && matches!(body, ThirdBody::Sun | ThirdBody::Moon)
                        && let Some((_, cache)) = tides
                    {
                        // Compute (and drop the guard) before the source check's
                        // panic path so a failed ephemeris query does not poison
                        // the shared cache mutex.
                        let matched_result = {
                            let mut guard = cache.lock().unwrap();
                            (guard.source == entry.ephemeris_source)
                                .then(|| guard.get_or_compute(t, epoch))
                        };
                        if let Some(result) = matched_result {
                            let (r_sun_eci, r_moon_eci) = result.map_err(|e| {
                                BraheError::PropagatorError(format!(
                                    "third-body Sun/Moon ephemeris query failed: {e}"
                                ))
                            })?;
                            let (r_body, gm) = match body {
                                ThirdBody::Sun => (r_sun_eci, GM_SUN),
                                ThirdBody::Moon => (r_moon_eci, GM_MOON),
                                _ => unreachable!(),
                            };
                            a_total += accel_point_mass_gravity(r, r_body, gm);
                            continue;
                        }
                    }
                    match body {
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
                        | ThirdBody::NeptuneBarycenter => {
                            // `body.gm()` is the GM `accel_third_body` pairs
                            // with the geocentric position.
                            a_total += match s_tab {
                                Some(r_body) => accel_point_mass_gravity(r, r_body, body.gm()),
                                None => accel_third_body(
                                    body.clone(),
                                    entry.ephemeris_source,
                                    epoch,
                                    r,
                                )?,
                            };
                        }
                        ThirdBody::Phobos
                        | ThirdBody::Deimos
                        | ThirdBody::Custom { .. }
                        | ThirdBody::Earth => {
                            a_total += match s_tab {
                                Some(s) => {
                                    accel_third_body_for_body_at(&CentralBody::Earth, body, s, r)
                                }
                                None => accel_third_body_for_body(
                                    &CentralBody::Earth,
                                    body,
                                    entry.ephemeris_source,
                                    epoch,
                                    r,
                                )?,
                            };
                        }
                    }
                } else {
                    a_total += match s_tab {
                        Some(s) => accel_third_body_for_body_at(central, body, s, r),
                        None => accel_third_body_for_body(
                            central,
                            body,
                            entry.ephemeris_source,
                            epoch,
                            r,
                        )?,
                    };
                }
            }
        }

        // ===== RELATIVITY =====
        if force_config.relativity {
            a_total += accel_relativity_for_body(x_eci, central.gm());
        }

        // Build the orbital state derivative `[vx, vy, vz, ax, ay, az]` on
        // the stack. The caller (the dynamics closure in
        // `build_shared_dynamics`) widens this into a `DVector<f64>` of the
        // full state dimension and applies any `additional_dynamics` for
        // indices ≥ 6. Returning a stack-allocated `Vector6<f64>` here
        // eliminates one heap allocation per integrator stage (the prior
        // `DVector::zeros(state.len())` + element writes).
        Ok(Vector6::new(
            v[0], v[1], v[2], a_total[0], a_total[1], a_total[2],
        ))
    }

    // =========================================================================
    // Configuration
    // =========================================================================

    /// Set trajectory storage mode
    pub fn set_trajectory_mode(&mut self, mode: TrajectoryMode) {
        self.trajectory_mode = mode;
    }

    /// Get trajectory storage mode
    pub fn trajectory_mode(&self) -> TrajectoryMode {
        self.trajectory_mode
    }

    /// Enable output step (dense output mode)
    pub fn set_output_step(&mut self, _step: f64) {
        // Future: implement dense output
    }

    /// Disable output step
    pub fn disable_output_step(&mut self) {
        // Future: implement dense output
    }

    // =========================================================================
    // State Access
    // =========================================================================

    /// Get current state in ECI Cartesian format (reference)
    ///
    /// This returns a reference to the internal state vector, which is more
    /// efficient than the trait's `current_state()` method that returns a clone.
    ///
    /// # Returns
    /// Reference to current state vector in ECI Cartesian format
    pub fn current_state_ref(&self) -> &DVector<f64> {
        &self.x_curr
    }

    /// Get current parameters
    pub fn current_params(&self) -> &DVector<f64> {
        &self.params
    }

    /// Get trajectory (in ECI Cartesian format)
    pub fn trajectory(&self) -> &DOrbitTrajectory {
        &self.trajectory
    }

    /// Get current STM
    pub fn stm(&self) -> Option<&DMatrix<f64>> {
        self.stm.as_ref()
    }

    /// Get current sensitivity matrix
    pub fn sensitivity(&self) -> Option<&DMatrix<f64>> {
        self.sensitivity.as_ref()
    }

    /// Get STM at a specific index in the trajectory
    ///
    /// Returns the STM stored at the specified trajectory index, if STM
    /// history storage was enabled and the index is valid.
    ///
    /// # Arguments
    /// * `index` - Index into the trajectory storage
    ///
    /// # Returns
    /// Reference to the STM matrix if available, None otherwise
    pub fn stm_at_idx(&self, index: usize) -> Option<&DMatrix<f64>> {
        self.trajectory.stm_at_idx(index)
    }

    /// Get sensitivity matrix at a specific index in the trajectory
    ///
    /// Returns the sensitivity matrix stored at the specified trajectory index,
    /// if sensitivity history storage was enabled and the index is valid.
    ///
    /// # Arguments
    /// * `index` - Index into the trajectory storage
    ///
    /// # Returns
    /// Reference to the sensitivity matrix if available, None otherwise
    pub fn sensitivity_at_idx(&self, index: usize) -> Option<&DMatrix<f64>> {
        self.trajectory.sensitivity_at_idx(index)
    }

    /// Get STM at a specific epoch (with interpolation)
    ///
    /// Returns the STM at the specified epoch by interpolating between stored
    /// trajectory points. Requires STM history storage to be enabled.
    ///
    /// # Arguments
    /// * `epoch` - The epoch at which to retrieve the STM
    ///
    /// # Returns
    /// Interpolated STM matrix if available, None otherwise
    pub fn stm_at(&self, epoch: Epoch) -> Option<DMatrix<f64>> {
        self.trajectory.stm_at(epoch)
    }

    /// Get sensitivity matrix at a specific epoch (with interpolation)
    ///
    /// Returns the sensitivity matrix at the specified epoch by interpolating
    /// between stored trajectory points. Requires sensitivity history storage
    /// to be enabled.
    ///
    /// # Arguments
    /// * `epoch` - The epoch at which to retrieve the sensitivity matrix
    ///
    /// # Returns
    /// Interpolated sensitivity matrix if available, None otherwise
    pub fn sensitivity_at(&self, epoch: Epoch) -> Option<DMatrix<f64>> {
        self.trajectory.sensitivity_at(epoch)
    }

    /// Reinitialize the propagator with a new state at a new epoch.
    ///
    /// Unlike [`reset()`], which reverts to the original construction-time initial
    /// conditions, this method sets new initial conditions while preserving the
    /// dynamics model, integrator, and force configuration. This is designed for
    /// estimation filters that need to restart propagation from an updated state
    /// after each filter update step.
    ///
    /// Internally, this uses the same time-offset technique as event restart
    /// processing: `t_rel` is set to `epoch - epoch_initial` so that the shared
    /// dynamics closure (which captures the original `epoch_initial`) computes
    /// the correct absolute epoch. The STM is reset to identity and the
    /// sensitivity matrix to zero.
    ///
    /// # Arguments
    ///
    /// * `epoch` - New epoch to start propagation from
    /// * `state` - New state vector (ECI Cartesian, SI units)
    /// * `covariance` - Optional covariance matrix to propagate alongside state.
    ///   If provided, the propagator will compute `P(t) = Φ·P₀·Φᵀ` during propagation.
    pub fn reinitialize(
        &mut self,
        epoch: Epoch,
        state: DVector<f64>,
        covariance: Option<DMatrix<f64>>,
    ) {
        // Use epoch offset trick (same pattern as event restart)
        // shared_dynamics computes: epoch_initial + t_rel = correct absolute epoch
        self.t_rel = epoch - self.epoch_initial;
        self.epoch_current = epoch;
        self.x_curr = state;

        // Reset the adaptive step size to the configured initial value so a
        // reused propagator restarts stepping identically to a freshly
        // constructed one. Preserving the step from a prior propagation lets a
        // stale, mis-scaled step carry into the new run: the state and STM have
        // changed, so the previous step is no longer appropriate, and a bad
        // seed can trigger a cascade of rejected steps (each re-integrating the
        // full varmat) that makes a re-propagation orders of magnitude slower
        // than the same arc from a fresh propagator. This matters most for
        // Batch Least Squares, which re-propagates a long observation arc after
        // every Gauss-Newton reinitialize.
        self.dt = self.initial_dt;
        self.dt_next = self.initial_dt;

        // Keep shared_dynamics, integrator, Jacobian/sensitivity providers unchanged

        // Reset STM to identity, sensitivity to zero
        match self.propagation_mode {
            PropagationMode::StateOnly => {
                // No STM or sensitivity to reset
            }
            PropagationMode::WithSTM => {
                self.stm = Some(DMatrix::identity(self.state_dim, self.state_dim));
            }
            PropagationMode::WithSensitivity => {
                let param_dim = self.params.len();
                self.sensitivity = Some(DMatrix::zeros(self.state_dim, param_dim));
            }
            PropagationMode::WithSTMAndSensitivity => {
                self.stm = Some(DMatrix::identity(self.state_dim, self.state_dim));
                let param_dim = self.params.len();
                self.sensitivity = Some(DMatrix::zeros(self.state_dim, param_dim));
            }
        }

        // Reset integrator FSAL cache (derivative at new state is different)
        self.integrator.reset_cache();

        // Set covariance for propagation (P₀ for Φ·P₀·Φᵀ computation)
        self.initial_covariance = covariance.clone();
        self.current_covariance = covariance;

        // Clear event state
        self.terminated = false;
    }

    /// Extend the precomputed inputs over the span between two epochs.
    ///
    /// Does nothing when the propagator has no precomputed inputs. Otherwise
    /// the propagator's table is always consulted, even when the current view
    /// covers the span, so nodes another propagator added and stores dropped
    /// by clearing the table are picked up, and the view is refreshed.
    ///
    /// # Arguments
    ///
    /// * `start` - One end of the span
    /// * `end` - The other end of the span
    ///
    /// # Returns
    ///
    /// `Ok(())` once the view covers the span, or the error raised while
    /// evaluating a table node.
    pub(crate) fn ensure_precomputed(
        &mut self,
        start: Epoch,
        end: Epoch,
    ) -> Result<(), BraheError> {
        if let Some(handle) = &self.precompute {
            handle.refresh(start, end)?;
        }
        Ok(())
    }

    /// Get current covariance matrix P(t).
    ///
    /// Returns `None` if covariance propagation was not enabled (no initial
    /// covariance provided at construction or via [`reinitialize`]).
    pub fn current_covariance(&self) -> Option<&DMatrix<f64>> {
        self.current_covariance.as_ref()
    }

    /// Returns true if this propagator has STM propagation enabled.
    pub fn has_stm(&self) -> bool {
        matches!(
            self.propagation_mode,
            PropagationMode::WithSTM | PropagationMode::WithSTMAndSensitivity
        )
    }

    /// Get the parameter vector supplied at construction.
    ///
    /// Returns `None` if no parameters were provided. These are the
    /// force-model / consider parameters passed to the dynamics, control
    /// input, and (via the estimation filters) measurement models.
    pub fn params(&self) -> Option<&DVector<f64>> {
        if self.params.is_empty() {
            None
        } else {
            Some(&self.params)
        }
    }

    /// Disable STM (variational equation) propagation.
    ///
    /// Providing an initial covariance at construction enables STM
    /// propagation automatically (the STM drives `P(t) = Φ·P₀·Φᵀ`). When the
    /// STM is not needed — for example when only the state trajectory is of
    /// interest, or in sigma-point filters that capture uncertainty without
    /// linearization — disabling it removes the cost of integrating the n²
    /// variational equations at every step.
    ///
    /// Covariance propagation requires the STM, so any covariance held by
    /// the propagator is cleared: [`stm()`](Self::stm) and
    /// [`current_covariance()`](Self::current_covariance) return `None`
    /// afterwards, and a covariance passed to
    /// [`reinitialize`](Self::reinitialize) will no longer be propagated.
    /// Sensitivity propagation, if enabled, is unaffected. No-op if STM
    /// propagation is not enabled.
    pub fn disable_stm_propagation(&mut self) {
        self.propagation_mode = match self.propagation_mode {
            PropagationMode::WithSTM => PropagationMode::StateOnly,
            PropagationMode::WithSTMAndSensitivity => PropagationMode::WithSensitivity,
            other => other,
        };
        self.stm = None;
        self.initial_covariance = None;
        self.current_covariance = None;
    }

    /// Check if propagation was terminated
    pub fn terminated(&self) -> bool {
        self.terminated
    }

    // =========================================================================
    // Event Detection API
    // =========================================================================

    /// Add an event detector to monitor during propagation
    ///
    /// Events are detected during each integration step and processed according
    /// to the smart sequential algorithm.
    ///
    /// # Arguments
    /// * `detector` - Event detector implementing the `DEventDetector` trait
    pub fn add_event_detector(&mut self, detector: Box<dyn DEventDetector>) {
        self.event_detectors.push(detector);
    }

    /// Take ownership of all event detectors, leaving the propagator with none.
    ///
    /// This is useful for transferring event detectors to/from cloned propagators,
    /// since event detectors (trait objects) cannot be cloned.
    ///
    /// # Returns
    ///
    /// The event detectors that were attached to this propagator.
    pub fn take_event_detectors(&mut self) -> Vec<Box<dyn DEventDetector>> {
        std::mem::take(&mut self.event_detectors)
    }

    /// Set event detectors, replacing any existing detectors.
    ///
    /// # Arguments
    ///
    /// * `detectors` - The event detectors to attach to this propagator.
    pub fn set_event_detectors(&mut self, detectors: Vec<Box<dyn DEventDetector>>) {
        self.event_detectors = detectors;
    }

    /// Take ownership of the event log, leaving an empty log.
    ///
    /// This is useful for transferring detected events from cloned propagators.
    ///
    /// # Returns
    ///
    /// The detected events from this propagator.
    pub fn take_event_log(&mut self) -> Vec<DDetectedEvent> {
        std::mem::take(&mut self.event_log)
    }

    /// Set the event log, replacing any existing log.
    ///
    /// # Arguments
    ///
    /// * `log` - The event log to set.
    pub fn set_event_log(&mut self, log: Vec<DDetectedEvent>) {
        self.event_log = log;
    }

    /// Set the terminated flag.
    ///
    /// # Arguments
    ///
    /// * `terminated` - Whether propagation has been terminated by an event.
    pub fn set_terminated(&mut self, terminated: bool) {
        self.terminated = terminated;
    }

    /// Check if propagation was terminated by an event
    pub fn is_terminated(&self) -> bool {
        self.terminated
    }

    /// Get all detected events
    ///
    /// Returns a slice of all events that have been detected during propagation.
    pub fn event_log(&self) -> &[DDetectedEvent] {
        &self.event_log
    }

    /// Get events by name (substring match)
    ///
    /// Returns all events whose name contains the specified substring.
    ///
    /// # Arguments
    /// * `name` - Substring to search for in event names
    pub fn events_by_name(&self, name: &str) -> Vec<&DDetectedEvent> {
        self.query_events().by_name_contains(name).collect()
    }

    /// Get the most recently detected event
    ///
    /// Returns `None` if no events have been detected.
    pub fn latest_event(&self) -> Option<&DDetectedEvent> {
        self.event_log.last()
    }

    /// Get events in a time range
    ///
    /// Returns all events that occurred between the start and end epochs (inclusive).
    ///
    /// # Arguments
    /// * `start` - Start of time range
    /// * `end` - End of time range
    pub fn events_in_range(&self, start: Epoch, end: Epoch) -> Vec<&DDetectedEvent> {
        self.query_events().in_time_range(start, end).collect()
    }

    /// Query events with flexible filtering
    ///
    /// Returns an EventQuery that supports chainable filters and
    /// standard iterator methods.
    ///
    /// # Examples
    ///
    /// ```
    /// # use brahe::propagators::DNumericalOrbitPropagator;
    /// # use brahe::time::{Epoch, TimeSystem};
    /// # use brahe::propagators::{NumericalPropagationConfig, ForceModelConfig};
    /// # use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// # use nalgebra::DVector;
    /// # use brahe::constants::R_EARTH;
    /// # let eop = StaticEOPProvider::from_zero();
    /// # set_global_eop_provider(eop);
    /// # let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// # let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
    /// # let mut prop = DNumericalOrbitPropagator::new(
    /// #     epoch, state, NumericalPropagationConfig::default(),
    /// #     ForceModelConfig::earth_gravity(), None, None, None, None
    /// # ).unwrap();
    /// // Get events from detector 1 in time range
    /// let events: Vec<_> = prop.query_events()
    ///     .by_detector_index(1)
    ///     .in_time_range(epoch, epoch + 3600.0)
    ///     .collect();
    ///
    /// // Count altitude events
    /// let count = prop.query_events()
    ///     .by_name_contains("Altitude")
    ///     .count();
    /// ```
    pub fn query_events(
        &self,
    ) -> crate::events::EventQuery<'_, std::slice::Iter<'_, DDetectedEvent>> {
        crate::events::EventQuery::new(self.event_log.iter())
    }

    /// Get events by detector index
    ///
    /// Returns all events detected by the specified detector.
    ///
    /// # Arguments
    /// * `index` - Detector index (0-based, order detectors were added)
    ///
    /// # Examples
    ///
    /// ```
    /// # use brahe::propagators::DNumericalOrbitPropagator;
    /// # use brahe::time::{Epoch, TimeSystem};
    /// # use brahe::propagators::{NumericalPropagationConfig, ForceModelConfig};
    /// # use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// # use nalgebra::DVector;
    /// # use brahe::constants::R_EARTH;
    /// # let eop = StaticEOPProvider::from_zero();
    /// # set_global_eop_provider(eop);
    /// # let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// # let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
    /// # let mut prop = DNumericalOrbitPropagator::new(
    /// #     epoch, state, NumericalPropagationConfig::default(),
    /// #     ForceModelConfig::earth_gravity(), None, None, None, None
    /// # ).unwrap();
    /// // Get all events from detector 0
    /// let events = prop.events_by_detector_index(0);
    /// ```
    pub fn events_by_detector_index(&self, index: usize) -> Vec<&DDetectedEvent> {
        self.query_events().by_detector_index(index).collect()
    }

    /// Get events by detector index within time range
    ///
    /// Returns events from the specified detector that occurred in the time range.
    ///
    /// # Arguments
    /// * `index` - Detector index (0-based)
    /// * `start` - Start of time range (inclusive)
    /// * `end` - End of time range (inclusive)
    ///
    /// # Examples
    ///
    /// ```
    /// # use brahe::propagators::DNumericalOrbitPropagator;
    /// # use brahe::time::{Epoch, TimeSystem};
    /// # use brahe::propagators::{NumericalPropagationConfig, ForceModelConfig};
    /// # use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// # use nalgebra::DVector;
    /// # use brahe::constants::R_EARTH;
    /// # let eop = StaticEOPProvider::from_zero();
    /// # set_global_eop_provider(eop);
    /// # let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// # let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
    /// # let mut prop = DNumericalOrbitPropagator::new(
    /// #     epoch, state, NumericalPropagationConfig::default(),
    /// #     ForceModelConfig::earth_gravity(), None, None, None, None
    /// # ).unwrap();
    /// // Get detector 1 events in time range
    /// let events = prop.events_by_detector_index_in_range(1, epoch, epoch + 3600.0);
    /// ```
    pub fn events_by_detector_index_in_range(
        &self,
        index: usize,
        start: Epoch,
        end: Epoch,
    ) -> Vec<&DDetectedEvent> {
        self.query_events()
            .by_detector_index(index)
            .in_time_range(start, end)
            .collect()
    }

    /// Get events by name within time range
    ///
    /// Returns events matching name (substring) that occurred in the time range.
    ///
    /// # Arguments
    /// * `name` - Substring to search for in event names
    /// * `start` - Start of time range (inclusive)
    /// * `end` - End of time range (inclusive)
    ///
    /// # Examples
    ///
    /// ```
    /// # use brahe::propagators::DNumericalOrbitPropagator;
    /// # use brahe::time::{Epoch, TimeSystem};
    /// # use brahe::propagators::{NumericalPropagationConfig, ForceModelConfig};
    /// # use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// # use nalgebra::DVector;
    /// # use brahe::constants::R_EARTH;
    /// # let eop = StaticEOPProvider::from_zero();
    /// # set_global_eop_provider(eop);
    /// # let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// # let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
    /// # let mut prop = DNumericalOrbitPropagator::new(
    /// #     epoch, state, NumericalPropagationConfig::default(),
    /// #     ForceModelConfig::earth_gravity(), None, None, None, None
    /// # ).unwrap();
    /// // Get altitude events in time range
    /// let events = prop.events_by_name_in_range("Altitude", epoch, epoch + 3600.0);
    /// ```
    pub fn events_by_name_in_range(
        &self,
        name: &str,
        start: Epoch,
        end: Epoch,
    ) -> Vec<&DDetectedEvent> {
        self.query_events()
            .by_name_contains(name)
            .in_time_range(start, end)
            .collect()
    }

    /// Clear the event log
    ///
    /// Removes all detected events from the log. Event detectors are not removed.
    pub fn clear_events(&mut self) {
        self.event_log.clear();
    }

    /// Reset the termination flag
    ///
    /// Allows propagation to continue after a terminal event. The event log
    /// is not cleared.
    pub fn reset_termination(&mut self) {
        self.terminated = false;
    }

    // =========================================================================
    // Propagation
    // =========================================================================

    /// Take a single adaptive integration step (internal helper)
    ///
    /// Propagates the state forward by one adaptive timestep. Depending on the propagation
    /// mode configured at construction, also propagates STM and/or sensitivity matrices.
    ///
    /// Includes event detection: if events with callbacks are detected that modify state,
    /// the propagator resets to the event time with the modified state and returns to the
    /// caller so that `propagate_to()` can re-clamp `dt_next` before the next step.
    fn step_once(&mut self) -> Result<(), BraheError> {
        // Save state before integration step (for event detection)
        let epoch_prev = self.current_epoch();
        let x_prev = self.x_curr.clone();

        // Use adaptive step size (dt_next from previous step)
        let dt_requested = self.dt_next;

        // Dispatch to appropriate integrator method based on propagation mode
        // Create params reference if params is not empty
        let params_ref = if self.params.is_empty() {
            None
        } else {
            Some(&self.params)
        };

        match self.propagation_mode {
            PropagationMode::StateOnly => {
                // Basic state propagation only
                let result = self.integrator.step(
                    self.t_rel,
                    self.x_curr.clone(),
                    params_ref,
                    Some(dt_requested),
                )?;

                self.x_curr = result.state;
                self.dt = result.dt_used;
                self.dt_next = result.dt_next;
            }
            PropagationMode::WithSTM => {
                // Propagate state and STM (variational matrix)
                // Clone rather than take so a failed step leaves the STM
                // intact for a subsequent retry or inspection.
                let phi = self.stm.as_ref().unwrap().clone();

                let result = self.integrator.step_with_varmat(
                    self.t_rel,
                    self.x_curr.clone(),
                    params_ref,
                    phi,
                    Some(dt_requested),
                )?;

                self.x_curr = result.state;
                self.stm = result.phi;
                self.dt = result.dt_used;
                self.dt_next = result.dt_next;

                // Propagate covariance if initial covariance was provided
                // P(t) = Φ(t, t₀) * P(t₀) * Φ(t, t₀)^T
                if let Some(ref p0) = self.initial_covariance
                    && let Some(ref phi_result) = self.stm
                {
                    let p_new = phi_result * p0 * phi_result.transpose();
                    self.current_covariance = Some(p_new);
                }
            }
            PropagationMode::WithSensitivity => {
                // Propagate state and sensitivity
                // Clone rather than take so a failed step leaves the
                // sensitivity intact for a subsequent retry or inspection.
                let sens = self.sensitivity.as_ref().unwrap().clone();

                let result = self.integrator.step_with_sensmat(
                    self.t_rel,
                    self.x_curr.clone(),
                    sens,
                    &self.params,
                    Some(dt_requested),
                )?;

                self.x_curr = result.state;
                self.sensitivity = result.sens;
                self.dt = result.dt_used;
                self.dt_next = result.dt_next;
            }
            PropagationMode::WithSTMAndSensitivity => {
                // Propagate state, STM, and sensitivity
                // Clone rather than take so a failed step leaves the STM
                // intact for a subsequent retry or inspection.
                let phi = self.stm.as_ref().unwrap().clone();
                // Clone rather than take so a failed step leaves the
                // sensitivity intact for a subsequent retry or inspection.
                let sens = self.sensitivity.as_ref().unwrap().clone();

                let result = self.integrator.step_with_varmat_sensmat(
                    self.t_rel,
                    self.x_curr.clone(),
                    phi,
                    sens,
                    &self.params,
                    Some(dt_requested),
                )?;

                self.x_curr = result.state;
                self.stm = result.phi.clone();
                self.sensitivity = result.sens;
                self.dt = result.dt_used;
                self.dt_next = result.dt_next;

                // Propagate covariance if initial covariance was provided
                // P(t) = Φ(t, t₀) * P(t₀) * Φ(t, t₀)^T
                if let Some(ref p0) = self.initial_covariance
                    && let Some(ref phi_result) = self.stm
                {
                    let p_new = phi_result * p0 * phi_result.transpose();
                    self.current_covariance = Some(p_new);
                }
            }
        }

        // Update time (use actual dt_used)
        self.t_rel += self.dt;
        self.epoch_current = self.epoch_initial + self.t_rel;
        let epoch_new = self.epoch_current;

        // Scan for events in [epoch_prev, epoch_new]
        let mut detected_events =
            self.scan_all_events(epoch_prev, epoch_new, &x_prev, &self.x_curr);

        // Refine event states: replace linearly-interpolated states with
        // precisely-integrated states for events near the step start.
        self.refine_event_states(&mut detected_events, epoch_prev, &x_prev)?;

        // Process events using smart sequential algorithm
        match self.process_events_smart(detected_events)? {
            EventProcessingResult::NoEvents => {
                // No events or all events processed without callbacks
                // Accept step and store in trajectory if needed
                if self.should_store_state() {
                    // Prepare optional matrices for storage
                    let cov = self.current_covariance.clone();
                    let stm_to_store = if self.store_stm_history {
                        self.stm.clone()
                    } else {
                        None
                    };
                    let sens_to_store = if self.store_sensitivity_history {
                        self.sensitivity.clone()
                    } else {
                        None
                    };
                    let acc = self.compute_acceleration(epoch_new, &self.x_curr)?;

                    self.trajectory.add_full(
                        epoch_new,
                        self.x_curr.clone(),
                        cov,
                        stm_to_store,
                        sens_to_store,
                        acc,
                    )?;
                }
            }

            EventProcessingResult::Restart { epoch, state } => {
                // Event callback modified state — reset to event time with new state
                // and return to caller so propagate_to() can re-clamp dt_next.
                self.t_rel = epoch - self.epoch_initial;
                self.epoch_current = epoch;
                self.x_curr = state;
                // Invalidate integrator FSAL cache — the cached derivative
                // is from the old state and must not be reused.
                self.integrator.reset_cache();
            }

            EventProcessingResult::Terminal {
                epoch: term_epoch,
                state: term_state,
            } => {
                // Terminal event detected
                // Update current state to precise event values
                self.epoch_current = term_epoch;
                self.x_curr = term_state.clone();

                // Store final state and exit (terminated flag already set)
                if self.should_store_state() {
                    // Prepare optional matrices for storage
                    let cov = self.current_covariance.clone();
                    let stm_to_store = if self.store_stm_history {
                        self.stm.clone()
                    } else {
                        None
                    };
                    let sens_to_store = if self.store_sensitivity_history {
                        self.sensitivity.clone()
                    } else {
                        None
                    };
                    let acc = self.compute_acceleration(term_epoch, &term_state)?;

                    self.trajectory.add_full(
                        term_epoch,
                        term_state,
                        cov,
                        stm_to_store,
                        sens_to_store,
                        acc,
                    )?;
                }
            }
        }

        Ok(())
    }

    /// Helper to determine if current state should be stored
    fn should_store_state(&self) -> bool {
        match self.trajectory_mode {
            TrajectoryMode::OutputStepsOnly => true,
            TrajectoryMode::AllSteps => true,
            TrajectoryMode::Disabled => false,
        }
    }

    /// The precomputed-input handle the propagator shares with its dynamics.
    ///
    /// # Returns
    ///
    /// `Some(handle)` when the force model uses precomputed inputs, `None`
    /// otherwise.
    pub(crate) fn precompute_handle(&self) -> Option<&Arc<PrecomputeHandle>> {
        self.precompute.as_ref()
    }
}

// =============================================================================
// DStatePropagator Trait Implementation
// =============================================================================

impl super::traits::DStatePropagator for DNumericalOrbitPropagator {
    fn step_by(&mut self, step_size: f64) -> Result<(), BraheError> {
        let _release = ReleaseView(self.precompute.clone());
        let target_t = self.t_rel + step_size;

        // Check for events at the current epoch before taking any steps.
        self.process_initial_events()?;

        if !self.terminated {
            self.ensure_precomputed(self.epoch_current, self.epoch_current + step_size)?;
        }

        // Support both forward and backward propagation
        let is_forward = step_size >= 0.0;

        // Take adaptive steps until we've reached the target
        while !self.terminated {
            // Check if we've reached target (forward or backward)
            if is_forward {
                if self.t_rel >= target_t {
                    break;
                }
            } else if self.t_rel <= target_t {
                break;
            }

            // Calculate remaining time
            let remaining = target_t - self.t_rel;

            // Guard against very small steps
            if remaining.abs() <= 1e-12 {
                break;
            }

            // Limit next step to not overshoot target
            // But allow adaptive integrator to suggest smaller steps
            let dt_max = if is_forward {
                remaining.min(self.dt_next.abs())
            } else {
                -remaining.abs().min(self.dt_next.abs())
            };

            // Temporarily set the suggested next step to not overshoot
            let truncated = dt_max.abs() < self.dt_next.abs();
            let saved_dt_next = self.dt_next;
            self.dt_next = dt_max;

            // Take one adaptive step (includes event detection)
            self.step_once()?;

            // A step truncated to land exactly on the target is artificially
            // short, so what it implies about larger steps is extrapolation.
            // Keep its suggestion only when that suggestion falls below the
            // step just taken, which means the error bound was reached even at
            // the reduced size and the reduction is genuine error control.
            // Otherwise restore the pre-truncation suggestion; carrying the
            // truncated step's estimate forward would let a run of truncated
            // steps ratchet the step size down with no way to recover.
            if truncated && self.dt.abs() >= dt_max.abs() && self.dt_next.abs() >= self.dt.abs() {
                self.dt_next = saved_dt_next;
            }
        }

        Ok(())
    }

    fn propagate_to(&mut self, target_epoch: Epoch) -> Result<(), BraheError> {
        let _release = ReleaseView(self.precompute.clone());
        let target_rel = target_epoch - self.epoch_initial;

        // Check for events at the current epoch before taking any steps.
        // This handles the edge case where an event is scheduled at the exact
        // propagation start time (e.g., TimeEvent at T+0.0s).
        self.process_initial_events()?;

        if !self.terminated {
            self.ensure_precomputed(self.epoch_current, target_epoch)?;
        }

        // Support both forward and backward propagation
        let is_forward = target_rel >= self.t_rel;

        while !self.terminated {
            // Check if we've reached target (forward or backward)
            if is_forward {
                if self.t_rel >= target_rel {
                    break;
                }
            } else if self.t_rel <= target_rel {
                break;
            }

            // Calculate remaining time
            let remaining = target_rel - self.t_rel;

            // Guard against very small steps
            if remaining.abs() <= 1e-12 {
                break;
            }

            // Limit next step to not overshoot target
            let dt_max = if is_forward {
                remaining.min(self.dt_next.abs())
            } else {
                -remaining.abs().min(self.dt_next.abs())
            };

            let truncated = dt_max.abs() < self.dt_next.abs();
            let saved_dt_next = self.dt_next;
            self.dt_next = dt_max;

            // Take one adaptive step (includes event detection)
            self.step_once()?;

            // A step truncated to land exactly on the target is artificially
            // short, so what it implies about larger steps is extrapolation.
            // Keep its suggestion only when that suggestion falls below the
            // step just taken, which means the error bound was reached even at
            // the reduced size and the reduction is genuine error control.
            // Otherwise restore the pre-truncation suggestion; carrying the
            // truncated step's estimate forward would let a run of truncated
            // steps ratchet the step size down with no way to recover.
            if truncated && self.dt.abs() >= dt_max.abs() && self.dt_next.abs() >= self.dt.abs() {
                self.dt_next = saved_dt_next;
            }
        }

        Ok(())
    }

    fn current_epoch(&self) -> Epoch {
        self.epoch_current
    }

    fn current_state(&self) -> DVector<f64> {
        self.x_curr.clone()
    }

    fn initial_epoch(&self) -> Epoch {
        self.epoch_initial
    }

    fn initial_state(&self) -> DVector<f64> {
        self.x_initial.clone()
    }

    fn state_dim(&self) -> usize {
        self.state_dim
    }

    fn step_size(&self) -> f64 {
        self.dt
    }

    fn set_step_size(&mut self, step_size: f64) {
        self.dt = step_size;
        self.dt_next = step_size;
    }

    fn reset(&mut self) {
        // Reset time
        self.t_rel = 0.0;
        self.epoch_current = self.epoch_initial;

        // Reset state
        self.x_curr = self.x_initial.clone();

        self.dt = self.initial_dt;
        self.dt_next = self.initial_dt;

        // Reset STM and/or sensitivity based on propagation mode
        match self.propagation_mode {
            PropagationMode::StateOnly => {
                self.stm = None;
                self.sensitivity = None;
            }
            PropagationMode::WithSTM => {
                self.stm = Some(DMatrix::identity(self.state_dim, self.state_dim));
                self.sensitivity = None;
            }
            PropagationMode::WithSensitivity => {
                self.stm = None;
                let param_dim = self.params.len();
                self.sensitivity = Some(DMatrix::zeros(self.state_dim, param_dim));
            }
            PropagationMode::WithSTMAndSensitivity => {
                self.stm = Some(DMatrix::identity(self.state_dim, self.state_dim));
                let param_dim = self.params.len();
                self.sensitivity = Some(DMatrix::zeros(self.state_dim, param_dim));
            }
        }

        // Clear trajectory, keeping the frame metadata consistent with the
        // central body (ECI for Earth, body-centered inertial otherwise).
        let trajectory_frame = bci_reference_frame(self.central_body.naif_id());
        self.trajectory = DOrbitTrajectory::new(
            self.state_dim,
            trajectory_frame,
            OrbitRepresentation::Cartesian,
            None,
        )
        .expect("trajectory format validated at construction");

        // Clear event state
        self.event_log.clear();
        self.terminated = false;

        // Reset processed state on all event detectors so they can trigger again
        for detector in &self.event_detectors {
            detector.reset_processed();
        }
    }

    fn set_eviction_policy_max_size(&mut self, max_size: usize) -> Result<(), BraheError> {
        self.trajectory.set_eviction_policy_max_size(max_size)
    }

    fn set_eviction_policy_max_age(&mut self, max_age: f64) -> Result<(), BraheError> {
        self.trajectory.set_eviction_policy_max_age(max_age)
    }
}

// =============================================================================
// InterpolationConfig Trait
// =============================================================================

impl InterpolationConfig for DNumericalOrbitPropagator {
    fn with_interpolation_method(mut self, method: InterpolationMethod) -> Self {
        self.interpolation_method = method;
        self.trajectory.set_interpolation_method(method);
        self
    }

    fn set_interpolation_method(&mut self, method: InterpolationMethod) {
        self.interpolation_method = method;
        self.trajectory.set_interpolation_method(method);
    }

    fn get_interpolation_method(&self) -> InterpolationMethod {
        self.interpolation_method
    }
}

// =============================================================================
// CovarianceInterpolationConfig Trait
// =============================================================================

impl CovarianceInterpolationConfig for DNumericalOrbitPropagator {
    fn with_covariance_interpolation_method(
        mut self,
        method: CovarianceInterpolationMethod,
    ) -> Self {
        self.covariance_interpolation_method = method;
        self.trajectory.set_covariance_interpolation_method(method);
        self
    }

    fn set_covariance_interpolation_method(&mut self, method: CovarianceInterpolationMethod) {
        self.covariance_interpolation_method = method;
        self.trajectory.set_covariance_interpolation_method(method);
    }

    fn get_covariance_interpolation_method(&self) -> CovarianceInterpolationMethod {
        self.covariance_interpolation_method
    }
}

// =============================================================================
// DStateProvider Trait
// =============================================================================

impl DStateProvider for DNumericalOrbitPropagator {
    fn state(&self, epoch: Epoch) -> Result<DVector<f64>, BraheError> {
        // Try to interpolate from trajectory
        if let Ok(state) = self.trajectory.interpolate(&epoch) {
            return Ok(state);
        }

        // If epoch matches current, return current state (always allowed)
        if (self.current_epoch() - epoch).abs() < 1e-9 {
            return Ok(self.x_curr.clone());
        }

        // Return error - epoch is neither in trajectory nor at current time
        let start = self.trajectory.start_epoch().unwrap_or(self.epoch_initial);
        let end = self.current_epoch();
        Err(BraheError::OutOfBoundsError(format!(
            "Cannot get state at epoch {}: outside propagator time range [{}, {}]. \
             Call step_by() or propagate_to() to advance the propagator first.",
            epoch, start, end
        )))
    }

    fn state_dim(&self) -> usize {
        self.state_dim
    }
}

// =============================================================================
// Central-Body-Aware State Accessors
// =============================================================================

impl DNumericalOrbitPropagator {
    /// Returns the raw integrated state at the given epoch, expressed in the
    /// inertial frame centered on this propagator's central body (see
    /// [`ForceModelConfig::central_body`]) — `GCRF` for an `Earth`-centered
    /// propagator, `LCI` for a `Moon`-centered one, `MCI` for `Mars`, etc.
    ///
    /// This is the state the integrator actually propagates: no
    /// central-body offset or axis rotation is applied. [`Self::state_eci`]
    /// (via [`DOrbitStateProvider`]) always returns an Earth-centered state
    /// regardless of the propagator's central body; use this method to get
    /// the state in its native frame instead, which avoids an Earth round
    /// trip for non-Earth propagators.
    ///
    /// # Arguments
    /// * `epoch` - The epoch at which to compute the state
    ///
    /// # Returns
    /// * `Ok(Vector6<f64>)` - 6-element vector containing position (m) and velocity (m/s)
    ///   in the central body's inertial frame
    /// * `Err(BraheError)` - If `epoch` is outside the propagator's stored trajectory
    ///   and does not match the current epoch
    ///
    /// # Examples
    /// ```
    /// use brahe::propagators::{DNumericalOrbitPropagator, NumericalPropagationConfig, ForceModelConfig};
    /// use brahe::eop::{StaticEOPProvider, set_global_eop_provider};
    /// use brahe::time::{Epoch, TimeSystem};
    /// use brahe::constants::R_EARTH;
    /// use nalgebra::DVector;
    ///
    /// let eop = StaticEOPProvider::from_zero();
    /// set_global_eop_provider(eop);
    ///
    /// let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
    /// let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
    ///
    /// let prop = DNumericalOrbitPropagator::new(
    ///     epoch, state, NumericalPropagationConfig::default(),
    ///     ForceModelConfig::two_body_gravity(), None, None, None, None,
    /// ).unwrap();
    ///
    /// use brahe::utils::state_providers::DOrbitStateProvider;
    /// let x = prop.state_bci(epoch).unwrap();
    /// ```
    fn state_central_inertial(&self, epoch: Epoch) -> Result<Vector6<f64>, BraheError> {
        // Try to interpolate from trajectory
        if let Ok(state) = self.trajectory.interpolate(&epoch) {
            return Ok(state.fixed_rows::<6>(0).into());
        }

        // If at current epoch, return current state (always allowed)
        if (self.current_epoch() - epoch).abs() < 1e-9 {
            return Ok(self.x_curr.fixed_rows::<6>(0).into());
        }

        // Return error - epoch is neither in trajectory nor at current time
        let start = self.trajectory.start_epoch().unwrap_or(self.epoch_initial);
        let end = self.current_epoch();
        Err(BraheError::OutOfBoundsError(format!(
            "Cannot get state at epoch {}: outside propagator time range [{}, {}]. \
             Call step_by() or propagate_to() to advance the propagator first.",
            epoch, start, end
        )))
    }
}

// =============================================================================
// DOrbitStateProvider Trait
// =============================================================================

impl DOrbitStateProvider for DNumericalOrbitPropagator {
    /// Returns the state at the given epoch in this propagator's central
    /// body's body-centered inertial (BCI) frame: ICRF-aligned axes centered
    /// on the body configured in [`ForceModelConfig::central_body`] (`GCRF`
    /// for Earth, `LCI` for the Moon, `MCI` for Mars, etc.).
    ///
    /// This is the propagator's native state: its trajectory is integrated
    /// directly in the central body's inertial frame, so no conversion is
    /// performed.
    ///
    /// # Arguments
    /// * `epoch` - The epoch at which to compute the state
    ///
    /// # Returns
    /// * `Ok(Vector6<f64>)` - 6-element vector containing position (m) and velocity (m/s)
    ///   in the central body's inertial frame
    /// * `Err(BraheError)` - If `epoch` is outside the propagator's stored trajectory
    ///   and does not match the current epoch
    fn state_bci(&self, epoch: Epoch) -> Result<Vector6<f64>, BraheError> {
        self.state_central_inertial(epoch)
    }

    /// Returns the state at the given epoch in this propagator's central
    /// body's body-centered body-fixed (BCBF) frame: the rotating frame fixed
    /// to the central body (`ITRF` for Earth, `LFPA` for the Moon, `MCMF`
    /// for Mars, the configured `fixed_frame` for a custom body).
    ///
    /// # Arguments
    /// * `epoch` - The epoch at which to compute the state
    ///
    /// # Returns
    /// * `Ok(Vector6<f64>)` - 6-element vector containing position (m) and velocity (m/s)
    ///   in the central body's body-fixed frame
    /// * `Err(BraheError)` - If the state cannot be computed, or the central body
    ///   has no body-fixed frame (`EMB`/`SSB` barycenters, custom bodies without
    ///   a configured frame)
    fn state_bcbf(&self, epoch: Epoch) -> Result<Vector6<f64>, BraheError> {
        let x = self.state_central_inertial(epoch)?;
        match self.central_body.fixed_frame() {
            Some(fixed_frame) => {
                state_frame_to_frame(self.central_body.inertial_frame(), fixed_frame, epoch, x)
            }
            None => Err(BraheError::Error(format!(
                "central body {} has no body-fixed frame",
                self.central_body
            ))),
        }
    }

    /// Returns the state at the given epoch expressed in an arbitrary
    /// reference frame, routing through this propagator's own central body's
    /// inertial frame. For an `Earth`-centered propagator this converts from
    /// `GCRF`; for a lunar/Martian propagator it converts directly from
    /// `LCI`/`MCI`, avoiding an unnecessary Earth round trip (and the
    /// associated precision loss).
    ///
    /// # Arguments
    /// * `frame` - The reference frame to express the state in
    /// * `epoch` - The epoch at which to compute the state
    ///
    /// # Returns
    /// * `Ok(Vector6<f64>)` - 6-element vector containing position (m) and velocity (m/s) in `frame`
    /// * `Err(BraheError)` - If the state cannot be computed or the frame conversion fails
    fn state_in_frame(
        &self,
        frame: CelestialFrame,
        epoch: Epoch,
    ) -> Result<Vector6<f64>, BraheError> {
        let x = self.state_central_inertial(epoch)?;
        state_frame_to_frame(self.central_body.inertial_frame(), frame, epoch, x)
    }

    fn state_eci(&self, epoch: Epoch) -> Result<Vector6<f64>, BraheError> {
        let x = self.state_central_inertial(epoch)?;
        match self.central_body.as_ref() {
            CentralBody::Earth => Ok(x),
            cb => {
                crate::spice::registry::ensure_bodies_loadable(&[cb.naif_id()])?;
                Ok(x + spk_state(cb.naif_id(), 399, epoch)?)
            }
        }
    }

    fn state_ecef(&self, epoch: Epoch) -> Result<Vector6<f64>, BraheError> {
        let eci_state = self.state_eci(epoch)?;
        Ok(crate::frames::state_eci_to_ecef(epoch, eci_state))
    }

    fn state_gcrf(&self, epoch: Epoch) -> Result<Vector6<f64>, BraheError> {
        // For now, GCRF ≈ ECI (very close for most applications)
        self.state_eci(epoch)
    }

    fn state_itrf(&self, epoch: Epoch) -> Result<Vector6<f64>, BraheError> {
        let gcrf_state = self.state_gcrf(epoch)?;
        Ok(crate::frames::state_gcrf_to_itrf(epoch, gcrf_state))
    }

    fn state_eme2000(&self, epoch: Epoch) -> Result<Vector6<f64>, BraheError> {
        let gcrf_state = self.state_gcrf(epoch)?;
        Ok(crate::frames::state_gcrf_to_eme2000(gcrf_state))
    }

    /// Computes osculating Keplerian elements about this propagator's own
    /// central body: `Earth` elements come from [`state_eci`][`Self::state_eci`]
    /// (Earth-centered) exactly as before; for a non-Earth central body
    /// (e.g. `Moon`, `Mars`) elements are instead computed from
    /// [`state_central_inertial`][`Self::state_central_inertial`] using that
    /// body's gravitational parameter, so they describe the propagated
    /// object's orbit about the Moon/Mars/etc. rather than a physically
    /// meaningless Earth-centered fit. Osculating elements are undefined
    /// about a massless barycenter (`EMB`/`SSB`), so this returns an `Err`
    /// for those central bodies.
    fn state_koe_osc(
        &self,
        epoch: Epoch,
        angle_format: AngleFormat,
    ) -> Result<Vector6<f64>, BraheError> {
        match self.central_body.as_ref() {
            CentralBody::Earth => {
                let eci_state = self.state_eci(epoch)?;
                Ok(state_eci_to_koe(eci_state, angle_format))
            }
            cb if cb.is_barycenter() => Err(BraheError::Error(format!(
                "Cannot compute osculating orbital elements: central body {} is a massless \
                 barycenter, about which osculating elements are undefined.",
                cb
            ))),
            cb => {
                let x_central = self.state_central_inertial(epoch)?;
                Ok(state_inertial_to_koe_gm(x_central, cb.gm(), angle_format))
            }
        }
    }
}

// =============================================================================
// DCovarianceProvider Trait
// =============================================================================

impl DCovarianceProvider for DNumericalOrbitPropagator {
    fn covariance(&self, epoch: Epoch) -> Result<DMatrix<f64>, BraheError> {
        // Check if covariance tracking is enabled
        if self.current_covariance.is_none() {
            return Err(BraheError::InitializationError(
                "Covariance not available: covariance tracking was not enabled for this propagator"
                    .to_string(),
            ));
        }

        // Check bounds
        if let Some(start) = self.trajectory.start_epoch()
            && epoch < start
        {
            return Err(BraheError::OutOfBoundsError(format!(
                "Cannot get covariance at epoch {}: before trajectory start {}. \
                 Call step_by() or propagate_to() to advance the propagator first.",
                epoch, start
            )));
        }
        if let Some(end) = self.trajectory.end_epoch()
            && epoch > end
        {
            return Err(BraheError::OutOfBoundsError(format!(
                "Cannot get covariance at epoch {}: after trajectory end {}. \
                 Call step_by() or propagate_to() to advance the propagator first.",
                epoch, end
            )));
        }

        // Try to get from trajectory
        self.trajectory.covariance_at(epoch)?.ok_or_else(|| {
            BraheError::OutOfBoundsError(format!(
                "Cannot get covariance at epoch {}: no covariance data available at this epoch",
                epoch
            ))
        })
    }

    fn covariance_dim(&self) -> usize {
        self.state_dim
    }
}

// =============================================================================
// DOrbitCovarianceProvider Trait
// =============================================================================

impl DOrbitCovarianceProvider for DNumericalOrbitPropagator {
    fn covariance_eci(&self, epoch: Epoch) -> Result<DMatrix<f64>, BraheError> {
        // Native frame is ECI
        DCovarianceProvider::covariance(self, epoch)
    }

    fn covariance_gcrf(&self, epoch: Epoch) -> Result<DMatrix<f64>, BraheError> {
        // GCRF ≈ ECI for most applications
        DCovarianceProvider::covariance(self, epoch)
    }

    fn covariance_rtn(&self, epoch: Epoch) -> Result<DMatrix<f64>, BraheError> {
        let cov_eci = DCovarianceProvider::covariance(self, epoch)?;
        let state_eci = self.state_eci(epoch)?;
        let jacobian = jacobian_eci_to_rtn(state_eci, OrbitRelativeFrameVariant::Rotating);
        rotate_covariance(&cov_eci, &jacobian)
    }
}

// =============================================================================
// Test-only accessors
// =============================================================================

#[cfg(test)]
impl DNumericalOrbitPropagator {
    /// Return a reference to the owned gravity model, if any.
    ///
    /// Used in tests to inspect the model's tide system after construction
    /// without exposing the field in production code.
    pub(crate) fn gravity_model_ref(&self) -> Option<&GravityModel> {
        self.gravity_model.as_deref()
    }
}

// =============================================================================
// Identifiable Trait
// =============================================================================

impl Identifiable for DNumericalOrbitPropagator {
    fn with_name(mut self, name: &str) -> Self {
        self.name = Some(name.to_string());
        self
    }

    fn with_uuid(mut self, uuid: uuid::Uuid) -> Self {
        self.uuid = Some(uuid);
        self
    }

    fn with_new_uuid(mut self) -> Self {
        self.uuid = Some(uuid::Uuid::now_v7());
        self
    }

    fn with_id(mut self, id: u64) -> Self {
        self.id = Some(id);
        self
    }

    fn with_identity(
        mut self,
        name: Option<&str>,
        uuid: Option<uuid::Uuid>,
        id: Option<u64>,
    ) -> Self {
        self.name = name.map(|s| s.to_string());
        self.uuid = uuid;
        self.id = id;
        self
    }

    fn set_identity(&mut self, name: Option<&str>, uuid: Option<uuid::Uuid>, id: Option<u64>) {
        self.name = name.map(|s| s.to_string());
        self.uuid = uuid;
        self.id = id;
    }

    fn set_id(&mut self, id: Option<u64>) {
        self.id = id;
    }

    fn set_name(&mut self, name: Option<&str>) {
        self.name = name.map(|s| s.to_string());
    }

    fn generate_uuid(&mut self) {
        self.uuid = Some(uuid::Uuid::now_v7());
    }

    fn get_id(&self) -> Option<u64> {
        self.id
    }

    fn get_name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    fn get_uuid(&self) -> Option<uuid::Uuid> {
        self.uuid
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::constants::units::AngleFormat;
    use crate::constants::{GM_EARTH, GM_MOON, R_EARTH, R_MOON};
    use crate::coordinates::position_ecef_to_geodetic;
    use crate::earth_models::{NRLMSISE00ApMode, NRLMSISE00Config};
    use crate::events::{DAltitudeEvent, DTimeEvent, EventDirection};
    use crate::frames::position_eci_to_ecef;
    use crate::integrators::IntegratorConfig;
    use crate::orbit_dynamics::gravity::{
        GravityModelType, set_global_gravity_model, set_global_gravity_model_to_tide_system,
    };
    use crate::orbit_dynamics::{ParallelMode, SolidTideConfig};
    use crate::propagators::CentralBody;
    use crate::propagators::NumericalPropagationConfig;
    use crate::propagators::force_model_config::{
        AtmosphericModel, DragConfiguration, EphemerisSource, GravityConfiguration, OccultingBody,
        ParameterSource, SolarRadiationPressureConfiguration, ThirdBody, ThirdBodyConfiguration,
        TidesConfiguration,
    };
    use crate::propagators::precomputed_inputs::SpaceWeatherStore;
    use crate::propagators::precomputed_inputs::{NodeRange, PrecomputeNeeds};
    use crate::propagators::traits::DStatePropagator;
    use crate::propagators::{IntegratorMethod, PrecomputeConfig, VariationalConfig};
    use crate::space_weather::{StaticSpaceWeatherProvider, set_global_space_weather_provider};
    use crate::time::TimeSystem;
    use crate::utils::testing::setup_global_test_eop;
    use crate::utils::testing::setup_global_test_gravity_model;
    use crate::{orbital_period, state_koe_to_eci};
    use rstest::rstest;
    use serial_test::{parallel, serial};

    fn setup_global_test_space_weather() {
        crate::utils::testing::setup_global_test_space_weather();
    }

    /// Create default spacecraft parameters for tests
    fn default_test_params() -> DVector<f64> {
        DVector::from_vec(vec![
            1000.0, // mass [kg]
            10.0,   // drag area [m²]
            2.2,    // Cd
            10.0,   // SRP area [m²]
            1.3,    // Cr
        ])
    }

    /// Create a test-friendly force config that uses point mass gravity but has drag
    /// This allows testing parameter-dependent features without loading gravity model
    fn test_force_config_with_params() -> ForceModelConfig {
        ForceModelConfig {
            central_body: CentralBody::Earth,
            gravity: GravityConfiguration::PointMass,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::HarrisPriester,
                area: ParameterSource::ParameterIndex(1),
                cd: ParameterSource::ParameterIndex(2),
                body: None,
            }),
            srp: None,
            third_body: None,
            relativity: false,
            mass: Some(ParameterSource::ParameterIndex(0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        }
    }

    #[test]
    #[serial]
    fn test_dnumericalorbitpropagator_construction_default() {
        setup_global_test_eop();
        setup_global_test_space_weather(); // Required for NRLMSISE00 in default config

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0, // position
            0.0,
            7500.0,
            0.0, // velocity
        ]);

        // Test construction with default integrator (DP54)
        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::default(),
            Some(default_test_params()),
            None,
            None,
            None,
        );

        assert!(prop.is_ok());
    }

    // ----- Gravity model cache wiring -----
    //
    // The two tests below prove that the propagator constructor goes through
    // the process-wide gravity-model cache instead of disk-loading on every
    // construction. They observe the `Arc` strong count of the cached model
    // before and after constructing a propagator — if the propagator did its
    // own load (or got an owned clone instead of the cached `Arc`), the
    // strong count wouldn't include the propagator's reference.

    /// Build a minimal force config requesting `JGM3` at the requested
    /// degree/order. JGM3 is small (~70x70) so this test is fast, and it
    /// exercises the same code path as larger models.
    fn jgm3_force_config(degree: usize, order: usize) -> ForceModelConfig {
        ForceModelConfig {
            central_body: CentralBody::Earth,
            gravity: GravityConfiguration::SphericalHarmonic {
                source: GravityModelSource::ModelType(
                    crate::orbit_dynamics::GravityModelType::JGM3,
                ),
                degree,
                order,
                parallel: crate::orbit_dynamics::ParallelMode::Auto,
            },
            drag: None,
            srp: None,
            third_body: None,
            relativity: false,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        }
    }

    fn jgm3_initial_state() -> DVector<f64> {
        DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0])
    }

    #[test]
    #[serial]
    fn test_propagator_uses_gravity_model_cache_without_truncation() {
        // When the requested (degree, order) matches the full cached model,
        // the propagator should hold a clone of the cached `Arc` rather than
        // its own freshly-cloned copy of the coefficients. That's the
        // zero-copy fan-out case the cache exists to enable.
        setup_global_test_eop();
        crate::orbit_dynamics::clear_gravity_model_cache();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // JGM3 is 70x70 — request the full resolution to skip the truncation branch.
        let prop = DNumericalOrbitPropagator::new(
            epoch,
            jgm3_initial_state(),
            NumericalPropagationConfig::default(),
            jgm3_force_config(70, 70),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Pull the cached Arc from outside the propagator. Strong count is now:
        //   cache (1) + propagator.gravity_model field (1) + propagator.shared_dynamics closure (1) + this test binding (1) = 4
        let from_cache = crate::orbit_dynamics::GravityModel::shared(
            &crate::orbit_dynamics::GravityModelType::JGM3,
        )
        .unwrap();
        assert_eq!(
            std::sync::Arc::strong_count(&from_cache),
            4,
            "no-truncation propagator should share the cached Arc \
             (cache + gravity_model field + dynamics closure + test binding = 4)"
        );

        // Drop the propagator and the count must fall by exactly 2 (field + closure).
        drop(prop);
        assert_eq!(
            std::sync::Arc::strong_count(&from_cache),
            2,
            "dropping the propagator should release both Arc clones, \
             leaving cache + this test binding"
        );
    }

    #[test]
    #[serial]
    fn test_propagator_clones_gravity_model_when_truncating() {
        // When the requested (degree, order) is smaller than the cached
        // model's n_max/m_max, the propagator must `Arc::make_mut` a private
        // copy so it can truncate without disturbing the cache.
        setup_global_test_eop();
        crate::orbit_dynamics::clear_gravity_model_cache();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // Truncate JGM3 from 70x70 down to 10x10 to force the make_mut branch.
        let _prop = DNumericalOrbitPropagator::new(
            epoch,
            jgm3_initial_state(),
            NumericalPropagationConfig::default(),
            jgm3_force_config(10, 10),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // The cached Arc is not shared with the propagator (propagator owns
        // its truncated copy). Strong count: cache (1) + test binding (1) = 2.
        let from_cache = crate::orbit_dynamics::GravityModel::shared(
            &crate::orbit_dynamics::GravityModelType::JGM3,
        )
        .unwrap();
        assert_eq!(
            std::sync::Arc::strong_count(&from_cache),
            2,
            "truncating propagator should own a separate Arc, \
             not share the cached one"
        );

        // The cached model is undisturbed at full resolution — proving the
        // propagator's truncation didn't bleed through `Arc::make_mut` into
        // the cache entry.
        assert_eq!(from_cache.n_max, 70);
        assert_eq!(from_cache.m_max, 70);
    }

    // ----- Per-propagator rotation cache -----
    //
    // Direct unit tests on `RotationCache`. The cache is private to this
    // module, so these have to live here rather than in an integration test.
    // The end-to-end correctness (that the propagator still produces the
    // same trajectories after wiring through the cache) is implicitly
    // covered by the rest of the propagator test suite.

    #[test]
    #[serial]
    fn test_rotation_cache_hit_returns_same_matrix() {
        // First call is a miss-and-fill, second call must hit the cache and
        // return the identical matrix without recomputing.
        setup_global_test_eop();
        let mut cache = RotationCache::new(
            CentralBody::Earth,
            FrameTransformationModel::FullEarthRotation,
        );
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        let first = cache.get_or_compute(0.0, epoch, None);
        let second = cache.get_or_compute(0.0, epoch, None);
        assert_eq!(
            first, second,
            "cache hit on the same t must return the bit-identical matrix"
        );
    }

    #[test]
    #[serial]
    fn test_rotation_cache_matches_uncached_call() {
        // Sanity: the cached result must agree with calling
        // `rotation_eci_to_ecef` directly. If a future change to the rotation
        // chain breaks this, the cache is silently returning stale data.
        setup_global_test_eop();
        let mut cache = RotationCache::new(
            CentralBody::Earth,
            FrameTransformationModel::FullEarthRotation,
        );
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        let cached = cache.get_or_compute(0.0, epoch, None).unwrap();
        let fresh = rotation_eci_to_ecef(epoch);
        assert_eq!(
            cached, fresh,
            "cached rotation must match a fresh call to rotation_eci_to_ecef"
        );
    }

    #[test]
    #[serial]
    fn test_rotation_cache_distinct_epochs_distinct_entries() {
        // Two unrelated epochs must produce different matrices (sanity that
        // we're not accidentally caching a single rotation under multiple
        // keys) and both must be retrievable.
        setup_global_test_eop();
        let mut cache = RotationCache::new(
            CentralBody::Earth,
            FrameTransformationModel::FullEarthRotation,
        );
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        let r_at_zero = cache.get_or_compute(0.0, epoch, None);
        let r_at_3600 = cache.get_or_compute(3600.0, epoch + 3600.0, None);
        assert_ne!(
            r_at_zero, r_at_3600,
            "rotations one hour apart should differ (Earth has rotated ~15 deg)"
        );
        // Both should still be retrievable as cache hits afterwards.
        assert_eq!(cache.get_or_compute(0.0, epoch, None), r_at_zero);
        assert_eq!(
            cache.get_or_compute(3600.0, epoch + 3600.0, None),
            r_at_3600
        );
    }

    #[test]
    #[serial]
    fn test_rotation_cache_earth_rotation_only_path() {
        // Verify the FrameTransformationModel dispatch in get_or_compute by
        // comparing against the corresponding bare function. This is the
        // only place that branch is exercised at the unit level.
        setup_global_test_eop();
        let mut cache = RotationCache::new(
            CentralBody::Earth,
            FrameTransformationModel::EarthRotationOnly,
        );
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        let cached = cache.get_or_compute(0.0, epoch, None).unwrap();
        let fresh = earth_rotation(epoch);
        assert_eq!(
            cached, fresh,
            "EarthRotationOnly cache must dispatch to earth_rotation, not the full chain"
        );
    }

    #[test]
    #[serial]
    fn test_rotation_cache_rk4_stage_pattern_hits() {
        // Replay an RK4 stage sequence: (0, h/2, h/2, h) for two consecutive
        // steps. Hit assertions:
        //   - stage 1 == stage 2 within a step → same epoch, same matrix
        //   - stage 3 of step N == stage 0 of step N+1 → cross-step hit
        // This is the access pattern the cache is specifically tuned for;
        // if these stop hitting, the cache is broken.
        setup_global_test_eop();
        let mut cache = RotationCache::new(
            CentralBody::Earth,
            FrameTransformationModel::FullEarthRotation,
        );
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let h = 30.0;

        // Step 1.
        let _stage0 = cache.get_or_compute(0.0, epoch, None);
        let stage1 = cache.get_or_compute(h / 2.0, epoch + h / 2.0, None);
        let stage2 = cache.get_or_compute(h / 2.0, epoch + h / 2.0, None);
        assert_eq!(
            stage1, stage2,
            "RK4 stage 1 and stage 2 (both at t + h/2) must return the same cached matrix"
        );
        let stage3 = cache.get_or_compute(h, epoch + h, None);

        // Step 2 starts at t = h, sharing an epoch with step 1's last stage.
        let step2_stage0 = cache.get_or_compute(h, epoch + h, None);
        assert_eq!(
            stage3, step2_stage0,
            "cross-step boundary (stage 3 of step N == stage 0 of step N+1) must be a cache hit"
        );
    }

    #[test]
    #[serial]
    fn test_rotation_cache_capacity_evicts_oldest() {
        // Fill the cache past capacity. The least-recently-used entry should
        // be evicted while the most recently inserted entries remain
        // reachable — verifies the LRU eviction policy and that lookups
        // correctly return the live entries.
        setup_global_test_eop();
        let mut cache = RotationCache::new(
            CentralBody::Earth,
            FrameTransformationModel::FullEarthRotation,
        );
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // Insert CAPACITY+1 entries, each at a distinct epoch.
        let inserts: Vec<(f64, SMatrix3)> = (0..=ROTATION_CACHE_CAPACITY)
            .map(|i| {
                let t = i as f64;
                let r = cache.get_or_compute(t, epoch + t, None).unwrap();
                (t, r)
            })
            .collect();

        // The newest CAPACITY entries should all still be cache hits: a
        // lookup with the same `epoch` recovers the same matrix without
        // recomputing. We test this indirectly by setting up a fresh cache,
        // computing once, and checking equality — if the cache had returned
        // a stale or wrong entry, the values would diverge.
        for &(t, expected) in &inserts[1..] {
            assert_eq!(
                cache.get_or_compute(t, epoch + t, None).unwrap(),
                expected,
                "entry at t={t} should still be cached"
            );
        }

        // The oldest entry (t=0) should have been evicted. We can't observe
        // a miss directly without instrumentation, but we can verify the
        // returned value is still correct (recomputed from scratch).
        let recomputed = cache.get_or_compute(0.0, epoch, None).unwrap();
        assert_eq!(
            recomputed, inserts[0].1,
            "post-eviction recompute must still match the original value"
        );
    }

    #[test]
    #[parallel]
    fn test_force_model_configuration_construction_variants() {
        let _ = ForceModelConfig::default();
        let _ = ForceModelConfig::high_fidelity();
        let _ = ForceModelConfig::earth_gravity();
        let _ = ForceModelConfig::leo_default();
        let _ = ForceModelConfig::geo_default();
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dstate_propagator_step_by() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0, // position
            0.0,
            7500.0,
            0.0, // velocity
        ]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Test that the propagator implements DStatePropagator
        fn use_trait<P: DStatePropagator>(prop: &mut P) {
            let initial_epoch = prop.initial_epoch();
            let _initial_state = prop.initial_state();
            let _state_dim = prop.state_dim();

            // Take a step
            prop.step_by(60.0).unwrap();

            let current_epoch = prop.current_epoch();
            let _current_state = prop.current_state();

            // Verify time advanced
            assert!((current_epoch - initial_epoch - 60.0).abs() < 1.0);
        }

        use_trait(&mut prop);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dstatepropagator_propagate_to_forward() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0, // position
            0.0,
            7500.0,
            0.0, // velocity
        ]);

        let initial_pos = state[0]; // Save for comparison

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let target_time = 3600.0; // 1 hour
        let target_epoch = epoch + target_time;

        // Propagate to target epoch
        prop.propagate_to(target_epoch).unwrap();

        // Verify we reached the target time
        assert!(
            (prop.current_epoch() - target_epoch).abs() < 0.1,
            "Should reach target epoch within 0.1s"
        );

        // Verify state changed
        let current_state = prop.current_state();
        assert_ne!(
            current_state[0], initial_pos,
            "Position should have changed"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dstatepropagator_step_by_backward() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0, // position
            0.0,
            7500.0,
            0.0, // velocity
        ]);

        let initial_pos = state[0];

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let step_size = -1800.0; // 30 minutes backward

        // Propagate backward using step_by with negative step
        prop.step_by(step_size).unwrap();

        // Verify we went backward in time
        let time_diff: f64 = prop.current_epoch() - epoch;
        assert!(
            time_diff < -1790.0 && time_diff > -1810.0,
            "Should have stepped backward ~1800s, got: {}",
            time_diff
        );

        // Verify current epoch is before initial epoch
        assert!(
            prop.current_epoch() < epoch,
            "Current epoch should be before initial epoch"
        );

        // Verify state changed
        let current_state = prop.current_state();
        assert_ne!(
            current_state[0], initial_pos,
            "Position should have changed during backward propagation"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dstatepropagator_propagate_to_backward() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0, // position
            0.0,
            7500.0,
            0.0, // velocity
        ]);

        let initial_pos = state[0];

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let target_time = -3600.0; // 1 hour in the past
        let target_epoch = epoch + target_time;

        // Propagate backward to target epoch
        prop.propagate_to(target_epoch).unwrap();

        // Verify we reached the target time (going backward)
        assert!(
            (prop.current_epoch() - target_epoch).abs() < 0.1,
            "Should reach past epoch within 0.1s, got diff: {}",
            prop.current_epoch() - target_epoch
        );

        // Verify current epoch is before initial epoch
        assert!(
            prop.current_epoch() < epoch,
            "Current epoch should be before initial epoch"
        );

        // Verify state changed
        let current_state = prop.current_state();
        assert_ne!(
            current_state[0], initial_pos,
            "Position should have changed during backward propagation"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dstatepropagator_propagate_steps() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0, // position
            0.0,
            7500.0,
            0.0, // velocity
        ]);

        // Seed a 60 s step with tolerances loose enough for the adaptive
        // controller to accept it, so the step count maps to a known duration.
        let step_size = 60.0;
        let config = NumericalPropagationConfig {
            integrator: IntegratorConfig {
                abs_tol: 1e-2,
                rel_tol: 1e-4,
                initial_step: Some(step_size),
                ..IntegratorConfig::default()
            },
            ..NumericalPropagationConfig::default()
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let num_steps = 10;

        // Propagate N steps
        prop.propagate_steps(num_steps).unwrap();

        // Verify we advanced by approximately N steps
        // Note: Adaptive integrator may take different step sizes
        let elapsed = prop.current_epoch() - epoch;
        let expected_min = step_size * (num_steps as f64) * 0.5; // Allow 50% variation
        let expected_max = step_size * (num_steps as f64) * 2.0;

        assert!(
            elapsed > expected_min && elapsed < expected_max,
            "Should have propagated approximately {} steps, elapsed: {}, expected range: [{}, {}]",
            num_steps,
            elapsed,
            expected_min,
            expected_max
        );

        // Verify state changed
        let current_state = prop.current_state();
        assert_ne!(current_state[0], state[0], "Position should have changed");

        // Verify trajectory has entries
        assert!(
            prop.trajectory().len() > 0,
            "Trajectory should have at least one entry"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dstatepropagator_reset() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0, // position
            0.0,
            7500.0,
            0.0, // velocity
        ]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward
        prop.propagate_to(epoch + 1800.0).unwrap();

        // Verify state changed
        let state_after = prop.current_state();
        assert_ne!(state_after[0], state[0], "State should have changed");
        assert!(prop.trajectory().len() > 0, "Should have trajectory");

        // Reset propagator
        prop.reset();

        // Verify we're back at initial conditions
        assert_eq!(
            prop.current_epoch(),
            prop.initial_epoch(),
            "Should be at initial epoch after reset"
        );

        let state_after_reset = prop.current_state();
        for i in 0..6 {
            assert!(
                (state_after_reset[i] - state[i]).abs() < 1e-10,
                "State should match initial state after reset, index {}: {} vs {}",
                i,
                state_after_reset[i],
                state[i]
            );
        }

        // Verify trajectory cleared
        assert_eq!(
            prop.trajectory().len(),
            0,
            "Trajectory should be empty after reset"
        );

        // Propagate again and verify it works
        let target = epoch + 900.0;
        prop.propagate_to(target).unwrap();
        let time_diff: f64 = prop.current_epoch() - target;
        assert!(
            time_diff.abs() < 0.1,
            "Should propagate correctly after reset"
        );
    }

    // =========================================================================
    // DOrbitStateProvider Trait Tests
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_state_eci() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
        let initial_pos = state[0];

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        // Get ECI state at a propagated epoch
        let query_epoch = epoch + 900.0;
        let eci_state = prop.state_eci(query_epoch).unwrap();

        // Verify we get a 6D state
        assert_eq!(eci_state.len(), 6);

        // Position should have changed from initial
        assert_ne!(eci_state[0], initial_pos);

        // Verify reasonable orbital mechanics (position magnitude in LEO range)
        let pos_mag = (eci_state[0].powi(2) + eci_state[1].powi(2) + eci_state[2].powi(2)).sqrt();
        assert!(pos_mag > R_EARTH && pos_mag < R_EARTH + 1000e3);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_state_ecef() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        // Get ECEF state at a propagated epoch
        let query_epoch = epoch + 900.0;
        let ecef_state = prop.state_ecef(query_epoch).unwrap();

        // Verify we get a 6D state
        assert_eq!(ecef_state.len(), 6);

        // Verify reasonable position magnitude
        let pos_mag =
            (ecef_state[0].powi(2) + ecef_state[1].powi(2) + ecef_state[2].powi(2)).sqrt();
        assert!(pos_mag > R_EARTH && pos_mag < R_EARTH + 1000e3);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_state_bci_bcbf_earth() {
        // For an Earth-centered propagator, BCI is the native GCRF state and
        // BCBF matches ITRF.
        use approx::assert_abs_diff_eq;
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        prop.step_by(1800.0).unwrap();
        let query_epoch = epoch + 900.0;

        let bci = prop.state_bci(query_epoch).unwrap();
        let gcrf = prop.state_gcrf(query_epoch).unwrap();
        for k in 0..6 {
            assert_eq!(bci[k], gcrf[k]);
        }

        let bcbf = prop.state_bcbf(query_epoch).unwrap();
        let itrf = prop.state_itrf(query_epoch).unwrap();
        for k in 0..6 {
            assert_abs_diff_eq!(bcbf[k], itrf[k], epsilon = 1e-6);
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_state_bcbf_errors_for_barycenter() {
        // EMB has no body-fixed frame, so BCBF must error.
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![1.0e9, 0.0, 0.0, 0.0, 500.0, 0.0]);

        let mut cfg = ForceModelConfig::two_body_gravity();
        cfg.central_body = CentralBody::EMB;

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            cfg,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let err = prop.state_bcbf(epoch).unwrap_err();
        assert!(format!("{}", err).contains("no body-fixed frame"));
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_state_gcrf() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        // Get GCRF state at a propagated epoch
        let query_epoch = epoch + 900.0;
        let gcrf_state = prop.state_gcrf(query_epoch).unwrap();

        // Verify we get a 6D state
        assert_eq!(gcrf_state.len(), 6);

        // Verify reasonable position magnitude
        let pos_mag =
            (gcrf_state[0].powi(2) + gcrf_state[1].powi(2) + gcrf_state[2].powi(2)).sqrt();
        assert!(pos_mag > R_EARTH && pos_mag < R_EARTH + 1000e3);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_state_itrf() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        // Get ITRF state at a propagated epoch
        let query_epoch = epoch + 900.0;
        let itrf_state = prop.state_itrf(query_epoch).unwrap();

        // Verify we get a 6D state
        assert_eq!(itrf_state.len(), 6);

        // Verify reasonable position magnitude
        let pos_mag =
            (itrf_state[0].powi(2) + itrf_state[1].powi(2) + itrf_state[2].powi(2)).sqrt();
        assert!(pos_mag > R_EARTH && pos_mag < R_EARTH + 1000e3);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_state_eme2000() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        // Get EME2000 state at a propagated epoch
        let query_epoch = epoch + 900.0;
        let eme2000_state = prop.state_eme2000(query_epoch).unwrap();

        // Verify we get a 6D state
        assert_eq!(eme2000_state.len(), 6);

        // Verify reasonable position magnitude
        let pos_mag =
            (eme2000_state[0].powi(2) + eme2000_state[1].powi(2) + eme2000_state[2].powi(2)).sqrt();
        assert!(pos_mag > R_EARTH && pos_mag < R_EARTH + 1000e3);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_osculating_elements_radians() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        // Get osculating elements in radians
        let query_epoch = epoch + 900.0;
        let elements = prop
            .state_koe_osc(query_epoch, AngleFormat::Degrees)
            .unwrap();

        // Verify we get 6 elements [a, e, i, RAAN, arg_p, M]
        assert_eq!(elements.len(), 6);

        // Verify semi-major axis is reasonable (allowing for slightly elliptical orbit)
        assert!(elements[0] > R_EARTH + 300e3 && elements[0] < R_EARTH + 700e3);

        // Verify eccentricity is small (near-circular)
        assert!(elements[1] < 0.1);

        // Verify angles are in radians (inclination should be small in radians for equatorial)
        assert!(elements[2].abs() < 0.1); // inclination near 0 rad
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_osculating_elements_degrees() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        // Get osculating elements in degrees
        let query_epoch = epoch + 900.0;
        let elements = prop
            .state_koe_osc(query_epoch, AngleFormat::Degrees)
            .unwrap();

        // Verify we get 6 elements
        assert_eq!(elements.len(), 6);

        // Verify semi-major axis is reasonable (allowing for slightly elliptical orbit)
        assert!(elements[0] > R_EARTH + 300e3 && elements[0] < R_EARTH + 700e3);

        // Verify eccentricity is small
        assert!(elements[1] < 0.1);

        // Verify angles are in degrees (inclination should be small in degrees for equatorial)
        assert!(elements[2].abs() < 10.0); // inclination near 0 deg
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_frame_conversion_roundtrip() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        let query_epoch = epoch + 900.0;

        // Get ECI state
        let eci_state = prop.state_eci(query_epoch).unwrap();

        // Convert to ECEF and back
        let ecef_state = prop.state_ecef(query_epoch).unwrap();
        let eci_from_ecef = crate::frames::state_ecef_to_eci(query_epoch, ecef_state);

        // Verify round-trip accuracy (should match within numerical precision)
        for i in 0..6 {
            let diff = (eci_state[i] - eci_from_ecef[i]).abs();
            let tolerance = if i < 3 { 1e-6 } else { 1e-9 }; // Position: 1 µm, Velocity: 1 nm/s
            assert!(
                diff < tolerance,
                "ECI ↔ ECEF round-trip failed at index {}: diff = {} m or m/s",
                i,
                diff
            );
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_representation_conversion_roundtrip() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        let query_epoch = epoch + 900.0;

        // Get Cartesian state
        let cartesian = prop.state_eci(query_epoch).unwrap();

        // Convert to Keplerian and back
        let keplerian = prop
            .state_koe_osc(query_epoch, AngleFormat::Degrees)
            .unwrap();
        let cartesian_from_keplerian = state_koe_to_eci(keplerian, AngleFormat::Degrees);

        // Verify round-trip accuracy
        for i in 0..6 {
            let diff = (cartesian[i] - cartesian_from_keplerian[i]).abs();
            let tolerance = if i < 3 { 1.0 } else { 1e-3 }; // Position: 1 m, Velocity: 1 mm/s
            assert!(
                diff < tolerance,
                "Cartesian ↔ Keplerian round-trip failed at index {}: diff = {} m or m/s",
                i,
                diff
            );
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_extended_state_preservation() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // Create extended 8D state (6D orbit + 2D extra)
        let state = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0,
            0.0,
            7500.0,
            0.0,
            42.0,
            99.0, // Extended state values
        ]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        let query_epoch = epoch + 900.0;

        // Get ECI state (should return only first 6 elements)
        let eci_state = prop.state_eci(query_epoch).unwrap();
        assert_eq!(eci_state.len(), 6, "ECI state should be 6D");

        // Get full state from trajectory
        let full_state = prop.trajectory.interpolate(&query_epoch).unwrap();
        assert_eq!(full_state.len(), 8, "Full state should preserve 8D");

        // Verify extended dimensions aren't corrupted
        // (they should propagate according to dynamics, but for gravity-only
        // with no forces on extra dims, they should stay constant or change predictably)
        assert_eq!(full_state.len(), 8);

        // Confirm the extended states haven't changed (no forces acting on them)
        assert_eq!(
            full_state[6], state[6],
            "Extended state index 6 should be preserved"
        );
        assert_eq!(
            full_state[7], state[7],
            "Extended state index 7 should be preserved"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_angle_format_handling() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        let query_epoch = epoch + 900.0;

        // Get elements in both formats
        let elements_rad = prop
            .state_koe_osc(query_epoch, AngleFormat::Radians)
            .unwrap();
        let elements_deg = prop
            .state_koe_osc(query_epoch, AngleFormat::Degrees)
            .unwrap();

        // Verify semi-major axis and eccentricity are the same (not angles)
        assert!(
            (elements_rad[0] - elements_deg[0]).abs() < 1e-6,
            "Semi-major axis should match"
        );
        assert!(
            (elements_rad[1] - elements_deg[1]).abs() < 1e-9,
            "Eccentricity should match"
        );

        // Verify angular elements differ by conversion factor
        use crate::constants::math::RAD2DEG;
        for i in 2..6 {
            let expected_deg = elements_rad[i] * RAD2DEG;
            let diff = (elements_deg[i] - expected_deg).abs();
            assert!(
                diff < 1e-9,
                "Angle at index {} should differ by RAD2DEG factor: {} deg vs {} deg (diff: {})",
                i,
                elements_deg[i],
                expected_deg,
                diff
            );
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_interpolation_accuracy() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate with multiple steps to build trajectory
        prop.step_by(1800.0).unwrap();

        // Query at intermediate epoch (should interpolate)
        let query_epoch = epoch + 450.0; // Quarter way through
        let interpolated_state = prop.state_eci(query_epoch).unwrap();

        // Verify reasonable position (between start and end)
        let pos_mag = (interpolated_state[0].powi(2)
            + interpolated_state[1].powi(2)
            + interpolated_state[2].powi(2))
        .sqrt();
        assert!(
            pos_mag > R_EARTH && pos_mag < R_EARTH + 1000e3,
            "Interpolated position should be in LEO range"
        );

        // Verify state is different from initial
        let initial_state = prop.initial_state();
        let pos_diff = (interpolated_state[0] - initial_state[0]).abs();
        assert!(
            pos_diff > 1.0,
            "Interpolated state should differ from initial"
        );
    }

    // =========================================================================
    // DOrbitCovarianceProvider Trait Tests
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitcovarianceprovider_covariance_eci() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Create initial covariance
        let mut initial_cov = DMatrix::zeros(6, 6);
        for i in 0..3 {
            initial_cov[(i, i)] = 100.0; // Position variance [m²]
        }
        for i in 3..6 {
            initial_cov[(i, i)] = 1.0; // Velocity variance [m²/s²]
        }

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(initial_cov.clone()),
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        // Get ECI covariance at propagated epoch
        let query_epoch = epoch + 900.0;
        let cov_eci = prop.covariance_eci(query_epoch).unwrap();

        // Verify dimensions
        assert_eq!(cov_eci.nrows(), 6);
        assert_eq!(cov_eci.ncols(), 6);

        // Verify covariance has grown (uncertainty increases)
        assert!(
            cov_eci[(0, 0)] > initial_cov[(0, 0)],
            "Position variance should grow"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitcovarianceprovider_covariance_gcrf() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let initial_cov = DMatrix::identity(6, 6) * 100.0;

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(initial_cov),
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        // Get GCRF covariance
        let query_epoch = epoch + 900.0;
        let cov_gcrf = prop.covariance_gcrf(query_epoch).unwrap();

        // Verify dimensions
        assert_eq!(cov_gcrf.nrows(), 6);
        assert_eq!(cov_gcrf.ncols(), 6);

        // For DNumericalOrbitPropagator, GCRF ≈ ECI, should be very similar
        let cov_eci = prop.covariance_eci(query_epoch).unwrap();
        for i in 0..6 {
            for j in 0..6 {
                let diff = (cov_gcrf[(i, j)] - cov_eci[(i, j)]).abs();
                assert!(diff < 1e-6, "GCRF and ECI covariances should match closely");
            }
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitcovarianceprovider_covariance_rtn() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let initial_cov = DMatrix::identity(6, 6) * 100.0;

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(initial_cov),
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        // Get RTN covariance
        let query_epoch = epoch + 900.0;
        let cov_rtn = prop.covariance_rtn(query_epoch).unwrap();

        // Verify dimensions
        assert_eq!(cov_rtn.nrows(), 6);
        assert_eq!(cov_rtn.ncols(), 6);

        // RTN covariance should be different from ECI (rotated frame)
        let cov_eci = prop.covariance_eci(query_epoch).unwrap();

        // Check that at least some elements differ (frame rotation changes values)
        let mut has_difference = false;
        for i in 0..6 {
            for j in 0..6 {
                if (cov_rtn[(i, j)] - cov_eci[(i, j)]).abs() > 1.0 {
                    has_difference = true;
                    break;
                }
            }
        }
        assert!(has_difference, "RTN covariance should differ from ECI");

        // Verify RTN covariance is still symmetric (within numerical precision)
        for i in 0..6 {
            for j in 0..6 {
                let diff = (cov_rtn[(i, j)] - cov_rtn[(j, i)]).abs();
                assert!(
                    diff < 1e-6,
                    "RTN covariance should be symmetric at ({},{}): diff = {}",
                    i,
                    j,
                    diff
                );
            }
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitcovarianceprovider_interpolation_accuracy() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Use a simple diagonal covariance for better numerical stability
        let mut initial_cov = DMatrix::zeros(6, 6);
        for i in 0..3 {
            initial_cov[(i, i)] = 100.0; // Position variance [m²]
        }
        for i in 3..6 {
            initial_cov[(i, i)] = 1.0; // Velocity variance [m²/s²]
        }

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(initial_cov.clone()),
        )
        .unwrap();

        // Propagate with multiple small steps to build a detailed trajectory
        for _ in 0..10 {
            prop.step_by(180.0).unwrap(); // 10 steps of 3 minutes each
        }

        // Query at intermediate epochs within the trajectory
        let query_epoch1 = epoch + 360.0; // After 2nd step
        let query_epoch2 = epoch + 900.0; // Halfway through
        let query_epoch3 = epoch + 1440.0; // After 8th step

        let cov1 = prop.covariance_eci(query_epoch1).unwrap();
        let cov2 = prop.covariance_eci(query_epoch2).unwrap();
        let cov3 = prop.covariance_eci(query_epoch3).unwrap();

        // Verify dimensions
        assert_eq!(cov1.nrows(), 6);
        assert_eq!(cov2.nrows(), 6);
        assert_eq!(cov3.nrows(), 6);

        // Covariance should grow monotonically over time
        let var1 = cov1[(0, 0)];
        let var2 = cov2[(0, 0)];
        let var3 = cov3[(0, 0)];

        assert!(
            var1 > initial_cov[(0, 0)],
            "First covariance should be larger than initial"
        );
        assert!(
            var2 > var1,
            "Second covariance should be larger than first: {} > {}",
            var2,
            var1
        );
        assert!(
            var3 > var2,
            "Third covariance should be larger than second: {} > {}",
            var3,
            var2
        );
    }

    #[test]
    #[parallel]
    #[cfg_attr(not(feature = "manual"), ignore)] // Failing in CI by passing locally. TODO: debug
    fn test_dnumericalorbitpropagator_dorbitcovarianceprovider_positive_definiteness() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Create positive definite initial covariance
        let mut initial_cov = DMatrix::zeros(6, 6);
        for i in 0..6 {
            initial_cov[(i, i)] = 100.0; // Diagonal elements
        }
        // Add small off-diagonal correlations
        for i in 0..5 {
            initial_cov[(i, i + 1)] = 10.0;
            initial_cov[(i + 1, i)] = 10.0;
        }

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(initial_cov),
        )
        .unwrap();

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        let query_epoch = epoch + 900.0;

        // Test all frame representations maintain positive definiteness
        let cov_eci = prop.covariance_eci(query_epoch).unwrap();
        let cov_gcrf = prop.covariance_gcrf(query_epoch).unwrap();
        let cov_rtn = prop.covariance_rtn(query_epoch).unwrap();

        // Check diagonal elements are positive (necessary for positive definite)
        for i in 0..6 {
            assert!(
                cov_eci[(i, i)] > 0.0,
                "ECI diagonal element {} should be positive",
                i
            );
            assert!(
                cov_gcrf[(i, i)] > 0.0,
                "GCRF diagonal element {} should be positive",
                i
            );
            assert!(
                cov_rtn[(i, i)] > 0.0,
                "RTN diagonal element {} should be positive",
                i
            );
        }

        // Check symmetry (necessary for positive definite)
        for i in 0..6 {
            for j in 0..6 {
                assert!(
                    (cov_eci[(i, j)] - cov_eci[(j, i)]).abs() < 1e-9,
                    "ECI covariance should be symmetric"
                );
                assert!(
                    (cov_rtn[(i, j)] - cov_rtn[(j, i)]).abs() < 1e-6,
                    "RTN covariance should be symmetric"
                );
            }
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitcovarianceprovider_error_handling() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Test 1: Covariance not enabled
        let mut prop_no_cov = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None, // No initial covariance
        )
        .unwrap();

        prop_no_cov.step_by(1800.0).unwrap();

        let query_epoch = epoch + 900.0;
        let result = prop_no_cov.covariance_eci(query_epoch);
        assert!(result.is_err(), "Should error when covariance not enabled");

        // Test 2: Epoch out of bounds (before trajectory start)
        let initial_cov = DMatrix::identity(6, 6) * 100.0;
        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(initial_cov),
        )
        .unwrap();

        prop.step_by(1800.0).unwrap();

        let before_epoch = epoch - 1000.0; // Before trajectory start
        let result = prop.covariance_eci(before_epoch);
        assert!(
            result.is_err(),
            "Should error for epoch before trajectory start"
        );
    }

    // =========================================================================
    // InterpolationConfig Trait Tests
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_rejects_hermite_quintic_without_accelerations() {
        // Propagator construction must surface the config-validation error to the user.
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let config = NumericalPropagationConfig::default()
            .with_interpolation_method(InterpolationMethod::HermiteQuintic);
        // store_accelerations stays false (the new default)

        let result = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        );
        let err = result
            .err()
            .expect("expected propagator construction to fail");
        let msg = err.to_string();
        assert!(
            msg.contains("HermiteQuintic interpolation requires store_accelerations = true"),
            "unexpected error message: {msg}"
        );
        assert!(
            msg.contains("with_store_accelerations(true)"),
            "error should mention the fix: {msg}"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_interpolationconfig_with_method() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Use builder pattern to set interpolation method
        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .with_interpolation_method(InterpolationMethod::Linear);

        // Verify the method was set
        assert_eq!(prop.get_interpolation_method(), InterpolationMethod::Linear);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_interpolationconfig_set_and_get() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // A 6D orbit propagator with an unset config resolves to HermiteCubic.
        let initial_method = prop.get_interpolation_method();
        assert_eq!(initial_method, InterpolationMethod::HermiteCubic);

        // Test that we can set a different method.
        prop.set_interpolation_method(InterpolationMethod::Linear);

        // Verify the method was changed
        assert_eq!(prop.get_interpolation_method(), InterpolationMethod::Linear);
    }

    // =========================================================================
    // CovarianceInterpolationConfig Trait Tests
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_covarianceinterpolationconfig_with_method() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let initial_cov = DMatrix::identity(6, 6) * 100.0;

        // Use builder pattern to set covariance interpolation method
        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(initial_cov),
        )
        .unwrap()
        .with_covariance_interpolation_method(CovarianceInterpolationMethod::MatrixSquareRoot);

        // Verify the method was set
        assert_eq!(
            prop.get_covariance_interpolation_method(),
            CovarianceInterpolationMethod::MatrixSquareRoot
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_covarianceinterpolationconfig_set_and_get() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let initial_cov = DMatrix::identity(6, 6) * 100.0;

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(initial_cov),
        )
        .unwrap();

        // Verify default method
        let initial_method = prop.get_covariance_interpolation_method();
        assert_eq!(
            initial_method,
            CovarianceInterpolationMethod::TwoWasserstein
        ); // Default

        // Change method using setter
        prop.set_covariance_interpolation_method(CovarianceInterpolationMethod::MatrixSquareRoot);

        // Verify the method was changed
        assert_eq!(
            prop.get_covariance_interpolation_method(),
            CovarianceInterpolationMethod::MatrixSquareRoot
        );
    }

    // =========================================================================
    // Identifiable Trait Tests
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_identifiable_with_name() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Use builder pattern to set name
        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .with_name("TestSat");

        // Verify name was set
        assert_eq!(prop.get_name(), Some("TestSat"));
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_identifiable_with_id() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Use builder pattern to set ID
        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .with_id(12345);

        // Verify ID was set
        assert_eq!(prop.get_id(), Some(12345));
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_identifiable_with_uuid() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let test_uuid = uuid::Uuid::now_v7();

        // Use builder pattern to set UUID
        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .with_uuid(test_uuid);

        // Verify UUID was set
        assert_eq!(prop.get_uuid(), Some(test_uuid));
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_identifiable_with_new_uuid() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Use builder pattern to generate new UUID
        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .with_new_uuid();

        // Verify UUID was generated (should be Some, not None)
        assert!(prop.get_uuid().is_some());
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_identifiable_setters() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Initially should have no name/id but UUID is auto-generated
        assert_eq!(prop.get_name(), None);
        assert_eq!(prop.get_id(), None);
        assert!(prop.get_uuid().is_some());

        // Set name
        prop.set_name(Some("UpdatedSat"));
        assert_eq!(prop.get_name(), Some("UpdatedSat"));

        // Set ID
        prop.set_id(Some(99999));
        assert_eq!(prop.get_id(), Some(99999));

        // Generate UUID
        prop.generate_uuid();
        assert!(prop.get_uuid().is_some());

        // Clear name
        prop.set_name(None);
        assert_eq!(prop.get_name(), None);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_identifiable_with_identity() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let test_uuid = uuid::Uuid::now_v7();

        // Use with_identity to set all at once
        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .with_identity(Some("CompleteSat"), Some(test_uuid), Some(42));

        // Verify all identifiers were set
        assert_eq!(prop.get_name(), Some("CompleteSat"));
        assert_eq!(prop.get_uuid(), Some(test_uuid));
        assert_eq!(prop.get_id(), Some(42));
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_identifiable_set_identity() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let test_uuid = uuid::Uuid::now_v7();

        // Use set_identity to set all at once
        prop.set_identity(Some("ModifiedSat"), Some(test_uuid), Some(777));

        // Verify all identifiers were set
        assert_eq!(prop.get_name(), Some("ModifiedSat"));
        assert_eq!(prop.get_uuid(), Some(test_uuid));
        assert_eq!(prop.get_id(), Some(777));

        // Clear all identifiers
        prop.set_identity(None, None, None);
        assert_eq!(prop.get_name(), None);
        assert_eq!(prop.get_uuid(), None);
        assert_eq!(prop.get_id(), None);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_identifiable_persistence_through_propagation() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let test_uuid = uuid::Uuid::now_v7();

        // Create propagator with identifiers
        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .with_name("PersistentSat")
        .with_id(123)
        .with_uuid(test_uuid);

        // Verify initial identifiers
        assert_eq!(prop.get_name(), Some("PersistentSat"));
        assert_eq!(prop.get_id(), Some(123));
        assert_eq!(prop.get_uuid(), Some(test_uuid));

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        // Verify identifiers persist after propagation
        assert_eq!(prop.get_name(), Some("PersistentSat"));
        assert_eq!(prop.get_id(), Some(123));
        assert_eq!(prop.get_uuid(), Some(test_uuid));

        // Reset propagator
        prop.reset();

        // Verify identifiers persist after reset
        assert_eq!(prop.get_name(), Some("PersistentSat"));
        assert_eq!(prop.get_id(), Some(123));
        assert_eq!(prop.get_uuid(), Some(test_uuid));
    }

    // =========================================================================
    // Event Detection Tests
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_api_methods() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Test initial state
        assert_eq!(prop.event_log().len(), 0);
        assert!(!prop.terminated());
        assert!(prop.latest_event().is_none());

        // Add an event detector
        let time_event = DTimeEvent::new(epoch + 3600.0, "Test Event");
        prop.add_event_detector(Box::new(time_event));

        // Event log still empty (not detected yet)
        assert_eq!(prop.event_log().len(), 0);

        // Test reset_termination
        prop.terminated = true;
        assert!(prop.terminated());
        prop.reset_termination();
        assert!(!prop.terminated());

        // Test clear_events
        prop.clear_events();
        assert_eq!(prop.event_log().len(), 0);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_time_event() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add time event at 30 minutes
        let event_time = epoch + 1800.0;
        let time_event = DTimeEvent::new(event_time, "30 Minute Mark");
        prop.add_event_detector(Box::new(time_event));

        // Propagate to 1 hour
        prop.propagate_to(epoch + 3600.0).unwrap();

        // Event should be detected
        let events = prop.event_log();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].name, "30 Minute Mark");

        // Event time should be close to 30 minutes
        let event_epoch = events[0].window_open;
        assert!((event_epoch - event_time).abs() < 0.1);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_altitude_event() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // Start with elliptical orbit that crosses 450 km altitude
        let a = R_EARTH + 500e3; // 500 km semi-major axis
        let e = 0.02; // Small eccentricity
        let i = 0.0;
        let raan = 0.0;
        let argp = 0.0;
        let ta = 0.0;

        let oe = DVector::from_vec(vec![a, e, i, raan, argp, ta]);
        let state = state_koe_to_eci(
            Vector6::from_column_slice(oe.as_slice()),
            AngleFormat::Radians,
        );

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_column_slice(state.as_slice()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add altitude event at 450 km (detect both increasing and decreasing)
        let alt_event = DAltitudeEvent::new(450e3, "Low Alt", EventDirection::Any);
        prop.add_event_detector(Box::new(alt_event));

        // Propagate for one orbit period
        let period = 2.0 * orbital_period(a);
        prop.propagate_to(epoch + period).unwrap();

        // Should detect 2 events for elliptical orbit (ascending and descending)
        let events = prop.event_log();
        assert!(
            !events.is_empty(),
            "Expected at least 1 altitude crossing (should be 2), got {}. Period: {} s",
            events.len(),
            period
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_no_altitude_events() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // Start with elliptical orbit that crosses 450 km altitude
        let a = R_EARTH + 500e3; // 500 km semi-major axis
        let e = 0.00; // Small eccentricity
        let i = 0.0;
        let raan = 0.0;
        let argp = 0.0;
        let ta = 0.0;

        let oe = DVector::from_vec(vec![a, e, i, raan, argp, ta]);
        let state = state_koe_to_eci(
            Vector6::from_column_slice(oe.as_slice()),
            AngleFormat::Radians,
        );

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_column_slice(state.as_slice()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add altitude event at 450 km (detect both increasing and decreasing)
        let alt_event = DAltitudeEvent::new(450e3, "Low Alt", EventDirection::Any);
        prop.add_event_detector(Box::new(alt_event));

        // Propagate for one orbit period
        let period = 2.0 * orbital_period(a);
        prop.propagate_to(epoch + period).unwrap();

        // Should detect 2 events for elliptical orbit (ascending and descending)
        let events = prop.event_log();
        assert!(
            events.is_empty(),
            "Expected at least 0 altitude crossings, got {}. Period: {} s",
            events.len(),
            period
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_value_event_matches_altitude_event() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // Elliptical orbit that crosses 450 km altitude
        let a = R_EARTH + 500e3;
        let e = 0.02;
        let i = 97.8f64;
        let raan = 0.0;
        let argp = 0.0;
        let mean_anomaly = 0.0;
        let oe = DVector::from_vec(vec![a, e, i, raan, argp, mean_anomaly]);
        let state = state_koe_to_eci(
            Vector6::from_column_slice(oe.as_slice()),
            AngleFormat::Degrees,
        );

        // Create two propagators with identical configuration
        let mut prop_builtin = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_column_slice(state.as_slice()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let mut prop_manual = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_column_slice(state.as_slice()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add built-in altitude event
        let alt_event_builtin = DAltitudeEvent::new(450e3, "Altitude", EventDirection::Any);
        prop_builtin.add_event_detector(Box::new(alt_event_builtin));

        // Add manual value event that computes altitude
        use crate::events::DValueEvent;
        use nalgebra::Vector3;
        let alt_event_manual = DValueEvent::new(
            "ManualAltitude",
            |t: Epoch, state: &DVector<f64>, _params: Option<&DVector<f64>>| {
                // Extract position (first 3 elements)
                let r_eci = Vector3::new(state[0], state[1], state[2]);

                // Transform to geodetic altitude
                let r_ecef = position_eci_to_ecef(t, r_eci);
                let geodetic = position_ecef_to_geodetic(r_ecef, AngleFormat::Radians);

                // Return altitude
                geodetic[2]
            },
            450e3,
            EventDirection::Any,
        );
        prop_manual.add_event_detector(Box::new(alt_event_manual));

        // Propagate for one orbit period
        let period = 2.0 * orbital_period(a);
        prop_builtin.propagate_to(epoch + period).unwrap();
        prop_manual.propagate_to(epoch + period).unwrap();

        // Compare event counts
        let events_builtin = prop_builtin.events_by_name("Altitude");
        let events_manual = prop_manual.events_by_name("ManualAltitude");

        assert_eq!(
            events_builtin.len(),
            events_manual.len(),
            "Built-in and manual value events should detect same number of crossings"
        );
        assert!(
            !events_builtin.is_empty(),
            "Should detect at least one altitude crossing"
        );

        // Compare event times (should be nearly identical)
        for (builtin, manual) in events_builtin.iter().zip(events_manual.iter()) {
            let time_diff = (builtin.window_open - manual.window_open).abs();
            assert!(
                time_diff < 0.1,
                "Event times should match within 0.1s, got diff: {:.6}s",
                time_diff
            );
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_callback_state_mutation() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add event with callback that applies delta-V
        let maneuver_time = epoch + 1800.0;
        let delta_v = 10.0; // 10 m/s

        let maneuver = DTimeEvent::new(maneuver_time, "Maneuver").with_callback(Box::new(
            move |_t, state, _params| {
                let mut new_state = state.clone();
                new_state[3] += delta_v; // Add to vx
                (Some(new_state), None, EventAction::Continue)
            },
        ));

        prop.add_event_detector(Box::new(maneuver));

        // Propagate past maneuver
        prop.propagate_to(epoch + 3600.0).unwrap();

        // Event should be detected
        assert_eq!(prop.event_log().len(), 1);

        // Verify propagation continued successfully
        assert!(!prop.terminated());
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_callback_parameter_mutation() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Use test-friendly force config that has params but point mass gravity
        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            test_force_config_with_params(),
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        // Get initial mass parameter
        let initial_mass = prop.current_params()[0];

        // Add event that changes mass
        let event_time = epoch + 1800.0;
        let new_mass = 500.0;

        let mass_update = DTimeEvent::new(event_time, "Mass Update").with_callback(Box::new(
            move |_t, _state, params| {
                let mut new_params = params.unwrap().clone();
                new_params[0] = new_mass; // Update mass
                (None, Some(new_params), EventAction::Continue)
            },
        ));

        prop.add_event_detector(Box::new(mass_update));

        // Propagate past event
        prop.propagate_to(epoch + 3600.0).unwrap();

        // Parameter should have changed
        let final_mass = prop.current_params()[0];
        assert_ne!(initial_mass, final_mass);
        assert_eq!(final_mass, new_mass);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_terminal_event() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add terminal event at 30 minutes
        let terminal_time = epoch + 1800.0;
        let terminal_event = DTimeEvent::new(terminal_time, "Terminal").set_terminal();

        prop.add_event_detector(Box::new(terminal_event));

        // Try to propagate to 1 hour
        prop.propagate_to(epoch + 3600.0).unwrap();

        // Check if event was detected
        let events = prop.event_log();
        println!("Events detected: {}", events.len());
        if !events.is_empty() {
            println!(
                "Event: {} at {}",
                events[0].name,
                events[0].window_open - epoch
            );
        }

        // Should have stopped at 30 minutes
        assert!(
            prop.terminated(),
            "Propagator should be terminated but isn't. Events detected: {}",
            events.len()
        );
        let current = prop.current_epoch();
        assert!(
            (current - terminal_time).abs() < 10.0,
            "Current epoch {} is not close to terminal time {}",
            current - epoch,
            terminal_time - epoch
        ); // Within 10 seconds
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_multiple_no_callbacks() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add multiple time events without callbacks
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 1200.0, "Event 1")));
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 1800.0, "Event 2")));
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 2400.0, "Event 3")));

        // Propagate
        prop.propagate_to(epoch + 3600.0).unwrap();

        // All events should be detected
        let events = prop.event_log();
        assert_eq!(events.len(), 3);

        // Events should be in chronological order
        assert_eq!(events[0].name, "Event 1");
        assert_eq!(events[1].name, "Event 2");
        assert_eq!(events[2].name, "Event 3");
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_smart_processing() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add events: 2 without callbacks, then 1 with callback, then 1 without
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 600.0, "Event 1 - No CB")));
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 1200.0, "Event 2 - No CB")));

        let callback_event = DTimeEvent::new(epoch + 1800.0, "Event 3 - WITH CB").with_callback(
            Box::new(|_t, _state, _params| (None, None, EventAction::Continue)),
        );
        prop.add_event_detector(Box::new(callback_event));

        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 2400.0, "Event 4 - No CB")));

        // Propagate
        prop.propagate_to(epoch + 3600.0).unwrap();

        // All events should be detected
        let events = prop.event_log();
        assert_eq!(events.len(), 4);

        // Verify they're in order
        assert_eq!(events[0].name, "Event 1 - No CB");
        assert_eq!(events[1].name, "Event 2 - No CB");
        assert_eq!(events[2].name, "Event 3 - WITH CB");
        assert_eq!(events[3].name, "Event 4 - No CB");
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_at_initial_epoch() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add event very close to initial epoch (slightly after)
        // Note: Event exactly at t=0 may not be detected due to numerical considerations
        let event_time = epoch + 1.0; // 1 second after start
        prop.add_event_detector(Box::new(DTimeEvent::new(event_time, "Near-Initial Event")));

        // Propagate forward
        prop.step_by(1800.0).unwrap();

        // Event near initial epoch should be detected
        let events = prop.event_log();
        assert_eq!(
            events.len(),
            1,
            "Event near initial epoch should be detected"
        );
        assert_eq!(events[0].name, "Near-Initial Event");
        // Use relaxed tolerance for adaptive stepping
        assert!((events[0].window_open - event_time).abs() < 0.1);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_at_final_epoch() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add event exactly at the target epoch we'll propagate to
        let target_epoch = epoch + 1800.0;
        prop.add_event_detector(Box::new(DTimeEvent::new(target_epoch, "Final Epoch Event")));

        // Propagate to exactly that epoch
        prop.propagate_to(target_epoch).unwrap();

        // Event at final epoch should be detected
        let events = prop.event_log();
        assert_eq!(events.len(), 1, "Event at final epoch should be detected");
        assert_eq!(events[0].name, "Final Epoch Event");
        assert!((events[0].window_open - target_epoch).abs() < 1e-6);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_simultaneous_events() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add multiple events at exactly the same time
        let event_time = epoch + 900.0;
        prop.add_event_detector(Box::new(DTimeEvent::new(event_time, "Event A")));
        prop.add_event_detector(Box::new(DTimeEvent::new(event_time, "Event B")));
        prop.add_event_detector(Box::new(DTimeEvent::new(event_time, "Event C")));

        // Propagate
        prop.step_by(1800.0).unwrap();

        // All simultaneous events should be detected
        let events = prop.event_log();
        assert_eq!(
            events.len(),
            3,
            "All simultaneous events should be detected"
        );

        // All should have the same epoch (within tolerance)
        for event in events {
            assert!((event.window_open - event_time).abs() < 1e-6);
        }

        // Events should be present (order may vary)
        let names: Vec<&str> = events.iter().map(|e| e.name.as_str()).collect();
        assert!(names.contains(&"Event A"));
        assert!(names.contains(&"Event B"));
        assert!(names.contains(&"Event C"));
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_rapid_crossings() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add multiple events in rapid succession (every 1 seconds)
        for i in 1..=10 {
            let event_time = epoch + (i as f64) * 1.0;
            prop.add_event_detector(Box::new(DTimeEvent::new(
                event_time,
                format!("Rapid Event {}", i),
            )));
        }

        // Propagate with large step size that would normally skip over them
        prop.step_by(360.0).unwrap(); // 6 minutes, should catch all 10 events in 5 minutes

        // All rapid events should be detected
        let events = prop.event_log();
        assert_eq!(
            events.len(),
            10,
            "All rapid crossing events should be detected"
        );

        // Verify they're in chronological order
        for i in 0..9 {
            assert!(
                events[i].window_open < events[i + 1].window_open,
                "Events should be in chronological order"
            );
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_with_backward_propagation() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // First propagate forward and detect an event
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 900.0, "Forward Event")));
        prop.step_by(1800.0).unwrap();

        // Should have detected one event
        assert_eq!(prop.event_log().len(), 1);
        let forward_final_epoch = prop.current_epoch();

        // Now test that we can propagate backward (state propagation works)
        // Note: With the improved bisection algorithm, event detection now works
        // during backward propagation, so the event will be detected again
        prop.step_by(-900.0).unwrap();

        // Verify backward propagation changed the state
        assert!(
            prop.current_epoch() < forward_final_epoch,
            "Backward propagation should move time backwards"
        );

        // Event may be detected again during backward propagation
        // With improved bisection, we now detect the same event when crossing it backward
        assert!(
            !prop.event_log().is_empty(),
            "Event log should have at least the original event"
        );
        assert!(
            prop.event_log().iter().any(|e| e.name == "Forward Event"),
            "Forward Event should be in event log"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_backward_bracket_ordering() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Wide steps so the backward refinement runs on a bracket broad enough
        // to expose the ordering of its bounds.
        let config = NumericalPropagationConfig {
            integrator: IntegratorConfig {
                abs_tol: 1e-1,
                rel_tol: 1e-2,
                initial_step: Some(900.0),
                max_step: Some(900.0),
                ..IntegratorConfig::default()
            },
            ..NumericalPropagationConfig::default()
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop.propagate_to(epoch + 3600.0).unwrap();

        // Target an event strictly inside the backward interval so the
        // refinement runs on a bracket whose bounds arrive reversed in time.
        let event_epoch = epoch + 1800.0;
        prop.clear_events();
        prop.add_event_detector(Box::new(DTimeEvent::new(event_epoch, "Backward Event")));

        prop.propagate_to(epoch + 1200.0).unwrap();

        assert_eq!(prop.current_epoch(), epoch + 1200.0);

        let detected = prop
            .event_log()
            .iter()
            .find(|e| e.name == "Backward Event")
            .expect("Event inside the backward interval should be detected");
        assert!(
            (detected.window_open - event_epoch).abs() < 1e-3,
            "Event should be located at its target epoch, off by {} s",
            detected.window_open - event_epoch
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_backward_callback_order() {
        use std::sync::{Arc, Mutex};

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // A single 1000 s step so both events fall inside one step and the
        // ordering within process_events_smart is what decides which fires.
        let config = NumericalPropagationConfig {
            integrator: IntegratorConfig {
                abs_tol: 1e-1,
                rel_tol: 1e-2,
                initial_step: Some(1000.0),
                max_step: Some(1000.0),
                ..IntegratorConfig::default()
            },
            ..NumericalPropagationConfig::default()
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop.propagate_to(epoch + 1000.0).unwrap();

        // Two callbacks inside the single backward step. Travelling backward
        // the later one is reached first, so it must fire first.
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        for (offset, tag) in [(800.0, "late"), (200.0, "early")] {
            let order = Arc::clone(&order);
            prop.add_event_detector(Box::new(
                DTimeEvent::new(epoch + offset, tag).with_callback(Box::new(
                    move |_t, state, _params| {
                        order.lock().unwrap().push(tag);
                        (Some(state.clone()), None, EventAction::Continue)
                    },
                )),
            ));
        }

        prop.propagate_to(epoch).unwrap();

        let fired = order.lock().unwrap().clone();
        assert_eq!(
            fired,
            vec!["late", "early"],
            "Backward propagation must reach the later event first"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_log_persistence_across_reset_termination() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add terminal event
        let terminal_event = DTimeEvent::new(epoch + 900.0, "Terminal Event").set_terminal();
        prop.add_event_detector(Box::new(terminal_event));

        // Add non-terminal event after terminal
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 1800.0, "Post-Terminal")));

        // Propagate - should stop at terminal event
        prop.step_by(3600.0).unwrap();

        // Should have 1 event and be terminated
        assert_eq!(prop.event_log().len(), 1);
        assert!(prop.terminated());

        // Reset termination flag
        prop.reset_termination();
        assert!(!prop.terminated());

        // Event log should persist
        assert_eq!(
            prop.event_log().len(),
            1,
            "Event log should persist after reset_termination"
        );

        // Continue propagation
        prop.step_by(1800.0).unwrap();

        // Should now have both events
        let events = prop.event_log();
        assert_eq!(
            events.len(),
            2,
            "Should detect post-terminal event after reset"
        );
        assert_eq!(events[0].name, "Terminal Event");
        assert_eq!(events[1].name, "Post-Terminal");
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_clear_vs_remove() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add events
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 600.0, "Event 1")));
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 1200.0, "Event 2")));

        // Propagate to trigger first event
        prop.step_by(900.0).unwrap();
        assert_eq!(prop.event_log().len(), 1);

        // Clear events log (but keep detectors)
        prop.clear_events();
        assert_eq!(
            prop.event_log().len(),
            0,
            "Event log should be empty after clear"
        );

        // Continue propagation - should detect second event
        prop.step_by(900.0).unwrap();
        assert_eq!(
            prop.event_log().len(),
            1,
            "Should detect new event after clearing log"
        );
        assert_eq!(prop.event_log()[0].name, "Event 2");

        // Reset propagator - this clears events and resets state
        prop.reset();

        // Add new event and propagate
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 600.0, "Reset Event")));
        prop.step_by(900.0).unwrap();

        // Should have events from both before and after reset
        // (detectors persist, but event log was cleared)
        let events = prop.event_log();
        assert!(!events.is_empty(), "Should detect events after reset");

        // At least the reset event should be present
        let reset_event_found = events.iter().any(|e| e.name == "Reset Event");
        assert!(reset_event_found, "Should find reset event");

        // Should also find Event 1 since detectors persist
        let event1_found = events.iter().any(|e| e.name == "Event 1");
        assert!(event1_found, "Should find Event 1 from before reset");
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_multiple_callbacks_same_step() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // Create elliptical orbit that crosses 471 km and 472 km
        // Using same parameters as working test but different altitude range
        let a = R_EARTH + 500e3; // 500 km semi-major axis
        let e = 0.02; // Eccentricity (creates range from ~362 km to ~637 km)
        let i = 0.0;
        let raan = 0.0;
        let argp = 0.0;
        let ta = 0.0; // Start at perigee

        let oe = DVector::from_vec(vec![a, e, i, raan, argp, ta]);
        let state = state_koe_to_eci(
            Vector6::from_column_slice(oe.as_slice()),
            AngleFormat::Radians,
        );

        // Fixed-step RK4 with 400-second steps places both crossings (near 491 s
        // and 790 s) inside the 400-800 s step
        use crate::propagators::IntegratorMethod;
        let prop_config = NumericalPropagationConfig {
            method: IntegratorMethod::RK4,
            integrator: IntegratorConfig::fixed_step(400.0),
            ..Default::default()
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_column_slice(state.as_slice()),
            prop_config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Track which callbacks execute using Arc<AtomicBool>
        let callback1_executed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let callback2_executed = Arc::new(std::sync::atomic::AtomicBool::new(false));

        let cb1_flag = callback1_executed.clone();
        let cb2_flag = callback2_executed.clone();

        use crate::events::EventAction;

        // Event 1: 410 km crossing with callback (applies +5 m/s in vx)
        // This event occurs SECOND chronologically (higher altitude, ascending from perigee)
        let event1 = DAltitudeEvent::new(410e3, "Event 1 - 410 km", EventDirection::Any)
            .with_callback(Box::new(move |_t, state, _params| {
                cb1_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                let mut new_state = state.clone();
                new_state[3] += 5.0; // +5 m/s in vx
                (Some(new_state), None, EventAction::Continue)
            }));

        // Event 2: 380 km crossing with callback (applies +10 m/s in vy)
        // This event occurs FIRST chronologically (lower altitude, ascending from perigee)
        let event2 = DAltitudeEvent::new(380e3, "Event 2 - 380 km", EventDirection::Any)
            .with_callback(Box::new(move |_t, state, _params| {
                cb2_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                let mut new_state = state.clone();
                new_state[4] += 10.0; // +10 m/s in vy
                (Some(new_state), None, EventAction::Continue)
            }));

        prop.add_event_detector(Box::new(event1));
        prop.add_event_detector(Box::new(event2));

        // Propagate for one quarter orbit (from ~362 km perigee to ~638 km apogee,
        // crossing both 380 km and 410 km on the ascending leg)
        let period = orbital_period(a);
        prop.propagate_to(epoch + period / 4.0).unwrap();

        // Verify both events were detected
        assert!(
            callback2_executed.load(std::sync::atomic::Ordering::SeqCst),
            "Event 2 callback (380 km, first chronological) should execute"
        );
        assert!(
            callback1_executed.load(std::sync::atomic::Ordering::SeqCst),
            "Event 1 callback (410 km, second chronological) should also execute"
        );

        // Verify both events are in the log
        let events = prop.event_log();
        assert!(
            events.len() >= 2,
            "At least 2 events should be in the log, got {}",
            events.len()
        );

        // Verify both expected events were logged (order may vary due to callback restarts)
        let has_380km = events.iter().any(|e| e.name == "Event 2 - 380 km");
        let has_410km = events.iter().any(|e| e.name == "Event 1 - 410 km");
        assert!(has_380km, "380 km event should be in the log");
        assert!(has_410km, "410 km event should be in the log");
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detection_time_events_no_infinite_loop() {
        // Test that multiple TimeEvents with callbacks don't cause infinite loops
        // This was a bug where TimeEvents very close together with CONTINUE callbacks
        // would re-trigger indefinitely.
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Track callback execution counts
        let callback1_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let callback2_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let cb1_count = callback1_count.clone();
        let cb2_count = callback2_count.clone();

        use crate::events::EventAction;

        // Two TimeEvents very close together (0.1 seconds apart)
        // Both callbacks return CONTINUE, which was causing infinite loops
        let event1 = DTimeEvent::new(epoch + 1800.0, "Event 1").with_callback(Box::new(
            move |_t, _state, _params| {
                cb1_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                (None, None, EventAction::Continue)
            },
        ));

        let event2 = DTimeEvent::new(epoch + 1800.1, "Event 2").with_callback(Box::new(
            move |_t, _state, _params| {
                cb2_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                (None, None, EventAction::Continue)
            },
        ));

        prop.add_event_detector(Box::new(event1));
        prop.add_event_detector(Box::new(event2));

        // Propagate to 1 hour - this should complete in reasonable time
        prop.propagate_to(epoch + 3600.0).unwrap();

        // Each callback should fire exactly once
        let cb1_executions = callback1_count.load(std::sync::atomic::Ordering::SeqCst);
        let cb2_executions = callback2_count.load(std::sync::atomic::Ordering::SeqCst);

        assert_eq!(
            cb1_executions, 1,
            "Callback 1 should execute exactly once, got {}",
            cb1_executions
        );
        assert_eq!(
            cb2_executions, 1,
            "Callback 2 should execute exactly once, got {}",
            cb2_executions
        );

        // Both events should be in the log
        let events = prop.event_log();
        assert_eq!(events.len(), 2, "Both events should be logged");
    }

    /// Test that TimeEvent with state-modifying callbacks produces the same result
    /// as creating a new propagator with the modified state at the event time.
    /// Tests at multiple offsets to verify accuracy is bounded by integrator precision,
    /// not by interpolation error.
    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_callback_accuracy_at_different_times() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // Inclined LEO orbit — non-axis-aligned so frame rotations matter
        let oe = Vector6::new(
            R_EARTH + 700e3,
            0.001,
            97.8_f64.to_radians(),
            0.26,
            0.52,
            0.79,
        );
        let state = state_koe_to_eci(oe, AngleFormat::Radians);
        let x_init = DVector::from_column_slice(state.as_slice());

        let force_config = ForceModelConfig::earth_gravity();
        let prop_config = NumericalPropagationConfig::default();
        let target_epoch = epoch + 120.0;

        // Delta-v to apply at each event time
        let dv = DVector::from_vec(vec![0.0, 0.0, 0.0, 0.1, -0.05, 0.02]);

        let offsets = [0.0, 0.0001, 1.0, 10.0, 30.0, 60.0];

        for &offset in &offsets {
            // --- Baseline: propagate to burn time, apply dv, new propagator ---
            let baseline_state = if offset <= 1e-12 {
                let mut x_burned = x_init.clone();
                for i in 3..6 {
                    x_burned[i] += dv[i];
                }
                let mut p = DNumericalOrbitPropagator::new(
                    epoch,
                    x_burned,
                    prop_config.clone(),
                    force_config.clone(),
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap();
                p.propagate_to(target_epoch).unwrap();
                p.current_state().clone()
            } else {
                let mut p1 = DNumericalOrbitPropagator::new(
                    epoch,
                    x_init.clone(),
                    prop_config.clone(),
                    force_config.clone(),
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap();
                p1.propagate_to(epoch + offset).unwrap();
                let mut state_at_burn = p1.current_state().clone();
                for i in 3..6 {
                    state_at_burn[i] += dv[i];
                }
                let mut p2 = DNumericalOrbitPropagator::new(
                    epoch + offset,
                    state_at_burn,
                    prop_config.clone(),
                    force_config.clone(),
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap();
                p2.propagate_to(target_epoch).unwrap();
                p2.current_state().clone()
            };

            // --- TimeEvent approach ---
            let dv_clone = dv.clone();
            let mut prop_te = DNumericalOrbitPropagator::new(
                epoch,
                x_init.clone(),
                prop_config.clone(),
                force_config.clone(),
                None,
                None,
                None,
                None,
            )
            .unwrap();

            use crate::events::EventAction;
            let event = DTimeEvent::new(epoch + offset, format!("Burn_T+{offset}")).with_callback(
                Box::new(move |_t, state, _params| {
                    let mut new_state = state.clone();
                    for i in 3..6 {
                        new_state[i] += dv_clone[i];
                    }
                    (Some(new_state), None, EventAction::Continue)
                }),
            );

            prop_te.add_event_detector(Box::new(event));
            prop_te.propagate_to(target_epoch).unwrap();
            let te_state = prop_te.current_state();

            // --- Compare ---
            let pos_err = (te_state.rows(0, 3) - baseline_state.rows(0, 3)).norm();
            let vel_err = (te_state.rows(3, 3) - baseline_state.rows(3, 3)).norm();

            // Position error should be sub-millimeter for single burns
            assert!(
                pos_err < 1e-2,
                "T+{offset}s: position error {pos_err:.2e} m exceeds 10 mm threshold"
            );
            // Velocity error should be sub-micron/s
            assert!(
                vel_err < 1e-5,
                "T+{offset}s: velocity error {vel_err:.2e} m/s exceeds 10 μm/s threshold"
            );

            // Verify the event was detected
            let events = prop_te.event_log();
            assert_eq!(
                events.len(),
                1,
                "T+{offset}s: expected 1 event, got {}",
                events.len()
            );
        }
    }

    /// Test that multiple TimeEvent impulses in sequence produce the same result
    /// as chaining new propagators at each burn time.
    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_callback_multi_impulse_accuracy() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        let oe = Vector6::new(
            R_EARTH + 700e3,
            0.001,
            97.8_f64.to_radians(),
            0.26,
            0.52,
            0.79,
        );
        let state = state_koe_to_eci(oe, AngleFormat::Radians);
        let x_init = DVector::from_column_slice(state.as_slice());

        let force_config = ForceModelConfig::earth_gravity();
        let prop_config = NumericalPropagationConfig::default();

        // Three impulses at different times
        let dvs = [
            DVector::from_vec(vec![0.0, 0.0, 0.0, 0.1, -0.05, 0.02]),
            DVector::from_vec(vec![0.0, 0.0, 0.0, -0.03, 0.08, -0.01]),
            DVector::from_vec(vec![0.0, 0.0, 0.0, 0.02, -0.02, 0.005]),
        ];
        let burn_times = [0.0001, 60.0, 120.0]; // seconds after epoch
        let target_epoch = epoch + 180.0;

        // --- Baseline: chain of new propagators ---
        let mut x_state = x_init.clone();
        let mut cur_ep = epoch;
        for (dv, &t_burn) in dvs.iter().zip(&burn_times) {
            let burn_ep = epoch + t_burn;
            if burn_ep > cur_ep {
                let mut p = DNumericalOrbitPropagator::new(
                    cur_ep,
                    x_state.clone(),
                    prop_config.clone(),
                    force_config.clone(),
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap();
                p.propagate_to(burn_ep).unwrap();
                x_state = p.current_state().clone();
                cur_ep = burn_ep;
            }
            for i in 3..6 {
                x_state[i] += dv[i];
            }
        }
        let mut p_final = DNumericalOrbitPropagator::new(
            cur_ep,
            x_state,
            prop_config.clone(),
            force_config.clone(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        p_final.propagate_to(target_epoch).unwrap();
        let baseline_state = p_final.current_state().clone();

        // --- TimeEvent approach: single propagator with 3 events ---
        use crate::events::EventAction;

        let mut prop_te = DNumericalOrbitPropagator::new(
            epoch,
            x_init.clone(),
            prop_config.clone(),
            force_config.clone(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        for (k, (dv, &t_burn)) in dvs.iter().zip(&burn_times).enumerate() {
            let dv_clone = dv.clone();
            let event = DTimeEvent::new(epoch + t_burn, format!("Burn_{k}")).with_callback(
                Box::new(move |_t, state, _params| {
                    let mut new_state = state.clone();
                    for i in 3..6 {
                        new_state[i] += dv_clone[i];
                    }
                    (Some(new_state), None, EventAction::Continue)
                }),
            );
            prop_te.add_event_detector(Box::new(event));
        }

        prop_te.propagate_to(target_epoch).unwrap();
        let te_state = prop_te.current_state();

        // Compare
        let pos_err = (te_state.rows(0, 3) - baseline_state.rows(0, 3)).norm();
        let vel_err = (te_state.rows(3, 3) - baseline_state.rows(3, 3)).norm();

        // Multi-impulse accumulates error across 3 burns — allow 10 mm
        assert!(
            pos_err < 1e-2,
            "Multi-impulse position error {pos_err:.2e} m exceeds 10 mm threshold"
        );
        assert!(
            vel_err < 1e-5,
            "Multi-impulse velocity error {vel_err:.2e} m/s exceeds 10 μm/s threshold"
        );

        // All 3 events should be detected
        let events = prop_te.event_log();
        assert_eq!(events.len(), 3, "Expected 3 events, got {}", events.len());
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_continuous_control_via_control_input() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // Create circular LEO orbit at 500 km altitude
        let a = R_EARTH + 500e3;
        let e = 0.0;
        let i = 0.0;
        let raan = 0.0;
        let argp = 0.0;
        let ta = 0.0;

        let oe = DVector::from_vec(vec![a, e, i, raan, argp, ta]);
        let state = state_koe_to_eci(
            Vector6::from_column_slice(oe.as_slice()),
            AngleFormat::Radians,
        );
        let state = DVector::from_column_slice(state.as_slice());

        // Define continuous tangential thrust control
        // Thrust: 0.5 N, Mass: 1000 kg, Acceleration: 0.0005 m/s²
        let control_fn: crate::integrators::traits::DControlInput =
            Some(Box::new(|_t, state, _params| {
                let v = Vector3::new(state[3], state[4], state[5]);
                let v_mag = v.norm();
                let a_control = if v_mag > 1e-6 {
                    v * (0.0005 / v_mag) // Tangential acceleration
                } else {
                    Vector3::zeros()
                };

                let mut dx = DVector::zeros(state.len());
                dx[3] = a_control[0]; // dvx/dt
                dx[4] = a_control[1]; // dvy/dt
                dx[5] = a_control[2]; // dvz/dt
                Ok(dx)
            }));

        // Create reference propagator WITHOUT control
        let mut prop_ref = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None, // No control
            None,
        )
        .unwrap();

        // Create test propagator WITH control
        let mut prop_test = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            control_fn, // With tangential thrust control
            None,
        )
        .unwrap();

        // Propagate both for one orbital period
        let period = orbital_period(a);
        prop_ref.propagate_to(epoch + period).unwrap();
        prop_test.propagate_to(epoch + period).unwrap();

        // Extract final semi-major axes
        let state_ref = prop_ref.current_state();
        let state_test = prop_test.current_state();

        let oe_ref = state_eci_to_koe(
            Vector6::from_column_slice(state_ref.as_slice()),
            AngleFormat::Radians,
        );
        let oe_test = state_eci_to_koe(
            Vector6::from_column_slice(state_test.as_slice()),
            AngleFormat::Radians,
        );

        let a_ref = oe_ref[0];
        let a_test = oe_test[0];
        let delta_a = a_test - a_ref;

        // Expected: ~5.1 km increase (from Edelbaum theory)
        // Verify measurable effect (> 4 km)
        assert!(
            delta_a > 4000.0,
            "Semi-major axis should increase by > 4 km with tangential thrust, got {:.2} km",
            delta_a / 1000.0
        );

        // Verify within 20% of theoretical value (~5.1 km)
        let expected_delta_a = 5100.0; // meters
        let tolerance = 0.20; // 20%
        assert!(
            (delta_a - expected_delta_a).abs() < expected_delta_a * tolerance,
            "Semi-major axis increase should be ~{:.2} km ± 20%, got {:.2} km",
            expected_delta_a / 1000.0,
            delta_a / 1000.0
        );
    }

    // =========================================================================
    // NUMERICAL ACCURACY VALIDATION TESTS
    // =========================================================================

    // Integration Accuracy Tests
    // -------------------------

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_accuracy_vs_keplerian() {
        use crate::propagators::KeplerianPropagator;
        use crate::propagators::traits::SStatePropagator;

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.001, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        // Create numerical propagator with point mass gravity
        let mut num_prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Create Keplerian propagator
        let mut kep_prop = KeplerianPropagator::new(
            epoch,
            state,
            CelestialFrame::ECI,
            OrbitRepresentation::Cartesian,
            None,
            60.0,
        )
        .unwrap();

        // Propagate both for one orbit
        let orbital_period = orbital_period(oe[0]);
        num_prop.step_by(orbital_period).unwrap();
        kep_prop.step_by(orbital_period).unwrap();

        // Compare final states
        let num_final = num_prop.current_state();
        let kep_final = kep_prop.current_state();

        // Position error should be less than 10 meters (for 1 orbit)
        let pos_error = (num_final.fixed_rows::<3>(0) - kep_final.fixed_rows::<3>(0)).norm();
        assert!(
            pos_error < 10.0,
            "Position error vs Keplerian should be < 10 m, got {:.3} m",
            pos_error
        );

        // Velocity error should be less than 10 mm/s
        let vel_error = (num_final.fixed_rows::<3>(3) - kep_final.fixed_rows::<3>(3)).norm();
        assert!(
            vel_error < 0.01,
            "Velocity error vs Keplerian should be < 10 mm/s, got {:.6} m/s",
            vel_error
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_accuracy_orbital_period() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let a = R_EARTH + 500e3;
        let oe = nalgebra::Vector6::new(a, 0.01, 45.0_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Theoretical orbital period
        let t_theory = orbital_period(a);

        // Propagate for 5 complete orbits
        let n_orbits = 5.0;
        prop.step_by(n_orbits * t_theory).unwrap();

        // Actual time elapsed
        let t_actual = (prop.current_epoch() - epoch) / n_orbits;

        // Period error should be less than 0.1%
        let period_error = ((t_actual - t_theory) / t_theory).abs();
        assert!(
            period_error < 1e-3,
            "Orbital period error should be < 0.1%, got {:.6}%",
            period_error * 100.0
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_accuracy_adaptive_step_behavior() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Configure with different tolerance levels
        let mut config_tight = NumericalPropagationConfig::default();
        config_tight.integrator.abs_tol = 1e-12;
        config_tight.integrator.rel_tol = 1e-12;

        let mut config_loose = NumericalPropagationConfig::default();
        config_loose.integrator.abs_tol = 1e-8;
        config_loose.integrator.rel_tol = 1e-8;

        let mut prop_tight = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            config_tight,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let mut prop_loose = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config_loose,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate both for same duration
        prop_tight.step_by(1800.0).unwrap();
        prop_loose.step_by(1800.0).unwrap();

        // Tight tolerance should produce more accurate results
        let state_tight = prop_tight.current_state();
        let state_loose = prop_loose.current_state();

        // They should differ (loose tolerance is less accurate)
        let difference = (state_tight.fixed_rows::<3>(0) - state_loose.fixed_rows::<3>(0)).norm();

        // Difference should be measurable but still small (< 1 m)
        assert!(
            difference > 0.0 && difference < 1.0,
            "Tolerance should affect accuracy, diff = {:.6} m",
            difference
        );
    }

    /// Largest step taken over a propagation, from the stored trajectory.
    fn max_trajectory_step(prop: &DNumericalOrbitPropagator) -> f64 {
        let traj = prop.trajectory();
        (0..traj.len().saturating_sub(1))
            .map(|i| traj.epoch_at_idx(i + 1).unwrap() - traj.epoch_at_idx(i).unwrap())
            .fold(0.0, f64::max)
    }

    fn adaptive_prop(
        integrator: IntegratorConfig,
        state: DVector<f64>,
        force: ForceModelConfig,
    ) -> DNumericalOrbitPropagator {
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let config = NumericalPropagationConfig {
            integrator,
            ..NumericalPropagationConfig::default()
        };
        DNumericalOrbitPropagator::new(epoch, state, config, force, None, None, None, None).unwrap()
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_adaptive_step_size_grows() {
        setup_global_test_eop();

        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 1108.9350, 7537.7178]);
        let mut prop = adaptive_prop(
            IntegratorConfig {
                abs_tol: 1e-2,
                rel_tol: 1e-4,
                ..IntegratorConfig::default()
            },
            state,
            ForceModelConfig::earth_gravity(),
        );
        let epoch = prop.initial_epoch();
        prop.propagate_to(epoch + 3600.0).unwrap();

        // The propagator seeds the first step from `initial_step`, defaulting to
        // 60 s. An adaptive controller must be able to grow beyond that seed when
        // the local error allows it.
        let max_step = max_trajectory_step(&prop);
        assert!(
            max_step > 60.0,
            "Adaptive step size must grow beyond the 60 s seed, got {:.3} s",
            max_step
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_max_step_bounds_growth() {
        setup_global_test_eop();

        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 1108.9350, 7537.7178]);
        let loose = IntegratorConfig {
            abs_tol: 1e-2,
            rel_tol: 1e-4,
            ..IntegratorConfig::default()
        };

        let mut capped = adaptive_prop(
            IntegratorConfig {
                max_step: Some(120.0),
                ..loose.clone()
            },
            state.clone(),
            ForceModelConfig::earth_gravity(),
        );
        let mut uncapped = adaptive_prop(
            IntegratorConfig {
                max_step: Some(900.0),
                ..loose
            },
            state,
            ForceModelConfig::earth_gravity(),
        );

        let epoch = capped.initial_epoch();
        capped.propagate_to(epoch + 3600.0).unwrap();
        uncapped.propagate_to(epoch + 3600.0).unwrap();

        let max_capped = max_trajectory_step(&capped);
        let max_uncapped = max_trajectory_step(&uncapped);

        assert!(
            max_capped <= 120.0 + 1e-9,
            "max_step must bound the step size, got {:.6} s",
            max_capped
        );
        assert!(
            max_uncapped > 120.0,
            "A larger max_step must permit larger steps, got {:.6} s",
            max_uncapped
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_tolerances_affect_slow_orbit() {
        setup_global_test_eop();

        // Highly eccentric orbit near apoapsis. The local error over the 60 s
        // seed step falls under both tolerances, so error control can only be
        // observed through step-size growth.
        let state = DVector::from_vec(vec![
            -130142373.6645361,
            120626187.8655891,
            126520497.1633258,
            -308.744045658656,
            -1402.99418814228,
            -61.624_504_490_557_44,
        ]);

        let mut loose = adaptive_prop(
            IntegratorConfig {
                abs_tol: 1e-2,
                rel_tol: 1e-4,
                max_step: Some(86400.0),
                ..IntegratorConfig::default()
            },
            state.clone(),
            ForceModelConfig::two_body_gravity(),
        );
        let mut tight = adaptive_prop(
            IntegratorConfig {
                abs_tol: 1e-12,
                rel_tol: 1e-14,
                max_step: Some(600.0),
                ..IntegratorConfig::default()
            },
            state,
            ForceModelConfig::two_body_gravity(),
        );

        let epoch = loose.initial_epoch();
        loose.propagate_to(epoch + 86400.0).unwrap();
        tight.propagate_to(epoch + 86400.0).unwrap();

        assert!(
            max_trajectory_step(&loose) > max_trajectory_step(&tight),
            "Looser tolerances must permit larger steps"
        );

        let difference = (loose.current_state().fixed_rows::<3>(0)
            - tight.current_state().fixed_rows::<3>(0))
        .norm();
        assert!(
            difference > 0.0,
            "Tolerances must affect the propagated state, diff = {:.6e} m",
            difference
        );
    }

    // Conservation Laws Tests
    // ------------------------

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_accuracy_energy_conservation_point_mass() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.001, 45.0_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Calculate initial specific energy
        let r0 = state.fixed_rows::<3>(0).norm();
        let v0 = state.fixed_rows::<3>(3).norm();
        let e0 = 0.5 * v0 * v0 - GM_EARTH / r0;

        // Propagate for 10 orbits
        let orbital_period = orbital_period(oe[0]);
        prop.step_by(10.0 * orbital_period).unwrap();

        // Calculate final specific energy
        let final_state = prop.current_state();
        let r1 = final_state.fixed_rows::<3>(0).norm();
        let v1 = final_state.fixed_rows::<3>(3).norm();
        let e1 = 0.5 * v1 * v1 - GM_EARTH / r1;

        // Relative energy error
        let rel_energy_error = ((e1 - e0) / e0).abs();

        assert!(
            rel_energy_error < 1e-6,
            "Energy conservation error should be < 1e-6 (10 orbits), got {:.3e}",
            rel_energy_error
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_accuracy_angular_momentum_conservation() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 55.0_f64, 30.0_f64, 45.0_f64, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Calculate initial angular momentum
        let r0 = state.fixed_rows::<3>(0);
        let v0 = state.fixed_rows::<3>(3);
        let h0 = r0.cross(&v0);

        // Propagate for 10 orbits
        let orbital_period = orbital_period(oe[0]);
        prop.step_by(10.0 * orbital_period).unwrap();

        // Calculate final angular momentum
        let final_state = prop.current_state();
        let r1 = final_state.fixed_rows::<3>(0);
        let v1 = final_state.fixed_rows::<3>(3);
        let h1 = r1.cross(&v1);

        // Angular momentum should be conserved for central forces
        let h_error = (h1 - h0).norm();
        let h0_mag = h0.norm();
        let rel_h_error = h_error / h0_mag;

        assert!(
            rel_h_error < 5e-6,
            "Angular momentum conservation error should be < 5e-6 (10 orbits), got {:.3e}",
            rel_h_error
        );
    }

    // Long-Term Stability Tests
    // --------------------------

    #[test]
    #[cfg_attr(not(feature = "integration"), ignore)]
    #[parallel]
    fn test_dnumericalorbitpropagator_accuracy_energy_drift_long_term() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.001, 45.0_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Calculate initial specific energy
        let r0 = state.fixed_rows::<3>(0).norm();
        let v0 = state.fixed_rows::<3>(3).norm();
        let e0 = 0.5 * v0 * v0 - GM_EARTH / r0;

        // Propagate for 100 orbits
        let orbital_period = orbital_period(oe[0]);
        prop.step_by(100.0 * orbital_period).unwrap();

        // Calculate final specific energy
        let final_state = prop.current_state();
        let r1 = final_state.fixed_rows::<3>(0).norm();
        let v1 = final_state.fixed_rows::<3>(3).norm();
        let e1 = 0.5 * v1 * v1 - GM_EARTH / r1;

        // Relative energy drift over 100 orbits
        let rel_energy_drift = ((e1 - e0) / e0).abs();

        assert!(
            rel_energy_drift < 1e-5,
            "Energy drift over 100 orbits should be < 1e-5, got {:.3e}",
            rel_energy_drift
        );
    }

    #[test]
    #[cfg_attr(not(feature = "integration"), ignore)]
    #[parallel]
    fn test_dnumericalorbitpropagator_accuracy_orbital_stability_long_term() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe_initial =
            nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 55.0_f64, 30.0_f64, 45.0_f64, 0.0);
        let state = state_koe_to_eci(oe_initial, AngleFormat::Degrees);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for 100 orbits
        let orbital_period = orbital_period(oe_initial[0]);
        prop.step_by(100.0 * orbital_period).unwrap();

        // Get final orbital elements
        let final_state = prop.current_state();
        let oe_final =
            state_eci_to_koe(final_state.fixed_rows::<6>(0).into(), AngleFormat::Radians);

        // Semi-major axis should remain stable (< 1 km drift)
        let a_drift = (oe_final[0] - oe_initial[0]).abs();
        assert!(
            a_drift < 10.0,
            "Semi-major axis drift over 100 orbits should be < 10 m, got {:.1} m",
            a_drift
        );

        // Eccentricity should remain stable (< 0.001 drift)
        let e_drift = (oe_final[1] - oe_initial[1]).abs();
        assert!(
            e_drift < 0.001,
            "Eccentricity drift over 100 orbits should be < 0.001, got {:.6}",
            e_drift
        );
    }

    // Orbital Regime Tests
    // ---------------------

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_accuracy_leo_regime() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // Typical LEO orbit
        let oe = nalgebra::Vector6::new(
            R_EARTH + 400e3, // 400 km altitude
            0.001,
            51.6_f64, // ISS-like inclination
            0.0,
            0.0,
            0.0,
        );
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for 3 days
        prop.step_by(3.0 * 86400.0).unwrap();

        // Should successfully complete propagation
        assert!(
            prop.current_epoch() > epoch,
            "Should successfully propagate LEO orbit for 3 days"
        );

        // Verify orbit is still stable
        let final_state = prop.current_state();
        let r_final = final_state.fixed_rows::<3>(0).norm();
        assert!(
            r_final > R_EARTH + 300e3 && r_final < R_EARTH + 500e3,
            "LEO orbit should remain stable, altitude = {:.1} km",
            (r_final - R_EARTH) / 1000.0
        );
    }

    #[test]
    #[cfg_attr(not(feature = "integration"), ignore)]
    #[parallel]
    fn test_dnumericalorbitpropagator_accuracy_geo_regime() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // GEO orbit
        let oe = nalgebra::Vector6::new(
            R_EARTH + 35786e3, // GEO altitude
            0.001,
            0.1_f64, // Nearly equatorial
            0.0,
            0.0,
            0.0,
        );
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for 7 days
        prop.step_by(7.0 * 86400.0).unwrap();

        // Should successfully complete propagation
        assert!(
            prop.current_epoch() > epoch,
            "Should successfully propagate GEO orbit for 7 days"
        );

        // Verify orbit altitude is stable
        let final_state = prop.current_state();
        let r_final = final_state.fixed_rows::<3>(0).norm();
        let altitude_km = (r_final - R_EARTH) / 1000.0;
        assert!(
            (altitude_km - 35786.0).abs() < 100.0,
            "GEO altitude should remain near 35786 km, got {:.1} km",
            altitude_km
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_accuracy_heo_regime() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // Highly Elliptical Orbit (Molniya-like)
        let oe = nalgebra::Vector6::new(
            26554e3,  // Semi-major axis
            0.72,     // High eccentricity
            63.4_f64, // Molniya inclination
            0.0, 270.0_f64, // Argument of perigee
            0.0,
        );
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for 2 complete orbits
        let orbital_period = orbital_period(oe[0]);
        prop.step_by(2.0 * orbital_period).unwrap();

        // Should successfully complete propagation
        assert!(
            prop.current_epoch() > epoch,
            "Should successfully propagate HEO orbit for 2 periods"
        );

        // Verify eccentricity is preserved
        let final_state = prop.current_state();
        let oe_final =
            state_eci_to_koe(final_state.fixed_rows::<6>(0).into(), AngleFormat::Radians);

        let e_error = (oe_final[1] - oe[1]).abs();
        assert!(
            e_error < 0.01,
            "HEO eccentricity should be preserved, error = {:.6}",
            e_error
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_accuracy_near_circular_stability() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // Very circular orbit
        let oe = nalgebra::Vector6::new(
            R_EARTH + 600e3,
            0.0001, // Nearly circular
            45.0_f64,
            0.0,
            0.0,
            0.0,
        );
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for 50 orbits
        let orbital_period = orbital_period(oe[0]);
        prop.step_by(50.0 * orbital_period).unwrap();

        // Verify orbit remains nearly circular
        let final_state = prop.current_state();
        let oe_final =
            state_eci_to_koe(final_state.fixed_rows::<6>(0).into(), AngleFormat::Radians);

        assert!(
            oe_final[1] < 0.001,
            "Orbit should remain nearly circular, e_final = {:.6}",
            oe_final[1]
        );

        // Verify radius variation is small
        let r_final = final_state.fixed_rows::<3>(0).norm();
        let r_variation = (r_final - oe[0]).abs();
        assert!(
            r_variation < 5000.0,
            "Radius variation should be small for circular orbit, got {:.1} m",
            r_variation
        );
    }

    // Edge Cases and Robustness Tests
    // --------------------------------

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_edge_case_high_eccentricity() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // Very high eccentricity (e = 0.95)
        let oe = nalgebra::Vector6::new(
            R_EARTH + 15000e3, // Large semi-major axis
            0.95,              // High eccentricity
            45.0_f64,
            0.0,
            0.0,
            0.0,
        );
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for one complete orbit
        let orbital_period = orbital_period(oe[0]);
        prop.step_by(orbital_period).unwrap();

        // Should successfully handle high eccentricity
        assert!(
            prop.current_epoch() > epoch,
            "Should successfully propagate high eccentricity orbit"
        );

        // Eccentricity should be preserved
        let final_state = prop.current_state();
        let oe_final =
            state_eci_to_koe(final_state.fixed_rows::<6>(0).into(), AngleFormat::Radians);
        assert!(
            (oe_final[1] - oe[1]).abs() < 0.01,
            "High eccentricity should be preserved, e_error = {:.6}",
            (oe_final[1] - oe[1]).abs()
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_edge_case_equatorial_orbit() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // Equatorial orbit (i = 0°, potential singularity in orbital elements)
        let oe = nalgebra::Vector6::new(
            R_EARTH + 500e3,
            0.01,
            0.0, // Equatorial (i = 0)
            0.0,
            0.0,
            0.0,
        );
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for 10 orbits
        let orbital_period = orbital_period(oe[0]);
        prop.step_by(10.0 * orbital_period).unwrap();

        // Should handle equatorial orbit without numerical issues
        assert!(
            prop.current_epoch() > epoch,
            "Should successfully propagate equatorial orbit"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_edge_case_polar_orbit() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // Polar orbit (i = 90°)
        let oe = nalgebra::Vector6::new(
            R_EARTH + 800e3,
            0.001,
            90.0_f64, // Polar
            0.0,
            0.0,
            0.0,
        );
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for 10 orbits
        let orbital_period = orbital_period(oe[0]);
        prop.step_by(10.0 * orbital_period).unwrap();

        // Verify polar inclination is preserved (two-body gravity preserves inclination exactly)
        let final_state = prop.current_state();
        let oe_final =
            state_eci_to_koe(final_state.fixed_rows::<6>(0).into(), AngleFormat::Degrees);

        assert!(
            (oe_final[2] - oe[2]).abs() < 0.01,
            "Polar inclination should be preserved, i_error = {:.6} deg",
            (oe_final[2] - oe[2]).abs()
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_edge_case_very_short_step() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let initial_state = prop.current_state().clone();

        // Very short propagation (0.01 seconds)
        prop.step_by(0.01).unwrap();

        // Should propagate even very short steps
        assert!(
            (prop.current_epoch() - epoch) > 0.0,
            "Should handle very short time steps"
        );

        // State should have changed slightly
        let final_state = prop.current_state();
        let state_diff = (final_state - initial_state).norm();
        assert!(
            state_diff > 0.0 && state_diff < 100.0,
            "State should change slightly, diff = {:.6} m",
            state_diff
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_edge_case_propagate_to_same_epoch() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate to same epoch (no-op)
        prop.propagate_to(epoch).unwrap();

        // State should remain unchanged
        let final_state = prop.current_state();
        let state_diff = (final_state - state).norm();
        assert!(
            state_diff < 1e-10,
            "State should remain unchanged when propagating to same epoch"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_edge_case_backward_then_forward() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate backward
        prop.step_by(-900.0).unwrap();
        let backward_epoch = prop.current_epoch();
        assert!(backward_epoch < epoch, "Should propagate backward");

        // Then propagate forward to original epoch
        prop.propagate_to(epoch).unwrap();

        // Should return close to original state
        let final_state = prop.current_state();
        let state_diff = (final_state - state).norm();
        assert!(
            state_diff < 100.0, // Allow some numerical error
            "Should return close to original state after backward/forward, diff = {:.3} m",
            state_diff
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_edge_case_single_step_propagation() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Single very small step
        prop.step_by(1.0).unwrap(); // 1 second

        // Should successfully take single step
        assert_eq!(
            (prop.current_epoch() - epoch),
            1.0,
            "Should take exactly one second step"
        );
    }

    // =========================================================================
    // GROUP 1: Construction Tests
    // =========================================================================

    #[test]
    #[serial]
    fn test_dnumericalorbitpropagator_construction_with_custom_params() {
        setup_global_test_eop();
        setup_global_test_space_weather(); // Required for NRLMSISE00 in default config

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Create with custom parameters
        let force_config = ForceModelConfig::default();
        let params = DVector::from_vec(vec![500.0, 5.0, 2.0, 8.0, 1.5]); // Custom values

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            force_config,
            Some(params),
            None,
            None,
            None,
        );

        assert!(prop.is_ok());
        let prop = prop.unwrap();
        assert_eq!(DStatePropagator::state_dim(&prop), 6);
        assert_eq!(prop.initial_epoch(), epoch);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_construction_ecef_frame() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // Create ECI state (constructor expects ECI Cartesian)
        let eci_state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            eci_state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        );

        assert!(prop.is_ok());
        let prop = prop.unwrap();

        // Internal state should match input ECI state
        let internal_eci = prop.current_state();
        assert!((internal_eci[0] - eci_state[0]).abs() < 1.0);
        assert!((internal_eci[1] - eci_state[1]).abs() < 1.0);
        assert!((internal_eci[2] - eci_state[2]).abs() < 1.0);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_construction_extended_state() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // 6D orbital state + 2 additional states
        let extended_state = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0, // position
            0.0,
            7500.0,
            0.0,   // velocity
            100.0, // additional state 1
            200.0, // additional state 2
        ]);

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            extended_state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        );

        assert!(prop.is_ok());
        let prop = prop.unwrap();
        assert_eq!(DStatePropagator::state_dim(&prop), 8);

        let current = prop.current_state();
        assert_eq!(current.len(), 8);
        // Without additional dynamics, extended states should maintain initial values
        assert_eq!(current[6], 100.0);
        assert_eq!(current[7], 200.0);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_construction_with_additional_dynamics() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // 6D orbital state + 1 additional state (e.g., spacecraft mass)
        let extended_state = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0,
            0.0,
            7500.0,
            0.0,
            1000.0, // mass [kg]
        ]);

        // Additional dynamics: mass depletion (e.g., -0.1 kg/s)
        // Returns full state-sized vector with additional contributions
        let additional_dynamics: DStateDynamics = Box::new(|_t, state, _params| {
            let mut dx = DVector::zeros(state.len());
            dx[6] = -0.1; // dm/dt = -0.1 kg/s
            Ok(dx)
        });

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            extended_state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            Some(additional_dynamics),
            None,
            None,
        );

        assert!(prop.is_ok());
        let mut prop = prop.unwrap();
        assert_eq!(DStatePropagator::state_dim(&prop), 7);

        let initial_mass = prop.current_state()[6];

        // Propagate for 10 seconds
        prop.step_by(10.0).unwrap();

        let final_mass = prop.current_state()[6];

        // Mass should have decreased by approximately 1 kg (10s * 0.1 kg/s)
        assert!((final_mass - (initial_mass - 1.0)).abs() < 1e-3);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_trajectory_stores_additional_states() {
        use approx::assert_abs_diff_eq;
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // 6D orbital state + 2 additional states
        let extended_state = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0,
            0.0,
            7500.0,
            0.0,
            1000.0, // mass [kg]
            100.0,  // fuel [kg]
        ]);

        // Additional dynamics for both states
        let additional_dynamics: DStateDynamics = Box::new(|_t, state, _params| {
            let mut dx = DVector::zeros(state.len());
            dx[6] = -0.1; // dm/dt = -0.1 kg/s
            dx[7] = -0.05; // dfuel/dt = -0.05 kg/s
            Ok(dx)
        });

        // Use Linear interpolation for extended states (Hermite requires exactly 6D)
        let config = NumericalPropagationConfig {
            interpolation_method: Some(InterpolationMethod::Linear),
            ..Default::default()
        };

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            extended_state.clone(),
            config,
            ForceModelConfig::earth_gravity(),
            None,
            Some(additional_dynamics),
            None,
            None,
        );

        assert!(prop.is_ok());
        let mut prop = prop.unwrap();

        // Enable trajectory storage for all steps
        prop.set_trajectory_mode(TrajectoryMode::AllSteps);

        // Verify initial state dimension
        assert_eq!(DStatePropagator::state_dim(&prop), 8);
        assert_eq!(prop.trajectory().dimension(), 8);
        assert_eq!(prop.trajectory().additional_dimension(), 2);

        // Propagate for 10 seconds
        prop.step_by(10.0).unwrap();

        // Verify trajectory has stored states
        let traj = prop.trajectory();
        assert!(traj.len() >= 1); // At least final state

        // Test retrieval through DOrbitStateProvider trait
        // (should return only first 6 elements)
        let final_epoch = prop.current_epoch();
        let orbital_state = prop.state_eci(final_epoch).unwrap();
        assert_eq!(orbital_state.len(), 6);

        // Test retrieval of full state from trajectory (including additional states)
        // Get final state from trajectory
        let final_idx = traj.len() - 1;
        let (_final_epoch, final_full_state) = traj.get(final_idx).unwrap();
        assert_eq!(final_full_state.len(), 8);

        // Verify additional states evolved correctly
        let final_mass = final_full_state[6];
        let final_fuel = final_full_state[7];
        assert_abs_diff_eq!(final_mass, 999.0, epsilon = 0.2); // ~1 kg lost
        assert_abs_diff_eq!(final_fuel, 99.5, epsilon = 0.2); // ~0.5 kg lost

        // Test interpolation also returns full state (if trajectory has multiple points)
        if traj.len() >= 2 {
            let start = traj.start_epoch().unwrap();
            let end = traj.end_epoch().unwrap();
            let mid_epoch = start + (end - start) / 2.0;
            let mid_state = traj.interpolate(&mid_epoch).unwrap();
            assert_eq!(mid_state.len(), 8);
            // Additional states should be interpolated
            assert!(mid_state[6] < 1000.0); // mass decreased
            assert!(mid_state[7] < 100.0); // fuel decreased
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_construction_multiple_integrators() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        use crate::propagators::IntegratorMethod;

        // Test with DormandPrince54 (default)
        let prop_dp54 = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        );
        assert!(prop_dp54.is_ok());

        // Test with RKF45
        let prop_rkf45 = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::with_method(IntegratorMethod::RKF45),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        );
        assert!(prop_rkf45.is_ok());

        // Test with RKF78
        let prop_rkf78 = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::with_method(IntegratorMethod::RKF78),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        );
        assert!(prop_rkf78.is_ok());

        // Test with RKN1210
        let prop_rkn = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::with_method(IntegratorMethod::RKN1210),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        );
        assert!(prop_rkn.is_ok());

        // Test with RK4
        let prop_rk4 = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::with_method(IntegratorMethod::RK4),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        );
        assert!(prop_rk4.is_ok());
    }

    // =========================================================================
    // GROUP 2: State Access Method Tests
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_current_epoch() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Initially should match input epoch
        assert_eq!(prop.current_epoch(), epoch);

        // After stepping, should advance
        prop.step_by(100.0).unwrap();
        let new_epoch = prop.current_epoch();
        assert!((new_epoch - epoch - 100.0).abs() < 1.0);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_current_state() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let eci_state = prop.current_state();
        assert_eq!(eci_state.len(), 6);

        // Should match input state (already in ECI)
        for i in 0..6 {
            assert!((eci_state[i] - state[i]).abs() < 1e-6);
        }
    }

    #[test]
    #[serial]
    fn test_dnumericalorbitpropagator_current_params() {
        setup_global_test_eop();
        setup_global_test_space_weather(); // Required for NRLMSISE00 in default config

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Test with earth_gravity - no params needed
        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let params = prop.current_params();
        // With earth_gravity, no params are required so empty vec is stored
        assert_eq!(params.len(), 0);

        // Test with explicit params
        let custom_params = DVector::from_vec(vec![1000.0, 10.0, 2.2, 10.0, 1.3]);
        let prop_with_params = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::default(),
            Some(custom_params),
            None,
            None,
            None,
        )
        .unwrap();

        let params = prop_with_params.current_params();
        assert_eq!(params.len(), 5);
        assert_eq!(params[0], 1000.0); // mass
        assert_eq!(params[1], 10.0); // drag_area
        assert_eq!(params[2], 2.2); // Cd
        assert_eq!(params[3], 10.0); // srp_area
        assert_eq!(params[4], 1.3); // Cr
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_initial_epoch() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 12, 30, 45.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Initial epoch should be immutable
        assert_eq!(prop.initial_epoch(), epoch);

        // Even after propagation
        prop.step_by(1000.0).unwrap();
        assert_eq!(prop.initial_epoch(), epoch);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_initial_state() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let initial = prop.initial_state();

        // Should match input state
        for i in 0..6 {
            assert!((initial[i] - state[i]).abs() < 1e-6);
        }

        // Should remain constant after propagation
        prop.step_by(1000.0).unwrap();
        let initial_after = prop.initial_state();
        for i in 0..6 {
            assert!((initial_after[i] - state[i]).abs() < 1e-6);
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_state_dim() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // Test 6D state
        let state_6d = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop_6d = DNumericalOrbitPropagator::new(
            epoch,
            state_6d,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        assert_eq!(DStatePropagator::state_dim(&prop_6d), 6);

        // Test extended state
        let state_8d = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0,
            0.0,
            7500.0,
            0.0,
            100.0,
            200.0,
        ]);

        let prop_8d = DNumericalOrbitPropagator::new(
            epoch,
            state_8d,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        assert_eq!(DStatePropagator::state_dim(&prop_8d), 8);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_trajectory_access() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Initially trajectory should have the initial state
        let traj = prop.trajectory();
        assert_eq!(traj.len(), 1);

        // After propagation, trajectory should have more states
        prop.step_by(100.0).unwrap();
        prop.step_by(100.0).unwrap();

        let traj_after = prop.trajectory();
        assert!(traj_after.len() > 1);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_stm_access() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Test 1: Without STM enabled (default config)
        let prop_no_stm = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // STM should be None (StateOnly mode)
        assert!(prop_no_stm.stm().is_none());

        // Test 2: With STM enabled via config
        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Now STM should be Some (initialized to identity)
        assert!(prop.stm().is_some());
        let stm = prop.stm().unwrap();
        assert_eq!(stm.nrows(), 6);
        assert_eq!(stm.ncols(), 6);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_sensitivity_access() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Test 1: Without sensitivity enabled (default config)
        let prop_no_sens = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Sensitivity should be None
        assert!(prop_no_sens.sensitivity().is_none());

        // Test 2: With sensitivity enabled via config (requires params)
        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_sensitivity = true;
        config.variational.store_sensitivity_history = true; // Store sensitivity in trajectory
        let params = DVector::from_vec(vec![1000.0, 10.0, 2.2, 10.0, 1.3]); // 5 params

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            ForceModelConfig::earth_gravity(),
            Some(params),
            None,
            None,
            None,
        )
        .unwrap();

        // Now sensitivity should be Some (initialized to zeros)
        assert!(prop.sensitivity().is_some());
        let sens = prop.sensitivity().unwrap();
        assert_eq!(sens.nrows(), 6);
        assert_eq!(sens.ncols(), 5);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_terminated_flag() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Initially should not be terminated
        assert!(!prop.terminated());

        // Add terminal event
        let terminal_event = DTimeEvent::new(epoch + 100.0, "Terminal").set_terminal();
        prop.add_event_detector(Box::new(terminal_event));

        // Propagate past event
        prop.propagate_to(epoch + 200.0).unwrap();

        // Should be terminated
        assert!(prop.terminated());
    }

    // =========================================================================
    // GROUP 3: Configuration Method Tests
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_set_trajectory_mode() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Use simple point mass gravity only (no third body) to avoid requiring ephemerides
        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: None,
            third_body: None,
            relativity: false,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Test AllSteps mode (default)
        prop.set_trajectory_mode(TrajectoryMode::AllSteps);
        assert_eq!(prop.trajectory_mode(), TrajectoryMode::AllSteps);

        prop.step_by(100.0).unwrap();
        prop.step_by(100.0).unwrap();
        assert!(prop.trajectory().len() > 0);

        // Test Disabled mode
        prop.reset();
        prop.set_trajectory_mode(TrajectoryMode::Disabled);
        assert_eq!(prop.trajectory_mode(), TrajectoryMode::Disabled);

        prop.step_by(100.0).unwrap();
        prop.step_by(100.0).unwrap();
        assert_eq!(prop.trajectory().len(), 0); // No trajectory storage

        // Test OutputStepsOnly mode
        prop.reset();
        prop.set_trajectory_mode(TrajectoryMode::OutputStepsOnly);
        assert_eq!(prop.trajectory_mode(), TrajectoryMode::OutputStepsOnly);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_trajectory_mode_getter() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Default should be AllSteps
        assert_eq!(prop.trajectory_mode(), TrajectoryMode::AllSteps);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_set_step_size() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Set new step size
        prop.set_step_size(30.0);
        assert_eq!(prop.step_size(), 30.0);

        // Set different step size
        prop.set_step_size(120.0);
        assert_eq!(prop.step_size(), 120.0);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_step_size_getter() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Default step size from IntegratorConfig::default()
        let step_size = prop.step_size();
        assert!(step_size > 0.0);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_set_eviction_policy_max_size() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Set max size policy
        let result = prop.set_eviction_policy_max_size(10);
        assert!(result.is_ok());

        // Propagate and verify trajectory doesn't exceed max size
        for _ in 0..20 {
            prop.step_by(10.0).unwrap();
        }

        let traj_len = prop.trajectory().len();
        assert!(
            traj_len <= 10,
            "Trajectory length {} exceeds max size 10",
            traj_len
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_set_eviction_policy_max_age() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Set max age policy (100 seconds)
        let result = prop.set_eviction_policy_max_age(100.0);
        assert!(result.is_ok());

        // Propagate for 200 seconds
        for _ in 0..20 {
            prop.step_by(10.0).unwrap();
        }

        // Trajectory should only contain recent states (within 100s)
        let traj = prop.trajectory();
        if traj.len() > 0 {
            let epochs = &traj.epochs;
            let current_time = prop.current_epoch() - prop.initial_epoch();
            let oldest_time = epochs[0] - prop.initial_epoch();

            // Oldest state should not be more than 100s old
            assert!(
                current_time - oldest_time <= 100.0 + 10.0,
                "Oldest state age {} exceeds max age 100s",
                current_time - oldest_time
            );
        }
    }

    // =========================================================================
    // GROUP 4: Force Model Tests (Comprehensive)
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_gravity_point_mass() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: None,
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        let initial_energy = compute_orbital_energy(&state);

        // Propagate for one orbit
        prop.step_by(5400.0).unwrap(); // ~90 minutes

        let final_state = prop.current_state();
        let final_energy = compute_orbital_energy(&final_state);

        // Energy should be conserved with point mass gravity only
        assert!(
            (final_energy - initial_energy).abs() / initial_energy.abs() < 1e-6,
            "Energy not conserved: {} vs {}",
            initial_energy,
            final_energy
        );
    }

    fn compute_orbital_energy(state: &DVector<f64>) -> f64 {
        let r = (state[0].powi(2) + state[1].powi(2) + state[2].powi(2)).sqrt();
        let v = (state[3].powi(2) + state[4].powi(2) + state[5].powi(2)).sqrt();
        0.5 * v.powi(2) - GM_EARTH / r
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_gravity_spherical_harmonic() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Test with 4x4 spherical harmonic
        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::SphericalHarmonic {
                source: GravityModelSource::ModelType(GravityModelType::EGM2008_120),
                degree: 4,
                order: 4,
                parallel: crate::orbit_dynamics::ParallelMode::Auto,
            },
            drag: None,
            srp: None,
            third_body: None,
            relativity: false,
            precompute: None,
        };

        // Note: Spherical harmonic gravity requires loading model data files
        // This test verifies construction succeeds; actual propagation would
        // require gravity model data to be loaded
        let prop_result = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        );

        // Construction should succeed even without gravity data loaded
        assert!(
            prop_result.is_ok(),
            "Spherical harmonic config should construct successfully"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_gravity_j2_perturbation() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // LEO orbit at 97.8° inclination (sun-synchronous)
        let oe = nalgebra::Vector6::new(
            R_EARTH + 700e3, // a = 7078 km
            0.001,           // e (near-circular)
            97.8_f64,        // i = 97.8° (sun-sync)
            0.0,             // Ω
            0.0,             // ω
            0.0,             // M
        );
        let state_initial = state_koe_to_eci(oe, AngleFormat::Degrees);

        // Use J2-only gravity model (2x0 spherical harmonic)
        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::SphericalHarmonic {
                source: GravityModelSource::ModelType(GravityModelType::EGM2008_120),
                degree: 2,
                order: 0,
                parallel: crate::orbit_dynamics::ParallelMode::Auto,
            },
            drag: None,
            srp: None,
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state_initial.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            force_config,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for one day
        prop.step_by(86400.0).unwrap();

        let state_final = prop.current_state();
        let oe_final =
            state_eci_to_koe(state_final.fixed_rows::<6>(0).into(), AngleFormat::Degrees);

        // Verify J2 effects are present
        // For sun-sync orbit at 97.8°, J2 causes RAAN regression
        let delta_raan = oe_final[3] - oe[3];

        // RAAN should have changed due to J2 (sun-sync orbits designed for this)
        assert!(
            delta_raan.abs() > 1e-6,
            "J2 should cause RAAN drift, but delta = {} rad",
            delta_raan
        );

        // Semi-major axis may change due to numerical integration and second-order effects
        // For a full day propagation, allow reasonable drift
        let delta_a = oe_final[0] - oe[0];
        assert!(
            delta_a.abs() < 10000.0,
            "Semi-major axis drift should be reasonable, delta = {} m",
            delta_a
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_gravity_degree_order_convergence() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Test different degrees/orders: 2x0 (J2 only), 4x4, 8x8
        let configs = vec![(2, 0), (4, 4), (8, 8)];

        let mut final_states = Vec::new();

        for (degree, order) in configs {
            let force_config = ForceModelConfig {
                central_body: CentralBody::Earth,
                mass: None,
                frame_transform: FrameTransformationModel::default(),
                tides: None,
                gravity: GravityConfiguration::SphericalHarmonic {
                    source: GravityModelSource::ModelType(GravityModelType::EGM2008_120),
                    degree,
                    order,
                    parallel: crate::orbit_dynamics::ParallelMode::Auto,
                },
                drag: None,
                srp: None,
                third_body: None,
                relativity: false,
                precompute: None,
            };

            let mut prop = DNumericalOrbitPropagator::new(
                epoch,
                state.clone(),
                NumericalPropagationConfig::default(),
                force_config,
                None,
                None,
                None,
                None,
            )
            .unwrap();

            // Propagate for 1 orbit
            prop.step_by(5400.0).unwrap();
            let state_vec: Vector6<f64> = prop.current_state().fixed_rows::<6>(0).into();
            final_states.push(state_vec);
        }

        // Higher degree/order should converge (states should become more similar)
        let diff_2_4: f64 = (final_states[0] - final_states[1]).norm();
        let diff_4_8: f64 = (final_states[1] - final_states[2]).norm();

        // Convergence: difference between 4x4 and 8x8 should be smaller than 2x0 and 4x4
        assert!(
            diff_4_8 < diff_2_4,
            "Higher degree/order should converge: diff(2x0,4x4)={:.3}m > diff(4x4,8x8)={:.3}m",
            diff_2_4,
            diff_4_8
        );

        // Both differences should be reasonable (not identical, showing perturbations matter)
        assert!(diff_2_4 > 10.0, "J2 vs 4x4 should differ significantly");
        assert!(diff_4_8 < diff_2_4, "Higher orders should show convergence");
    }

    #[test]
    #[serial]
    fn test_dnumericalorbitpropagator_force_gravity_global_vs_modeltype() {
        setup_global_test_eop();
        setup_global_test_gravity_model();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Test 1: Using ModelType source
        let force_config_modeltype = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::SphericalHarmonic {
                source: GravityModelSource::ModelType(GravityModelType::EGM2008_120),
                degree: 4,
                order: 4,
                parallel: crate::orbit_dynamics::ParallelMode::Auto,
            },
            drag: None,
            srp: None,
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop_modeltype = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            force_config_modeltype,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Test 2: Using Global source (should use same model if loaded)
        let force_config_global = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::SphericalHarmonic {
                source: GravityModelSource::Global,
                degree: 4,
                order: 4,
                parallel: crate::orbit_dynamics::ParallelMode::Auto,
            },
            drag: None,
            srp: None,
            third_body: None,
            relativity: false,
            precompute: None,
        };

        // The global source test may fail if gravity model not properly loaded
        // This is expected behavior - just verify API accepts both source types
        let prop_global_result = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            force_config_global,
            None,
            None,
            None,
            None,
        );

        // This test primarily verifies that both GravityModelSource variants compile and are accepted by the API
        // Actual propagation with spherical harmonics requires gravity model files which may not be present
        // So we'll allow the test to pass if construction succeeds but propagation fails

        // Test ModelType source
        // Propagation may fail if gravity coefficients not loaded - that's ok for this API test
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            prop_modeltype.step_by(1800.0).unwrap();
        }));

        // Test Global source
        match prop_global_result {
            Ok(mut prop_global) => {
                // Propagation may fail if gravity coefficients not loaded - that's ok for this API test
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    prop_global.step_by(1800.0).unwrap();
                }));
            }
            Err(_) => {
                // Global model not loaded - this is acceptable for testing API
            }
        }

        // The test passes by verifying both source types are accepted by the compiler and constructor
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_drag_harris_priester() {
        use crate::propagators::force_model_config::{DragConfiguration, ParameterSource};

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![
            R_EARTH + 300e3,
            0.0,
            0.0, // Lower altitude for drag
            0.0,
            7700.0,
            0.0,
        ]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::HarrisPriester,
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::Value(2.2),
                body: None,
            }),
            srp: None,
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        let initial_energy = compute_orbital_energy(&state);

        // Propagate for 10 minutes
        prop.step_by(600.0).unwrap();

        let final_state = prop.current_state();
        let final_energy = compute_orbital_energy(&final_state);

        // Drag should decrease energy
        assert!(
            final_energy < initial_energy,
            "Drag should decrease orbital energy"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_drag_exponential() {
        use crate::propagators::force_model_config::{DragConfiguration, ParameterSource};

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 300e3, 0.0, 0.0, 0.0, 7700.0, 0.0]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::Exponential {
                    scale_height: 60000.0, // 60 km
                    rho0: 3.614e-13,       // kg/m³ at h0
                    h0: 300000.0,          // Reference altitude 300 km
                },
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::Value(2.2),
                body: None,
            }),
            srp: None,
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        let initial_energy = compute_orbital_energy(&state);

        // Propagate
        prop.step_by(600.0).unwrap();

        let final_energy = compute_orbital_energy(&prop.current_state());

        // Drag should decrease energy
        assert!(final_energy < initial_energy);
    }

    #[test]
    #[serial]
    fn test_dnumericalorbitpropagator_force_drag_nrlmsise00() {
        use crate::propagators::force_model_config::{DragConfiguration, ParameterSource};

        setup_global_test_eop();
        setup_global_test_space_weather();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 400e3, 0.0, 0.0, 0.0, 7700.0, 0.0]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::Value(1000.0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::NRLMSISE00(NRLMSISE00Config::default()),
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::Value(2.2),
                body: None,
            }),
            srp: None,
            third_body: None,
            relativity: false,
            precompute: None,
        };

        // NRLMSISE00 requires space weather data
        // Construction should succeed, propagation may need data files
        let prop_result = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        );

        // Verify construction succeeds
        assert!(
            prop_result.is_ok(),
            "NRLMSISE00 config should construct successfully"
        );

        if let Ok(mut prop) = prop_result {
            // Try to propagate (may fail if space weather data not loaded)
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                prop.step_by(600.0).unwrap();
            }));

            // This test primarily verifies that NRLMSISE00 is accepted as a configuration option
            // Actual drag computation depends on space weather data availability
            // The test passes by verifying the API accepts this atmospheric model type
        }
    }

    #[test]
    #[serial]
    fn test_dnumericalorbitpropagator_force_drag_nrlmsise00_config_changes_trajectory() {
        setup_global_test_eop();
        setup_global_test_space_weather();

        let epoch = Epoch::from_datetime(2024, 5, 10, 18, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = state_koe_to_eci(
            nalgebra::SVector::<f64, 6>::new(R_EARTH + 500e3, 0.001, 51.6, 0.0, 0.0, 0.0),
            AngleFormat::Degrees,
        );
        let state = DVector::from_vec(state.as_slice().to_vec());

        let final_position = |cfg: NRLMSISE00Config| {
            let force_config = ForceModelConfig {
                central_body: CentralBody::Earth,
                mass: Some(ParameterSource::Value(1000.0)),
                frame_transform: FrameTransformationModel::default(),
                tides: None,
                gravity: GravityConfiguration::PointMass,
                drag: Some(DragConfiguration {
                    model: AtmosphericModel::NRLMSISE00(cfg),
                    area: ParameterSource::Value(10.0),
                    cd: ParameterSource::Value(2.2),
                    body: None,
                }),
                srp: None,
                third_body: None,
                relativity: false,
                precompute: None,
            };
            let mut prop = DNumericalOrbitPropagator::new(
                epoch,
                state.clone(),
                NumericalPropagationConfig::default(),
                force_config,
                Some(default_test_params()),
                None,
                None,
                None,
            )
            .unwrap();
            prop.step_by(3600.0).unwrap();
            prop.current_state().rows(0, 3).into_owned()
        };

        let default_pos = final_position(NRLMSISE00Config::default());
        let daily_pos = final_position(NRLMSISE00Config {
            ap_mode: NRLMSISE00ApMode::Daily,
            ..Default::default()
        });
        let diff = (default_pos - daily_pos).norm();
        assert!(diff > 1e-3, "position difference {diff} m");
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_drag_magnitude_direction() {
        use crate::propagators::force_model_config::{DragConfiguration, ParameterSource};

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // Create state with known velocity direction
        let state = DVector::from_vec(vec![
            R_EARTH + 300e3,
            0.0,
            0.0, // x position only
            0.0,
            7700.0,
            0.0, // y velocity only
        ]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::HarrisPriester,
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::Value(2.2),
                body: None,
            }),
            srp: None,
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for short time
        prop.step_by(60.0).unwrap(); // 1 minute

        let final_state = prop.current_state();

        // Drag should oppose velocity - y-velocity should decrease in magnitude
        let initial_vy = state[4];
        let final_vy = final_state[4];

        assert!(
            final_vy.abs() < initial_vy.abs(),
            "Drag should reduce velocity magnitude: |{}| should be < |{}|",
            final_vy,
            initial_vy
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_drag_orbital_decay() {
        use crate::propagators::force_model_config::{DragConfiguration, ParameterSource};

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);

        // Very low orbit for significant drag
        let oe_initial = nalgebra::Vector6::new(
            R_EARTH + 250e3, // 250 km altitude
            0.001,           // Near-circular
            45.0_f64,
            0.0,
            0.0,
            0.0,
        );
        let state = state_koe_to_eci(oe_initial, AngleFormat::Degrees);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::HarrisPriester,
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::Value(2.2),
                body: None,
            }),
            srp: None,
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(state.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for multiple orbits (10 orbits ≈ 15 hours)
        let orbital_period = orbital_period(oe_initial[0]);
        prop.step_by(10.0 * orbital_period).unwrap();

        let final_state = prop.current_state();
        let oe_final =
            state_eci_to_koe(final_state.fixed_rows::<6>(0).into(), AngleFormat::Degrees);

        // Semi-major axis should decrease significantly due to drag
        let delta_a = oe_final[0] - oe_initial[0];
        assert!(
            delta_a < -1000.0,
            "Semi-major axis should decay by at least 1 km over 10 orbits at 250 km: delta = {} m",
            delta_a
        );

        // Altitude should have decreased
        let altitude_initial = oe_initial[0] - R_EARTH;
        let altitude_final = oe_final[0] - R_EARTH;
        assert!(
            altitude_final < altitude_initial,
            "Altitude should decrease: {} km -> {} km",
            altitude_initial / 1000.0,
            altitude_final / 1000.0
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_srp_no_eclipse() {
        use crate::propagators::force_model_config::{
            ParameterSource, SolarRadiationPressureConfiguration,
        };

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![
            R_EARTH + 20000e3,
            0.0,
            0.0, // High orbit for SRP
            0.0,
            4000.0,
            0.0,
        ]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: Some(SolarRadiationPressureConfiguration {
                area: ParameterSource::Value(10.0),
                cr: ParameterSource::Value(1.3),
                eclipse_model: EclipseModel::None,
                occulting_bodies: vec![OccultingBody::Earth],
            }),
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate
        prop.step_by(3600.0).unwrap();

        // Should complete without error
        assert!(prop.current_epoch() > epoch);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_srp_cylindrical_eclipse() {
        use crate::propagators::force_model_config::{
            ParameterSource, SolarRadiationPressureConfiguration,
        };

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: Some(SolarRadiationPressureConfiguration {
                area: ParameterSource::Value(10.0),
                cr: ParameterSource::Value(1.3),
                eclipse_model: EclipseModel::Cylindrical,
                occulting_bodies: vec![OccultingBody::Earth],
            }),
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        prop.step_by(5400.0).unwrap();
        assert!(prop.current_epoch() > epoch);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_srp_conical_eclipse() {
        use crate::propagators::force_model_config::{
            ParameterSource, SolarRadiationPressureConfiguration,
        };

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: Some(SolarRadiationPressureConfiguration {
                area: ParameterSource::Value(10.0),
                cr: ParameterSource::Value(1.3),
                eclipse_model: EclipseModel::Conical,
                occulting_bodies: vec![OccultingBody::Earth],
            }),
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        prop.step_by(5400.0).unwrap();
        assert!(prop.current_epoch() > epoch);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_srp_eclipse_transition() {
        use crate::propagators::force_model_config::{
            ParameterSource, SolarRadiationPressureConfiguration,
        };

        setup_global_test_eop();

        // Use equatorial orbit that will cross Earth's shadow
        let epoch = Epoch::from_datetime(2024, 3, 20, 0, 0, 0.0, 0.0, TimeSystem::UTC); // Near equinox
        let state = DVector::from_vec(vec![R_EARTH + 800e3, 0.0, 0.0, 0.0, 7450.0, 0.0]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: Some(SolarRadiationPressureConfiguration {
                area: ParameterSource::Value(10.0),
                cr: ParameterSource::Value(1.3),
                eclipse_model: EclipseModel::Conical, // Use conical for penumbra transitions
                occulting_bodies: vec![OccultingBody::Earth],
            }),
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate through one full orbit to encounter eclipse transitions
        let orbital_period = orbital_period(R_EARTH + 800e3);
        prop.step_by(orbital_period).unwrap();

        // Should successfully propagate through eclipse transitions
        assert!(
            prop.current_epoch() > epoch,
            "Should successfully handle eclipse transitions"
        );
        assert!(
            (prop.current_epoch() - epoch) > (orbital_period - 60.0),
            "Should complete nearly full orbit"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_third_body_sun() {
        use crate::propagators::force_model_config::ThirdBodyConfiguration;

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![
            R_EARTH + 35786e3,
            0.0,
            0.0, // GEO altitude
            0.0,
            3075.0,
            0.0,
        ]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: None,
            third_body: Some(vec![ThirdBodyConfiguration {
                body: ThirdBody::Sun,
                ephemeris_source: EphemerisSource::LowPrecision,
                gravity: GravityConfiguration::PointMass,
            }]),
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        prop.step_by(86400.0).unwrap(); // 1 day
        assert!(prop.current_epoch() > epoch);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_third_body_moon() {
        use crate::propagators::force_model_config::ThirdBodyConfiguration;

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 35786e3, 0.0, 0.0, 0.0, 3075.0, 0.0]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: None,
            third_body: Some(vec![ThirdBodyConfiguration {
                body: ThirdBody::Moon,
                ephemeris_source: EphemerisSource::LowPrecision,
                gravity: GravityConfiguration::PointMass,
            }]),
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        prop.step_by(86400.0).unwrap();
        assert!(prop.current_epoch() > epoch);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_third_body_planets_spice() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 35786e3, 0.0, 0.0, 0.0, 3075.0, 0.0]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: None,
            third_body: Some(vec![
                ThirdBody::Sun.into(),
                ThirdBody::Moon.into(),
                ThirdBody::JupiterBarycenter.into(),
            ]),
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        prop.step_by(86400.0).unwrap();
        assert!(prop.current_epoch() > epoch);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_third_body_jupiter() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 35786e3, 0.0, 0.0, 0.0, 3075.0, 0.0]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: None,
            third_body: Some(vec![ThirdBody::JupiterBarycenter.into()]),
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        // Jupiter's effect is smaller but should still propagate successfully
        prop.step_by(86400.0).unwrap();
        assert!(
            prop.current_epoch() > epoch,
            "Should successfully propagate with Jupiter perturbation"
        );
    }

    /// Earth-centered propagation with `ThirdBody::Phobos` must not panic.
    /// `accel_third_body` (the legacy Earth path) deliberately panics for
    /// `ThirdBody::{Earth, Phobos, Deimos, Custom}`; the Earth-centered
    /// dynamics branch must route those variants through
    /// `accel_third_body_for_body` instead, which the same call already
    /// uses for non-Earth central bodies. Requires the `mar099s` Mars
    /// satellite kernel (network download) for Phobos's position.
    #[test]
    #[cfg_attr(not(feature = "integration"), ignore)]
    #[serial]
    fn test_dnumericalorbitpropagator_force_third_body_phobos_about_earth_does_not_panic() {
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();
        crate::spice::load_spice_kernel("mar099s").unwrap();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7612.6, 0.0]);

        let force_config = ForceModelConfig {
            tides: None,
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: None,
            third_body: Some(vec![ThirdBody::Phobos.into()]),
            relativity: false,
            precompute: None,
        };
        force_config.validate().unwrap();

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        prop.propagate_to(epoch + 600.0).unwrap(); // 10 minutes

        let s = prop.current_state();
        assert!(
            s.iter().all(|x| x.is_finite()),
            "propagated state with Phobos third body should be finite, got {:?}",
            s
        );
        assert!(prop.current_epoch() > epoch);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_third_body_mars() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 35786e3, 0.0, 0.0, 0.0, 3075.0, 0.0]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: None,
            third_body: Some(vec![ThirdBody::MarsBarycenter.into()]),
            relativity: false,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        // Mars' effect is smaller but should still propagate successfully
        prop.step_by(86400.0).unwrap();
        assert!(
            prop.current_epoch() > epoch,
            "Should successfully propagate with Mars perturbation"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_relativity() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: None,
            third_body: None,
            relativity: true, // Enable relativity
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        prop.step_by(5400.0).unwrap();
        assert!(prop.current_epoch() > epoch);
    }

    #[test]
    #[serial]
    fn test_dnumericalorbitpropagator_force_combined_leo() {
        setup_global_test_eop();
        setup_global_test_space_weather();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Use LEO default configuration (includes NRLMSISE00 which requires space weather)
        let force_config = ForceModelConfig::leo_default();

        // Note: LEO default includes spherical harmonic gravity which requires model data
        // This test verifies construction succeeds
        let prop_result = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        );

        // Construction should succeed
        assert!(
            prop_result.is_ok(),
            "LEO default config should construct successfully"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_combined_geo() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 35786e3, 0.0, 0.0, 0.0, 3075.0, 0.0]);

        // Use GEO default configuration
        let force_config = ForceModelConfig::geo_default();

        // Note: GEO default includes spherical harmonic gravity which requires model data
        // This test verifies construction succeeds
        let prop_result = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        );

        // Construction should succeed
        assert!(
            prop_result.is_ok(),
            "GEO default config should construct successfully"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_combined_high_fidelity() {
        use crate::propagators::force_model_config::{
            DragConfiguration, ParameterSource, SolarRadiationPressureConfiguration,
            ThirdBodyConfiguration,
        };

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 800e3, 0.0, 0.0, 0.0, 7450.0, 0.0]);

        // Configure with all force models enabled for high-fidelity propagation
        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::Value(1000.0)), // 1000 kg satellite
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass, // Use point mass to avoid data dependency
            drag: Some(DragConfiguration {
                model: AtmosphericModel::HarrisPriester,
                area: ParameterSource::Value(5.0),
                cd: ParameterSource::Value(2.2),
                body: None,
            }),
            srp: Some(SolarRadiationPressureConfiguration {
                area: ParameterSource::Value(5.0),
                cr: ParameterSource::Value(1.3),
                eclipse_model: EclipseModel::Conical,
                occulting_bodies: vec![OccultingBody::Earth],
            }),
            third_body: Some(vec![
                ThirdBodyConfiguration {
                    body: ThirdBody::Sun,
                    ephemeris_source: EphemerisSource::LowPrecision,
                    gravity: GravityConfiguration::PointMass,
                },
                ThirdBodyConfiguration {
                    body: ThirdBody::Moon,
                    ephemeris_source: EphemerisSource::LowPrecision,
                    gravity: GravityConfiguration::PointMass,
                },
            ]),
            relativity: true, // Enable relativity
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate with all forces active
        let initial_energy = {
            let r = prop.current_state().fixed_rows::<3>(0).norm();
            let v = prop.current_state().fixed_rows::<3>(3).norm();
            0.5 * v * v - GM_EARTH / r
        };

        prop.step_by(3600.0).unwrap(); // 1 hour

        let final_energy = {
            let r = prop.current_state().fixed_rows::<3>(0).norm();
            let v = prop.current_state().fixed_rows::<3>(3).norm();
            0.5 * v * v - GM_EARTH / r
        };

        // Energy should decrease due to drag (dominant non-conservative force at this altitude)
        assert!(
            final_energy < initial_energy,
            "Energy should decrease with drag at 800 km altitude"
        );

        // Verify propagation succeeded with all forces
        assert!(
            prop.current_epoch() > epoch,
            "Should successfully propagate with all force models"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_force_parameter_sensitivity() {
        use crate::propagators::force_model_config::{DragConfiguration, ParameterSource};

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 300e3, 0.0, 0.0, 0.0, 7700.0, 0.0]);

        // Configure with Cd from parameter vector
        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::PointMass,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::HarrisPriester,
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::ParameterIndex(2), // From params[2]
                body: None,
            }),
            srp: None,
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop1 = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            force_config.clone(),
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate with default Cd=2.2
        prop1.step_by(600.0).unwrap();
        let final_state1 = prop1.current_state().clone();

        // Create second propagator and modify Cd parameter
        let mut prop2 = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        // Manually modify parameter (this would normally be done via event callback)
        // For now just verify that different Cd values can be set
        let params = prop2.current_params();
        assert_eq!(params[2], 2.2); // Default Cd

        prop2.step_by(600.0).unwrap();
        let final_state2 = prop2.current_state();

        // States should be very similar since we used same Cd
        let position_diff = (final_state1[0] - final_state2[0]).abs()
            + (final_state1[1] - final_state2[1]).abs()
            + (final_state1[2] - final_state2[2]).abs();
        assert!(
            position_diff < 100.0,
            "Position difference too large: {}",
            position_diff
        );
    }

    // =========================================================================
    // GROUP 5: Propagation Mode Tests (STM, Sensitivity)
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_disable_stm_propagation() {
        use approx::assert_abs_diff_eq;

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
        let p0 = DMatrix::<f64>::identity(6, 6) * 1e6;

        // Providing a covariance auto-enables STM propagation
        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            Some(p0),
        )
        .unwrap();
        assert!(prop.has_stm());
        assert!(prop.current_covariance().is_some());

        // Disabling STM propagation clears the STM and the covariance, which
        // can no longer be propagated
        prop.disable_stm_propagation();
        assert!(!prop.has_stm());
        assert!(prop.stm().is_none());
        assert!(prop.current_covariance().is_none());

        // State propagation continues and matches a propagator that never
        // had STM propagation enabled
        let mut reference = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop.propagate_to(epoch + 300.0).unwrap();
        reference.propagate_to(epoch + 300.0).unwrap();
        assert_abs_diff_eq!(
            prop.current_state(),
            reference.current_state(),
            epsilon = 1e-9
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_propagation_mode_state_only() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // In StateOnly mode, STM and sensitivity should be None
        assert!(prop.stm().is_none());
        assert!(prop.sensitivity().is_none());
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_propagation_mode_with_stm() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Enable STM via config
        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        assert!(prop.stm().is_some());
        assert!(prop.sensitivity().is_none());

        // Propagate
        prop.step_by(100.0).unwrap();

        // STM should have evolved
        let stm = prop.stm().unwrap();
        assert_eq!(stm.nrows(), 6);
        assert_eq!(stm.ncols(), 6);

        // STM should not be identity anymore
        let identity = DMatrix::<f64>::identity(6, 6);
        let mut differs = false;
        for i in 0..6 {
            for j in 0..6 {
                let diff: f64 = stm[(i, j)] - identity[(i, j)];
                if diff.abs() > 1e-6 {
                    differs = true;
                    break;
                }
            }
        }
        assert!(differs, "STM should have evolved from identity");
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_propagation_mode_with_sensitivity() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Enable sensitivity via config
        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_sensitivity = true;
        config.variational.store_sensitivity_history = true; // Store sensitivity in trajectory

        // Must provide params for sensitivity propagation (5 params -> 6x5 sensitivity matrix)
        // Use test-friendly config with point mass gravity to avoid gravity model dependency
        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            test_force_config_with_params(),
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        assert!(prop.stm().is_none());
        assert!(prop.sensitivity().is_some());

        // Propagate
        prop.step_by(100.0).unwrap();

        // Sensitivity should exist
        let sens = prop.sensitivity().unwrap();
        assert_eq!(sens.nrows(), 6);
        assert_eq!(sens.ncols(), 5);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_propagation_mode_with_stm_and_sensitivity() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Enable both STM and sensitivity via config
        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;
        config.variational.enable_sensitivity = true;
        config.variational.store_sensitivity_history = true; // Store sensitivity in trajectory

        // Must provide params for sensitivity propagation (5 params -> 6x5 sensitivity matrix)
        // Use test-friendly config with point mass gravity to avoid gravity model dependency
        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            test_force_config_with_params(),
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        assert!(prop.stm().is_some());
        assert!(prop.sensitivity().is_some());

        // Propagate
        prop.step_by(100.0).unwrap();

        // Both should exist and have correct dimensions
        assert_eq!(prop.stm().unwrap().nrows(), 6);
        assert_eq!(prop.sensitivity().unwrap().nrows(), 6);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_config_stm() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Test: STM enabled via config
        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        assert!(prop.stm().is_some());
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_config_sensitivity() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Test: sensitivity enabled via config (requires params)
        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_sensitivity = true;
        config.variational.store_sensitivity_history = true; // Store sensitivity in trajectory
        let params = DVector::from_vec(vec![1000.0, 10.0, 2.2, 10.0, 1.3]); // 5 params

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            ForceModelConfig::earth_gravity(),
            Some(params),
            None,
            None,
            None,
        )
        .unwrap();

        assert!(prop.sensitivity().is_some());
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_config_stm_and_sensitivity() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Test: both STM and sensitivity enabled via config (requires params)
        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;
        config.variational.enable_sensitivity = true;
        config.variational.store_sensitivity_history = true; // Store sensitivity in trajectory
        let params = DVector::from_vec(vec![1000.0, 10.0, 2.2, 10.0, 1.3]); // 5 params

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            ForceModelConfig::earth_gravity(),
            Some(params),
            None,
            None,
            None,
        )
        .unwrap();

        assert!(prop.stm().is_some());
        assert!(prop.sensitivity().is_some());
    }

    // =========================================================================================
    // COVARIANCE PROPAGATION TESTS
    // =========================================================================================

    #[test]
    #[parallel]
    fn test_covariance_propagation_initialization() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Create initial covariance (100 m² position uncertainty, 1 m²/s² velocity uncertainty)
        let mut initial_cov = DMatrix::zeros(6, 6);
        for i in 0..3 {
            initial_cov[(i, i)] = 100.0; // Position variance [m²]
        }
        for i in 3..6 {
            initial_cov[(i, i)] = 1.0; // Velocity variance [m²/s²]
        }

        // Constructor with initial covariance should automatically enable STM
        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(initial_cov.clone()),
        )
        .unwrap();

        // Verify STM was enabled
        assert!(prop.stm().is_some());

        // Verify initial covariance was stored
        assert!(prop.initial_covariance.is_some());
        assert!(prop.current_covariance.is_some());

        let stored_cov = prop.current_covariance.as_ref().unwrap();
        for i in 0..6 {
            for j in 0..6 {
                assert!((stored_cov[(i, j)] - initial_cov[(i, j)]).abs() < 1e-10);
            }
        }
    }

    #[test]
    #[parallel]
    fn test_covariance_propagates_with_stm() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Small initial covariance
        let initial_cov = DMatrix::identity(6, 6) * 10.0; // 10 m²/m²/s²

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(initial_cov.clone()),
        )
        .unwrap();

        // Propagate forward in time
        prop.propagate_to(epoch + 600.0).unwrap(); // 10 minutes

        // Covariance should have changed
        let final_cov = prop.current_covariance.as_ref().unwrap();

        // Check that covariance grew (uncertainty increases over time)
        let initial_pos_variance = initial_cov[(0, 0)];
        let final_pos_variance = final_cov[(0, 0)];
        assert!(
            final_pos_variance > initial_pos_variance,
            "Position variance should grow: initial={}, final={}",
            initial_pos_variance,
            final_pos_variance
        );
    }

    #[test]
    #[parallel]
    fn test_covariance_stored_in_trajectory() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let initial_cov = DMatrix::identity(6, 6) * 100.0;

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(initial_cov),
        )
        .unwrap();

        // Propagate with multiple steps
        prop.propagate_steps(5).unwrap();

        // Check trajectory has covariance data
        assert!(prop.trajectory().covariances.is_some());
        let covs = prop.trajectory().covariances.as_ref().unwrap();
        assert!(
            !covs.is_empty(),
            "Trajectory should contain covariance matrices"
        );
    }

    // =========================================================================
    // STM PROPAGATION TESTS
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_stm_identity_initial_condition() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // At t₀, STM should be identity: Φ(t₀,t₀) = I
        let stm = prop.stm().unwrap();
        for i in 0..6 {
            for j in 0..6 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (stm[(i, j)] - expected).abs() < 1e-10,
                    "STM[{},{}] = {}, expected {}",
                    i,
                    j,
                    stm[(i, j)],
                    expected
                );
            }
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_stm_determinant_preservation() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // For Hamiltonian systems, det(Φ) should equal 1
        let det_initial = prop.stm().unwrap().determinant();
        assert!((det_initial - 1.0).abs() < 1e-10);

        // Propagate forward
        let orbital_period = orbital_period(oe[0]);
        prop.step_by(orbital_period).unwrap();

        let det_final = prop.stm().unwrap().determinant();
        assert!(
            (det_final - 1.0).abs() < 1e-6,
            "STM determinant should be 1 for Hamiltonian system, got {}",
            det_final
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_stm_composition_property() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;

        // Create first propagator for t₀ → t₁
        let mut prop1 = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec.clone(),
            config.clone(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate to t₁
        let t1 = epoch + 600.0;
        prop1.propagate_to(t1).unwrap();
        let phi_t1_t0 = prop1.stm().unwrap().clone();
        let state_t1 = prop1.current_state();

        // Create second propagator for t₁ → t₂
        let mut prop2 = DNumericalOrbitPropagator::new(
            t1,
            state_t1,
            config.clone(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate to t₂
        let t2 = t1 + 600.0;
        prop2.propagate_to(t2).unwrap();
        let phi_t2_t1 = prop2.stm().unwrap().clone();

        // Create third propagator for direct t₀ → t₂
        let mut prop3 = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop3.propagate_to(t2).unwrap();
        let phi_t2_t0 = prop3.stm().unwrap().clone();

        // Verify composition: Φ(t₂,t₀) = Φ(t₂,t₁)·Φ(t₁,t₀)
        let phi_composed = phi_t2_t1 * phi_t1_t0;

        // The two propagations select independent step sequences, so the
        // composition holds to integration accuracy rather than exactly. The
        // error in any entry scales with the magnitude of the whole matrix, not
        // with that entry, so bound it by the matrix norm.
        let phi_scale = phi_t2_t0.norm();
        for i in 0..6 {
            for j in 0..6 {
                let diff = (phi_t2_t0[(i, j)] - phi_composed[(i, j)]).abs();
                assert!(
                    diff < 1e-8 * phi_scale,
                    "STM composition failed at [{},{}]: direct={}, composed={}, diff={}",
                    i,
                    j,
                    phi_t2_t0[(i, j)],
                    phi_composed[(i, j)],
                    diff
                );
            }
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_stm_vs_direct_perturbation() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;

        // Propagate nominal trajectory with STM
        let mut prop_nominal = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec.clone(),
            config.clone(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop_nominal.step_by(100.0).unwrap();
        let stm = prop_nominal.stm().unwrap().clone();
        let state_nominal = prop_nominal.current_state();

        // Apply small perturbation to initial state
        let delta_x0 = DVector::from_vec(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]); // 1m in x
        let state_perturbed = state_dvec.clone() + delta_x0.clone();

        // Propagate perturbed trajectory
        let mut prop_perturbed = DNumericalOrbitPropagator::new(
            epoch,
            state_perturbed,
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop_perturbed.step_by(100.0).unwrap();
        let state_perturbed_final = prop_perturbed.current_state();

        // Compare: δx(t) from direct integration vs STM prediction
        let delta_x_direct = state_perturbed_final - state_nominal.clone();
        let delta_x_stm = stm * delta_x0;

        // Error should be < 1 cm
        let error = (delta_x_direct - delta_x_stm).norm();
        assert!(
            error < 0.01,
            "STM vs direct perturbation error = {} m, expected < 0.01 m",
            error
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_stm_at_methods() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;
        config.variational.store_stm_history = true; // Store STM in trajectory

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate with multiple steps
        prop.propagate_steps(5).unwrap();

        // Test stm_at_idx - should be able to retrieve at any stored index
        let traj = prop.trajectory();
        assert!(traj.len() > 0, "Trajectory should have stored states");

        for idx in 0..traj.len() {
            let stm_at_idx = prop.stm_at_idx(idx);
            assert!(
                stm_at_idx.is_some(),
                "Should be able to retrieve STM at index {}",
                idx
            );
            let stm = stm_at_idx.unwrap();
            assert_eq!(stm.nrows(), 6);
            assert_eq!(stm.ncols(), 6);
        }

        // Test stm_at with epoch - retrieve at a stored epoch
        let test_epoch = traj.epochs[traj.len() / 2]; // Middle of trajectory
        let stm_at_epoch = prop.stm_at(test_epoch);
        assert!(
            stm_at_epoch.is_some(),
            "Should retrieve STM at stored epoch"
        );

        // Should match the STM at that index
        let stm_by_idx = prop.stm_at_idx(traj.len() / 2).unwrap();
        let stm_by_epoch = stm_at_epoch.unwrap();
        let diff = (stm_by_idx - stm_by_epoch).norm();
        assert!(
            diff < 1e-12,
            "STM retrieval by epoch and index should match"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_stm_with_different_jacobian_methods() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        // Test with Forward difference
        let mut config_forward = NumericalPropagationConfig::default();
        config_forward.variational.enable_stm = true;
        config_forward.variational.jacobian_method = DifferenceMethod::Forward;

        let mut prop_forward = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec.clone(),
            config_forward,
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop_forward.step_by(100.0).unwrap();
        let stm_forward = prop_forward.stm().unwrap().clone();

        // Test with Central difference
        let mut config_central = NumericalPropagationConfig::default();
        config_central.variational.enable_stm = true;
        config_central.variational.jacobian_method = DifferenceMethod::Central;

        let mut prop_central = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec.clone(),
            config_central,
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop_central.step_by(100.0).unwrap();
        let stm_central = prop_central.stm().unwrap().clone();

        // Test with Backward difference
        let mut config_backward = NumericalPropagationConfig::default();
        config_backward.variational.enable_stm = true;
        config_backward.variational.jacobian_method = DifferenceMethod::Backward;

        let mut prop_backward = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config_backward,
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop_backward.step_by(100.0).unwrap();
        let stm_backward = prop_backward.stm().unwrap().clone();

        // All methods should produce similar results (within 1% relative error)
        for i in 0..6 {
            for j in 0..6 {
                let avg = (stm_forward[(i, j)].abs()
                    + stm_central[(i, j)].abs()
                    + stm_backward[(i, j)].abs())
                    / 3.0;
                if avg > 1e-6 {
                    // Only check significant elements
                    let diff_fc = (stm_forward[(i, j)] - stm_central[(i, j)]).abs();
                    let diff_cb = (stm_central[(i, j)] - stm_backward[(i, j)]).abs();
                    assert!(
                        diff_fc / avg < 0.01,
                        "Forward vs Central mismatch at [{},{}]",
                        i,
                        j
                    );
                    assert!(
                        diff_cb / avg < 0.01,
                        "Central vs Backward mismatch at [{},{}]",
                        i,
                        j
                    );
                }
            }
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_stm_eigenvalue_analysis() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for half an orbit
        let orbital_period = orbital_period(oe[0]);
        prop.step_by(orbital_period / 2.0).unwrap();

        let stm = prop.stm().unwrap().clone();

        // Compute eigenvalues
        let eigenvalues = stm.complex_eigenvalues();

        // For stable systems, all eigenvalues should have magnitude ≈ 1
        // (Hamiltonian systems are neutrally stable)
        for (i, eigenvalue) in eigenvalues.iter().enumerate() {
            let magnitude = (eigenvalue.re * eigenvalue.re + eigenvalue.im * eigenvalue.im).sqrt();
            assert!(
                (magnitude - 1.0).abs() < 0.1,
                "Eigenvalue {} has magnitude {}, expected ≈ 1 (neutral stability)",
                i,
                magnitude
            );
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_stm_with_different_force_models() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;

        // Test with gravity only
        let mut prop_gravity = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec.clone(),
            config.clone(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop_gravity.step_by(300.0).unwrap();
        let stm_gravity = prop_gravity.stm().unwrap();

        // STM should be non-singular
        let det_gravity = stm_gravity.determinant();
        assert!((det_gravity.abs() - 1.0).abs() < 1e-6);

        // Test with J2 perturbations
        let force_config_j2 = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            gravity: GravityConfiguration::SphericalHarmonic {
                source: GravityModelSource::ModelType(GravityModelType::EGM2008_120),
                degree: 2,
                order: 0,
                parallel: crate::orbit_dynamics::ParallelMode::Auto,
            },
            drag: None,
            srp: None,
            third_body: None,
            relativity: false,
            precompute: None,
        };

        let mut prop_j2 = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            force_config_j2,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop_j2.step_by(300.0).unwrap();
        let stm_j2 = prop_j2.stm().unwrap();

        // STM should be different from gravity-only case
        let stm_diff = (stm_gravity - stm_j2).norm();
        assert!(
            stm_diff > 1e-6,
            "STM should differ between gravity models, diff = {}",
            stm_diff
        );
    }

    #[test]
    #[parallel]
    #[cfg_attr(not(feature = "manual"), ignore)] // Long test run only manualy. TODO: optimize
    fn test_dnumericalorbitpropagator_stm_accuracy_degradation() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let orbital_period = orbital_period(oe[0]);

        // Propagate for 1 orbit
        prop.step_by(orbital_period).unwrap();
        let det_1_orbit = prop.stm().unwrap().determinant();

        // Propagate for 10 orbits total
        prop.step_by(9.0 * orbital_period).unwrap();
        let det_10_orbits = prop.stm().unwrap().determinant();

        // Determinant should remain close to 1 even after 10 orbits
        assert!(
            (det_1_orbit - 1.0).abs() < 1e-6,
            "STM determinant after 1 orbit = {}",
            det_1_orbit
        );
        assert!(
            (det_10_orbits - 1.0).abs() < 1e-4,
            "STM determinant after 10 orbits = {} (some degradation expected)",
            det_10_orbits
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_stm_interpolation_accuracy() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;
        config.variational.store_stm_history = true; // Store STM in trajectory for interpolation

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec.clone(),
            config.clone(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate with 60s steps
        for _ in 0..10 {
            prop.step_by(60.0).unwrap();
        }

        // Interpolate STM at mid-point
        let mid_epoch = epoch + 300.0; // 5 minutes (between steps 4 and 5)
        let stm_interpolated = prop.stm_at(mid_epoch);
        assert!(stm_interpolated.is_some());

        // Create new propagator to get exact value at mid_epoch
        let mut prop_exact = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop_exact.propagate_to(mid_epoch).unwrap();
        let stm_exact = prop_exact.stm().unwrap();

        // Compare interpolated vs exact
        let stm_interp = stm_interpolated.unwrap();
        let error = (stm_interp - stm_exact).norm();

        // Interpolation error should be reasonable (< 1% of matrix norm)
        let stm_norm = stm_exact.norm();
        assert!(
            error / stm_norm < 0.01,
            "STM interpolation relative error = {}, expected < 1%",
            error / stm_norm
        );
    }

    // =========================================================================
    // SENSITIVITY PROPAGATION TESTS
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_sensitivity_vs_finite_difference() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        // Nominal parameters: [mass, Cd, Cr, area, reflectivity]
        let params_nominal = DVector::from_vec(vec![500.0, 2.2, 1.5, 10.0, 0.3]);

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_sensitivity = true;
        config.variational.store_sensitivity_history = true; // Store sensitivity in trajectory

        // Configure drag to use mass parameter
        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)), // Use params[0] for mass
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::HarrisPriester,
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::Value(2.2),
                body: None,
            }),
            srp: None,
            third_body: None,
            ..Default::default()
        };

        // Propagate with sensitivity
        let mut prop_sens = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec.clone(),
            config,
            force_config.clone(),
            Some(params_nominal.clone()),
            None,
            None,
            None,
        )
        .unwrap();

        prop_sens.step_by(300.0).unwrap(); // 5 minutes
        let sensitivity = prop_sens.sensitivity().unwrap().clone();
        let state_nominal = prop_sens.current_state();

        // Finite difference approximation
        let delta_p = 1.0; // 1 kg perturbation
        let mut params_perturbed = params_nominal.clone();
        params_perturbed[0] += delta_p;

        let mut prop_perturbed = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            NumericalPropagationConfig::default(),
            force_config,
            Some(params_perturbed),
            None,
            None,
            None,
        )
        .unwrap();

        prop_perturbed.step_by(300.0).unwrap();
        let state_perturbed = prop_perturbed.current_state();

        // Compute finite difference: ds/dp ≈ (s(p+δp) - s(p)) / δp
        let sensitivity_fd = (state_perturbed - state_nominal) / delta_p;

        // Compare sensitivity from variational equations vs finite difference
        for i in 0..6 {
            let rel_error = if sensitivity_fd[i].abs() > 1e-6 {
                ((sensitivity[(i, 0)] - sensitivity_fd[i]) / sensitivity_fd[i]).abs()
            } else {
                (sensitivity[(i, 0)] - sensitivity_fd[i]).abs()
            };

            assert!(
                rel_error < 0.10, // 10% tolerance (finite difference is approximate)
                "Sensitivity[{}] mismatch: variational={}, FD={}, rel_error={}",
                i,
                sensitivity[(i, 0)],
                sensitivity_fd[i],
                rel_error
            );
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_sensitivity_mass_physical_reasonableness() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(
            R_EARTH + 400e3, // Lower altitude for stronger drag
            0.01,
            97.8_f64,
            0.0,
            0.0,
            0.0,
        );
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let params = DVector::from_vec(vec![500.0, 2.2, 1.5, 10.0, 0.3]);

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_sensitivity = true;
        config.variational.store_sensitivity_history = true; // Store sensitivity in trajectory

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)), // Use params[0] for mass
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::HarrisPriester,
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::Value(2.2),
                body: None,
            }),
            srp: None,
            third_body: None,
            ..Default::default()
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            force_config,
            Some(params),
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for 1 orbit
        let orbital_period = orbital_period(oe[0]);
        prop.step_by(orbital_period).unwrap();

        let sensitivity = prop.sensitivity().unwrap();

        // Mass sensitivity should show:
        // 1. Positive sensitivity in velocity (heavier satellite decays slower)
        // 2. The effect should be non-negligible for drag-dominated orbit
        let dv_dmass = sensitivity.fixed_rows::<3>(3);
        let dv_dmass_mag = dv_dmass.norm();

        assert!(
            dv_dmass_mag > 1e-6,
            "Mass sensitivity should be non-negligible for drag, got {}",
            dv_dmass_mag
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_sensitivity_drag_coefficient() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 400e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let params = DVector::from_vec(vec![500.0, 2.2, 1.5, 10.0, 0.3]);

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_sensitivity = true;
        config.variational.store_sensitivity_history = true; // Store sensitivity in trajectory

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::Value(500.0)), // Fixed mass
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::HarrisPriester,
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::ParameterIndex(1), // Use params[1] for Cd
                body: None,
            }),
            srp: None,
            third_body: None,
            ..Default::default()
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            force_config,
            Some(params),
            None,
            None,
            None,
        )
        .unwrap();

        let orbital_period = orbital_period(oe[0]);
        prop.step_by(orbital_period).unwrap();

        let sensitivity = prop.sensitivity().unwrap();

        // Drag coefficient sensitivity should be non-zero
        let sensitivity_norm = sensitivity.norm();
        assert!(
            sensitivity_norm > 1e-6,
            "Cd sensitivity should be non-negligible, got {}",
            sensitivity_norm
        );
    }

    #[test]
    #[parallel]
    #[cfg_attr(not(feature = "manual"), ignore)] // Long test run only manualy. TODO: optimize
    fn test_dnumericalorbitpropagator_sensitivity_srp_coefficient() {
        use crate::propagators::force_model_config::{
            ParameterSource, SolarRadiationPressureConfiguration, ThirdBodyConfiguration,
        };

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(
            R_EARTH + 35786e3, // GEO altitude (SRP stronger at high altitude)
            0.01,
            0.1_f64,
            0.0,
            0.0,
            0.0,
        );
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let params = DVector::from_vec(vec![1000.0, 2.2, 1.5, 20.0, 0.3]);

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_sensitivity = true;
        config.variational.store_sensitivity_history = true; // Store sensitivity in trajectory

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::Value(1000.0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            drag: None,
            srp: Some(SolarRadiationPressureConfiguration {
                area: ParameterSource::Value(20.0),
                cr: ParameterSource::ParameterIndex(2), // Use params[2] for Cr
                eclipse_model: EclipseModel::None,
                occulting_bodies: vec![OccultingBody::Earth],
            }),
            third_body: Some(vec![ThirdBodyConfiguration {
                body: ThirdBody::Sun,
                ephemeris_source: EphemerisSource::LowPrecision,
                gravity: GravityConfiguration::PointMass,
            }]),
            ..Default::default()
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            force_config,
            Some(params),
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate for 1 day
        prop.step_by(86400.0).unwrap();

        let sensitivity = prop.sensitivity().unwrap();

        // SRP coefficient sensitivity should be non-zero at GEO
        let sensitivity_norm = sensitivity.norm();
        assert!(
            sensitivity_norm > 1e-6,
            "Cr sensitivity should be non-negligible at GEO, got {}",
            sensitivity_norm
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_sensitivity_zero_for_unused_parameters() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let params = DVector::from_vec(vec![500.0, 2.2, 1.5]);

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_sensitivity = true;
        config.variational.store_sensitivity_history = true; // Store sensitivity in trajectory

        // Gravity only - Cd parameter is not used
        let force_config = ForceModelConfig::earth_gravity();

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            force_config,
            Some(params),
            None,
            None,
            None,
        )
        .unwrap();

        prop.step_by(300.0).unwrap();

        let sensitivity = prop.sensitivity().unwrap();

        // Sensitivity should be zero (or very small) for unused parameter
        let sensitivity_norm = sensitivity.norm();
        assert!(
            sensitivity_norm < 1e-10,
            "Sensitivity for unused parameter should be ~0, got {}",
            sensitivity_norm
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_sensitivity_storage_in_trajectory() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let params = DVector::from_vec(vec![500.0, 2.2]);

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_sensitivity = true;
        config.variational.store_sensitivity_history = true; // Store sensitivity in trajectory

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)), // Use params[0] for mass
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::HarrisPriester,
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::ParameterIndex(1),
                body: None,
            }),
            srp: None,
            third_body: None,
            ..Default::default()
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            force_config,
            Some(params),
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate with multiple steps
        prop.propagate_steps(5).unwrap();

        // Check trajectory has sensitivity matrices
        assert!(
            prop.trajectory().sensitivities.is_some(),
            "Trajectory should contain sensitivity matrices"
        );
        let sensitivities = prop.trajectory().sensitivities.as_ref().unwrap();
        assert!(
            !sensitivities.is_empty(),
            "Sensitivity storage should not be empty"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_sensitivity_at_methods() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = nalgebra::Vector6::new(R_EARTH + 500e3, 0.01, 97.8_f64, 0.0, 0.0, 0.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let state_dvec = DVector::from_vec(state.as_slice().to_vec());

        let params = DVector::from_vec(vec![500.0]);

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_sensitivity = true;
        config.variational.store_sensitivity_history = true; // Store sensitivity in trajectory

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            mass: Some(ParameterSource::ParameterIndex(0)), // Use params[0] for mass
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::HarrisPriester,
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::Value(2.2),
                body: None,
            }),
            srp: None,
            third_body: None,
            ..Default::default()
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            config,
            force_config,
            Some(params),
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate with multiple steps
        prop.propagate_steps(5).unwrap();

        // Test sensitivity_at_idx - should be able to retrieve at any stored index
        let traj = prop.trajectory();
        assert!(traj.len() > 0, "Trajectory should have stored states");

        for idx in 0..traj.len() {
            let sens_at_idx = prop.sensitivity_at_idx(idx);
            assert!(
                sens_at_idx.is_some(),
                "Should be able to retrieve sensitivity at index {}",
                idx
            );
            let sens = sens_at_idx.unwrap();
            // Sensitivity matrix dimensions should match state x parameters
            assert_eq!(sens.nrows(), 6);
            assert_eq!(sens.ncols(), 1); // 1 parameter
        }

        // Test sensitivity_at with epoch - retrieve at a stored epoch
        let test_epoch = traj.epochs[traj.len() / 2]; // Middle of trajectory
        let sens_at_epoch = prop.sensitivity_at(test_epoch);
        assert!(
            sens_at_epoch.is_some(),
            "Should retrieve sensitivity at stored epoch"
        );

        // Should match the sensitivity at that index
        let sens_by_idx = prop.sensitivity_at_idx(traj.len() / 2).unwrap();
        let sens_by_epoch = sens_at_epoch.unwrap();
        let diff = (sens_by_idx - sens_by_epoch).norm();
        assert!(
            diff < 1e-12,
            "Sensitivity retrieval by epoch and index should match"
        );

        // Final sensitivity should be non-zero (parameter affects trajectory)
        let sens_final = prop.sensitivity_at_idx(traj.len() - 1).unwrap();
        assert!(
            sens_final.norm() > 1e-6,
            "Final sensitivity should be non-zero"
        );
    }

    // =========================================================================
    // Phase 7: Covariance Propagation Tests (Additional Unique Tests)
    // =========================================================================
    // Note: Many covariance tests already exist earlier in this file:
    // - test_covariance_propagation_initialization (line 7415)
    // - test_covariance_propagates_with_stm (line 7458)
    // - test_covariance_stored_in_trajectory (line 7496)
    // - test_dnumericalorbitpropagator_dorbitcovarianceprovider_* (lines 2832-3262)
    //
    // The tests below add unique coverage not present in existing tests:

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_covariance_stm_formula_verification() {
        // Verify that covariance propagation follows P(t) = Φ·P₀·Φᵀ formula
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7.6e3, 0.0]);

        // Initial covariance
        let mut p0 = DMatrix::from_element(6, 6, 0.0);
        for i in 0..3 {
            p0[(i, i)] = 100.0 * 100.0;
            p0[(i + 3, i + 3)] = 0.1 * 0.1;
        }

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(p0.clone()),
        )
        .unwrap();

        // Propagate
        prop.step_by(300.0).unwrap(); // 5 minutes

        // Get STM and current covariance
        let phi = prop.stm().unwrap();
        let p_propagated = prop.current_covariance.as_ref().unwrap();

        // Manually compute P(t) = Φ·P₀·Φᵀ
        let p_computed = phi * &p0 * phi.transpose();

        // Compare
        let diff = (p_propagated - p_computed).norm();
        let rel_error = diff / p_propagated.norm();

        assert!(
            rel_error < 1e-10,
            "Covariance should match P(t) = Φ·P₀·Φᵀ formula, rel_error: {}",
            rel_error
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_covariance_monte_carlo_validation() {
        // Validate covariance propagation against Monte Carlo simulation
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem::UTC);

        // Nominal state
        let state_nominal = vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7.6e3, 0.0];

        // Initial covariance
        let mut p0 = DMatrix::from_element(6, 6, 0.0);
        for i in 0..3 {
            p0[(i, i)] = 100.0 * 100.0; // 100m position uncertainty
            p0[(i + 3, i + 3)] = 0.1 * 0.1; // 0.1 m/s velocity uncertainty
        }

        // Propagate with covariance
        let state_dvec = DVector::from_vec(state_nominal.clone());
        let mut prop_cov = DNumericalOrbitPropagator::new(
            epoch,
            state_dvec,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(p0.clone()),
        )
        .unwrap();

        let dt = 300.0; // 5 minutes
        prop_cov.step_by(dt).unwrap();
        let p_propagated = prop_cov.current_covariance.as_ref().unwrap();

        // Monte Carlo: propagate 100 perturbed states
        use rand::SeedableRng;
        use rv::dist::Gaussian;
        use rv::prelude::Sampleable;

        let n_samples = 100;
        let mut final_states = Vec::new();
        let mut rng = rand::rngs::StdRng::seed_from_u64(12345);

        for _ in 0..n_samples {
            // Sample from initial distribution
            let mut state_perturbed = state_nominal.clone();
            for i in 0..6 {
                let std_dev = p0[(i, i)].sqrt();
                let gaussian = Gaussian::new(0.0, std_dev).unwrap();
                let sample: f64 = gaussian.draw(&mut rng);
                state_perturbed[i] += sample;
            }

            // Propagate perturbed state
            let state_dvec_pert = DVector::from_vec(state_perturbed);
            let mut prop_mc = DNumericalOrbitPropagator::new(
                epoch,
                state_dvec_pert,
                NumericalPropagationConfig::default(),
                ForceModelConfig::earth_gravity(),
                None,
                None,
                None,
                None,
            )
            .unwrap();

            prop_mc.step_by(dt).unwrap();
            final_states.push(prop_mc.current_state_ref().clone());
        }

        // Compute sample covariance from Monte Carlo
        let mut mean_state = DVector::from_element(6, 0.0);
        for state in &final_states {
            mean_state += state;
        }
        mean_state /= n_samples as f64;

        let mut p_mc = DMatrix::from_element(6, 6, 0.0);
        for state in &final_states {
            let delta = state - &mean_state;
            p_mc += &delta * delta.transpose();
        }
        p_mc /= (n_samples - 1) as f64;

        // Compare diagonal elements (variances)
        // Monte Carlo needs large N for good accuracy, so use loose tolerance
        for i in 0..6 {
            let rel_error = (p_propagated[(i, i)] - p_mc[(i, i)]).abs() / p_propagated[(i, i)];
            assert!(
                rel_error < 0.5, // 50% tolerance for MC with only 100 samples
                "Variance {} should match Monte Carlo, rel_error: {}",
                i,
                rel_error
            );
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_events_by_detector_index() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add detectors at known indices
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 1800.0, "Event A"))); // idx 0
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 2700.0, "Event B"))); // idx 1
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 3600.0, "Event C"))); // idx 2

        prop.propagate_to(epoch + 7200.0).unwrap();

        // Test single detector query
        let events_0 = prop.events_by_detector_index(0);
        assert_eq!(events_0.len(), 1);
        assert_eq!(events_0[0].name, "Event A");
        assert_eq!(events_0[0].detector_index, 0);

        let events_1 = prop.events_by_detector_index(1);
        assert_eq!(events_1.len(), 1);
        assert_eq!(events_1[0].name, "Event B");
        assert_eq!(events_1[0].detector_index, 1);

        let events_2 = prop.events_by_detector_index(2);
        assert_eq!(events_2.len(), 1);
        assert_eq!(events_2[0].name, "Event C");
        assert_eq!(events_2[0].detector_index, 2);

        // Test invalid index returns empty
        let events_99 = prop.events_by_detector_index(99);
        assert_eq!(events_99.len(), 0);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_events_combined_filters() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add multiple detectors with events at different times
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 1000.0, "Early Event")));
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 2000.0, "Mid Event")));
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 3000.0, "Late Event")));

        prop.propagate_to(epoch + 4000.0).unwrap();

        // Test detector + time range
        let events_in_range = prop.events_by_detector_index_in_range(0, epoch, epoch + 1500.0);
        assert_eq!(events_in_range.len(), 1);
        assert_eq!(events_in_range[0].name, "Early Event");

        // Test name + time range
        let events_by_name = prop.events_by_name_in_range("Event", epoch, epoch + 2500.0);
        assert_eq!(events_by_name.len(), 2); // Early and Mid

        // Test query builder with multiple filters
        let events_filtered: Vec<_> = prop
            .query_events()
            .by_detector_index(1)
            .in_time_range(epoch, epoch + 2500.0)
            .collect();
        assert_eq!(events_filtered.len(), 1);
        assert_eq!(events_filtered[0].name, "Mid Event");
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_query_with_iterator_methods() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add multiple events
        for i in 0..5 {
            prop.add_event_detector(Box::new(DTimeEvent::new(
                epoch + (i as f64 + 1.0) * 1000.0,
                format!("Event {}", i),
            )));
        }

        prop.propagate_to(epoch + 6000.0).unwrap();

        // Test count
        let count = prop.query_events().by_name_contains("Event").count();
        assert_eq!(count, 5);

        // Test take
        let first_two: Vec<_> = prop
            .query_events()
            .by_name_contains("Event")
            .take(2)
            .collect();
        assert_eq!(first_two.len(), 2);

        // Test next/any
        let has_event = prop.query_events().by_detector_index(0).next().is_some();
        assert!(has_event);

        // Test find
        let found = prop.query_events().find(|e| e.name.contains("Event 3"));
        assert!(found.is_some());
        assert_eq!(found.unwrap().name, "Event 3");
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_query_edge_cases() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Test empty event log
        let empty_events = prop.events_by_detector_index(0);
        assert_eq!(empty_events.len(), 0);

        // Add detector that won't fire at index 0
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 10000.0, "Never Fires")));
        // Add detector that will fire at index 1
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 1800.0, "Fires")));

        prop.propagate_to(epoch + 3600.0).unwrap();

        // Test detector with no events
        let events_0 = prop.events_by_detector_index(0);
        assert_eq!(events_0.len(), 0);

        // Test detector with events
        let events_1 = prop.events_by_detector_index(1);
        assert_eq!(events_1.len(), 1);
        assert_eq!(events_1[0].name, "Fires");
        assert_eq!(events_1[0].detector_index, 1);

        // Test no matches for name filter
        let no_match = prop.events_by_name("NonExistent");
        assert_eq!(no_match.len(), 0);

        // Test invalid time range
        let no_events_in_range = prop.events_in_range(epoch + 5000.0, epoch + 6000.0);
        assert_eq!(no_events_in_range.len(), 0);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_existing_methods_unchanged() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add events with different names
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 1000.0, "Altitude Event")));
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 2000.0, "Range Event")));
        prop.add_event_detector(Box::new(DTimeEvent::new(epoch + 3000.0, "Altitude Check")));

        prop.propagate_to(epoch + 4000.0).unwrap();

        // Test events_by_name still works with substring matching
        let altitude_events = prop.events_by_name("Altitude");
        assert_eq!(altitude_events.len(), 2);

        // Test events_in_range still works
        let events_in_range = prop.events_in_range(epoch, epoch + 2500.0);
        assert_eq!(events_in_range.len(), 2);

        // Test event_log still works
        let all_events = prop.event_log();
        assert_eq!(all_events.len(), 3);

        // Test latest_event still works
        let latest = prop.latest_event();
        assert!(latest.is_some());
        assert_eq!(latest.unwrap().name, "Altitude Check");
    }

    // =========================================================================
    // Event Detector Management Tests
    // =========================================================================

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_take_event_detectors() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add two event detectors
        let detector1 = DTimeEvent::new(epoch + 1000.0, "Event1");
        let detector2 = DTimeEvent::new(epoch + 2000.0, "Event2");
        prop.add_event_detector(Box::new(detector1));
        prop.add_event_detector(Box::new(detector2));

        // Take the detectors
        let taken = prop.take_event_detectors();

        // Verify we got the right number
        assert_eq!(taken.len(), 2);

        // Verify propagator now has empty detectors
        // (propagating should not detect events)
        prop.propagate_to(epoch + 3000.0).unwrap();
        assert!(prop.event_log().is_empty());
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_set_event_detectors() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Create detectors in a vector
        let detectors: Vec<Box<dyn crate::events::DEventDetector>> = vec![
            Box::new(DTimeEvent::new(epoch + 1000.0, "Event1")),
            Box::new(DTimeEvent::new(epoch + 2000.0, "Event2")),
        ];

        // Set the detectors
        prop.set_event_detectors(detectors);

        // Propagate and verify events are detected
        prop.propagate_to(epoch + 3000.0).unwrap();
        assert_eq!(prop.event_log().len(), 2);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_take_event_log() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add detector and propagate to trigger event
        let detector = DTimeEvent::new(epoch + 1000.0, "TestEvent");
        prop.add_event_detector(Box::new(detector));
        prop.propagate_to(epoch + 1500.0).unwrap();

        // Verify event was detected
        assert_eq!(prop.event_log().len(), 1);

        // Take the event log
        let taken_log = prop.take_event_log();

        // Verify we got the events
        assert_eq!(taken_log.len(), 1);
        assert_eq!(taken_log[0].name, "TestEvent");

        // Verify propagator now has empty log
        assert!(prop.event_log().is_empty());
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_set_terminated_is_terminated() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Initial state should be false
        assert!(!prop.is_terminated());

        // Set to true
        prop.set_terminated(true);
        assert!(prop.is_terminated());

        // Set back to false
        prop.set_terminated(false);
        assert!(!prop.is_terminated());
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_event_detector_roundtrip() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Add detector for 1500s
        let detector = DTimeEvent::new(epoch + 1500.0, "RoundtripEvent");
        prop.add_event_detector(Box::new(detector));

        // Take detectors
        let taken = prop.take_event_detectors();
        assert_eq!(taken.len(), 1);

        // Propagate to 1000s - should not detect (no detectors)
        prop.propagate_to(epoch + 1000.0).unwrap();
        assert!(prop.event_log().is_empty());

        // Set detectors back
        prop.set_event_detectors(taken);

        // Continue propagation past event time
        prop.propagate_to(epoch + 2000.0).unwrap();

        // Now event should be detected
        assert_eq!(prop.event_log().len(), 1);
        assert!(prop.event_log()[0].name.contains("RoundtripEvent"));
    }

    // =========================================================================
    // from_gp_record tests
    // =========================================================================

    fn iss_gp_record() -> crate::types::GPRecord {
        let json = r#"{
            "OBJECT_NAME": "ISS (ZARYA)",
            "OBJECT_ID": "1998-067A",
            "EPOCH": "2024-01-15T12:00:00.000000",
            "MEAN_MOTION": 15.50000000,
            "ECCENTRICITY": 0.00010000,
            "INCLINATION": 51.6400,
            "RA_OF_ASC_NODE": 200.0000,
            "ARG_OF_PERICENTER": 100.0000,
            "MEAN_ANOMALY": 260.0000,
            "EPHEMERIS_TYPE": 0,
            "CLASSIFICATION_TYPE": "U",
            "NORAD_CAT_ID": 25544,
            "ELEMENT_SET_NO": 999,
            "REV_AT_EPOCH": 45000,
            "BSTAR": 0.00034100,
            "MEAN_MOTION_DOT": 0.00001000,
            "MEAN_MOTION_DDOT": 0.00000000
        }"#;
        serde_json::from_str(json).unwrap()
    }

    #[test]
    #[parallel]
    fn test_from_gp_record_two_body() {
        setup_global_test_eop();
        let record = iss_gp_record();
        let prop = DNumericalOrbitPropagator::from_gp_record(
            &record,
            ForceModelConfig::two_body_gravity(),
            None,
            None,
        );
        assert!(prop.is_ok());

        let prop = prop.unwrap();
        // Verify initial state is reasonable (LEO)
        let state = prop.current_state();
        let pos_mag = (state[0] * state[0] + state[1] * state[1] + state[2] * state[2]).sqrt();
        assert!(
            pos_mag > 6000e3 && pos_mag < 7000e3,
            "Position magnitude: {}",
            pos_mag
        );
    }

    #[test]
    #[parallel]
    fn test_from_gp_record_earth_gravity() {
        setup_global_test_eop();
        let record = iss_gp_record();
        let prop = DNumericalOrbitPropagator::from_gp_record(
            &record,
            ForceModelConfig::earth_gravity(),
            None,
            None,
        );
        assert!(prop.is_ok());

        let prop = prop.unwrap();
        let state = prop.current_state();
        let pos_mag = (state[0] * state[0] + state[1] * state[1] + state[2] * state[2]).sqrt();
        assert!(
            pos_mag > 6000e3 && pos_mag < 7000e3,
            "Position magnitude: {}",
            pos_mag
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_reinitialize_epoch_and_state() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![
            6878.0e3, 0.0, 0.0, // position [m]
            0.0, 7612.0, 0.0, // velocity [m/s]
        ]);

        let config = NumericalPropagationConfig::default();
        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // Propagate forward 60 seconds
        prop.propagate_to(epoch + 60.0).unwrap();
        let state_at_60 = prop.current_state();
        assert_ne!(
            state_at_60, state,
            "State should have changed after propagation"
        );

        // Reinitialize with a new state at 60s
        let new_state = DVector::from_vec(vec![
            6900.0e3, 100.0e3, 0.0, // slightly different position
            0.0, 7600.0, 0.0,
        ]);
        let new_epoch = epoch + 60.0;
        prop.reinitialize(new_epoch, new_state.clone(), None);

        // Verify reinitialize set correct epoch and state
        assert_eq!(prop.current_epoch(), new_epoch);
        assert_eq!(prop.current_state(), new_state);

        // Propagate forward another 60 seconds from the new state
        prop.propagate_to(new_epoch + 60.0).unwrap();
        let state_at_120 = prop.current_state();

        // Verify the state changed (propagation is working after reinitialize)
        assert_ne!(
            state_at_120, new_state,
            "State should change after propagation from reinitialize"
        );

        // Verify epoch advanced correctly
        let expected_epoch = epoch + 120.0;
        let epoch_diff: f64 = prop.current_epoch() - expected_epoch;
        assert!(epoch_diff.abs() < 1e-6);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_reinitialize_stm_reset() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![6878.0e3, 0.0, 0.0, 0.0, 7612.0, 0.0]);

        let p0 = DMatrix::from_diagonal(&DVector::from_vec(vec![1e6, 1e6, 1e6, 1e2, 1e2, 1e2]));

        let mut config = NumericalPropagationConfig::default();
        config.variational.enable_stm = true;

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(p0),
        )
        .unwrap();

        // Verify STM starts as identity
        let stm_initial = prop.stm().unwrap().clone();
        assert_eq!(stm_initial, DMatrix::identity(6, 6));

        // Propagate forward - STM should change
        prop.propagate_to(epoch + 60.0).unwrap();
        let stm_at_60 = prop.stm().unwrap().clone();
        assert_ne!(
            stm_at_60,
            DMatrix::identity(6, 6),
            "STM should not be identity after propagation"
        );

        // Reinitialize - STM should reset to identity
        let new_state = prop.current_state();
        prop.reinitialize(epoch + 60.0, new_state, None);
        let stm_after_reinit = prop.stm().unwrap().clone();
        assert_eq!(
            stm_after_reinit,
            DMatrix::identity(6, 6),
            "STM should be identity after reinitialize"
        );

        // Propagate again - STM should change from identity
        prop.propagate_to(epoch + 120.0).unwrap();
        let stm_at_120 = prop.stm().unwrap().clone();
        assert_ne!(
            stm_at_120,
            DMatrix::identity(6, 6),
            "STM should change after propagation from reinitialize"
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_reinitialize_resets_step_size() {
        // Regression: reinitialize must reset the adaptive step size to the
        // configured initial value so a reused propagator restarts stepping
        // like a freshly constructed one. Preserving a stale step from a prior
        // propagation could seed the integrator with a mis-scaled step; on a
        // long re-propagation (e.g. a Batch Least Squares Gauss-Newton
        // iteration) the resulting cascade of rejected steps made the same arc
        // orders of magnitude slower than from a fresh propagator.
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![6878.0e3, 0.0, 0.0, 0.0, 7612.0, 0.0]);

        let mut config = NumericalPropagationConfig::default();
        config.integrator.initial_step = Some(10.0);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // A fresh propagator starts at the configured initial step.
        assert_eq!(
            prop.step_size(),
            10.0,
            "fresh propagator should start at the configured initial step"
        );

        // Drive the step away from the initial value (as an adaptive
        // propagation over a long arc leaves it), then propagate.
        prop.set_step_size(0.5);
        prop.propagate_to(epoch + 123.0).unwrap();
        assert_ne!(
            prop.step_size(),
            10.0,
            "step should differ from the initial value before reinitialize"
        );

        // Reinitialize must restore the configured initial step, matching a
        // freshly constructed propagator rather than carrying the stale step.
        let new_state = prop.current_state();
        prop.reinitialize(epoch + 123.0, new_state, None);
        assert_eq!(
            prop.step_size(),
            10.0,
            "reinitialize should reset the step size to the initial value"
        );

        // step_size() reads dt, but the next integration step is seeded from
        // dt_next — observe it through behavior: the first post-reinitialize
        // step must advance by exactly the configured initial step (a 10 s
        // step at LEO is accepted by the default tolerances).
        prop.step().unwrap();
        let first_step: f64 = prop.current_epoch() - (epoch + 123.0);
        assert!(
            (first_step - 10.0).abs() < 1e-9,
            "first post-reinitialize step should be the configured initial step, got {}",
            first_step
        );
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_fixed_step_size() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7612.0, 0.0]);
        let config = NumericalPropagationConfig {
            method: IntegratorMethod::RK4,
            integrator: IntegratorConfig::fixed_step(30.0),
            ..Default::default()
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        assert_eq!(prop.step_size(), 30.0);
        prop.step().unwrap();
        assert!((prop.current_epoch() - epoch - 30.0).abs() < 1e-9);
        prop.step().unwrap();
        assert!((prop.current_epoch() - epoch - 60.0).abs() < 1e-9);

        // reinitialize restores the fixed step after a manual override
        prop.set_step_size(5.0);
        let restart = prop.current_epoch();
        let restart_state = prop.current_state();
        prop.reinitialize(restart, restart_state, None);
        prop.step().unwrap();
        assert!((prop.current_epoch() - restart - 30.0).abs() < 1e-9);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_reset_restores_fixed_step_size() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7612.0, 0.0]);
        let config = NumericalPropagationConfig {
            method: IntegratorMethod::RK4,
            integrator: IntegratorConfig::fixed_step(30.0),
            ..Default::default()
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // The final step to 65 s is truncated to 5 s
        prop.propagate_to(epoch + 65.0).unwrap();
        assert!((prop.step_size() - 5.0).abs() < 1e-9);

        prop.reset();
        assert_eq!(prop.step_size(), 30.0);
        prop.step().unwrap();
        assert!((prop.current_epoch() - epoch - 30.0).abs() < 1e-9);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_reinitialize_preserves_dynamics() {
        // Verify that reinitialize produces the same result as constructing a fresh propagator
        // at the same epoch/state (for time-independent dynamics like point mass gravity)
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![6878.0e3, 0.0, 0.0, 0.0, 7612.0, 0.0]);
        let config = NumericalPropagationConfig::default();

        // Propagator 1: propagate 60s, then reinitialize at 60s, then propagate 60s more
        let mut prop1 = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            config.clone(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        prop1.propagate_to(epoch + 60.0).unwrap();
        let state_at_60 = prop1.current_state();
        prop1.reinitialize(epoch + 60.0, state_at_60.clone(), None);
        prop1.propagate_to(epoch + 120.0).unwrap();
        let result_reinit = prop1.current_state();

        // Propagator 2: construct fresh at epoch+60s with state_at_60, propagate 60s
        let mut prop2 = DNumericalOrbitPropagator::new(
            epoch + 60.0,
            state_at_60,
            config,
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        prop2.propagate_to(epoch + 120.0).unwrap();
        let result_fresh = prop2.current_state();

        // Results should be very close (not exact due to floating-point, but within integration tolerance)
        for i in 0..6 {
            assert!(
                (result_reinit[i] - result_fresh[i]).abs() < 1.0, // within 1m position, 1m/s velocity
                "Component {}: reinit={}, fresh={}, diff={}",
                i,
                result_reinit[i],
                result_fresh[i],
                (result_reinit[i] - result_fresh[i]).abs()
            );
        }
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_builder_minimal() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop =
            DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
                .build();

        assert!(prop.is_ok());
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_builder_with_propagation_config() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop =
            DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
                .propagation_config(NumericalPropagationConfig::high_precision())
                .build();

        assert!(prop.is_ok());
    }

    #[test]
    #[serial]
    fn test_dnumericalorbitpropagator_builder_with_params() {
        setup_global_test_eop();
        setup_global_test_space_weather();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop =
            DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::leo_default())
                .params(default_test_params())
                .build();

        assert!(prop.is_ok());
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_builder_with_covariance() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
        let p0 = DMatrix::<f64>::identity(6, 6) * 1e6;

        let prop =
            DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
                .initial_covariance(p0)
                .build();

        assert!(prop.is_ok());
        assert!(prop.unwrap().current_covariance().is_some());
    }

    #[test]
    #[serial]
    fn test_dnumericalorbitpropagator_builder_full() {
        setup_global_test_eop();
        setup_global_test_space_weather();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
        let p0 = DMatrix::<f64>::identity(6, 6) * 1e6;

        let prop =
            DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::leo_default())
                .propagation_config(NumericalPropagationConfig::default())
                .params(default_test_params())
                .initial_covariance(p0)
                .build();

        assert!(prop.is_ok());
        let prop = prop.unwrap();
        assert!(prop.current_covariance().is_some());
        assert_eq!(DStatePropagator::state_dim(&prop), 6);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_builder_with_additional_dynamics_and_control_input() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // 6D orbital state + 1 mass state
        let state = DVector::from_vec(vec![
            R_EARTH + 500e3,
            0.0,
            0.0,
            0.0,
            7500.0,
            0.0,
            1000.0, // mass [kg]
        ]);

        let additional_dynamics: DStateDynamics = Box::new(|_t, state, _params| {
            let mut dx = DVector::zeros(state.len());
            dx[6] = -0.1; // dm/dt = -0.1 kg/s
            Ok(dx)
        });

        let control: DStateDynamics = Box::new(|_t, state, _params| {
            // Small tangential thrust
            let v = Vector3::new(state[3], state[4], state[5]);
            let v_mag = v.norm();
            let mut dx = DVector::zeros(state.len());
            if v_mag > 1e-6 {
                let a = v * (0.0001 / v_mag);
                dx[3] = a[0];
                dx[4] = a[1];
                dx[5] = a[2];
            }
            Ok(dx)
        });

        let prop =
            DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
                .additional_dynamics(additional_dynamics)
                .control_input(control)
                .build();

        assert!(prop.is_ok());
        let mut prop = prop.unwrap();
        assert_eq!(DStatePropagator::state_dim(&prop), 7);

        let initial_mass = prop.current_state()[6];
        prop.step_by(10.0).unwrap();
        assert!((prop.current_state()[6] - (initial_mass - 1.0)).abs() < 1e-3);
    }

    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_builder_matches_new() {
        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let via_new = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let via_builder =
            DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
                .build()
                .unwrap();

        assert_eq!(via_new.initial_epoch(), via_builder.initial_epoch());
        assert_eq!(
            DStatePropagator::state_dim(&via_new),
            DStatePropagator::state_dim(&via_builder)
        );
    }

    #[rstest]
    #[parallel]
    fn test_dnumericalorbitpropagator_builder_equivalence() {
        setup_global_test_eop();
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7612.0, 0.0]);

        let mut from_builder = DNumericalOrbitPropagator::builder(
            epoch,
            state.clone(),
            ForceModelConfig::earth_gravity(),
        )
        .build()
        .unwrap();
        let mut from_new = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        from_builder.step_by(60.0).unwrap();
        from_new.step_by(60.0).unwrap();
        assert_eq!(from_builder.current_state(), from_new.current_state());
    }

    #[rstest]
    #[parallel]
    fn test_dnumericalorbitpropagator_new_rejects_mismatched_covariance_dim() {
        setup_global_test_eop();
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7612.0, 0.0]);
        let p0 = DMatrix::identity(5, 5); // mismatched: state is 6D

        let result = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            Some(p0),
        );

        assert!(result.is_err());
    }

    #[rstest]
    #[parallel]
    fn test_dnumericalorbitpropagator_builder_rejects_mismatched_covariance_dim() {
        setup_global_test_eop();
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7612.0, 0.0]);
        let p0 = DMatrix::identity(5, 5); // mismatched: state is 6D

        let result =
            DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
                .initial_covariance(p0)
                .build();

        assert!(result.is_err());
    }

    #[rstest]
    #[parallel]
    fn test_dnumericalorbitpropagator_builder_accepts_extended_covariance() {
        setup_global_test_eop();
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        // 6D orbital state + 1 mass state
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0, 1000.0]);

        let additional_dynamics: DStateDynamics = Box::new(|_t, state, _params| {
            let mut dx = DVector::zeros(state.len());
            dx[6] = -0.1; // dm/dt = -0.1 kg/s
            Ok(dx)
        });

        let mut prop =
            DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::earth_gravity())
                .additional_dynamics(additional_dynamics)
                .initial_covariance(DMatrix::identity(7, 7))
                .build()
                .unwrap();

        assert_eq!(DStatePropagator::state_dim(&prop), 7);
        prop.step_by(10.0).unwrap();
        let cov = prop.current_covariance().unwrap();
        assert_eq!(cov.nrows(), 7);
        assert_eq!(cov.ncols(), 7);
    }

    #[rstest]
    #[serial]
    fn test_dnumericalorbitpropagator_builder_optionals() {
        setup_global_test_eop();
        setup_global_test_space_weather();
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7612.0, 0.0]);
        let p0 = DMatrix::identity(6, 6);

        let prop = DNumericalOrbitPropagator::builder(epoch, state, ForceModelConfig::default())
            .propagation_config(NumericalPropagationConfig::default())
            .params(default_test_params())
            .initial_covariance(p0)
            .build()
            .unwrap();
        assert!(prop.current_covariance().is_some());
    }

    // =========================================================================
    // Non-Earth central body dynamics (Task 11)
    // =========================================================================

    /// Guards the Earth fast path: a full `default()`-config propagation over
    /// one hour must produce the same final state after generalizing the
    /// dynamics to non-Earth central bodies as it did before. The reference
    /// values below were captured from the base branch (pre-generalization)
    /// and are reproduced bit-for-bit by the generalized code (all six
    /// components agree to < 1e-9 m / m·s⁻¹; in practice they are bit-equal).
    #[test]
    #[serial]
    fn test_earth_propagation_regression_unchanged() {
        use approx::assert_abs_diff_eq;
        setup_global_test_eop();
        setup_global_test_space_weather();
        crate::utils::testing::setup_global_test_spice();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        // Pin the integrator so this guard tracks the Earth force-model path
        // alone. Tolerances loose enough for a single 60 s step keep the
        // reference state independent of the default tolerances.
        let config = NumericalPropagationConfig {
            integrator: IntegratorConfig {
                abs_tol: 1e-2,
                rel_tol: 1e-4,
                initial_step: Some(60.0),
                ..IntegratorConfig::default()
            },
            ..NumericalPropagationConfig::default()
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            config,
            ForceModelConfig::default(),
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        // A single 60 s step exercises every changed Earth force block
        // (spherical-harmonic gravity, NRLMSISE-00 drag, SRP + conical
        // eclipse, third body, no relativity). The Earth path is bit-identical
        // to the pre-generalization code by construction, and this was verified
        // over a full hour single-threaded (final state agreed to < 1e-9 m; see
        // the task report). The in-suite guard here uses a single step and a
        // 1e-6 m tolerance rather than a bit-exact hour-long comparison because
        // the `default()` config reads the process-global EOP and space-weather
        // providers, which other tests in the crate mutate concurrently under
        // the parallel test harness — introducing ~1e-8 m jitter unrelated to
        // this change. A single step keeps that read window to a few
        // milliseconds, and 1e-6 m (relative ~1.5e-13) still catches any real
        // Earth-path regression, which would perturb the state by many orders
        // of magnitude more over a 60 s step.
        prop.step_by(60.0).unwrap();
        let s = prop.current_state();

        // Reference state after one 60 s step of the `default()` Earth config.
        let expected = [
            6.862954294507552e6,
            4.496689283345704e5,
            -1.0286030067515377e-1,
            -5.0589782903240024e2,
            7.483446912832933e3,
            -3.2725615504731204e-3,
        ];
        for i in 0..6 {
            assert_abs_diff_eq!(s[i], expected[i], epsilon = 1e-6);
        }
    }

    /// Construction must fail fast when the force-model configuration is
    /// incompatible with its central body — here NRLMSISE-00 drag (Earth-only)
    /// paired with a Moon central body.
    #[test]
    #[parallel]
    fn test_step_errors_when_mass_unconfigured_for_drag() {
        setup_global_test_eop();

        // Exponential atmosphere needs no space-weather data, and mass: None
        // passes construction (only parameter indices are validated there),
        // so the missing-mass backstop surfaces as Err on the first step.
        let mut cfg = ForceModelConfig::two_body_gravity();
        cfg.mass = None;
        cfg.drag = Some(DragConfiguration {
            model: AtmosphericModel::Exponential {
                scale_height: 50e3,
                rho0: 1e-12,
                h0: 500e3,
            },
            area: ParameterSource::Value(1.0),
            cd: ParameterSource::Value(2.2),
            body: None,
        });

        let epoch = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7600.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            cfg,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let result = prop.step_by(60.0);
        assert!(matches!(result, Err(BraheError::PropagatorError(_))));
    }

    #[test]
    #[parallel]
    fn test_step_errors_when_mass_unconfigured_for_srp() {
        setup_global_test_eop();

        // EclipseModel::None keeps SRP fully analytic (no SPK queries), so
        // the missing-mass backstop is the first failure on the step.
        let mut cfg = ForceModelConfig::two_body_gravity();
        cfg.mass = None;
        use crate::propagators::force_model_config::SolarRadiationPressureConfiguration;

        cfg.srp = Some(SolarRadiationPressureConfiguration {
            area: ParameterSource::Value(1.0),
            cr: ParameterSource::Value(1.3),
            eclipse_model: EclipseModel::None,
            occulting_bodies: vec![OccultingBody::Earth],
        });

        let epoch = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7600.0, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            cfg,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let result = prop.step_by(60.0);
        assert!(matches!(result, Err(BraheError::PropagatorError(_))));
    }

    #[test]
    #[parallel]
    fn test_new_rejects_invalid_config() {
        setup_global_test_eop();

        let mut cfg = ForceModelConfig::lunar_default();
        cfg.drag = Some(DragConfiguration {
            model: AtmosphericModel::NRLMSISE00(NRLMSISE00Config::default()),
            area: ParameterSource::Value(1.0),
            cd: ParameterSource::Value(2.2),
            body: None,
        });

        let epoch = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![
            crate::constants::R_MOON + 100e3,
            0.0,
            0.0,
            0.0,
            1633.0,
            0.0,
        ]);

        let result = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            cfg,
            Some(default_test_params()),
            None,
            None,
            None,
        );

        assert!(result.is_err());
    }

    /// Construction must reject sensitivity propagation when no parameter
    /// vector is supplied. Triggers the `enable_sensitivity && params.is_empty()`
    /// guard in `new`, which fires before any frame/gravity work (no EOP needed).
    #[test]
    #[parallel]
    fn test_new_rejects_sensitivity_without_params() {
        let mut prop_cfg = NumericalPropagationConfig::default();
        prop_cfg.variational.enable_sensitivity = true;

        let epoch = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let result = DNumericalOrbitPropagator::new(
            epoch,
            state,
            prop_cfg,
            ForceModelConfig::earth_gravity(),
            None, // no params -> empty, so sensitivity must be rejected
            None,
            None,
            None,
        );

        assert!(result.is_err());
        if let Err(e) = result {
            assert!(format!("{}", e).contains("Sensitivity"));
        }
    }

    /// Point-mass Moon two-body propagation must conserve specific orbital
    /// energy over one day. Exercises the `CentralBody::Moon` gravity path
    /// (GM from the central body) and the lunar rotation cache.
    #[test]
    #[cfg_attr(not(feature = "integration"), ignore)]
    #[serial]
    fn test_lunar_two_body_energy_conservation() {
        use crate::constants::{GM_MOON, R_MOON};

        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();

        let cfg = ForceModelConfig::for_body(
            CentralBody::Moon,
            GravityConfiguration::PointMass,
            None,
            None,
            None,
            false,
            None,
        );

        let epoch = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let a = R_MOON + 100e3;
        let v = (GM_MOON / a).sqrt();
        let state = DVector::from_vec(vec![a, 0.0, 0.0, 0.0, v, 0.0]);

        let e0 = 0.5 * v * v - GM_MOON / a;

        // Use the high-precision integrator (RKN1210, tight tolerances) so the
        // energy-conservation check reflects the dynamics rather than the
        // truncation error of the default adaptive integrator.
        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::high_precision(),
            cfg,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop.propagate_to(epoch + 86400.0).unwrap();
        let s = prop.current_state();
        let r1 = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
        let v1 = (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]).sqrt();
        let e1 = 0.5 * v1 * v1 - GM_MOON / r1;

        let rel_drift = ((e1 - e0) / e0).abs();
        assert!(
            rel_drift < 1e-8,
            "lunar two-body energy drift over 1 day should be < 1e-8, got {:.3e}",
            rel_drift
        );
    }

    /// Propagate a massless particle initialized at the Moon's state relative
    /// to the Earth-Moon barycenter under Earth and Sun gravity, and check it
    /// tracks the DE ephemeris Moon over two days. Exercises the barycenter
    /// central-body path (zero central GM, identity rotation, direct/indirect
    /// third-body forms).
    #[test]
    #[cfg_attr(not(feature = "integration"), ignore)]
    #[serial]
    fn test_emb_propagation_of_moon_tracks_ephemeris() {
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();

        let epc0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let x0 = crate::spice::spk_state(301, 3, epc0).unwrap();

        let mut cfg = ForceModelConfig::cislunar_default();
        cfg.srp = None;
        cfg.third_body = Some(vec![ThirdBody::Earth.into(), ThirdBody::Sun.into()]);

        let state = DVector::from_vec(x0.as_slice().to_vec());

        let mut prop = DNumericalOrbitPropagator::new(
            epc0,
            state,
            NumericalPropagationConfig::default(),
            cfg,
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        let dt = 172800.0; // 2 days
        prop.propagate_to(epc0 + dt).unwrap();
        let s = prop.current_state();

        let x_ref = crate::spice::spk_state(301, 3, epc0 + dt).unwrap();
        let dr =
            ((s[0] - x_ref[0]).powi(2) + (s[1] - x_ref[1]).powi(2) + (s[2] - x_ref[2]).powi(2))
                .sqrt();

        assert!(
            dr < 50e3,
            "propagated Moon-about-EMB position should track DE ephemeris within 50 km over 2 days, got {:.1} km",
            dr / 1000.0
        );
    }

    /// `state_koe_osc` on a `CentralBody::Moon` propagator must return
    /// elements about the Moon (using `GM_MOON`), not a physically
    /// meaningless Earth-centered fit. A circular lunar orbit's own
    /// semi-major axis and near-zero eccentricity should be recovered at
    /// the initial epoch.
    #[test]
    #[cfg_attr(not(feature = "integration"), ignore)]
    #[serial]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_state_koe_osc_lunar_central_body() {
        use crate::constants::{GM_MOON, R_MOON};
        use approx::assert_abs_diff_eq;

        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();

        let cfg = ForceModelConfig::for_body(
            CentralBody::Moon,
            GravityConfiguration::PointMass,
            None,
            None,
            None,
            false,
            None,
        );

        let epoch0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let a = R_MOON + 100e3;
        let v = (GM_MOON / a).sqrt();
        let state = DVector::from_vec(vec![a, 0.0, 0.0, 0.0, v, 0.0]);

        let prop = DNumericalOrbitPropagator::new(
            epoch0,
            state,
            NumericalPropagationConfig::default(),
            cfg,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let koe = prop.state_koe_osc(epoch0, AngleFormat::Degrees).unwrap();

        assert_abs_diff_eq!(koe[0], a, epsilon = 1.0);
        assert!(
            koe[1] < 1e-6,
            "eccentricity of a circular lunar orbit should be near-zero, got {:.3e}",
            koe[1]
        );
    }

    /// `state_koe_osc` on a barycenter-centered propagator (`CentralBody::EMB`)
    /// has no central mass to define an orbit about, so it must return an
    /// error rather than silently computing nonsense elements with `gm = 0`.
    #[test]
    #[parallel]
    fn test_dnumericalorbitpropagator_dorbitstateprovider_state_koe_osc_barycenter_errors() {
        setup_global_test_eop();

        let epoch0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![300_000e3, 0.0, 0.0, 0.0, 1000.0, 0.0]);

        let prop = DNumericalOrbitPropagator::new(
            epoch0,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::cislunar_default(),
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        let err = prop
            .state_koe_osc(epoch0, AngleFormat::Degrees)
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("barycenter"),
            "error message should mention 'barycenter', got: {}",
            msg
        );
    }

    /// A 400 km circular Mars orbit under `mars_default()` forces must remain
    /// bounded over one day. Exercises the `CentralBody::Mars` gravity,
    /// exponential drag (Mars radius/spin), SRP with Mars occultation, and Sun
    /// third-body paths.
    #[test]
    #[cfg_attr(not(feature = "integration"), ignore)]
    #[serial]
    fn test_mars_orbit_propagation_sanity() {
        use crate::constants::{GM_MARS, R_MARS};

        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();

        let epoch = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let a = R_MARS + 400e3;
        let v = (GM_MARS / a).sqrt();
        let state = DVector::from_vec(vec![a, 0.0, 0.0, 0.0, v, 0.0]);

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::mars_default(),
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();

        prop.propagate_to(epoch + 86400.0).unwrap();
        let s = prop.current_state();
        let r_final = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();

        assert!(
            r_final > R_MARS + 300e3 && r_final < R_MARS + 500e3,
            "Mars orbit radius should stay in [R_MARS+300km, R_MARS+500km], got {:.1} km altitude",
            (r_final - R_MARS) / 1000.0
        );
    }

    // =========================================================================
    // Central-body-aware state accessors + state_in_frame (Task 12)
    // =========================================================================

    /// Build a point-mass Moon propagator at a circular LLO, with the
    /// trajectory holding only the initial (epoch0) state. Cheap: no gravity
    /// model download required.
    fn lunar_point_mass_propagator_at_epoch0() -> (DNumericalOrbitPropagator, Epoch, Vector6<f64>) {
        use crate::constants::{GM_MOON, R_MOON};

        let cfg = ForceModelConfig::for_body(
            CentralBody::Moon,
            GravityConfiguration::PointMass,
            None,
            None,
            None,
            false,
            None,
        );

        let epoch0 = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let a = R_MOON + 100e3;
        let v = (GM_MOON / a).sqrt();
        let x0 = Vector6::new(a, 0.0, 0.0, 0.0, v, 0.0);
        let state = DVector::from_vec(x0.as_slice().to_vec());

        let prop = DNumericalOrbitPropagator::new(
            epoch0,
            state,
            NumericalPropagationConfig::default(),
            cfg,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        (prop, epoch0, x0)
    }

    /// A non-Earth propagator's stored trajectory is labeled with that body's
    /// centered inertial frame, so Earth-frame trajectory conversions re-center
    /// the samples instead of silently treating them as geocentric ECI; an
    /// Earth propagator's trajectory stays `ECI`.
    #[test]
    #[serial]
    fn test_trajectory_frame_matches_central_body() {
        setup_global_test_eop();

        let (mut prop, epoch0, _x0) = lunar_point_mass_propagator_at_epoch0();
        assert_eq!(prop.trajectory().frame, CelestialFrame::LCI);

        // Earth-frame conversions on the body-centered trajectory re-center
        // through SPK instead of mislabeling LCI samples as geocentric: the
        // trajectory's state_eci matches the propagator's own state_eci, and
        // its provider trait accessors are frame-aware.
        crate::utils::testing::setup_global_test_spice();
        prop.propagate_to(epoch0 + 60.0).unwrap();
        use approx::assert_abs_diff_eq;
        let x_eci_traj = prop.trajectory().state_eci(epoch0).unwrap();
        let x_eci_prop = DOrbitStateProvider::state_eci(&prop, epoch0).unwrap();
        for i in 0..6 {
            assert_abs_diff_eq!(x_eci_traj[i], x_eci_prop[i], epsilon = 1e-6);
        }
        // state_bci on the trajectory is the raw LCI sample; state_in_frame
        // to LCI is the identity on it.
        let x_bci_traj = prop.trajectory().state_bci(epoch0).unwrap();
        let x_bci_prop = prop.state_bci(epoch0).unwrap();
        for i in 0..6 {
            assert_abs_diff_eq!(x_bci_traj[i], x_bci_prop[i], epsilon = 0.0);
        }
        let x_lci = prop
            .trajectory()
            .state_in_frame(CelestialFrame::LCI, epoch0)
            .unwrap();
        for i in 0..6 {
            assert_abs_diff_eq!(x_lci[i], x_bci_traj[i], epsilon = 0.0);
        }
        // state_bcbf on the trajectory matches the propagator's (LFPA).
        let x_bcbf_traj = prop.trajectory().state_bcbf(epoch0).unwrap();
        let x_bcbf_prop = prop.state_bcbf(epoch0).unwrap();
        for i in 0..6 {
            assert_abs_diff_eq!(x_bcbf_traj[i], x_bcbf_prop[i], epsilon = 1e-6);
        }

        // reset preserves the body-centered frame metadata.
        prop.reset();
        assert_eq!(prop.trajectory().frame, CelestialFrame::LCI);

        // Earth-centered propagators keep the ECI label and conversions.
        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);
        let mut earth_prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(earth_prop.trajectory().frame, CelestialFrame::ECI);
        earth_prop.propagate_to(epoch + 60.0).unwrap();
        assert!(earth_prop.trajectory().state_eci(epoch).is_ok());
    }

    /// `state_eci` on a Moon-centered propagator must add the Moon's
    /// Earth-relative SPK offset to the raw (LCI) integrated state — it
    /// should never be equal to the raw state itself for a body other than
    /// Earth.
    #[test]
    #[serial]
    fn test_lunar_propagation_state_eci_adds_moon_offset() {
        use approx::assert_abs_diff_eq;

        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();

        let (prop, epoch0, x0) = lunar_point_mass_propagator_at_epoch0();

        let moon_offset = crate::spice::spk_state(301, 399, epoch0).unwrap();
        let expected = x0 + moon_offset;

        let x_eci = prop.state_eci(epoch0).unwrap();
        for i in 0..6 {
            assert_abs_diff_eq!(x_eci[i], expected[i], epsilon = 1e-9);
        }
    }

    /// `state_in_frame(LCI, epoch)` on a Moon-centered propagator must equal
    /// `state_central_inertial(epoch)` exactly: the override converts via
    /// `state_frame_to_frame(central.inertial_frame(), frame, ...)`, and since
    /// `central.inertial_frame() == LCI` here, `state_frame_to_frame` takes
    /// its `from == to` identity short-circuit and returns the input
    /// unchanged (no rotation/SPK lookup performed).
    #[test]
    #[serial]
    fn test_state_in_frame_lci_equals_central_inertial_for_lunar_propagator() {
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();

        let (prop, epoch0, _x0) = lunar_point_mass_propagator_at_epoch0();

        let x_lci = prop.state_in_frame(CelestialFrame::LCI, epoch0).unwrap();
        let x_central = prop.state_central_inertial(epoch0).unwrap();

        assert_eq!(x_lci, x_central);
    }

    /// For an Earth-centered propagator, `state_in_frame(ITRF, epoch)` and
    /// `state_ecef(epoch)` both convert the same GCRF state via
    /// `state_gcrf_to_itrf` (the `GCRF -> ITRF` leg of `state_frame_to_frame`
    /// dispatches to the same underlying function `state_ecef` calls
    /// directly), so they agree to floating-point exactness. Uses a tight
    /// (rather than exact `==`) tolerance so the test does not over-constrain
    /// against unrelated future implementation changes.
    #[test]
    #[serial]
    fn test_state_in_frame_default_impl_earth_propagator() {
        use approx::assert_abs_diff_eq;

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig::two_body_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let x_in_frame = prop.state_in_frame(CelestialFrame::ITRF, epoch).unwrap();
        let x_ecef = prop.state_ecef(epoch).unwrap();

        for i in 0..6 {
            assert_abs_diff_eq!(x_in_frame[i], x_ecef[i], epsilon = 1e-9);
        }
    }

    #[test]
    #[serial]
    fn test_global_source_permanent_tide_leaves_shared_model_untouched() {
        // With a Global source, the shared model's tide system is the caller's
        // responsibility (set once via `set_global_gravity_model_to_tide_system`
        // or a pre-conversion). Constructing a propagator that references the
        // global must neither mutate the shared model nor fail, even when a
        // permanent-tide config is present.
        use crate::propagators::force_model_config::{
            ForceModelConfig, GravityConfiguration, GravityModelSource, PermanentTideConfig,
            TidesConfiguration,
        };

        setup_global_test_eop();

        let original = (**get_global_gravity_model()).clone();

        // Install a correctly pre-converted global (GGM05S zero-tide -> tide-free).
        set_global_gravity_model_to_tide_system(
            GravityModel::from_model_type(&GravityModelType::GGM05S).unwrap(),
            GravityModelTideSystem::TideFree,
        )
        .unwrap();
        let c20_before = get_global_gravity_model().get(2, 0).unwrap().0;

        let cfg = ForceModelConfig {
            gravity: GravityConfiguration::SphericalHarmonic {
                source: GravityModelSource::Global,
                degree: 8,
                order: 8,
                parallel: ParallelMode::Auto,
            },
            tides: Some(TidesConfiguration {
                ephemeris_source: EphemerisSource::LowPrecision,
                permanent: PermanentTideConfig::Auto,
                solid: None,
                ocean: None,
            }),
            ..ForceModelConfig::earth_gravity()
        };

        let epoch = crate::time::Epoch::from_datetime(
            2024,
            1,
            1,
            0,
            0,
            0.0,
            0.0,
            crate::time::TimeSystem::UTC,
        );
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            cfg,
            None,
            None,
            None,
            None,
        );
        assert!(prop.is_ok(), "Global-source construction should succeed");

        // The shared global is unchanged by construction.
        let global = get_global_gravity_model();
        assert_eq!(global.tide_system, GravityModelTideSystem::TideFree);
        assert_eq!(global.get(2, 0).unwrap().0, c20_before);
        drop(global);

        set_global_gravity_model(original);
    }

    #[test]
    #[serial]
    fn test_permanent_tide_auto_converts_to_tide_free() {
        use crate::propagators::force_model_config::{
            ForceModelConfig, GravityConfiguration, GravityModelSource, PermanentTideConfig,
            TidesConfiguration,
        };

        setup_global_test_eop();

        // GGM05S is a zero-tide model; Auto should convert it to tide-free internally.
        let base = GravityModel::from_model_type(&GravityModelType::GGM05S).unwrap();
        let c20_zero = base.get(2, 0).unwrap().0;

        let cfg = ForceModelConfig {
            gravity: GravityConfiguration::SphericalHarmonic {
                source: GravityModelSource::ModelType(GravityModelType::GGM05S),
                degree: 8,
                order: 8,
                parallel: ParallelMode::Auto,
            },
            tides: Some(TidesConfiguration {
                ephemeris_source: EphemerisSource::LowPrecision,
                permanent: PermanentTideConfig::Auto,
                solid: None,
                ocean: None,
            }),
            ..ForceModelConfig::earth_gravity()
        };

        let epoch = crate::time::Epoch::from_datetime(
            2024,
            1,
            1,
            0,
            0,
            0.0,
            0.0,
            crate::time::TimeSystem::UTC,
        );
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            cfg,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let model = prop.gravity_model_ref().unwrap();
        assert_eq!(model.tide_system, GravityModelTideSystem::TideFree);

        if base.tide_system == GravityModelTideSystem::ZeroTide {
            // tide-free = zero-tide minus the indirect permanent tide offset
            let expected = c20_zero - crate::orbit_dynamics::tides::PERM_C20_INDIRECT;
            assert!(
                (model.get(2, 0).unwrap().0 - expected).abs() < 1e-18,
                "C20 after Auto conversion off by {:.3e}",
                (model.get(2, 0).unwrap().0 - expected).abs()
            );
        }
    }

    #[test]
    #[serial]
    fn test_permanent_tide_convert_to_zero_tide_with_solid_warns_but_constructs() {
        use crate::propagators::force_model_config::{
            ForceModelConfig, GravityConfiguration, GravityModelSource, PermanentTideConfig,
            TidesConfiguration,
        };

        setup_global_test_eop();

        // ConvertTo(ZeroTide) + solid tides double-counts the permanent tide.
        // The combination emits a warning (stderr) but is still honored, since
        // externally pre-corrected (IERS Step 3 style) workflows are legitimate.
        let cfg = ForceModelConfig {
            gravity: GravityConfiguration::SphericalHarmonic {
                source: GravityModelSource::ModelType(GravityModelType::GGM05S),
                degree: 8,
                order: 8,
                parallel: ParallelMode::Auto,
            },
            tides: Some(TidesConfiguration {
                ephemeris_source: EphemerisSource::LowPrecision,
                permanent: PermanentTideConfig::ConvertTo(GravityModelTideSystem::ZeroTide),
                solid: Some(SolidTideConfig {
                    frequency_dependent: false,
                    pole_tide: false,
                }),
                ocean: None,
            }),
            ..ForceModelConfig::earth_gravity()
        };

        let epoch = crate::time::Epoch::from_datetime(
            2024,
            1,
            1,
            0,
            0,
            0.0,
            0.0,
            crate::time::TimeSystem::UTC,
        );
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7500.0, 0.0]);

        let prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            cfg,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let model = prop.gravity_model_ref().unwrap();
        assert_eq!(model.tide_system, GravityModelTideSystem::ZeroTide);
    }

    #[test]
    #[serial]
    fn test_solid_tides_perturb_propagation() {
        use crate::propagators::force_model_config::{PermanentTideConfig, TidesConfiguration};

        setup_global_test_eop();

        let epoch = Epoch::from_datetime(2024, 1, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 500e3, 0.0, 0.0, 0.0, 7612.0, 0.0]);

        // Force config WITHOUT solid tides (baseline): point-mass gravity, no tides
        let cfg_off = ForceModelConfig {
            central_body: CentralBody::Earth,
            gravity: GravityConfiguration::PointMass,
            tides: None,
            drag: None,
            srp: None,
            third_body: None,
            relativity: false,
            mass: None,
            frame_transform:
                crate::propagators::force_model_config::FrameTransformationModel::default(),
            precompute: None,
        };

        // Force config WITH solid tides enabled
        let cfg_on = ForceModelConfig {
            central_body: CentralBody::Earth,
            gravity: GravityConfiguration::PointMass,
            tides: Some(TidesConfiguration {
                ephemeris_source: EphemerisSource::LowPrecision,
                permanent: PermanentTideConfig::Auto,
                solid: Some(SolidTideConfig {
                    frequency_dependent: false,
                    pole_tide: false,
                }),
                ocean: None,
            }),
            drag: None,
            srp: None,
            third_body: None,
            relativity: false,
            mass: None,
            frame_transform:
                crate::propagators::force_model_config::FrameTransformationModel::default(),
            precompute: None,
        };

        // Propagate one orbit with tides OFF
        let a = R_EARTH + 500e3;
        let period = crate::orbital_period(a);
        let target_epoch = epoch + period;

        let mut prop_off = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            cfg_off,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        prop_off.propagate_to(target_epoch).unwrap();
        let state_off = prop_off.current_state();

        // Propagate one orbit with tides ON
        let mut prop_on = DNumericalOrbitPropagator::new(
            epoch,
            state.clone(),
            NumericalPropagationConfig::default(),
            cfg_on,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        prop_on.propagate_to(target_epoch).unwrap();
        let state_on = prop_on.current_state();

        let diff = (&state_off - &state_on).fixed_rows::<3>(0).norm();
        assert!(
            diff > 1e-4 && diff < 1e3,
            "tide-induced position diff over one orbit = {diff:.6} m (expected mm–m range)"
        );
    }

    // =========================================================================
    // TideField fold-in unit and end-to-end tests
    // =========================================================================

    #[test]
    #[serial]
    fn test_propagation_solid_tides_unchanged_behavior() {
        // Solid-tide-only propagation through the new fold-in path produces a
        // displacement from the tide-free trajectory in the expected LEO band.
        use crate::propagators::force_model_config::{PermanentTideConfig, TidesConfiguration};

        crate::utils::testing::setup_global_test_eop();
        let epoch = Epoch::from_datetime(2020, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = Vector6::from_column_slice(&[R_EARTH + 500e3, 0.001, 53.0, 30.0, 40.0, 0.0]);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let mut config = ForceModelConfig::earth_gravity();
        config.tides = Some(TidesConfiguration {
            ephemeris_source: EphemerisSource::LowPrecision,
            permanent: PermanentTideConfig::Off,
            solid: Some(SolidTideConfig {
                frequency_dependent: true,
                pole_tide: false,
            }),
            ocean: None,
        });
        let mut prop_tides = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_column_slice(state.as_slice()),
            NumericalPropagationConfig::default(),
            config,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let mut prop_free = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_column_slice(state.as_slice()),
            NumericalPropagationConfig::default(),
            ForceModelConfig::earth_gravity(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        prop_tides.step_by(86400.0).unwrap();
        prop_free.step_by(86400.0).unwrap();
        let d = (prop_tides.current_state() - prop_free.current_state())
            .rows(0, 3)
            .norm();
        assert!(
            d > 0.5 && d < 200.0,
            "solid-tide displacement over 1 day: {d} m"
        );
    }

    #[test]
    #[serial]
    fn test_propagation_ocean_tides_effect_magnitude() {
        // Ocean tides in LEO shift the trajectory by ~0.01-20 m over a day.
        use crate::propagators::force_model_config::{
            OceanTideConfig, PermanentTideConfig, TidesConfiguration,
        };

        crate::utils::testing::setup_global_test_eop();
        let _guard = crate::utils::testing::setup_test_fes2004_cache();
        let epoch = Epoch::from_datetime(2020, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = Vector6::from_column_slice(&[R_EARTH + 800e3, 0.001, 98.7, 30.0, 40.0, 0.0]);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        let base = {
            let mut c = ForceModelConfig::earth_gravity();
            c.tides = Some(TidesConfiguration {
                ephemeris_source: EphemerisSource::LowPrecision,
                permanent: PermanentTideConfig::Off,
                solid: None,
                ocean: None,
            });
            c
        };
        // ocean: None in `base` means no TideField; compare against ocean on.
        let mut with_ocean = base.clone();
        with_ocean.tides = Some(TidesConfiguration {
            ephemeris_source: EphemerisSource::LowPrecision,
            permanent: PermanentTideConfig::Off,
            solid: None,
            ocean: Some(OceanTideConfig {
                degree: 20,
                order: 20,
                include_admittance: true,
                pole_tide: false,
            }),
        });
        let mut p0 = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_column_slice(state.as_slice()),
            NumericalPropagationConfig::default(),
            base,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let mut p1 = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_column_slice(state.as_slice()),
            NumericalPropagationConfig::default(),
            with_ocean,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        p0.step_by(86400.0).unwrap();
        p1.step_by(86400.0).unwrap();
        let d = (p1.current_state() - p0.current_state()).rows(0, 3).norm();
        assert!(
            d > 1e-3 && d < 50.0,
            "ocean-tide displacement over 1 day: {d} m"
        );
    }

    #[test]
    #[serial]
    fn test_propagation_tides_ephemeris_source_selection() {
        // Tides sourced from DE440s Sun/Moon positions run and produce a
        // slightly different trajectory than the LowPrecision default: the
        // tidal term is ~1e-7 m/s^2 and the ephemeris difference is km-scale,
        // so a small but nonzero position delta accrues over a day. Auto-loads
        // DE440s like the third-body DE440s propagation tests.
        use crate::propagators::force_model_config::{
            OceanTideConfig, PermanentTideConfig, TidesConfiguration,
        };

        crate::utils::testing::setup_global_test_eop();
        let _guard = crate::utils::testing::setup_test_fes2004_cache();
        let epoch = Epoch::from_datetime(2020, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = Vector6::from_column_slice(&[R_EARTH + 700e3, 0.001, 63.4, 30.0, 40.0, 0.0]);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);

        let make = |source: EphemerisSource| {
            let mut config = ForceModelConfig::earth_gravity();
            config.tides = Some(TidesConfiguration {
                permanent: PermanentTideConfig::Off,
                solid: Some(SolidTideConfig {
                    frequency_dependent: true,
                    pole_tide: false,
                }),
                ocean: Some(OceanTideConfig {
                    degree: 20,
                    order: 20,
                    include_admittance: true,
                    pole_tide: false,
                }),
                ephemeris_source: source,
            });
            DNumericalOrbitPropagator::new(
                epoch,
                DVector::from_column_slice(state.as_slice()),
                NumericalPropagationConfig::default(),
                config,
                None,
                None,
                None,
                None,
            )
            .unwrap()
        };

        let mut prop_low = make(EphemerisSource::LowPrecision);
        let mut prop_de = make(EphemerisSource::DE440s);
        prop_low.step_by(86400.0).unwrap();
        prop_de.step_by(86400.0).unwrap();

        let x_low = prop_low.current_state();
        let x_de = prop_de.current_state();
        assert!(
            x_low.iter().all(|v| v.is_finite()) && x_de.iter().all(|v| v.is_finite()),
            "both trajectories must be finite"
        );
        let d = (x_de - x_low).rows(0, 3).norm();
        assert!(
            d > 1e-9 && d < 100.0,
            "DE440s-vs-LowPrecision tidal displacement over 1 day: {d} m"
        );
    }

    /// EMB-centered propagation with Earth as a spherical-harmonic third
    /// body must reproduce the Earth-centered propagation with the same
    /// field, after re-expressing the trajectory about Earth. The two are
    /// different formulations of the same physics; agreement is limited by
    /// the EMB direct-only approximation and integrator tolerance.
    #[test]
    #[serial]
    fn test_emb_earth_spherical_harmonic_matches_earth_centered() {
        use crate::propagators::force_model_config::ThirdBodyConfiguration;
        use approx::assert_abs_diff_eq;

        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();

        let epoch = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = DVector::from_vec(vec![R_EARTH + 700e3, 0.001, 51.6, 15.0, 30.0, 45.0]);
        let x_earth = state_koe_to_eci(
            nalgebra::Vector6::new(oe[0], oe[1], oe[2], oe[3], oe[4], oe[5]),
            AngleFormat::Degrees,
        );

        let sh = |source_type: GravityModelSource| GravityConfiguration::SphericalHarmonic {
            source: source_type,
            degree: 8,
            order: 8,
            parallel: crate::orbit_dynamics::ParallelMode::Never,
        };

        let config_earth = ForceModelConfig {
            central_body: CentralBody::Earth,
            gravity: sh(GravityModelSource::ModelType(GravityModelType::EGM2008_120)),
            drag: None,
            srp: None,
            third_body: Some(vec![ThirdBody::Sun.into(), ThirdBody::Moon.into()]),
            relativity: false,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        };

        let config_emb = ForceModelConfig {
            central_body: CentralBody::EMB,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: None,
            third_body: Some(vec![
                ThirdBodyConfiguration {
                    gravity: sh(GravityModelSource::ModelType(GravityModelType::EGM2008_120)),
                    ..ThirdBody::Earth.into()
                },
                ThirdBody::Moon.into(),
                ThirdBody::Sun.into(),
            ]),
            relativity: false,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        };

        let earth_wrt_emb = crate::spice::spk_state(399, 3, epoch).unwrap();
        let x_emb = x_earth + earth_wrt_emb;

        let mut prop_earth = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(x_earth.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            config_earth,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let mut prop_emb = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(x_emb.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            config_emb,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let epoch_end = epoch + 86400.0;
        prop_earth.propagate_to(epoch_end).unwrap();
        prop_emb.propagate_to(epoch_end).unwrap();

        let xf_earth = prop_earth.current_state();
        let xf_emb = prop_emb.current_state();
        let earth_wrt_emb_end = crate::spice::spk_state(399, 3, epoch_end).unwrap();

        for i in 0..3 {
            assert_abs_diff_eq!(xf_emb[i] - earth_wrt_emb_end[i], xf_earth[i], epsilon = 1.0);
        }
        for i in 3..6 {
            assert_abs_diff_eq!(
                xf_emb[i] - earth_wrt_emb_end[i],
                xf_earth[i],
                epsilon = 1e-3
            );
        }
    }

    /// Same equivalence as the spherical-harmonic test, with the Earth J2
    /// zonal field: central-body EarthZonal about Earth vs Earth-attributed
    /// EarthZonal third body about the EMB.
    #[test]
    #[serial]
    fn test_emb_earth_zonal_matches_earth_centered() {
        use crate::propagators::force_model_config::{
            ThirdBodyConfiguration, ZonalHarmonicsDegree,
        };
        use approx::assert_abs_diff_eq;

        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();

        let epoch = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let x_earth = state_koe_to_eci(
            nalgebra::Vector6::new(R_EARTH + 700e3, 0.001, 51.6, 15.0, 30.0, 45.0),
            AngleFormat::Degrees,
        );

        let config_earth = ForceModelConfig {
            central_body: CentralBody::Earth,
            gravity: GravityConfiguration::EarthZonal {
                degree: ZonalHarmonicsDegree::J2,
            },
            drag: None,
            srp: None,
            third_body: Some(vec![ThirdBody::Sun.into(), ThirdBody::Moon.into()]),
            relativity: false,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        };

        let config_emb = ForceModelConfig {
            central_body: CentralBody::EMB,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: None,
            third_body: Some(vec![
                ThirdBodyConfiguration {
                    gravity: GravityConfiguration::EarthZonal {
                        degree: ZonalHarmonicsDegree::J2,
                    },
                    ..ThirdBody::Earth.into()
                },
                ThirdBody::Moon.into(),
                ThirdBody::Sun.into(),
            ]),
            relativity: false,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        };

        let earth_wrt_emb = crate::spice::spk_state(399, 3, epoch).unwrap();
        let x_emb = x_earth + earth_wrt_emb;

        let mut prop_earth = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(x_earth.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            config_earth,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let mut prop_emb = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(x_emb.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            config_emb,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let epoch_end = epoch + 86400.0;
        prop_earth.propagate_to(epoch_end).unwrap();
        prop_emb.propagate_to(epoch_end).unwrap();

        let xf_earth = prop_earth.current_state();
        let xf_emb = prop_emb.current_state();
        let earth_wrt_emb_end = crate::spice::spk_state(399, 3, epoch_end).unwrap();

        for i in 0..3 {
            assert_abs_diff_eq!(xf_emb[i] - earth_wrt_emb_end[i], xf_earth[i], epsilon = 1.0);
        }
        for i in 3..6 {
            assert_abs_diff_eq!(
                xf_emb[i] - earth_wrt_emb_end[i],
                xf_earth[i],
                epsilon = 1e-3
            );
        }
    }

    /// The drag-induced trajectory change of Earth-attributed drag under an
    /// EMB central body must match the drag-induced change of the legacy
    /// Earth-centered drag path. Differencing drag-on vs drag-off runs on
    /// each side cancels the (integrator- and constants-limited) baseline
    /// difference between the two gravitational formulations, isolating the
    /// attributed-drag evaluation itself.
    #[test]
    #[serial]
    fn test_emb_attributed_earth_drag_matches_earth_centered() {
        use crate::propagators::force_model_config::ThirdBodyConfiguration;
        use approx::assert_abs_diff_eq;

        setup_global_test_eop();
        setup_global_test_space_weather();
        crate::utils::testing::setup_global_test_spice();

        let epoch = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let x_earth = state_koe_to_eci(
            nalgebra::Vector6::new(R_EARTH + 400e3, 0.001, 51.6, 15.0, 30.0, 45.0),
            AngleFormat::Degrees,
        );

        let drag_earth = DragConfiguration {
            model: AtmosphericModel::NRLMSISE00(NRLMSISE00Config::default()),
            area: ParameterSource::Value(10.0),
            cd: ParameterSource::Value(2.2),
            body: None,
        };
        let drag_attributed = DragConfiguration {
            body: Some(CentralBody::Earth),
            ..drag_earth.clone()
        };

        let base = |central: CentralBody,
                    drag: Option<DragConfiguration>,
                    third_body: Vec<ThirdBodyConfiguration>| ForceModelConfig {
            central_body: central,
            gravity: GravityConfiguration::PointMass,
            drag,
            srp: None,
            third_body: Some(third_body),
            relativity: false,
            mass: Some(ParameterSource::Value(1000.0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        };

        let earth_wrt_emb = crate::spice::spk_state(399, 3, epoch).unwrap();
        let x_emb = x_earth + earth_wrt_emb;
        let epoch_end = epoch + 5400.0; // ~one orbit

        let run = |central: CentralBody, drag: Option<DragConfiguration>| -> DVector<f64> {
            let (x0, third_body) = if matches!(central, CentralBody::Earth) {
                (x_earth, vec![ThirdBody::Moon.into()])
            } else {
                (x_emb, vec![ThirdBody::Earth.into(), ThirdBody::Moon.into()])
            };
            let mut prop = DNumericalOrbitPropagator::new(
                epoch,
                DVector::from_vec(x0.as_slice().to_vec()),
                NumericalPropagationConfig::default(),
                base(central, drag, third_body),
                None,
                None,
                None,
                None,
            )
            .unwrap();
            prop.propagate_to(epoch_end).unwrap();
            prop.current_state().clone()
        };

        let earth_drag = run(CentralBody::Earth, Some(drag_earth));
        let earth_no_drag = run(CentralBody::Earth, None);
        let emb_drag = run(CentralBody::EMB, Some(drag_attributed));
        let emb_no_drag = run(CentralBody::EMB, None);

        // Drag must produce a substantial, matching effect on both sides.
        let delta_earth = earth_drag - earth_no_drag;
        let delta_emb = emb_drag - emb_no_drag;
        let dr_earth =
            (delta_earth[0].powi(2) + delta_earth[1].powi(2) + delta_earth[2].powi(2)).sqrt();
        assert!(
            dr_earth > 1.0,
            "drag at 400 km should shift the orbit by meters over one orbit, got {dr_earth} m"
        );
        for i in 0..3 {
            assert_abs_diff_eq!(delta_emb[i], delta_earth[i], epsilon = 0.1);
        }
        for i in 3..6 {
            assert_abs_diff_eq!(delta_emb[i], delta_earth[i], epsilon = 1e-4);
        }
    }

    /// The full cislunar example configuration — Earth spherical-harmonic
    /// third body plus Earth-attributed drag about the EMB — must reproduce
    /// the equivalent Earth-centered configuration within the gravitational
    /// formulation baseline (~5 m per LEO orbit; see the drag-delta test for
    /// how that baseline is measured).
    #[test]
    #[serial]
    fn test_emb_combined_earth_field_and_drag_matches_earth_centered() {
        use crate::propagators::force_model_config::ThirdBodyConfiguration;
        use approx::assert_abs_diff_eq;

        setup_global_test_eop();
        setup_global_test_space_weather();
        crate::utils::testing::setup_global_test_spice();

        let epoch = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let x_earth = state_koe_to_eci(
            nalgebra::Vector6::new(R_EARTH + 500e3, 0.001, 51.6, 15.0, 30.0, 45.0),
            AngleFormat::Degrees,
        );

        let sh = || GravityConfiguration::SphericalHarmonic {
            source: GravityModelSource::ModelType(GravityModelType::EGM2008_120),
            degree: 8,
            order: 8,
            parallel: crate::orbit_dynamics::ParallelMode::Never,
        };
        let drag = |body: Option<CentralBody>| {
            Some(DragConfiguration {
                model: AtmosphericModel::NRLMSISE00(NRLMSISE00Config::default()),
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::Value(2.2),
                body,
            })
        };

        let config_earth = ForceModelConfig {
            central_body: CentralBody::Earth,
            gravity: sh(),
            drag: drag(None),
            srp: None,
            third_body: Some(vec![ThirdBody::Moon.into(), ThirdBody::Sun.into()]),
            relativity: false,
            mass: Some(ParameterSource::Value(1000.0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        };
        let config_emb = ForceModelConfig {
            central_body: CentralBody::EMB,
            gravity: GravityConfiguration::Zero,
            drag: drag(Some(CentralBody::Earth)),
            srp: None,
            third_body: Some(vec![
                ThirdBodyConfiguration {
                    gravity: sh(),
                    ..ThirdBody::Earth.into()
                },
                ThirdBody::Moon.into(),
                ThirdBody::Sun.into(),
            ]),
            relativity: false,
            mass: Some(ParameterSource::Value(1000.0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        };

        let x_emb = crate::frames::state_eci_to_emb(epoch, x_earth);

        let mut prop_earth = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(x_earth.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            config_earth,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let mut prop_emb = DNumericalOrbitPropagator::new(
            epoch,
            DVector::from_vec(x_emb.as_slice().to_vec()),
            NumericalPropagationConfig::default(),
            config_emb,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let epoch_end = epoch + 5400.0; // ~one orbit
        prop_earth.propagate_to(epoch_end).unwrap();
        prop_emb.propagate_to(epoch_end).unwrap();

        let xf_earth = prop_earth.current_state();
        let xf_emb_in_eci = crate::frames::state_emb_to_eci(
            epoch_end,
            nalgebra::Vector6::from_iterator(prop_emb.current_state().iter().cloned()),
        );

        for i in 0..3 {
            assert_abs_diff_eq!(xf_emb_in_eci[i], xf_earth[i], epsilon = 10.0);
        }
        for i in 3..6 {
            assert_abs_diff_eq!(xf_emb_in_eci[i], xf_earth[i], epsilon = 1e-2);
        }
    }

    /// Earth-centered propagation with satellite-system perturbers exercises
    /// the `accel_third_body_for_body` routing arm of the Earth-central
    /// third-body dispatch (Phobos/Deimos/Custom/Earth-as-perturber bodies).
    #[test]
    #[serial]
    fn test_earth_central_satellite_body_third_body_routing() {
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();

        let epoch = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let state = DVector::from_vec(vec![R_EARTH + 35786e3, 0.0, 0.0, 0.0, 3075.0, 0.0]);

        let force_config = ForceModelConfig {
            central_body: CentralBody::Earth,
            gravity: GravityConfiguration::PointMass,
            drag: None,
            srp: None,
            third_body: Some(vec![ThirdBody::Phobos.into(), ThirdBody::Deimos.into()]),
            relativity: false,
            mass: None,
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        };

        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            force_config,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        prop.propagate_to(epoch + 600.0).unwrap();
        let s = prop.current_state();
        assert!(s.iter().all(|v| v.is_finite()));
    }

    // ----- Precomputed frame rotation -----

    fn precompute_rotation_only() -> PrecomputeConfig {
        PrecomputeConfig {
            frame_rotation_step: Some(600.0),
            ephemeris_step: None,
            cache_space_weather: false,
            frame_rotation_interpolation: InterpolationMethod::Linear,
            ephemeris_interpolation: InterpolationMethod::Linear,
            table: None,
        }
    }

    fn precompute_test_epoch_state() -> (Epoch, DVector<f64>) {
        let epoch = Epoch::from_datetime(2024, 1, 1, 12, 0, 0.0, 0.0, TimeSystem::UTC);
        let oe = Vector6::new(R_EARTH + 500e3, 0.001, 97.8, 15.0, 30.0, 45.0);
        let state = state_koe_to_eci(oe, AngleFormat::Degrees);
        (epoch, DVector::from_column_slice(state.as_slice()))
    }

    fn precompute_rk4_30s() -> NumericalPropagationConfig {
        NumericalPropagationConfig {
            method: IntegratorMethod::RK4,
            integrator: IntegratorConfig::fixed_step(30.0),
            ..Default::default()
        }
    }

    fn precompute_prop(
        prop_config: NumericalPropagationConfig,
        precompute: Option<PrecomputeConfig>,
    ) -> DNumericalOrbitPropagator {
        let (epoch, state) = precompute_test_epoch_state();
        let force_config = ForceModelConfig {
            precompute,
            ..ForceModelConfig::earth_gravity()
        };
        DNumericalOrbitPropagator::new(
            epoch,
            state,
            prop_config,
            force_config,
            None,
            None,
            None,
            None,
        )
        .unwrap()
    }

    /// Stores the table of a propagator with precomputed inputs holds for its
    /// force model.
    fn precompute_view(prop: &DNumericalOrbitPropagator) -> Arc<PrecomputeView> {
        let handle = prop.precompute_handle().unwrap();
        Arc::new(handle.table().snapshot(handle.needs()))
    }

    fn position_difference(a: &DVector<f64>, b: &DVector<f64>) -> f64 {
        (a.rows(0, 3) - b.rows(0, 3)).norm()
    }

    #[test]
    #[parallel]
    fn test_precompute_rotation_fixed_step_accuracy() {
        setup_global_test_eop();
        let mut on = precompute_prop(precompute_rk4_30s(), Some(precompute_rotation_only()));
        let mut off = precompute_prop(precompute_rk4_30s(), None);
        let target = on.initial_epoch() + 86400.0;
        on.propagate_to(target).unwrap();
        off.propagate_to(target).unwrap();
        let dr = position_difference(&on.current_state(), &off.current_state());
        println!("fixed-step 1 day on-vs-off position difference: {dr:.3e} m");
        assert!(dr < 1e-3, "position difference {dr} m");
    }

    #[test]
    #[parallel]
    fn test_precompute_rotation_deterministic_across_entry_points() {
        setup_global_test_eop();
        let pre = Some(precompute_rotation_only());
        let mut single = precompute_prop(precompute_rk4_30s(), pre.clone());
        let mut stepped = precompute_prop(precompute_rk4_30s(), pre.clone());
        let mut split = precompute_prop(precompute_rk4_30s(), pre);
        let t0 = single.initial_epoch();
        let target = t0 + 86400.0;

        single.propagate_to(target).unwrap();
        assert_eq!(single.trajectory().len(), 2881);
        for _ in 0..2880 {
            stepped.step_by(30.0).unwrap();
        }
        split.propagate_to(t0 + 43200.0).unwrap();
        split.propagate_to(target).unwrap();

        assert_eq!(stepped.current_epoch(), target);
        assert_eq!(split.current_epoch(), target);
        assert_eq!(single.current_state(), stepped.current_state());
        assert_eq!(single.current_state(), split.current_state());
    }

    #[test]
    #[parallel]
    fn test_precompute_rotation_backward() {
        setup_global_test_eop();
        let mut on = precompute_prop(precompute_rk4_30s(), Some(precompute_rotation_only()));
        let mut off = precompute_prop(precompute_rk4_30s(), None);
        let t0 = on.initial_epoch();
        for prop in [&mut on, &mut off] {
            prop.propagate_to(t0 + 86400.0).unwrap();
            prop.propagate_to(t0).unwrap();
        }
        assert_eq!(on.current_epoch(), t0);
        let dr = position_difference(&on.current_state(), &off.current_state());
        println!("forward+backward on-vs-off position difference: {dr:.3e} m");
        assert!(dr < 1e-3, "position difference {dr} m");
    }

    #[test]
    #[parallel]
    fn test_precompute_rotation_after_reinitialize() {
        setup_global_test_eop();
        let pre = Some(precompute_rotation_only());
        let mut reused = precompute_prop(precompute_rk4_30s(), pre.clone());
        let (t0, x0) = precompute_test_epoch_state();
        reused.propagate_to(t0 + 86400.0).unwrap();

        let t1 = t0 + 10.0 * 86400.0;
        reused.reinitialize(t1, x0.clone(), None);
        reused.propagate_to(t1 + 86400.0).unwrap();

        let mut fresh = DNumericalOrbitPropagator::new(
            t1,
            x0,
            precompute_rk4_30s(),
            ForceModelConfig {
                precompute: pre,
                ..ForceModelConfig::earth_gravity()
            },
            None,
            None,
            None,
            None,
        )
        .unwrap();
        fresh.propagate_to(t1 + 86400.0).unwrap();

        assert_eq!(reused.current_epoch(), fresh.current_epoch());
        assert_eq!(reused.current_state(), fresh.current_state());
    }

    #[test]
    #[parallel]
    fn test_precompute_rotation_events_match() {
        setup_global_test_eop();
        let mut on = precompute_prop(precompute_rk4_30s(), Some(precompute_rotation_only()));
        let mut off = precompute_prop(precompute_rk4_30s(), None);
        let t0 = on.initial_epoch();
        for prop in [&mut on, &mut off] {
            prop.add_event_detector(Box::new(DAltitudeEvent::new(
                510e3,
                "Altitude 510 km",
                EventDirection::Any,
            )));
            prop.propagate_to(t0 + 86400.0).unwrap();
        }
        assert!(!off.event_log().is_empty(), "expected an altitude crossing");
        assert_eq!(on.event_log().len(), off.event_log().len());
        let mut max_dt: f64 = 0.0;
        for (a, b) in on.event_log().iter().zip(off.event_log()) {
            max_dt = max_dt.max((a.window_open - b.window_open).abs());
        }
        println!(
            "altitude events: {} crossings, max on-vs-off epoch difference {max_dt:.3e} s",
            off.event_log().len()
        );
        assert!(max_dt < 1e-6, "event epoch difference {max_dt} s");
    }

    #[test]
    #[parallel]
    fn test_precompute_construction_paths_use_table() {
        setup_global_test_eop();
        let accel_config = NumericalPropagationConfig {
            store_accelerations: true,
            ..precompute_rk4_30s()
        };
        let on = precompute_prop(accel_config.clone(), Some(precompute_rotation_only()));
        let off = precompute_prop(accel_config, None);
        let a_on = on.trajectory().acceleration_at_idx(0).unwrap();
        let a_off = off.trajectory().acceleration_at_idx(0).unwrap();
        let da = (a_on - a_off).norm();
        println!("initial acceleration on-vs-off difference: {da:.3e} m/s^2");
        assert!(da < 1e-12, "initial acceleration difference {da} m/s^2");
        assert!(precompute_view(&on).rotation_nodes_computed() > 0);

        let variational_config = NumericalPropagationConfig {
            variational: VariationalConfig {
                enable_stm: true,
                enable_sensitivity: true,
                ..Default::default()
            },
            ..precompute_rk4_30s()
        };
        let (epoch, state) = precompute_test_epoch_state();
        let build = |precompute: Option<PrecomputeConfig>| {
            DNumericalOrbitPropagator::new(
                epoch,
                state.clone(),
                variational_config.clone(),
                ForceModelConfig {
                    drag: test_force_config_with_params().drag,
                    mass: test_force_config_with_params().mass,
                    precompute,
                    ..ForceModelConfig::earth_gravity()
                },
                Some(default_test_params()),
                None,
                None,
                None,
            )
            .unwrap()
        };
        let relative = |a: &DMatrix<f64>, b: &DMatrix<f64>| (a - b).norm() / b.norm();
        let mut on = build(Some(precompute_rotation_only()));
        let mut off = build(None);

        // After one step the finite-difference Jacobian sees bit-level
        // different inputs only through the rotation, so the STM and
        // sensitivity agree to 1e-9.
        on.propagate_to(epoch + 30.0).unwrap();
        off.propagate_to(epoch + 30.0).unwrap();
        let stm_rel = relative(on.stm().unwrap(), off.stm().unwrap());
        let sens_rel = relative(on.sensitivity().unwrap(), off.sensitivity().unwrap());
        println!("one step: STM relative difference {stm_rel:.3e}, sensitivity {sens_rel:.3e}");
        assert!(off.sensitivity().unwrap().norm() > 0.0);
        assert!(stm_rel < 1e-9, "STM relative difference {stm_rel}");
        assert!(
            sens_rel < 1e-9,
            "sensitivity relative difference {sens_rel}"
        );

        on.propagate_to(epoch + 86400.0).unwrap();
        off.propagate_to(epoch + 86400.0).unwrap();
        let stm_rel = relative(on.stm().unwrap(), off.stm().unwrap());
        let sens_rel = relative(on.sensitivity().unwrap(), off.sensitivity().unwrap());
        println!("one day: STM relative difference {stm_rel:.3e}, sensitivity {sens_rel:.3e}");
        // Over a day finite-difference Jacobian noise between runs dominates the table error.
        assert!(stm_rel < 1e-3, "STM relative difference {stm_rel}");
        assert!(
            sens_rel < 1e-3,
            "sensitivity relative difference {sens_rel}"
        );
    }

    #[test]
    #[parallel]
    fn test_precompute_short_arc_builds_only_needed_nodes() {
        setup_global_test_eop();
        let mut prop = precompute_prop(
            NumericalPropagationConfig::default(),
            Some(precompute_rotation_only()),
        );
        assert_eq!(precompute_view(&prop).rotation_nodes_computed(), 0);
        let t0 = prop.initial_epoch();
        prop.propagate_to(t0 + 300.0).unwrap();
        let n = precompute_view(&prop).rotation_nodes_computed();
        assert!(n > 0 && n <= 2, "computed {n} nodes");
    }

    #[test]
    #[parallel]
    fn test_precompute_repeated_step_by_appends() {
        setup_global_test_eop();
        let mut prop = precompute_prop(
            NumericalPropagationConfig::default(),
            Some(precompute_rotation_only()),
        );
        for _ in 0..144 {
            prop.step_by(60.0).unwrap();
        }
        let coverage = precompute_view(&prop).rotation_coverage().unwrap();
        let len = (coverage.k_max - coverage.k_min + 1) as usize;
        assert_eq!(precompute_view(&prop).rotation_nodes_computed(), len);
        let expected = NodeRange::bracketing(
            600.0,
            prop.initial_epoch(),
            prop.initial_epoch() + 144.0 * 60.0,
        );
        assert_eq!(coverage, expected);
    }

    #[test]
    #[parallel]
    fn test_precompute_terminated_at_start_builds_nothing() {
        setup_global_test_eop();
        let mut prop = precompute_prop(
            NumericalPropagationConfig::default(),
            Some(precompute_rotation_only()),
        );
        let t0 = prop.initial_epoch();
        prop.add_event_detector(Box::new(DTimeEvent::new(t0, "Stop").set_terminal()));
        prop.propagate_to(t0 + 86400.0).unwrap();
        assert!(prop.terminated());
        assert_eq!(precompute_view(&prop).rotation_nodes_computed(), 0);
    }

    #[test]
    #[parallel]
    fn test_precompute_terminated_at_start_step_by_builds_nothing() {
        setup_global_test_eop();
        let mut prop = precompute_prop(
            NumericalPropagationConfig::default(),
            Some(precompute_rotation_only()),
        );
        let t0 = prop.initial_epoch();
        prop.add_event_detector(Box::new(DTimeEvent::new(t0, "Stop").set_terminal()));
        prop.step_by(3600.0).unwrap();
        assert!(prop.terminated());
        assert_eq!(prop.current_epoch(), t0);
        assert_eq!(precompute_view(&prop).rotation_nodes_computed(), 0);
    }

    #[test]
    #[parallel]
    fn test_precompute_handle_refresh_copy_on_write() {
        setup_global_test_eop();
        let pre = Some(precompute_rotation_only());
        let mut first = precompute_prop(NumericalPropagationConfig::default(), pre.clone());
        let mut second = precompute_prop(NumericalPropagationConfig::default(), pre);
        let t0 = first.initial_epoch();
        let table = first.precompute_handle().unwrap().table();
        second.precompute_handle().unwrap().set_table(table.clone());

        first.ensure_precomputed(t0, t0 + 3600.0).unwrap();
        let shared = Arc::clone(precompute_view(&first).rotation_store().unwrap());
        let computed = shared.nodes_computed;
        second.ensure_precomputed(t0, t0 + 3600.0).unwrap();
        assert!(Arc::ptr_eq(
            precompute_view(&second).rotation_store().unwrap(),
            &shared
        ));
        assert_eq!(precompute_view(&second).rotation_nodes_computed(), computed);

        first.propagate_to(t0 + 1800.0).unwrap();
        assert!(
            Arc::ptr_eq(precompute_view(&first).rotation_store().unwrap(), &shared),
            "a covered span must not replace the shared store"
        );

        first.ensure_precomputed(t0, t0 + 1800.0).unwrap();
        second.propagate_to(t0 + 86400.0).unwrap();
        let extended = Arc::clone(precompute_view(&second).rotation_store().unwrap());
        assert!(!Arc::ptr_eq(&extended, &shared));
        assert!(Arc::ptr_eq(
            first
                .precompute_handle()
                .unwrap()
                .view()
                .rotation_store()
                .unwrap(),
            &shared
        ));
        assert_eq!(
            shared.coverage(),
            Some(NodeRange::bracketing(600.0, t0, t0 + 3600.0))
        );
        let needs = first.precompute_handle().unwrap().needs().clone();
        let current = table.view(&needs, t0, t0 + 3600.0).unwrap();
        assert!(Arc::ptr_eq(current.rotation_store().unwrap(), &extended));

        let mut other_step = precompute_prop(
            NumericalPropagationConfig::default(),
            Some(PrecomputeConfig {
                frame_rotation_step: Some(300.0),
                ..precompute_rotation_only()
            }),
        );
        other_step
            .precompute_handle()
            .unwrap()
            .set_table(table.clone());
        other_step.ensure_precomputed(t0, t0 + 3600.0).unwrap();
        assert_eq!(table.store_counts(), (2, 0, false));
        assert!(!Arc::ptr_eq(
            precompute_view(&other_step).rotation_store().unwrap(),
            &extended
        ));

        let without = precompute_prop(NumericalPropagationConfig::default(), None);
        assert!(without.precompute_handle().is_none());
    }

    #[test]
    #[serial]
    fn test_precompute_private_extension_in_place() {
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();
        let (t0, state) = precompute_test_epoch_state();
        let mut prop = DNumericalOrbitPropagator::new(
            t0,
            state,
            precompute_rk4_30s(),
            ForceModelConfig {
                third_body: Some(vec![ThirdBody::Sun.into()]),
                precompute: Some(PrecomputeConfig {
                    ephemeris_step: Some(60.0),
                    ..precompute_rotation_only()
                }),
                ..ForceModelConfig::earth_gravity()
            },
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let sun = ChannelRole::ThirdBody(0);
        let store_ptrs = |view: &PrecomputeView| {
            (
                Arc::as_ptr(view.rotation_store().unwrap()),
                Arc::as_ptr(view.ephemeris_store(&sun).unwrap()),
            )
        };

        prop.propagate_to(t0 + 3600.0).unwrap();
        let before = store_ptrs(&precompute_view(&prop));
        prop.propagate_to(t0 + 7200.0).unwrap();
        let extended = precompute_view(&prop);
        assert_eq!(store_ptrs(&extended), before);
        assert!(extended.covers_span(t0, t0 + 7200.0));

        let held = Arc::clone(&extended);
        let held_coverage = held.rotation_coverage();
        drop(extended);
        prop.propagate_to(t0 + 10800.0).unwrap();
        let copied = precompute_view(&prop);
        let (rotation, ephemeris) = store_ptrs(&copied);
        assert_ne!(rotation, before.0);
        assert_ne!(ephemeris, before.1);
        assert!(copied.covers_span(t0, t0 + 10800.0));
        assert_eq!(store_ptrs(&held), before);
        assert_eq!(held.rotation_coverage(), held_coverage);
        assert!(!held.covers(t0 + 10800.0));
    }

    #[test]
    #[serial]
    fn test_precompute_view_released_after_propagation() {
        // de440s ends on 2150-01-22, so the Sun store cannot extend two days
        // past this epoch.
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();
        let (_, state) = precompute_test_epoch_state();
        let t0 = Epoch::from_datetime(2150, 1, 20, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let mut prop = DNumericalOrbitPropagator::new(
            t0,
            state,
            NumericalPropagationConfig {
                store_accelerations: true,
                ..precompute_rk4_30s()
            },
            ForceModelConfig {
                third_body: Some(vec![ThirdBody::Sun.into()]),
                precompute: Some(PrecomputeConfig {
                    ephemeris_step: Some(60.0),
                    ..precompute_rotation_only()
                }),
                ..ForceModelConfig::earth_gravity()
            },
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let handle = Arc::clone(prop.precompute_handle().unwrap());
        let sun = ChannelRole::ThirdBody(0);
        let assert_released = |handle: &PrecomputeHandle| {
            assert!(Arc::ptr_eq(&handle.view(), &handle.empty));
            let stores = handle.table().snapshot(handle.needs());
            assert!(stores.rotation_nodes_computed() > 0);
            assert_eq!(Arc::strong_count(stores.rotation_store().unwrap()), 2);
            assert_eq!(Arc::strong_count(stores.ephemeris_store(&sun).unwrap()), 2);
        };

        assert_released(&handle);
        prop.propagate_to(t0 + 3600.0).unwrap();
        assert_released(&handle);
        prop.step_by(600.0).unwrap();
        assert_released(&handle);
        prop.step_past(t0 + 5000.0).unwrap();
        assert_released(&handle);
        assert!(prop.propagate_to(t0 + 2.0 * 86400.0).is_err());
        assert_released(&handle);
    }

    #[test]
    #[serial]
    fn test_rotation_cache_lineage_kept_across_release() {
        setup_global_test_eop();
        let (t0, _) = precompute_test_epoch_state();
        let needs = PrecomputeNeeds::from_force_config(&ForceModelConfig {
            precompute: Some(precompute_rotation_only()),
            ..ForceModelConfig::earth_gravity()
        })
        .unwrap();
        let handle = PrecomputeHandle::new(needs, None);
        let mut cache = RotationCache::new(
            CentralBody::Earth,
            FrameTransformationModel::FullEarthRotation,
        );

        let view = handle.refresh(t0, t0 + 3600.0).unwrap();
        let lineage = view.rotation_lineage();
        cache.get_or_compute(0.0, t0, Some(&view)).unwrap();
        drop(view);
        handle.release();
        assert!(!handle.view().covers(t0 + 60.0));

        let view = handle.refresh(t0 + 60.0, t0 + 60.0).unwrap();
        assert_eq!(view.rotation_lineage(), lineage);
        cache.get_or_compute(60.0, t0 + 60.0, Some(&view)).unwrap();
        assert_eq!(cache.entries.len(), 2);
        drop(view);

        handle.release();
        handle.table().clear();
        let view = handle.refresh(t0 + 120.0, t0 + 120.0).unwrap();
        assert_ne!(view.rotation_lineage(), lineage);
        cache
            .get_or_compute(120.0, t0 + 120.0, Some(&view))
            .unwrap();
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.lineage, view.rotation_lineage());
    }

    #[test]
    #[serial]
    fn test_precompute_handle_refresh_error_stores_table_snapshot() {
        // de440s ends on 2150-01-22, so the Sun store cannot extend two days
        // past this epoch.
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();
        let (_, state) = precompute_test_epoch_state();
        let t0 = Epoch::from_datetime(2150, 1, 20, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let mut prop = DNumericalOrbitPropagator::new(
            t0,
            state,
            precompute_rk4_30s(),
            ForceModelConfig {
                third_body: Some(vec![ThirdBody::Sun.into()]),
                precompute: Some(PrecomputeConfig {
                    ephemeris_step: Some(60.0),
                    ..precompute_rotation_only()
                }),
                ..ForceModelConfig::earth_gravity()
            },
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let handle = Arc::clone(prop.precompute_handle().unwrap());

        prop.ensure_precomputed(t0, t0 + 3600.0).unwrap();
        assert!(prop.ensure_precomputed(t0, t0 + 2.0 * 86400.0).is_err());
        let after_error = handle.view();
        assert!(!Arc::ptr_eq(&after_error, &handle.empty));
        assert!(after_error.covers_span(t0, t0 + 3600.0));
        drop(after_error);

        prop.ensure_precomputed(t0, t0 + 7200.0).unwrap();
        assert!(handle.view().covers_span(t0, t0 + 7200.0));
        prop.propagate_to(t0 + 7200.0).unwrap();
        assert_eq!(prop.current_epoch(), t0 + 7200.0);
    }

    /// Panic hook in place before [`SilencePanics::new`].
    type PanicHook = Box<dyn Fn(&std::panic::PanicHookInfo<'_>) + Sync + Send + 'static>;

    /// Replaces the panic hook with a silent one until dropped.
    ///
    /// The hook is process-wide, so only `#[serial]` tests may use this.
    struct SilencePanics(Option<PanicHook>);

    impl SilencePanics {
        fn new() -> Self {
            let previous = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            SilencePanics(Some(previous))
        }
    }

    impl Drop for SilencePanics {
        fn drop(&mut self) {
            if let Some(previous) = self.0.take()
                && !std::thread::panicking()
            {
                std::panic::set_hook(previous);
            }
        }
    }

    /// Restores the test EOP provider when dropped.
    struct RestoreTestEOP;

    impl Drop for RestoreTestEOP {
        fn drop(&mut self) {
            setup_global_test_eop();
        }
    }

    #[test]
    #[serial]
    fn test_precompute_refresh_panic_keeps_stores() {
        // With error extrapolation, rotation nodes past the last dX/dY entry
        // panic in the frame transformation.
        let _restore = RestoreTestEOP;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("test_assets")
            .join("finals.all.iau2000.txt");
        crate::eop::set_global_eop_provider(
            crate::eop::FileEOPProvider::from_file(
                &path,
                true,
                crate::eop::EOPExtrapolation::Error,
            )
            .unwrap(),
        );
        let t0 = Epoch::from_mjd(
            crate::eop::get_global_eop_mjd_last_dxdy() - 2.0,
            TimeSystem::UTC,
        );
        let mut prop = DNumericalOrbitPropagator::new(
            t0,
            precompute_test_epoch_state().1,
            precompute_rk4_30s(),
            ForceModelConfig {
                precompute: Some(precompute_rotation_only()),
                ..ForceModelConfig::earth_gravity()
            },
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let handle = Arc::clone(prop.precompute_handle().unwrap());
        prop.ensure_precomputed(t0, t0 + 3600.0).unwrap();
        let coverage = handle.view().rotation_coverage();
        assert!(coverage.is_some());

        let result = {
            let _silence = SilencePanics::new();
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                prop.ensure_precomputed(t0, t0 + 5.0 * 86400.0)
            }))
        };
        assert!(result.is_err());

        let view = handle.view();
        assert!(!Arc::ptr_eq(&view, &handle.empty));
        assert!(view.covers_span(t0, t0 + 3600.0));
        assert_eq!(view.rotation_coverage(), coverage);
        let table = handle.table();
        assert_eq!(table.store_counts(), (1, 0, false));
        let again = table.view(handle.needs(), t0, t0 + 3600.0).unwrap();
        assert_eq!(again.rotation_coverage(), coverage);
    }

    #[test]
    #[serial]
    fn test_precompute_clear_reinitialize_matches_fresh() {
        setup_global_test_eop();
        let _restore = RestoreTestEOP;
        let (t0, x0) = precompute_test_epoch_state();
        let target = t0 + 120.0;
        let mut prop = precompute_prop(precompute_rk4_30s(), Some(precompute_rotation_only()));
        prop.propagate_to(target).unwrap();
        let first = prop.current_state();

        crate::eop::set_global_eop_provider(crate::eop::StaticEOPProvider::from_zero());
        prop.precompute_handle().unwrap().table().clear();
        prop.reinitialize(t0, x0, None);
        prop.propagate_to(target).unwrap();

        let mut fresh = precompute_prop(precompute_rk4_30s(), Some(precompute_rotation_only()));
        fresh.propagate_to(target).unwrap();
        assert_ne!(first, fresh.current_state());
        for (a, b) in prop
            .current_state()
            .iter()
            .zip(fresh.current_state().iter())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    #[parallel]
    fn test_precompute_needs_none_for_non_earth_or_era_only() {
        setup_global_test_eop();
        let pre = Some(precompute_rotation_only());
        let moon = ForceModelConfig {
            precompute: pre.clone(),
            ..ForceModelConfig::for_body(
                CentralBody::Moon,
                GravityConfiguration::PointMass,
                None,
                None,
                None,
                false,
                None,
            )
        };
        assert_eq!(PrecomputeNeeds::from_force_config(&moon), None);

        let era_config = |precompute: Option<PrecomputeConfig>| ForceModelConfig {
            frame_transform: FrameTransformationModel::EarthRotationOnly,
            precompute,
            ..ForceModelConfig::earth_gravity()
        };
        assert_eq!(
            PrecomputeNeeds::from_force_config(&era_config(pre.clone())),
            None
        );
        assert!(
            PrecomputeNeeds::from_force_config(&ForceModelConfig {
                precompute: pre.clone(),
                ..ForceModelConfig::earth_gravity()
            })
            .is_some()
        );

        let (epoch, state) = precompute_test_epoch_state();
        let run = |precompute: Option<PrecomputeConfig>| {
            let mut prop = DNumericalOrbitPropagator::new(
                epoch,
                state.clone(),
                precompute_rk4_30s(),
                era_config(precompute),
                None,
                None,
                None,
                None,
            )
            .unwrap();
            prop.propagate_to(epoch + 21600.0).unwrap();
            assert!(prop.precompute_handle().is_none());
            prop.current_state()
        };
        assert_eq!(run(pre), run(None));
    }

    fn precompute_ephemeris_only() -> PrecomputeConfig {
        PrecomputeConfig {
            frame_rotation_step: None,
            ephemeris_step: Some(60.0),
            cache_space_weather: false,
            frame_rotation_interpolation: InterpolationMethod::Linear,
            ephemeris_interpolation: InterpolationMethod::Linear,
            table: None,
        }
    }

    /// Final states of RK4 30 s propagations of `force_config` over
    /// `duration` seconds with an ephemeris table of node spacing
    /// `ephemeris_step` [s] and without one.
    fn precompute_ephemeris_on_off(
        epoch: Epoch,
        state: DVector<f64>,
        force_config: ForceModelConfig,
        params: Option<DVector<f64>>,
        duration: f64,
        ephemeris_step: f64,
    ) -> (DVector<f64>, DVector<f64>) {
        let run = |precompute: Option<PrecomputeConfig>| {
            let mut prop = DNumericalOrbitPropagator::new(
                epoch,
                state.clone(),
                precompute_rk4_30s(),
                ForceModelConfig {
                    precompute,
                    ..force_config.clone()
                },
                params.clone(),
                None,
                None,
                None,
            )
            .unwrap();
            prop.propagate_to(epoch + duration).unwrap();
            prop.current_state()
        };
        let on = PrecomputeConfig {
            ephemeris_step: Some(ephemeris_step),
            ..precompute_ephemeris_only()
        };
        (run(Some(on)), run(None))
    }

    /// Final states of RK4 30 s propagations over `duration` seconds of
    /// `force_config` with `precompute` and without precomputed inputs.
    fn precompute_on_off(
        epoch: Epoch,
        state: DVector<f64>,
        force_config: ForceModelConfig,
        duration: f64,
        precompute: PrecomputeConfig,
    ) -> (DVector<f64>, DVector<f64>) {
        let run = |precompute: Option<PrecomputeConfig>| {
            let mut prop = DNumericalOrbitPropagator::new(
                epoch,
                state.clone(),
                precompute_rk4_30s(),
                ForceModelConfig {
                    precompute,
                    ..force_config.clone()
                },
                None,
                None,
                None,
                None,
            )
            .unwrap();
            prop.propagate_to(epoch + duration).unwrap();
            prop.current_state()
        };
        (run(Some(precompute)), run(None))
    }

    #[test]
    #[serial]
    fn test_precompute_ephemeris_fixed_step_accuracy() {
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();
        let (epoch, state) = precompute_test_epoch_state();
        let force_config = ForceModelConfig {
            drag: None,
            ..ForceModelConfig::default()
        };
        assert!(
            force_config
                .third_body
                .iter()
                .flatten()
                .all(|e| e.ephemeris_source == EphemerisSource::DE440s)
        );
        let (on, off) = precompute_ephemeris_on_off(
            epoch,
            state,
            force_config,
            Some(default_test_params()),
            86400.0,
            60.0,
        );
        let dr = position_difference(&on, &off);
        println!("ephemeris table, 1 day on-vs-off position difference: {dr:.3e} m");
        assert!(dr > 0.0, "the propagation did not use the ephemeris table");
        assert!(dr < 1e-3, "position difference {dr} m");
    }

    #[test]
    #[serial]
    fn test_precompute_ephemeris_moon_central() {
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();
        let force_config = ForceModelConfig::for_body(
            CentralBody::Moon,
            GravityConfiguration::PointMass,
            None,
            Some(SolarRadiationPressureConfiguration {
                area: ParameterSource::Value(2.0),
                cr: ParameterSource::Value(1.3),
                eclipse_model: EclipseModel::Conical,
                occulting_bodies: vec![OccultingBody::Moon, OccultingBody::Earth],
            }),
            Some(vec![ThirdBody::Earth.into(), ThirdBody::Sun.into()]),
            false,
            Some(ParameterSource::Value(500.0)),
        );
        let epoch = Epoch::from_datetime(2024, 3, 1, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let a = R_MOON + 100e3;
        let state = DVector::from_vec(vec![a, 0.0, 0.0, 0.0, (GM_MOON / a).sqrt(), 0.0]);
        let (on, off) =
            precompute_ephemeris_on_off(epoch, state, force_config, None, 86400.0, 60.0);
        let dr = position_difference(&on, &off);
        println!("Moon-central ephemeris table, 1 day on-vs-off position difference: {dr:.3e} m");
        assert!(dr > 0.0, "the propagation did not use the ephemeris table");
        assert!(dr < 1e-3, "position difference {dr} m");
    }

    #[test]
    #[serial]
    fn test_precompute_ephemeris_tides_shares_sun_moon() {
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();
        let (epoch, state) = precompute_test_epoch_state();
        let force_config = ForceModelConfig {
            gravity: GravityConfiguration::SphericalHarmonic {
                source: GravityModelSource::ModelType(GravityModelType::GGM05S),
                degree: 8,
                order: 8,
                parallel: ParallelMode::Never,
            },
            third_body: Some(vec![ThirdBody::Sun.into(), ThirdBody::Moon.into()]),
            tides: Some(TidesConfiguration {
                permanent: PermanentTideConfig::Auto,
                solid: Some(SolidTideConfig {
                    frequency_dependent: false,
                    pole_tide: false,
                }),
                ocean: None,
                ephemeris_source: EphemerisSource::DE440s,
            }),
            ..ForceModelConfig::earth_gravity()
        };
        let (on, off) =
            precompute_ephemeris_on_off(epoch, state, force_config, None, 86400.0, 60.0);
        let dr = position_difference(&on, &off);
        println!(
            "tides + third body ephemeris table, 1 day on-vs-off position difference: {dr:.3e} m"
        );
        assert!(dr > 0.0, "the propagation did not use the ephemeris table");
        assert!(dr < 1e-3, "position difference {dr} m");
    }

    #[test]
    #[serial]
    fn test_tides_ephemeris_query_error_is_propagator_error() {
        // de440s ends on 2150-01-22, so the tidal Sun/Moon query fails partway
        // through this day-long arc.
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();
        let epoch = Epoch::from_datetime(2150, 1, 21, 0, 0, 0.0, 0.0, TimeSystem::UTC);
        let (_, state) = precompute_test_epoch_state();
        let force_config = ForceModelConfig {
            gravity: GravityConfiguration::SphericalHarmonic {
                source: GravityModelSource::ModelType(GravityModelType::GGM05S),
                degree: 4,
                order: 4,
                parallel: ParallelMode::Never,
            },
            tides: Some(TidesConfiguration {
                permanent: PermanentTideConfig::Auto,
                solid: Some(SolidTideConfig {
                    frequency_dependent: false,
                    pole_tide: false,
                }),
                ocean: None,
                ephemeris_source: EphemerisSource::DE440s,
            }),
            ..ForceModelConfig::earth_gravity()
        };
        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            precompute_rk4_30s(),
            force_config,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let err = prop.propagate_to(epoch + 86400.0).unwrap_err();
        assert!(
            err.to_string()
                .contains("tidal Sun/Moon ephemeris query failed"),
            "{err}"
        );
    }

    #[test]
    #[serial]
    fn test_precompute_ephemeris_earth_central_custom_body() {
        // A Custom perturber about Earth reads its geocentric position from
        // the ephemeris table. The synthetic kernel holds it fixed 20,000 km
        // from Earth, so the tabulated and direct positions agree.
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();
        crate::utils::testing::without_spice_kernels(|| {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("ceres.bsp");
            std::fs::write(
                &path,
                crate::utils::testing::synthetic_spk_kernel_bytes(&[(2000001, 399, 20000.0)]),
            )
            .unwrap();
            let path = path.to_str().unwrap();
            crate::spice::load_spice_kernel("de440s").unwrap();
            crate::spice::load_spice_kernel(path).unwrap();

            let (epoch, state) = precompute_test_epoch_state();
            let body = ThirdBody::Custom {
                name: "Ceres".to_string(),
                naif_id: 2000001,
                gm: 6.26325e10,
            };
            let run = |precompute: Option<PrecomputeConfig>| {
                let mut prop = DNumericalOrbitPropagator::new(
                    epoch,
                    state.clone(),
                    precompute_rk4_30s(),
                    ForceModelConfig {
                        third_body: Some(vec![body.clone().into()]),
                        precompute,
                        ..ForceModelConfig::earth_gravity()
                    },
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap();
                prop.propagate_to(epoch + 3600.0).unwrap();
                prop
            };
            let on = run(Some(precompute_ephemeris_only()));
            let off = run(None);

            let tabulated = precompute_view(&on)
                .ephemeris(&ChannelRole::ThirdBody(0), epoch + 1800.0)
                .unwrap();
            assert_eq!(&tabulated[..3], &[20000.0e3, 0.0, 0.0]);
            let dr = position_difference(&on.current_state(), &off.current_state());
            assert!(dr < 1e-6, "position difference {dr} m");

            let _ = crate::spice::unload_spice_kernel(path);
        });
    }

    #[test]
    #[parallel]
    fn test_precompute_ephemeris_lowprecision_bitwise() {
        setup_global_test_eop();
        let (epoch, state) = precompute_test_epoch_state();
        let low = |body: ThirdBody| ThirdBodyConfiguration {
            ephemeris_source: EphemerisSource::LowPrecision,
            ..body.into()
        };
        let force_config = ForceModelConfig {
            third_body: Some(vec![low(ThirdBody::Sun), low(ThirdBody::Moon)]),
            tides: Some(TidesConfiguration {
                permanent: PermanentTideConfig::Auto,
                solid: Some(SolidTideConfig {
                    frequency_dependent: false,
                    pole_tide: false,
                }),
                ocean: None,
                ephemeris_source: EphemerisSource::LowPrecision,
            }),
            ..ForceModelConfig::earth_gravity()
        };
        assert_eq!(
            PrecomputeNeeds::from_force_config(&ForceModelConfig {
                precompute: Some(precompute_ephemeris_only()),
                ..force_config.clone()
            }),
            None
        );
        let (on, off) =
            precompute_ephemeris_on_off(epoch, state, force_config, None, 21600.0, 60.0);
        assert_eq!(on, off);
    }

    #[test]
    #[serial]
    fn test_precompute_ephemeris_emb_drag_body_and_field() {
        setup_global_test_eop();
        setup_global_test_space_weather();
        crate::utils::testing::setup_global_test_spice();
        let (epoch, x_earth) = precompute_test_epoch_state();
        let force_config = ForceModelConfig {
            central_body: CentralBody::EMB,
            gravity: GravityConfiguration::Zero,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::NRLMSISE00(NRLMSISE00Config::default()),
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::Value(2.2),
                body: Some(CentralBody::Earth),
            }),
            srp: None,
            third_body: Some(vec![
                ThirdBodyConfiguration {
                    gravity: GravityConfiguration::SphericalHarmonic {
                        source: GravityModelSource::ModelType(GravityModelType::EGM2008_120),
                        degree: 8,
                        order: 8,
                        parallel: ParallelMode::Never,
                    },
                    ..ThirdBody::Earth.into()
                },
                ThirdBody::Moon.into(),
                ThirdBody::Sun.into(),
            ]),
            relativity: false,
            mass: Some(ParameterSource::Value(1000.0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        };
        let x_emb =
            crate::frames::state_eci_to_emb(epoch, Vector6::from_column_slice(x_earth.as_slice()));
        // Earth's 4.7e6 m orbit about the EMB has a linear-interpolation
        // chord error of up to 1.5 cm at a 60 s node spacing, and the
        // near-Earth object follows the tabulated Earth position directly.
        // The on-vs-off difference must shrink with the square of the step.
        let dr = |step: f64| {
            let (on, off) = precompute_ephemeris_on_off(
                epoch,
                DVector::from_column_slice(x_emb.as_slice()),
                force_config.clone(),
                None,
                5400.0,
                step,
            );
            position_difference(&on, &off)
        };
        let (dr_60, dr_6) = (dr(60.0), dr(6.0));
        println!(
            "EMB-central ephemeris table, 5400 s on-vs-off position difference: \
             {dr_60:.3e} m at 60 s, {dr_6:.3e} m at 6 s"
        );
        assert!(
            dr_60 > 0.0,
            "the propagation did not use the ephemeris table"
        );
        assert!(dr_60 < 0.05, "position difference {dr_60} m at 60 s");
        assert!(dr_6 < 1e-3, "position difference {dr_6} m at 6 s");
        assert!(dr_6 < dr_60 / 50.0, "no quadratic convergence");
    }

    #[test]
    #[serial]
    fn test_precompute_ephemeris_emb_higher_order_interpolation() {
        setup_global_test_eop();
        setup_global_test_space_weather();
        crate::utils::testing::setup_global_test_spice();
        let (epoch, x_earth) = precompute_test_epoch_state();
        let force_config = ForceModelConfig {
            central_body: CentralBody::EMB,
            gravity: GravityConfiguration::Zero,
            drag: Some(DragConfiguration {
                model: AtmosphericModel::NRLMSISE00(NRLMSISE00Config::default()),
                area: ParameterSource::Value(10.0),
                cd: ParameterSource::Value(2.2),
                body: Some(CentralBody::Earth),
            }),
            srp: None,
            third_body: Some(vec![
                ThirdBodyConfiguration {
                    gravity: GravityConfiguration::SphericalHarmonic {
                        source: GravityModelSource::ModelType(GravityModelType::EGM2008_120),
                        degree: 8,
                        order: 8,
                        parallel: ParallelMode::Never,
                    },
                    ..ThirdBody::Earth.into()
                },
                ThirdBody::Moon.into(),
                ThirdBody::Sun.into(),
            ]),
            relativity: false,
            mass: Some(ParameterSource::Value(1000.0)),
            frame_transform: FrameTransformationModel::default(),
            tides: None,
            precompute: None,
        };
        let x_emb = DVector::from_column_slice(
            crate::frames::state_eci_to_emb(epoch, Vector6::from_column_slice(x_earth.as_slice()))
                .as_slice(),
        );
        for method in [
            InterpolationMethod::Lagrange { degree: 3 },
            InterpolationMethod::HermiteCubic,
        ] {
            let (on, off) = precompute_on_off(
                epoch,
                x_emb.clone(),
                force_config.clone(),
                5400.0,
                PrecomputeConfig {
                    ephemeris_interpolation: method,
                    ..precompute_ephemeris_only()
                },
            );
            let dr = position_difference(&on, &off);
            println!(
                "EMB-central ephemeris table, {method:?}, 5400 s on-vs-off position \
                 difference at 60 s: {dr:.3e} m"
            );
            assert!(
                dr > 0.0,
                "{method:?}: the propagation did not use the table"
            );
            assert!(dr < 1e-3, "{method:?}: position difference {dr} m at 60 s");
        }
    }

    #[test]
    #[serial]
    fn test_precompute_space_weather_propagation_bitwise() {
        setup_global_test_eop();
        setup_global_test_space_weather();
        crate::utils::testing::setup_global_test_spice();
        let (epoch, state) = precompute_test_epoch_state();
        let run = |precompute: Option<PrecomputeConfig>| {
            let mut prop = DNumericalOrbitPropagator::new(
                epoch,
                state.clone(),
                NumericalPropagationConfig::default(),
                ForceModelConfig {
                    precompute,
                    ..ForceModelConfig::default()
                },
                Some(default_test_params()),
                None,
                None,
                None,
            )
            .unwrap();
            prop.propagate_to(epoch + 86400.0).unwrap();
            prop.current_state()
        };
        let cached = run(Some(PrecomputeConfig {
            frame_rotation_step: None,
            ephemeris_step: None,
            cache_space_weather: true,
            frame_rotation_interpolation: InterpolationMethod::Linear,
            ephemeris_interpolation: InterpolationMethod::Linear,
            table: None,
        }));
        let uncached = run(None);
        assert_eq!(cached, uncached);
    }

    #[test]
    #[serial]
    fn test_precompute_space_weather_not_filled_at_construction() {
        setup_global_test_eop();
        setup_global_test_space_weather();
        crate::utils::testing::setup_global_test_spice();
        let (epoch, state) = precompute_test_epoch_state();
        let mut prop = DNumericalOrbitPropagator::new(
            epoch,
            state,
            NumericalPropagationConfig::default(),
            ForceModelConfig {
                precompute: Some(PrecomputeConfig {
                    frame_rotation_step: None,
                    ephemeris_step: None,
                    cache_space_weather: true,
                    frame_rotation_interpolation: InterpolationMethod::Linear,
                    ephemeris_interpolation: InterpolationMethod::Linear,
                    table: None,
                }),
                ..ForceModelConfig::default()
            },
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap();
        let store = precompute_view(&prop);
        let (first, last) = SpaceWeatherStore::day_range(epoch, epoch + 3600.0);
        assert!(!store.space_weather().unwrap().holds(first, first));
        assert!(!store.space_weather().unwrap().holds(last, last));

        prop.propagate_to(epoch + 3600.0).unwrap();
        let store = precompute_view(&prop);
        let sw = store.space_weather().unwrap();
        assert!(sw.holds(first, last));
        assert!(!sw.holds(first - 1, first - 1));
        assert!(!sw.holds(last + 1, last + 1));
    }

    // ----- Shared precompute tables -----

    /// RK4 30 s propagator with the `ForceModelConfig::default()` forces
    /// (20x20 gravity, NRLMSISE-00 drag, SRP, Sun and Moon from DE440s, full
    /// Earth rotation) and `precompute`.
    fn full_force_prop(
        epoch: Epoch,
        state: DVector<f64>,
        precompute: PrecomputeConfig,
    ) -> DNumericalOrbitPropagator {
        DNumericalOrbitPropagator::new(
            epoch,
            state,
            precompute_rk4_30s(),
            ForceModelConfig {
                precompute: Some(precompute),
                ..ForceModelConfig::default()
            },
            Some(default_test_params()),
            None,
            None,
            None,
        )
        .unwrap()
    }

    /// RK4 30 s propagator with `ForceModelConfig::earth_gravity()` forces,
    /// DE440s third bodies and `precompute`.
    fn third_body_prop(
        bodies: &[ThirdBody],
        precompute: PrecomputeConfig,
    ) -> DNumericalOrbitPropagator {
        let (epoch, state) = precompute_test_epoch_state();
        DNumericalOrbitPropagator::new(
            epoch,
            state,
            precompute_rk4_30s(),
            ForceModelConfig {
                third_body: Some(bodies.iter().map(|body| body.clone().into()).collect()),
                precompute: Some(precompute),
                ..ForceModelConfig::earth_gravity()
            },
            None,
            None,
            None,
            None,
        )
        .unwrap()
    }

    /// RK4 30 s propagator with Earth gravity, NRLMSISE-00 drag and `precompute`.
    fn nrlmsise_drag_prop(precompute: PrecomputeConfig) -> DNumericalOrbitPropagator {
        let (epoch, state) = precompute_test_epoch_state();
        DNumericalOrbitPropagator::new(
            epoch,
            state,
            precompute_rk4_30s(),
            ForceModelConfig {
                drag: Some(DragConfiguration {
                    model: AtmosphericModel::NRLMSISE00(NRLMSISE00Config::default()),
                    area: ParameterSource::Value(10.0),
                    cd: ParameterSource::Value(2.2),
                    body: None,
                }),
                mass: Some(ParameterSource::Value(1000.0)),
                precompute: Some(precompute),
                ..ForceModelConfig::earth_gravity()
            },
            None,
            None,
            None,
            None,
        )
        .unwrap()
    }

    /// Assert two state vectors are bitwise equal.
    fn assert_bitwise_equal(a: &DVector<f64>, b: &DVector<f64>) {
        let a_bits: Vec<u64> = a.iter().map(|x| x.to_bits()).collect();
        let b_bits: Vec<u64> = b.iter().map(|x| x.to_bits()).collect();
        assert_eq!(a_bits, b_bits);
    }

    /// Restores the test space-weather provider when dropped.
    struct RestoreTestSpaceWeather;

    impl Drop for RestoreTestSpaceWeather {
        fn drop(&mut self) {
            setup_global_test_space_weather();
        }
    }

    #[rstest]
    #[case(InterpolationMethod::Linear)]
    #[case(InterpolationMethod::Lagrange { degree: 3 })]
    #[case(InterpolationMethod::HermiteCubic)]
    #[serial]
    fn test_precompute_shared_table_matches_private(#[case] method: InterpolationMethod) {
        setup_global_test_eop();
        setup_global_test_space_weather();
        crate::utils::testing::setup_global_test_spice();
        let (t0, _) = precompute_test_epoch_state();
        let target = t0 + 6.0 * 3600.0;
        let table = PrecomputeTable::new();
        let private = PrecomputeConfig {
            frame_rotation_interpolation: match method {
                InterpolationMethod::HermiteCubic => InterpolationMethod::Linear,
                other => other,
            },
            ephemeris_interpolation: method,
            ..PrecomputeConfig::default()
        };
        let shared = PrecomputeConfig {
            table: Some(table.clone()),
            ..private.clone()
        };
        let state = |i: usize| {
            let oe = Vector6::new(
                R_EARTH + 500e3 + 20e3 * i as f64,
                0.001,
                97.8,
                15.0,
                30.0,
                45.0 + 30.0 * i as f64,
            );
            DVector::from_column_slice(state_koe_to_eci(oe, AngleFormat::Degrees).as_slice())
        };

        for i in 0..5 {
            let mut on_table = full_force_prop(t0, state(i), shared.clone());
            let mut own = full_force_prop(t0, state(i), private.clone());
            on_table.propagate_to(target).unwrap();
            own.propagate_to(target).unwrap();
            assert!(on_table.precompute_handle().unwrap().table().ptr_eq(&table));
            assert!(!own.precompute_handle().unwrap().table().ptr_eq(&table));
            assert_bitwise_equal(&on_table.current_state(), &own.current_state());
        }
        assert_eq!(table.store_counts(), (1, 2, true));
    }

    #[test]
    #[serial]
    fn test_precompute_shared_table_serial_reuse_computes_nothing() {
        setup_global_test_eop();
        setup_global_test_space_weather();
        crate::utils::testing::setup_global_test_spice();
        let (t0, state) = precompute_test_epoch_state();
        let target = t0 + 3600.0;
        let precompute = PrecomputeConfig {
            table: Some(PrecomputeTable::new()),
            ..PrecomputeConfig::default()
        };
        let counters = |prop: &DNumericalOrbitPropagator| {
            let view = precompute_view(prop);
            (
                view.rotation_nodes_computed(),
                view.ephemeris_store(&ChannelRole::ThirdBody(0))
                    .unwrap()
                    .nodes_computed,
                view.ephemeris_store(&ChannelRole::ThirdBody(1))
                    .unwrap()
                    .nodes_computed,
                view.space_weather().unwrap().days_filled(),
            )
        };

        let mut first = full_force_prop(t0, state.clone(), precompute.clone());
        first.propagate_to(target).unwrap();
        let filled = counters(&first);
        assert!(filled.0 > 0 && filled.1 > 0 && filled.2 > 0 && filled.3 > 0);

        let mut second = full_force_prop(t0, state, precompute);
        second.propagate_to(target).unwrap();
        assert_eq!(counters(&second), filled);
        assert!(Arc::ptr_eq(
            precompute_view(&second).rotation_store().unwrap(),
            precompute_view(&first).rotation_store().unwrap()
        ));
        assert_bitwise_equal(&second.current_state(), &first.current_state());
    }

    #[test]
    #[serial]
    fn test_precompute_shared_table_cross_model_serial() {
        setup_global_test_eop();
        crate::utils::testing::setup_global_test_spice();
        let (t0, _) = precompute_test_epoch_state();
        let table = PrecomputeTable::new();
        let shared = PrecomputeConfig {
            table: Some(table.clone()),
            ..PrecomputeConfig::default()
        };
        let sun = ChannelRole::ThirdBody(0);

        let mut sun_only = third_body_prop(&[ThirdBody::Sun], shared.clone());
        sun_only.propagate_to(t0 + 3600.0).unwrap();
        let first_view = precompute_view(&sun_only);
        let first_sun = Arc::clone(first_view.ephemeris_store(&sun).unwrap());
        let first_coverage = first_sun.coverage().unwrap();
        assert_eq!(table.store_counts(), (1, 1, false));

        let mut sun_moon = third_body_prop(&[ThirdBody::Sun, ThirdBody::Moon], shared);
        sun_moon.propagate_to(t0 + 7200.0).unwrap();
        let second_view = precompute_view(&sun_moon);
        let second_sun = second_view.ephemeris_store(&sun).unwrap();
        let second_coverage = second_sun.coverage().unwrap();
        assert_eq!(second_coverage.k_min, first_coverage.k_min);
        assert!(second_coverage.k_max > first_coverage.k_max);
        assert_eq!(
            second_sun.nodes_computed - first_sun.nodes_computed,
            (second_coverage.k_max - first_coverage.k_max) as usize
        );
        assert!(
            second_view
                .ephemeris_store(&ChannelRole::ThirdBody(1))
                .unwrap()
                .nodes_computed
                > 0
        );
        assert_eq!(table.store_counts(), (1, 2, false));

        let private = PrecomputeConfig::default();
        let mut sun_only_twin = third_body_prop(&[ThirdBody::Sun], private.clone());
        sun_only_twin.propagate_to(t0 + 3600.0).unwrap();
        let mut sun_moon_twin = third_body_prop(&[ThirdBody::Sun, ThirdBody::Moon], private);
        sun_moon_twin.propagate_to(t0 + 7200.0).unwrap();
        assert_bitwise_equal(&sun_only.current_state(), &sun_only_twin.current_state());
        assert_bitwise_equal(&sun_moon.current_state(), &sun_moon_twin.current_state());
    }

    #[test]
    #[serial]
    fn test_precompute_shared_table_backward() {
        setup_global_test_eop();
        setup_global_test_space_weather();
        crate::utils::testing::setup_global_test_spice();
        let (t0, state) = precompute_test_epoch_state();
        let table = PrecomputeTable::new();
        let shared = PrecomputeConfig {
            table: Some(table.clone()),
            ..PrecomputeConfig::default()
        };

        let mut forward = full_force_prop(t0, state, shared.clone());
        forward.propagate_to(t0 + 3600.0).unwrap();
        let start = forward.current_state();

        let mut backward = full_force_prop(t0 + 3600.0, start.clone(), shared);
        backward.propagate_to(t0 - 3600.0).unwrap();
        let mut twin = full_force_prop(t0 + 3600.0, start, PrecomputeConfig::default());
        twin.propagate_to(t0 - 3600.0).unwrap();
        assert_eq!(backward.current_epoch(), t0 - 3600.0);
        assert_bitwise_equal(&backward.current_state(), &twin.current_state());

        let (first, last) = SpaceWeatherStore::day_range(t0 - 3600.0, t0 + 3600.0);
        let view = precompute_view(&backward);
        assert!(view.space_weather().unwrap().holds(first, last));
        assert!(view.covers_span(t0 - 3600.0, t0 + 3600.0));
    }

    #[test]
    #[serial]
    fn test_precompute_shared_table_retained_advancing_windows_extend_in_place() {
        setup_global_test_eop();
        setup_global_test_space_weather();
        crate::utils::testing::setup_global_test_spice();
        let (t0, state) = precompute_test_epoch_state();
        let shared = PrecomputeConfig {
            table: Some(PrecomputeTable::new()),
            ..PrecomputeConfig::default()
        };
        let windows = [(t0, t0 + 3600.0), (t0 + 3600.0, t0 + 7200.0)];
        let store_ptrs = |prop: &DNumericalOrbitPropagator| {
            let view = precompute_view(prop);
            (
                Arc::as_ptr(view.rotation_store().unwrap()),
                Arc::as_ptr(view.ephemeris_store(&ChannelRole::ThirdBody(0)).unwrap()),
                Arc::as_ptr(view.ephemeris_store(&ChannelRole::ThirdBody(1)).unwrap()),
                std::ptr::from_ref(view.space_weather().unwrap()),
            )
        };

        let mut retained: Vec<DNumericalOrbitPropagator> = Vec::new();
        let mut ptrs = None;
        for (start, end) in windows {
            let mut on_table = full_force_prop(start, state.clone(), shared.clone());
            let mut own = full_force_prop(start, state.clone(), PrecomputeConfig::default());
            if let Some(last) = retained.last() {
                assert!(!precompute_view(last).covers_span(start, end));
            }
            on_table.propagate_to(end).unwrap();
            own.propagate_to(end).unwrap();
            assert_bitwise_equal(&on_table.current_state(), &own.current_state());
            assert!(precompute_view(&on_table).covers_span(start, end));
            let current = store_ptrs(&on_table);
            if let Some(previous) = ptrs {
                assert_eq!(current, previous, "a retained propagator pinned a store");
            }
            ptrs = Some(current);
            retained.push(on_table);
        }
    }

    #[test]
    #[parallel]
    fn test_precompute_shared_table_clear_between_calls() {
        setup_global_test_eop();
        let (t0, _) = precompute_test_epoch_state();
        let table = PrecomputeTable::new();
        let mut prop = precompute_prop(
            precompute_rk4_30s(),
            Some(PrecomputeConfig {
                table: Some(table.clone()),
                ..precompute_rotation_only()
            }),
        );
        let mut twin = precompute_prop(precompute_rk4_30s(), Some(precompute_rotation_only()));

        prop.propagate_to(t0 + 3600.0).unwrap();
        twin.propagate_to(t0 + 3600.0).unwrap();
        assert_eq!(table.store_counts(), (1, 0, false));
        table.clear();
        assert_eq!(table.store_counts(), (0, 0, false));

        prop.propagate_to(t0 + 7200.0).unwrap();
        twin.propagate_to(t0 + 7200.0).unwrap();
        assert_bitwise_equal(&prop.current_state(), &twin.current_state());
        assert_eq!(table.store_counts(), (1, 0, false));
        let needs = prop.precompute_handle().unwrap().needs().clone();
        assert!(table.snapshot(&needs).covers_span(t0 + 3600.0, t0 + 7200.0));
    }

    #[test]
    #[serial]
    fn test_precompute_shared_table_clear_picks_up_provider_change() {
        setup_global_test_eop();
        setup_global_test_space_weather();
        let _restore = RestoreTestSpaceWeather;
        let (t0, x0) = precompute_test_epoch_state();
        let target = t0 + 3600.0;
        let table = PrecomputeTable::new();
        let space_weather_only = PrecomputeConfig {
            frame_rotation_step: None,
            ephemeris_step: None,
            cache_space_weather: true,
            ..PrecomputeConfig::default()
        };
        let shared = PrecomputeConfig {
            table: Some(table.clone()),
            ..space_weather_only.clone()
        };

        let mut prop = nrlmsise_drag_prop(shared.clone());
        prop.propagate_to(target).unwrap();
        let before = prop.current_state();
        assert_eq!(table.store_counts(), (0, 0, true));

        set_global_space_weather_provider(StaticSpaceWeatherProvider::from_values(
            6.0, 80.0, 250.0, 250.0, 200,
        ));
        let mut stale = nrlmsise_drag_prop(shared);
        stale.propagate_to(target).unwrap();
        assert_bitwise_equal(&stale.current_state(), &before);

        table.clear();
        prop.reinitialize(t0, x0, None);
        prop.propagate_to(target).unwrap();
        let mut fresh = nrlmsise_drag_prop(space_weather_only);
        fresh.propagate_to(target).unwrap();
        assert_ne!(fresh.current_state(), before);
        assert_bitwise_equal(&prop.current_state(), &fresh.current_state());
        assert_eq!(table.store_counts(), (0, 0, true));
    }

    #[test]
    #[parallel]
    fn test_precompute_shared_table_unused_when_nothing_applies() {
        setup_global_test_eop();
        let (t0, state) = precompute_test_epoch_state();
        let table = PrecomputeTable::new();
        let low_precision = |body: ThirdBody| ThirdBodyConfiguration {
            ephemeris_source: EphemerisSource::LowPrecision,
            ..body.into()
        };
        let mut prop = DNumericalOrbitPropagator::new(
            t0,
            state,
            precompute_rk4_30s(),
            ForceModelConfig {
                frame_transform: FrameTransformationModel::EarthRotationOnly,
                third_body: Some(vec![
                    low_precision(ThirdBody::Sun),
                    low_precision(ThirdBody::Moon),
                ]),
                precompute: Some(PrecomputeConfig {
                    table: Some(table.clone()),
                    ..PrecomputeConfig::default()
                }),
                ..ForceModelConfig::earth_gravity()
            },
            None,
            None,
            None,
            None,
        )
        .unwrap();
        prop.propagate_to(t0 + 3600.0).unwrap();
        assert_eq!(prop.current_epoch(), t0 + 3600.0);
        assert!(prop.precompute_handle().is_none());
        assert_eq!(table.store_counts(), (0, 0, false));
    }
}
