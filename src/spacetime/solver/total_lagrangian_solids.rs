//! Elastic solids moved by the total Lagrangian step, inside `Simulation`.
//!
//! An opt-in path (`SimConfig::total_lagrangian`): each frame advances the
//! solids by the total Lagrangian conserving step (`spacetime::
//! total_lagrangian`), walls and bodies meeting by the contact law of
//! `forces::boundary::signorini_coulomb` held over each step on the
//! velocity, the steps' lengths chosen by Acary's error estimate. Energy is
//! kept exactly in every step, friction's share turned into heat.
//!
//! The state that counts is kept here in `f64` and in SI, per metre of
//! depth (positions m, velocities m/s, masses kg/m, areas m^2, Lame
//! parameters Pa, energies J/m), converted from and to the particles' grid
//! units in one place (`grid_units::GridUnits`); the particles'
//! `f32` copies are written each frame for the renderer, the queries and
//! the GPU. Round-tripping through `f32` would cost about `1e-7` relative a
//! frame, a slow drift of the energy the step keeps exactly.
//!
//! What this path does not do yet it refuses, with the reason, instead of
//! ignoring: materials other than the corotated elastic solid (another law
//! would be a substitution until it has its own `f64` form), force fields
//! other than gravity, boundaries without a contact form, phase rules,
//! sleeping, rods, grains, thermal or scalar diffusion, granular fluidity,
//! Cosserat fields, the contact grip, and switching paths in a run (the
//! particles' APIC affine velocity is zeroed here, as this path does not
//! use it, and the explicit path's position residuals are not this one's).

use glam::{DMat2, DVec2, Vec2};

use super::Simulation;
use super::grid_units::GridUnits;
use crate::energy::thermodynamics::temperature_rise_from_dissipation;
use crate::matter::materials::solid::corotated::CorotatedMaterial;
use crate::matter::materials::solid::elastic::NeoHookeanMaterial;
use crate::matter::materials::solid::von_mises::VonMisesMaterial;
use crate::spacetime::solver::config::SpawnRegion;
use crate::spacetime::solver::config::SpawnShape;
use crate::spacetime::total_lagrangian::{
    ActiveFiber, ConservingSettings, ContactKey, ContactSet, Elastic, Enclosure, Estimator,
    Friction, GridLayout, LagrangianCache, Modes, Particles, Plane, Setae, Stall, StepControl,
    body_modes, contact_grid, controlled_step, start_velocity_field, tolerance_energy,
};
use crate::spacetime::transfer::friction_heat::MIN_APPLIED_TEMPERATURE_RISE_K;

/// The path's settings: the step controller's tolerance (relative: the
/// error's energy per step is at most `(0.9 tolerance)^2` of the scene's
/// `tolerance_energy`, its kinetic and stored energy at the start plus each
/// body's `m g L` over its own extent) and the step's own settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TotalLagrangianConfig {
    pub tolerance: f64,
    pub settings: ConservingSettings,
    /// Carry a lone body's flights between contacts by its modes (`flight`)
    /// instead of stepping them. Off by default.
    pub modal_flight: bool,
    /// Carry a lone body's rest on frictionless walls by its constrained
    /// modes (`rest`) while its held contacts provably stay compressive.
    /// Off by default.
    pub modal_rest: bool,
    /// With `modal_flight`: a frame that cannot be flown whole is flown up
    /// to its contact and after it, the step taking only the part between
    /// (`handoff`). Off by default.
    pub subframe_handoff: bool,
    /// With `modal_rest`: a damped body enters its rest only once every
    /// constrained mode has decayed, in the material's exact flow over the
    /// time its held set has been stable, to within the tolerance; the
    /// stepped state's content in those modes (and the velocity outside
    /// them) is then the step's error, and is turned into the material's
    /// heat at the entry (`Rest::start`). Off by default.
    pub rest_dissipation: bool,
}

impl TotalLagrangianConfig {
    /// The path with the step controller's `tolerance` and the step's
    /// default settings.
    pub fn new(tolerance: f64) -> Self {
        Self {
            tolerance,
            settings: ConservingSettings::default(),
            modal_flight: false,
            modal_rest: false,
            subframe_handoff: false,
            rest_dissipation: false,
        }
    }

    /// The same, a damped body's rest entered with its decayed modes'
    /// content turned into heat (`rest_dissipation`).
    pub fn with_rest_dissipation(mut self) -> Self {
        self.modal_rest = true;
        self.rest_dissipation = true;
        self
    }

    /// The same, modal flight cut at the frame's contact (`handoff`).
    pub fn with_subframe_handoff(mut self) -> Self {
        self.modal_flight = true;
        self.subframe_handoff = true;
        self
    }

    /// The same, a lone body's rest carried by its constrained modes
    /// (`rest`).
    pub fn with_modal_rest(mut self) -> Self {
        self.modal_rest = true;
        self
    }

    /// The same, a lone body's flights carried by its modes (`flight`).
    pub fn with_modal_flight(mut self) -> Self {
        self.modal_flight = true;
        self
    }
}

mod frame;
pub use frame::TotalLagrangianFrame;

/// A body's view of a reference grid (`Simulation::reference_offsets`): per
/// stacked face its particles reach, the face's kind (0 none, 1 an unstable
/// unknown, 2 a stable unknown, 3 an extension) and an extension's sources
/// by stacked face and coefficient bits.
type GridView = Vec<(usize, u8, Vec<(usize, u64)>)>;

/// `GridView` of the particles `ps` (indices into the grid's positions).
fn grid_view(
    grid: &crate::spacetime::total_lagrangian::Grid,
    ps: std::ops::Range<usize>,
) -> GridView {
    let mut faces = std::collections::BTreeSet::new();
    for p in ps {
        for a in 0..2 {
            grid.visit_stacked(p, a, |k, _, _| {
                faces.insert(k);
            });
        }
    }
    faces
        .into_iter()
        .map(|k| {
            let unknown = grid.slot[k];
            if unknown != usize::MAX {
                (k, 1 + u8::from(grid.stable_unknown[unknown]), Vec::new())
            } else if let Some(list) = &grid.extension[k] {
                let sources = list
                    .iter()
                    .map(|&(u, e)| (grid.stacked_of[u], e.to_bits()))
                    .collect();
                (k, 3, sources)
            } else {
                (k, 0, Vec::new())
            }
        })
        .collect()
}

/// The path's state, kept between frames.
#[cfg_attr(all(test, feature = "experimental"), derive(Clone))]
pub(crate) struct TotalLagrangianState {
    /// The solids' particles first, the bodies' contact points after them.
    reference: Vec<DVec2>,
    x: Vec<DVec2>,
    v: Vec<DVec2>,
    f: Vec<DMat2>,
    mass: Vec<f64>,
    v0: Vec<f64>,
    solids: Vec<Elastic>,
    penalty: Vec<f64>,
    /// Each body's contact points, by index, counter-clockwise.
    outlines: Vec<Vec<usize>>,
    /// Per outline, the indices (into it) of its corners.
    corners: Vec<Vec<usize>>,
    /// The fluids enclosed in the bodies, each holding its area
    /// (`Simulation::add_total_lagrangian_enclosure`).
    enclosures: Vec<Enclosure>,
    /// Per particle, the acceleration a force from outside gives it over
    /// the coming frame, m/s^2 (`Simulation::push_total_lagrangian_each`);
    /// empty when none, cleared after the frame.
    applied: Vec<DVec2>,
    /// How many of the entries are the solids' particles.
    particles: usize,
    /// Each contact point's host, the particle of its body nearest to it in
    /// the reference configuration, in the order of the points after the
    /// particles: the point's surface is its host's material, and its
    /// deformation, where the point's own is not carried (a modal flight or
    /// rest advances the particles' alone), its host's.
    hosts: Vec<usize>,
    cache: Option<LagrangianCache>,
    step_length: f64,
    heat_debt: Vec<f32>,
    /// What tells a host's write into the particles from this state.
    host: host_writes::HostGuard,
    heat: f64,
    /// The work the active fibers did since the start (`StepReport::active`).
    active_work: f64,
    /// The crack energy stored since the start (`StepReport::crack_energy`).
    crack_energy: f64,
    /// The precise path stopped on a gap of the model
    /// (`TotalLagrangianFrame::model_gap`).
    model_gap: bool,
    /// The precise path stopped on a failed try (`TotalLagrangianFrame::stall`).
    stall: Option<(f64, Stall)>,
    /// The work of the impulses given from outside since the start
    /// (`kick_total_lagrangian_body`).
    external_work: f64,
    start_energy: f64,
    /// The step tolerance's energy (`tolerance_energy`), fixed at the start.
    tolerance_energy: f64,
    /// The particles' momentum at the start.
    start_momentum: DVec2,
    /// The time since the start, s.
    time: f64,
    /// The lone body's modes once a flight needed them (`None` inside when
    /// its law has none), and the flight under way.
    modes: Option<Option<Modes>>,
    flight: Option<Flight>,
    /// `TotalLagrangianFrame::modal_frames` and `hand_backs`.
    modal_frames: u64,
    hand_backs: u64,
    /// The rest under way, the held set the stepped frame before the last
    /// ended on, and `TotalLagrangianFrame::modal_rest_frames` and
    /// `rest_hand_backs`.
    rest: Option<Rest>,
    /// The last held set's rest basis (`rest::Basis`), kept so a refused
    /// rest is not rebuilt at every frame on the same set.
    rest_basis: Option<rest::Basis>,
    last_held: Vec<ContactKey>,
    modal_rest_frames: u64,
    rest_hand_backs: u64,
    modal_refused: [u64; 3],
    modal_check_failed: u64,
    modal_rest_refused: u64,
    /// The step tolerance a modal segment is held to (`modal_energy_kept`),
    /// the bound the last kept segment was held to, J/m, and the segments
    /// refused for changing by more.
    modal_tolerance: f64,
    modal_energy_bound: f64,
    modal_energy_refused: u64,
    rest_beyond_record: u64,
    /// The entry projection's loss of the rest started this frame, J/m
    /// (`Rest::entry_loss`), until the frame reports it.
    rest_entry_loss: f64,
    /// The last controlled step's mean velocity per particle, its
    /// displacement over its length, m/s; empty unless the rest enters on it
    /// (`Rest::start`). The midpoint rule holds a held point's mean velocity,
    /// its end velocity flips (`v_n+1 = 2 u / dt - v_n`): the mean is the
    /// velocity the step resolves (Laursen and Love, IJNME 53 (2002), sec.
    /// 4.1, judge contact velocities by `v_n+1/2`).
    step_mean_velocity: Vec<DVec2>,
    /// The loaded equilibrium the rest basis expands about, per particle
    /// `F_s` (`rest::Basis::build`); `None`: about the reference.
    loaded: Option<Vec<DMat2>>,
    /// The stepped frames, in a row, that started and ended on the same
    /// held set (`rest_dissipation`'s stable time, in frames).
    held_stable_frames: u64,
    /// Since the start, the rest entries that waited for the modes to
    /// decay (`rest_dissipation`).
    rest_waiting: u64,
    /// Whether a step has held a contact since the last flight ended
    /// (`handoff`: a flight resumes only after a contact has ended).
    held_since_flight: bool,
    pub(crate) frame: TotalLagrangianFrame,
    /// The exponential flight's trial (`exponential_flight`): its flight
    /// under way and each step's record.
    #[cfg(all(test, feature = "experimental"))]
    exponential: Option<exponential_flight::Exponential>,
    #[cfg(all(test, feature = "experimental"))]
    exponential_log: Vec<exponential_flight::Record>,
}

/// The solids' energy, J/m: kinetic, stored (the step's law) and gravity's.
pub(crate) fn solids_energy(state: &TotalLagrangianState, gravity: DVec2) -> f64 {
    (0..state.particles)
        .map(|p| {
            let (kinetic, stored, potential) = frame::particle_energy(state, gravity, p);
            kinetic + stored - potential
        })
        .sum()
}

/// Whether a modal segment (a flight or a rest, rebuilt at its end) kept the
/// energy: its change under the material's own law, plus the heat its
/// branches made, within `TotalLagrangianState::modal_energy_bound`. Counted
/// in `modal_energy_refused` if not; the caller then restores the segment's
/// start and steps it.
///
/// The modes are exact for the linearised law only, so the rebuilt state's
/// law energy differs from the start's by the linearisation's residual (and,
/// entering a rest, by the held points' normal velocity the constrained
/// modes leave out). Neither is a physical exchange, so neither may leave
/// the ledger: a segment is kept only when it is as good as a step. The
/// bound is the step's own. Its error control keeps the local error
/// `||e||_E <= tol sqrt(E0)` in
/// the energy norm `||.||_E` (`tolerance_energy`), `E = ||x||_E^2` the
/// kinetic and stored energy. A state within that error of `x` has an
/// energy within `|E(x + e) - E(x)| <= 2 ||x||_E ||e||_E + ||e||_E^2 = 2 tol
/// sqrt(E E0) + tol^2 E0` (the triangle inequality, squared), `E` the
/// segment start's kinetic and stored energy (gravity's potential is
/// linear in the positions and carries no such error). Derived here, no
/// factor chosen. It shrinks with the tolerance, so the kept segments
/// converge with it; a refused one costs a stepped frame.
pub(crate) fn modal_energy_kept(
    state: &mut TotalLagrangianState,
    gravity: DVec2,
    (before, held): (f64, f64),
    heat: f64,
) -> bool {
    let (tol, e0) = (state.modal_tolerance, state.tolerance_energy);
    let bound = 2.0 * tol * (held.max(0.0) * e0).sqrt() + tol * tol * e0;
    let change = solids_energy(state, gravity) + heat - before;
    let kept = change.abs() <= bound;
    state.modal_energy_refused += u64::from(!kept);
    if kept {
        state.modal_energy_bound = bound;
    }
    kept
}

/// The solids' kinetic and stored energy, J/m (the energy norm's square,
/// `modal_energy_kept`).
pub(crate) fn kinetic_and_stored(state: &TotalLagrangianState) -> f64 {
    (0..state.particles)
        .map(|p| {
            0.5 * state.mass[p] * state.v[p].length_squared()
                + state.v0[p] * state.solids[p].energy(state.f[p])
        })
        .sum()
}

/// A body's contact outline: its points and the indices of its corners
/// (`spawn_outline`).
pub(crate) type SpawnOutline = (Vec<Vec2>, Vec<usize>);

/// What the path records of a body at its spawn: its outline, its
/// material, and the tag its particles carry (`add_body`'s; 0 for the
/// initial spawn's).
pub(crate) struct SpawnedBody {
    pub(crate) outline: SpawnOutline,
    pub(crate) material: u32,
    pub(crate) tag: u32,
}

/// A body's surface as contact points, counter-clockwise, one every half
/// cell: the spawn region's box or disk; and the indices of its corners,
/// the points where the exact shape's normal jumps (a box's four, a disk's
/// none), where its contact conditions split (`weighted_gap`).
pub(crate) fn spawn_outline(spawn: &SpawnRegion) -> SpawnOutline {
    let spacing = 0.5;
    match spawn.shape {
        SpawnShape::Box => {
            let half = spawn.box_size.as_vec2() * 0.5;
            let (min, max) = (spawn.box_center - half, spawn.box_center + half);
            let corners = [min, Vec2::new(max.x, min.y), max, Vec2::new(min.x, max.y)];
            let (mut points, mut at) = (Vec::new(), Vec::new());
            for (k, &a) in corners.iter().enumerate() {
                let b = corners[(k + 1) % 4];
                let count = ((b - a).length() / spacing).ceil().max(1.0) as usize;
                at.push(points.len());
                points.extend((0..count).map(|i| a + (b - a) * (i as f32 / count as f32)));
            }
            (points, at)
        }
        SpawnShape::Disk { radius } => {
            let count = (std::f32::consts::TAU * radius / spacing).ceil().max(3.0) as usize;
            let points = (0..count)
                .map(|i| {
                    let angle = std::f32::consts::TAU * i as f32 / count as f32;
                    spawn.box_center + radius * Vec2::new(angle.cos(), angle.sin())
                })
                .collect();
            (points, Vec::new())
        }
    }
}

impl Simulation {
    /// Refuses, with the reason, what this path does not do yet.
    fn assert_total_lagrangian_supported(&self) {
        let refuse = |what: &str| {
            panic!(
                "the total Lagrangian solid path (SimConfig::total_lagrangian) does not support {what} yet; \
                 remove it or leave the path off"
            )
        };
        if !self.force_fields.is_empty() {
            refuse("force fields other than gravity");
        }
        if self.thermal.is_some() || !self.scalar_fields.is_empty() {
            refuse("thermal or scalar diffusion");
        }
        if self.granular_fluidity.is_some() || self.cosserat.is_some() {
            refuse("granular fluidity or Cosserat fields");
        }
        if !self.phase_rules.is_empty() {
            refuse("phase rules");
        }
        if !self.rods.is_empty() || !self.grain_populations.is_empty() {
            refuse("rods or grains");
        }
        if self.contact_grip.is_some() {
            refuse("the directional contact grip");
        }
        if self.config.sleep_threshold > 0.0 {
            refuse("sleeping particles");
        }
        // Checked every frame: a host writes activations while the run goes.
        if (0..self.particles.len()).any(|p| {
            self.particles.activation[p] != 0.0
                && self
                    .total_lagrangian_muscle(self.particles.material_id[p])
                    .is_none()
        }) {
            refuse(
                "muscle activation on a material without a muscle record (MaterialModel::muscle)",
            );
        }
        if self.particles.pinned.iter().any(|&p| p != 0) {
            refuse("pinned particles");
        }
        // The explicit path scales a corotated material's moduli by its
        // temperature (`CorotatedMaterial::thermal_expansion`) and adds a
        // particle's pre-stress pressure (`MaterialModel::pressure_scale`);
        // this path carries neither.
        let mut used: Vec<u32> = self.particles.material_id.clone();
        used.sort_unstable();
        used.dedup();
        if used.iter().any(|&id| {
            self.materials
                .get(id)
                .as_any()
                .downcast_ref::<CorotatedMaterial>()
                .is_some_and(|m| m.thermal_expansion != 0.0)
        }) {
            refuse("thermal expansion (CorotatedMaterial::thermal_expansion)");
        }
        if (0..self.particles.len()).any(|p| {
            self.particles.internal_pressure[p] != 0.0
                && self
                    .materials
                    .get(self.particles.material_id[p])
                    .pressure_scale()
                    != 0.0
        }) {
            refuse("internal pre-stress pressure (Particle::internal_pressure)");
        }
        if self.particles.contact_group.iter().any(|&g| g != 0) {
            refuse("contact groups (bodies meet through their outlines on this path)");
        }
        if self.boundaries.iter().any(|b| b.domain_walls().is_none()) {
            refuse(
                "this boundary (only slip and Coulomb friction domain walls have a contact form)",
            );
        }
    }

    /// Material `id`'s muscle record (`MaterialModel::muscle`), whatever its
    /// passive law.
    fn total_lagrangian_muscle(
        &self,
        id: u32,
    ) -> Option<crate::matter::materials::solid::hill_muscle::HillMuscle> {
        self.materials.get(id).muscle()
    }

    /// The work the sources inside the bodies can do over their own extent
    /// (`tolerance_energy`'s `inner_work`), J/m: each particle's muscle
    /// fiber, its maximal isometric stress times its reference volume,
    /// whatever its activation now.
    fn total_lagrangian_inner_work(&self, state: &TotalLagrangianState) -> f64 {
        (0..state.particles)
            .filter_map(|p| {
                self.total_lagrangian_muscle(self.particles.material_id[p])
                    .map(|m| m.max_isometric_stress_pa * state.v0[p])
            })
            .sum()
    }

    /// The host's activations into the step's solids, each frame: a fiber
    /// along the particle's `activation_dir` (its reference direction) at
    /// its `activation`, held over the frame (the host's value is the
    /// activation itself; the excitation-to-activation dynamics of
    /// `HillMuscle::activation_rate` is not integrated yet, declared).
    /// Returns whether any fiber is active.
    fn carry_total_lagrangian_activations(&self, state: &mut TotalLagrangianState) -> bool {
        let mut any = false;
        for p in 0..state.particles {
            let activation = f64::from(self.particles.activation[p]);
            state.solids[p].active = if activation == 0.0 {
                None
            } else {
                let muscle = self
                    .total_lagrangian_muscle(self.particles.material_id[p])
                    .expect("refused above without a muscle record");
                let dir = self.particles.activation_dir[p];
                let fiber = DVec2::new(f64::from(dir.x), f64::from(dir.y));
                assert!(
                    fiber.length_squared() > 0.0 && (0.0..=1.0).contains(&activation),
                    "particle {p}: an activation needs a fiber direction and lies in [0, 1], got {activation}"
                );
                any = true;
                Some(ActiveFiber {
                    muscle,
                    fiber: fiber.normalize(),
                    activation,
                })
            };
        }
        any
    }

    /// The elastic law of particle `p`'s material on this path.
    fn total_lagrangian_solid(&self, p: usize) -> Elastic {
        self.total_lagrangian_material(self.particles.material_id[p])
    }

    /// The elastic law of material `id` on this path.
    fn total_lagrangian_material(&self, id: u32) -> Elastic {
        let model = self.materials.get(id);
        let any = model.as_any();
        // The corotated material's own law (`matter`, in `f64`). Any other
        // law would be a substitution: refused until it has its own `f64`
        // form for the step's discrete gradient.
        // A ductile material's coefficients (`VonMisesMaterial`: its Lame
        // moduli, yield stress, hardening and dashpot) read into this path's
        // own law, J2 on Hencky elasticity (Love and Sulsky 2005; `matter`'s
        // `HenckyJ2`). The material's yield condition is `|dev tau|_F >=
        // yield_stress + H_m kappa`, the in-plane deviator's Frobenius norm,
        // `yield_stress = sqrt(2/3)` of the uniaxial stress
        // (`VonMisesMaterial::from_physical`), `kappa` the accumulated plastic
        // strain, `H_m` the radius's slope per unit of it. The law's: `|dev
        // tau| >= sqrt(2/3) (Y + H alpha)`, `alpha = sqrt(2/3) gamma`. In pure
        // shear the in-plane and 3D deviators coincide, so the onsets agree
        // when `Y = sqrt(3/2) yield_stress`, and the radii's slopes per unit
        // plastic strain when `(2/3) H = H_m` (`H = 3/2 H_m`); measured:
        // `j2_hencky::tests::the_von_mises_mapping_matches_in_pure_shear`.
        // Adaptation, declared: the dashpot reads the material's
        // `elastic_viscosity` as the textbook shear viscosity (Pa s) of
        // `matter`'s `newtonian_viscous_stress`, no bulk viscosity; the
        // explicit path still reads it with its half-factor convention (the
        // open engine-wide dashpot item).
        if let Some(m) = any.downcast_ref::<VonMisesMaterial>() {
            let units = GridUnits::of(&self.config);
            let law = Elastic::hencky_j2(
                units.stress(m.lambda),
                units.stress(m.mu),
                (1.5f64).sqrt() * units.stress(m.yield_stress),
                1.5 * units.stress(m.hardening_modulus),
                0.0,
            );
            // Norton's flow is SI already (Pa, 1/s), as the path is.
            let law = match m.norton {
                Some(norton) => law.with_norton(norton),
                None => law,
            };
            return law.with_viscosity(units.stress(m.elastic_viscosity), 0.0);
        }
        // Liquid water's record is SI (Pa), as the path is.
        if let Some(m) = any.downcast_ref::<crate::LiquidWaterMaterial>() {
            return Elastic::barotropic(m.bulk_modulus());
        }
        match any.downcast_ref::<CorotatedMaterial>() {
            Some(m) => {
                // Viscosities in Pa s: time is the second on both sides,
                // so they convert as stresses do.
                let units = GridUnits::of(&self.config);
                let solid = Elastic::corotated(units.stress(m.lambda), units.stress(m.mu))
                    .with_viscosity(
                        units.stress(m.elastic_viscosity),
                        units.stress(m.elastic_bulk_viscosity),
                    );
                // The relaxation spectrum's frequencies are per second, the
                // path's time unit; its weights are ratios.
                match &m.relaxation {
                    None => solid,
                    Some(spectrum) => solid.with_relaxation(spectrum).unwrap_or_else(|e| {
                        panic!("material {id}: its relaxation spectrum is refused: {e}")
                    }),
                }
            }
            // The compressible neo-Hookean solid, Simo and Pister's energy
            // `mu/2 (I1 - 3) - mu ln J + lambda/2 (ln J)^2` (`matter`'s
            // `neo_hookean`), from the material's Lame moduli. Its energy
            // grows without bound as `J -> 0` (Kelly, Solid Mechanics Part
            // III, sec. 4.2: the stored energy "tends to infinity as the
            // material is compressed to a point"), which the corotated law's
            // `lambda/2 (J - 1)^2` does not: a corotated body pressed past
            // `lambda` collapses to zero volume at a finite energy (measured,
            // a soft block thrown at a wall, one particle to det F 4e-10).
            // The explicit path's `NeoHookeanMaterial` stress is a different
            // law with the same linearisation (`neo_hookean`'s note); this
            // path takes the sourced one. The terms this path does not carry
            // are refused rather than dropped.
            None if any.downcast_ref::<NeoHookeanMaterial>().is_some() => {
                let m = any
                    .downcast_ref::<NeoHookeanMaterial>()
                    .expect("checked by the guard");
                assert!(
                    m.thermal_expansion == 0.0
                        && m.active_stress_coeff == 0.0
                        && m.damage_softening_rate == 0.0
                        && m.viscosity == 0.0,
                    "neo-Hookean on the total Lagrangian solid path: thermal softening, the explicit path's isotropic active stress (a muscle goes in `muscle`), damage and viscosity are not carried yet; material {id}"
                );
                let units = GridUnits::of(&self.config);
                Elastic::neo_hookean(units.stress(m.lambda), units.stress(m.mu))
            }
            None => panic!(
                "the total Lagrangian solid path supports the corotated elastic solid only; material {id} is {model:?}"
            ),
        }
    }

    /// The step's grid layout: the simulation's grid, in metres.
    fn total_lagrangian_layout(&self) -> GridLayout {
        GridLayout::new(
            self.config.grid_res,
            self.config.grid_res,
            self.config.dx_meters,
        )
    }

    /// Each body's reference offset, in whole cells (`user_tag` to the
    /// offset). The grid lives in the reference configuration and knows no
    /// bodies: two bodies are separate systems only where it keeps them so.
    /// Through it they meet three ways: an unknown both reach, a face made
    /// stable by the other's volume (the occupation test's 3 by 3 cells), and
    /// a degenerate face extended from the other's nearest stable block. A
    /// body spawned close to another (a block 2 cells above a slab: 108 of
    /// 644 unknowns shared) was glued to it before any contact. So each body
    /// in turn, after the first, takes the first integer offset `c`, searched
    /// by rings `max(|i|, |j|)` from (0, 0), rows then columns, for which the
    /// grid of the bodies placed so far restricted to each of them is that
    /// body's own grid (the same reached faces, the same unknowns and
    /// stability, the same extension sources) and its translated particles
    /// stay inside the lattice with their support. The deformation `F =
    /// dx/dX` does not change under `X + c`, and every read of the reference
    /// is invariant to it (contacts, walls and gravity read the positions in
    /// space). Adaptation, declared: the reference lattice is shared, and
    /// removal is a lattice per body (de Vaucorbeil, Nguyen and Hutchinson
    /// 2020, p. 14: the grid covers only the solid in the reference
    /// configuration). Where no offset fits in the lattice the build refuses.
    /// Added in grid coordinates before the units: `q + c` is exact in
    /// `f32`, so a translated body is bitwise one spawned there.
    fn reference_offsets(
        &self,
        units: &GridUnits,
        (mass, v0): (&[f64], &[f64]),
        settings: &ConservingSettings,
    ) -> std::collections::HashMap<u32, Vec2> {
        let n = self.particles.len();
        let mut order: Vec<u32> = Vec::new();
        for body in &self.total_lagrangian_outlines {
            if !order.contains(&body.tag) {
                order.push(body.tag);
            }
        }
        let mut rest: Vec<u32> = self.particles.user_tag[..n]
            .iter()
            .copied()
            .filter(|t| !order.contains(t))
            .collect();
        rest.sort_unstable();
        rest.dedup();
        order.extend(rest);
        let mut offsets = std::collections::HashMap::new();
        if order.len() < 2 {
            return offsets;
        }
        let layout = self.total_lagrangian_layout();
        let members: Vec<Vec<usize>> = order
            .iter()
            .map(|&t| {
                (0..n)
                    .filter(|&p| self.particles.user_tag[p] == t)
                    .collect()
            })
            .collect();
        let place = |c: Vec2, ps: &[usize]| -> Vec<DVec2> {
            ps.iter()
                .map(|&p| units.position(self.particles.x[p] + c))
                .collect()
        };
        let own_view = |positions: &[DVec2], ps: &[usize]| -> GridView {
            let m: Vec<f64> = ps.iter().map(|&p| mass[p]).collect();
            let v: Vec<f64> = ps.iter().map(|&p| v0[p]).collect();
            let grid = contact_grid(&layout, positions, (&m, &v), settings);
            grid_view(&grid, 0..ps.len())
        };
        let cells = self.config.grid_res as f32;
        let inside = |c: Vec2, ps: &[usize]| {
            ps.iter().all(|&p| {
                let q = self.particles.x[p] + c;
                q.x >= 1.5 && q.y >= 1.5 && q.x <= cells - 1.5 && q.y <= cells - 1.5
            })
        };
        let mut placed: Vec<(Vec2, GridView)> = Vec::new();
        for (b, ps) in members.iter().enumerate() {
            let mut chosen = None;
            for r in 0..self.config.grid_res as i32 {
                for j in -r..=r {
                    for i in -r..=r {
                        if chosen.is_some() || i.abs().max(j.abs()) != r {
                            continue;
                        }
                        let c = Vec2::new(i as f32, j as f32);
                        if c != Vec2::ZERO && !inside(c, ps) {
                            continue;
                        }
                        let candidate = own_view(&place(c, ps), ps);
                        if b > 0 {
                            // The combined grid of the bodies placed so far
                            // and this one, each body's view against its own.
                            let mut positions = Vec::new();
                            let (mut m, mut v) = (Vec::new(), Vec::new());
                            let mut ranges = Vec::new();
                            for (k, (ck, _)) in placed.iter().enumerate() {
                                let start = positions.len();
                                positions.extend(place(*ck, &members[k]));
                                m.extend(members[k].iter().map(|&p| mass[p]));
                                v.extend(members[k].iter().map(|&p| v0[p]));
                                ranges.push(start..positions.len());
                            }
                            let start = positions.len();
                            positions.extend(place(c, ps));
                            m.extend(ps.iter().map(|&p| mass[p]));
                            v.extend(ps.iter().map(|&p| v0[p]));
                            ranges.push(start..positions.len());
                            let grid = contact_grid(&layout, &positions, (&m, &v), settings);
                            let apart = ranges.iter().enumerate().all(|(k, range)| {
                                let own = if k < placed.len() {
                                    &placed[k].1
                                } else {
                                    &candidate
                                };
                                grid_view(&grid, range.clone()) == *own
                            });
                            if !apart {
                                continue;
                            }
                        }
                        chosen = Some((c, candidate));
                    }
                }
                if chosen.is_some() {
                    break;
                }
            }
            let Some((c, own)) = chosen else {
                panic!(
                    "the total Lagrangian path cannot keep body {} apart from the others on its reference grid: no whole-cell offset of its reference fits in the lattice (removal: a lattice per body)",
                    order[b]
                );
            };
            offsets.insert(order[b], c);
            placed.push((c, own));
        }
        offsets
    }

    /// Builds the path's state from the particles as they are now, which
    /// becomes the reference configuration; `settings` are the step's. With
    /// `modal_flight`, a lone body's modes are computed here, at its spawn,
    /// on the grid the step will keep, not inside its first flight.
    fn build_total_lagrangian_state(
        &self,
        (settings, modal_flight): (&ConservingSettings, bool),
    ) -> TotalLagrangianState {
        let n = self.particles.len();
        let units = GridUnits::of(&self.config);
        let mut reference: Vec<DVec2> = self
            .particles
            .x
            .iter()
            .map(|&q| units.position(q))
            .collect();
        // `EMERGE_PROBE_ULP_NUDGE=p`: particle p's start x raised by one ulp,
        // the null envelope of a round-off-class lever (a judge, test builds).
        #[cfg(all(test, feature = "experimental"))]
        if let Some(p) = std::env::var("EMERGE_PROBE_ULP_NUDGE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&p| p < reference.len())
        {
            reference[p].x = f64::from_bits(reference[p].x.to_bits() + 1);
        }
        let mut v: Vec<DVec2> = self
            .particles
            .v
            .iter()
            .map(|&q| units.velocity(q))
            .collect();
        let mut f: Vec<DMat2> = self
            .particles
            .deformation_gradient
            .iter()
            .map(|&m| units.deformation(m))
            .collect();
        let mut mass: Vec<f64> = self.particles.mass.iter().map(|&m| units.mass(m)).collect();
        let mut v0: Vec<f64> = (0..n)
            .map(|p| self.total_lagrangian_reference_area(&units, p))
            .collect();
        let mut solids: Vec<Elastic> = (0..n).map(|p| self.total_lagrangian_solid(p)).collect();
        // Each body's reference placed where the grid keeps it a system of
        // its own (`reference_offsets`); its particles' positions in space
        // are unchanged.
        let offsets = self.reference_offsets(&units, (&mass, &v0), settings);
        // The positions in space, before the reference is offset.
        let mut space = reference.clone();
        for (p, at) in reference.iter_mut().enumerate().take(n) {
            if let Some(&c) = offsets.get(&self.particles.user_tag[p])
                && c != Vec2::ZERO
            {
                *at = units.position(self.particles.x[p] + c);
            }
        }
        // Each enclosed fluid, holding the area its polygon has in the
        // reference configuration; its mass lumped on the polygon's
        // particles in equal shares. Adaptation, declared: the fluid's
        // inertia rides on its wall (no flow inside it is resolved), and its
        // weight with it; removal: the fluid carried by its own unknowns.
        let enclosures: Vec<Enclosure> = self
            .total_lagrangian_enclosures
            .iter()
            .map(|(points, density)| {
                let e = Enclosure::new(points.clone().into_boxed_slice(), &reference);
                let share = density * e.rest_area / points.len() as f64;
                for &q in points {
                    mass[q] += share;
                }
                e
            })
            .collect();
        let mut penalty = vec![0.0; n];
        let (mut outlines, mut corners, mut hosts) = (Vec::new(), Vec::new(), Vec::new());
        // Each body's mass (its tagged particles') and its outline's
        // reference points, for the tolerance's energy.
        let mut bodies = Vec::new();
        for body in &self.total_lagrangian_outlines {
            let (points, at) = &body.outline;
            corners.push(at.clone());
            let stiffness = &self.total_lagrangian_material(body.material);
            let start = reference.len();
            let own: Vec<usize> = (0..n)
                .filter(|&p| self.particles.user_tag[p] == body.tag)
                .collect();
            for &q in points {
                let at = units.position(q + offsets.get(&body.tag).copied().unwrap_or(Vec2::ZERO));
                hosts.push(
                    own.iter()
                        .copied()
                        .min_by(|&a, &b| {
                            let d = |p: usize| (reference[p] - at).length_squared();
                            d(a).total_cmp(&d(b))
                        })
                        .expect("a body has particles"),
                );
                reference.push(at);
                space.push(units.position(q));
                v.push(DVec2::ZERO);
                f.push(DMat2::IDENTITY);
                mass.push(0.0);
                v0.push(0.0);
                solids.push(*stiffness);
                // The multipliers' penalty, an iteration parameter: the
                // P wave's stiffness (the step adds the inertia's).
                penalty.push(stiffness.bulk + stiffness.mu);
            }
            outlines.push((start..reference.len()).collect());
            let body_mass: f64 = (0..n)
                .filter(|&p| self.particles.user_tag[p] == body.tag)
                .map(|p| mass[p])
                .sum();
            bodies.push((body_mass, start..reference.len()));
        }
        // The contact points carry no mass, so no velocity of their own:
        // they start at the body's velocity field, the one the step's
        // increments then move (`start_velocity_field`). Started at rest,
        // they lagged a body spawned moving by its spawn velocity, read by
        // the contact tolerance's motion scale.
        let field = start_velocity_field(
            &self.total_lagrangian_layout(),
            &reference,
            (&mass, &v0, &v),
            settings,
        );
        v[n..].copy_from_slice(&field[n..]);
        let x = space;
        let mut state = TotalLagrangianState {
            reference,
            x,
            v,
            f,
            mass,
            v0,
            solids,
            penalty,
            outlines,
            corners,
            enclosures,
            applied: Vec::new(),
            particles: n,
            hosts,
            cache: None,
            step_length: f64::from(self.config.dt),
            heat_debt: vec![0.0; n],
            host: self.total_lagrangian_host_guard(),
            heat: 0.0,
            active_work: 0.0,
            crack_energy: 0.0,
            model_gap: false,
            stall: None,
            external_work: 0.0,
            start_energy: 0.0,
            tolerance_energy: 0.0,
            start_momentum: DVec2::ZERO,
            time: 0.0,
            modes: None,
            flight: None,
            modal_frames: 0,
            hand_backs: 0,
            rest: None,
            rest_basis: None,
            last_held: Vec::new(),
            modal_rest_frames: 0,
            rest_hand_backs: 0,
            modal_refused: [0; 3],
            modal_check_failed: 0,
            modal_rest_refused: 0,
            modal_tolerance: 0.0,
            modal_energy_bound: 0.0,
            modal_energy_refused: 0,
            rest_beyond_record: 0,
            rest_entry_loss: 0.0,
            held_stable_frames: 0,
            rest_waiting: 0,
            step_mean_velocity: Vec::new(),
            loaded: None,
            held_since_flight: false,
            frame: TotalLagrangianFrame::default(),
            #[cfg(all(test, feature = "experimental"))]
            exponential: None,
            #[cfg(all(test, feature = "experimental"))]
            exponential_log: Vec::new(),
        };
        state.start_momentum = (0..n).fold(DVec2::ZERO, |sum, p| sum + state.mass[p] * state.v[p]);
        // A count, test builds only (`EMERGE_PROBE_SHARED_UNKNOWNS`): the grid
        // unknowns reached by particles of two bodies (two `user_tag`s) in the
        // reference configuration. Such bodies are one system there, glued
        // through those unknowns, however far apart in space.
        #[cfg(all(test, feature = "experimental"))]
        if std::env::var_os("EMERGE_PROBE_SHARED_UNKNOWNS").is_some() {
            let grid = contact_grid(
                &self.total_lagrangian_layout(),
                &state.reference,
                (&state.mass, &state.v0),
                settings,
            );
            let mut first_body: Vec<Option<u32>> = vec![None; grid.len];
            let mut shared = std::collections::BTreeSet::new();
            for (p, &tag) in self.particles.user_tag.iter().enumerate().take(n) {
                for a in 0..2 {
                    grid.visit(p, a, |k, _, _| match first_body[k] {
                        None => first_body[k] = Some(tag),
                        Some(t) if t != tag => {
                            shared.insert(k);
                        }
                        _ => {}
                    });
                }
            }
            let tags: std::collections::BTreeSet<u32> =
                self.particles.user_tag[..n].iter().copied().collect();
            println!(
                "shared unknowns: {} of {} reached by two bodies ({} bodies)",
                shared.len(),
                grid.len,
                tags.len()
            );
        }
        if modal_flight && state.outlines.len() == 1 {
            let grid = contact_grid(
                &self.total_lagrangian_layout(),
                &state.reference,
                (&state.mass, &state.v0),
                settings,
            );
            state.modes = Some(body_modes(
                &grid,
                (&state.mass, &state.v0, &state.solids),
                (state.particles, state.x.len()),
            ));
        }
        state.start_energy = self.total_lagrangian_energy(&state);
        let kinetic_and_stored: f64 = (0..n)
            .map(|p| {
                0.5 * state.mass[p] * state.v[p].length_squared()
                    + state.v0[p] * state.solids[p].energy(state.f[p])
            })
            .sum();
        state.tolerance_energy = tolerance_energy(
            kinetic_and_stored + self.total_lagrangian_inner_work(&state),
            self.total_lagrangian_gravity(),
            bodies
                .iter()
                .map(|(m, points)| (*m, &state.reference[points.clone()])),
        );
        #[cfg(all(test, feature = "experimental"))]
        multi_body_probes::set_body_scales(self, &state, &bodies);
        state
    }

    /// Gravity, m/s^2.
    fn total_lagrangian_gravity(&self) -> DVec2 {
        GridUnits::of(&self.config).velocity(self.config.gravity)
    }

    /// The solids' energy, J/m: kinetic, stored (the step's law) and
    /// gravity's.
    fn total_lagrangian_energy(&self, state: &TotalLagrangianState) -> f64 {
        solids_energy(state, self.total_lagrangian_gravity())
    }

    /// One frame on this path: controlled steps until the frame's time is
    /// covered, the heat into the particles' temperatures, the particles'
    /// `f32` copies written.
    pub(crate) fn step_total_lagrangian_solids(&mut self, config: TotalLagrangianConfig) {
        self.assert_total_lagrangian_supported();
        // The explicit path's state (its APIC affine velocity, its
        // position residuals) is not this path's, nor the reverse: a run
        // stays on one path from its first frame.
        assert!(
            self.total_lagrangian.is_some() || self.frame_index == 0,
            "the total Lagrangian solid path cannot be switched on after the explicit path has run"
        );
        // The step's reference configuration is each body's start, and
        // its state (`f64` positions, deformation, multipliers) lives here:
        // rebuilt from the particles mid-run, the bodies already moving
        // would take their deformed shape as their reference and lose that
        // state. A body added later is refused, not silently re-referenced.
        match &self.total_lagrangian {
            None => {
                self.total_lagrangian =
                    Some(self.build_total_lagrangian_state((&config.settings, config.modal_flight)))
            }
            Some(state) => {
                assert!(
                    state.particles == self.particles.len(),
                    "the total Lagrangian solid path does not support adding bodies after its first frame (its reference configuration is the bodies' start)"
                );
                self.assert_total_lagrangian_unwritten(state);
            }
        }
        let planes = self.total_lagrangian_planes();
        let layout = self.total_lagrangian_layout();
        // A diagnostic, test builds only: the longest step set by
        // `EMERGE_PROBE_LARGEST` (s), for fixed-step runs at a tolerance no
        // try exceeds. Elsewhere the frame.
        #[cfg(all(test, feature = "experimental"))]
        let largest = std::env::var("EMERGE_PROBE_LARGEST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(f64::from(self.config.dt));
        #[cfg(not(all(test, feature = "experimental")))]
        let largest = f64::from(self.config.dt);
        let control = StepControl::klapproth(
            config.tolerance,
            largest,
            crate::spacetime::total_lagrangian::estimator_knob(Estimator::Acary),
        );
        let gravity = self.total_lagrangian_gravity();
        let mut state = self.total_lagrangian.take().expect("built above");
        state.host.written = false;
        let friction = self.total_lagrangian_friction(&state);
        // A muscle puts energy in: the modal flight and rest, which carry a
        // free body's own modes, are left to the step while any fiber pulls.
        let active = self.carry_total_lagrangian_activations(&mut state);
        // A force from outside over this frame (`push_total_lagrangian_each`)
        // drives the bodies as a muscle does: the step carries them, and its
        // work is booked at the frame's end from the particles' motion.
        let pushed_from = (!state.applied.is_empty()).then(|| state.x[..state.particles].to_vec());
        let active = active || pushed_from.is_some();
        let scale = state.tolerance_energy.max(f64::MIN_POSITIVE).sqrt();
        // The energy a flown span may leave off (`flown_energy_kept`): the
        // error energy the controller allows one step, `(rho tol)^2 E0`.
        let flight_budget = (control.safety * control.tolerance * scale).powi(2);
        let mut frame = TotalLagrangianFrame::default();
        state.modal_tolerance = config.tolerance;
        // The frame's checkpoints for the per-step ledger trace
        // (`EMERGE_PROBE_STEP_LEDGER`): mechanical energy plus pending and
        // deposited heat at the frame's start, and the steps' changes summed.
        #[cfg(all(test, feature = "experimental"))]
        let books = |state: &TotalLagrangianState| {
            solids_energy(state, gravity)
                + state
                    .cache
                    .as_ref()
                    .map_or(0.0, |c| c.heat.iter().sum::<f64>())
                + state.heat
        };
        #[cfg(all(test, feature = "experimental"))]
        let frame_start_books = books(&state);
        #[cfg(all(test, feature = "experimental"))]
        let mut steps_change = 0.0f64;
        let framing = std::time::Instant::now();
        let length = f64::from(self.config.dt);
        // The modal flight and rest carry a free body's own modes, which do
        // not hold an enclosed fluid's area: such a body is stepped
        // (declared; removal: the enclosures' constraint in the modes).
        // A body with phase-field damage is stepped too: its modes change as
        // it degrades, and its crack energy has no modal form (declared:
        // damaged bodies never fly modally nor rest).
        let carried = !active
            && state.enclosures.is_empty()
            && state.cache.as_ref().is_none_or(|c| c.damage.is_none());
        frame.modal = config.modal_flight
            && carried
            && Self::fly_total_lagrangian_frame(
                &mut state,
                (&planes, gravity),
                (length, flight_budget),
            );
        // A damped flight's heat (`Flight::carry_branches`), deposited like
        // the step's.
        if frame.modal
            && let Some(flight) = state.flight.as_mut()
        {
            let made = std::mem::take(&mut flight.heat);
            frame.relaxation_heat = made.iter().sum();
            frame.relaxation_strain = flight.strain;
            self.deposit_total_lagrangian_heat(&mut state, &made);
        }
        if frame.modal {
            frame.modal_energy_bound += flight_budget;
        }
        let now = state.time;
        // Test-only opt-in `EMERGE_PROBE_REST_LOADED`: before a basis is built
        // for a new held set, the loaded equilibrium it expands about.
        #[cfg(all(test, feature = "experimental"))]
        if std::env::var_os("EMERGE_PROBE_REST_LOADED").is_some()
            && !frame.modal
            && config.modal_rest
            && state.rest.is_none()
        {
            let keys = rest::held_keys(&state);
            // `EMERGE_PROBE_REST_LOADED_EVERY=k`: also every `k` stable
            // frames, the equilibrium recomputed and the basis rebuilt.
            let every = std::env::var("EMERGE_PROBE_REST_LOADED_EVERY")
                .ok()
                .and_then(|v| v.parse::<u64>().ok());
            if every.is_some_and(|k| {
                state.held_stable_frames > 0 && state.held_stable_frames.is_multiple_of(k)
            }) {
                state.rest_basis = None;
            }
            let built = state.rest_basis.as_ref().is_some_and(|b| b.keys == keys);
            if !keys.is_empty()
                && keys == state.last_held
                && !built
                && rest::every_body_held(&state)
            {
                let clock = std::time::Instant::now();
                let (fs, converged, residual) = self.loaded_equilibrium_of(&state);
                println!(
                    "loaded equilibrium for the rest: converged {converged}, residual {residual:.3e}, {:.2} s",
                    clock.elapsed().as_secs_f64()
                );
                state.loaded = converged.then_some(fs);
            }
        }
        frame.modal_rest = !frame.modal
            && config.modal_rest
            && carried
            && rest::rest_frame(
                &mut state,
                (&planes, friction.view(), gravity),
                (now, length, control.tolerance),
                config.rest_dissipation,
            );
        // A damped rest's heat (`Rest::carry_branches`), deposited like the
        // step's.
        if frame.modal_rest
            && let Some(rest) = state.rest.as_mut()
        {
            let made = std::mem::take(&mut rest.heat);
            frame.relaxation_heat = made.iter().sum();
            frame.relaxation_strain = rest.strain;
            self.deposit_total_lagrangian_heat(&mut state, &made);
        }
        if frame.modal_rest {
            frame.modal_energy_bound += state.modal_energy_bound;
        }
        // A modal frame takes no step; a stepped one first records the held
        // set it starts from (a rest needs two stepped frames ending on the
        // same set).
        if !frame.modal && !frame.modal_rest {
            let keys = rest::held_keys(&state);
            state.held_stable_frames = if !keys.is_empty() && keys == state.last_held {
                state.held_stable_frames + 1
            } else {
                0
            };
            state.last_held = keys;
        }
        let mut remaining = if frame.modal || frame.modal_rest {
            0.0
        } else {
            length
        };
        // A frame that is not flown whole: flown up to its contact
        // (`handoff`), the step from there.
        let handoff = config.subframe_handoff && config.modal_flight && carried;
        let mut flown_change = 0.0;
        if frame.modal {
            state.held_since_flight = false;
        }
        if handoff && remaining > 0.0 {
            let (reach, change) = self.fly_as_far_as_clear(
                &mut state,
                (&planes, gravity, flight_budget),
                (now, now + length),
            );
            if reach > now {
                state.held_since_flight = false;
            }
            if reach > now {
                frame.modal_energy_bound += flight_budget;
            }
            frame.flown += reach - now;
            flown_change += change;
            remaining = now + length - reach;
        }
        while !state.model_gap
            && state.stall.is_none()
            && remaining > 4.0 * f64::EPSILON * f64::from(self.config.dt)
        {
            // A step cut short to end on the frame's time says nothing
            // about the step the solution allows: kept at its first try,
            // the next proposal is never below the one it was cut from
            // (else each frame climbs back from its remainder, `growth`
            // per step).
            let proposed = state.step_length;
            let cut = proposed > remaining;
            state.step_length = proposed.min(remaining);
            #[cfg(all(test, feature = "experimental"))]
            handoff::before_step(&mut state, &planes);
            let take = |state: &mut TotalLagrangianState, settings: &ConservingSettings| {
                controlled_step(
                    &layout,
                    Particles {
                        x: &mut state.x,
                        v: &mut state.v,
                        f: &mut state.f,
                        mass: &state.mass,
                        v0: &state.v0,
                    },
                    (&state.reference, &mut state.solids),
                    (gravity, &mut state.step_length),
                    (
                        ContactSet {
                            planes: &planes,
                            pairs: &[],
                            outlines: &state.outlines,
                            corners: &state.corners,
                            friction: friction.view(),
                            enclosures: &state.enclosures,
                            applied: &state.applied,
                        },
                        &state.penalty,
                        settings,
                    ),
                    &mut state.cache,
                    (&control, scale),
                )
            };
            // The per-step ledger trace (`EMERGE_PROBE_STEP_LEDGER`, test
            // builds): the step's energy change, heat pending included,
            // against its own booked allowance, and the held conditions'
            // own planes against the real walls.
            #[cfg(all(test, feature = "experimental"))]
            let step_ledger = std::env::var_os("EMERGE_PROBE_STEP_LEDGER").is_some();
            #[cfg(all(test, feature = "experimental"))]
            let pending = |state: &TotalLagrangianState| {
                state
                    .cache
                    .as_ref()
                    .map_or(0.0, |c| c.heat.iter().sum::<f64>())
            };
            #[cfg(all(test, feature = "experimental"))]
            let energy_before = solids_energy(&state, gravity) + pending(&state);
            // Test-only opt-in: `EMERGE_PROBE_REST_MEAN_VELOCITY`.
            #[cfg(all(test, feature = "experimental"))]
            let step_start = std::env::var_os("EMERGE_PROBE_REST_MEAN_VELOCITY")
                .is_some()
                .then(|| state.x[..state.particles].to_vec());
            let step = take(&mut state, &config.settings);
            #[cfg(all(test, feature = "experimental"))]
            if let Some(start) = step_start {
                state.step_mean_velocity = start
                    .iter()
                    .zip(&state.x)
                    .map(|(a, b)| (*b - *a) / step.dt)
                    .collect();
            }
            #[cfg(all(test, feature = "experimental"))]
            if step_ledger {
                let change = solids_energy(&state, gravity) + pending(&state) - energy_before;
                steps_change += change;
                let allowed: f64 = step
                    .kept
                    .iter()
                    .map(|k| k.residual_work + k.contact_work_bound)
                    .sum();
                let work: f64 = step.kept.iter().map(|k| k.work.0).sum();
                println!(
                    "step ledger at t {:.6}: dt {:.3e}, change {change:+.3e} J/m against {allowed:.3e}, contact work {work:+.3e}, kept {}, rejected {}, contact {}",
                    now + length - remaining,
                    step.dt,
                    step.kept.len(),
                    step.rejected,
                    step.contact
                );
                if change.abs() > 1e-7
                    && let Some(cache) = state.cache.as_ref()
                {
                    for c in cache.contacts.iter().filter(|c| c.multiplier > 0.0) {
                        let own = c.points.first().map(|(point, _)| point.plane);
                        let (own_at, wall_at) = match own {
                            Some(i)
                                if i < cache.planes.len()
                                    && c.key.0 != 4
                                    && c.key.2 < planes.len() =>
                            {
                                (cache.planes[i].at, planes[c.key.2].at)
                            }
                            _ => (f64::NAN, f64::NAN),
                        };
                        println!(
                            "  held {:?}: multiplier {:.3e}, own plane at {own_at:.9e}, real wall at {wall_at:.9e}, offset {:+.3e}",
                            c.key,
                            c.multiplier,
                            own_at - wall_at
                        );
                    }
                }
            }
            if step.model_gap {
                state.model_gap = true;
                frame.rejected += step.rejected;
                break;
            }
            if let Some(stall) = step.stall {
                state.stall = Some((now + length - remaining, stall));
                frame.rejected += step.rejected;
                break;
            }
            remaining -= step.dt;
            #[cfg(all(test, feature = "experimental"))]
            pressure_wave_energy::after_step(&state, step.dt);
            if cut && step.rejected == 0 {
                state.step_length = state.step_length.max(proposed);
            }
            let substep = step.dt / step.kept.len().max(1) as f64;
            for kept in &step.kept {
                frame.residual_impulse += substep * kept.residual_force.abs();
                frame.impulse_round_off += substep * kept.force_round_off;
                frame.newton += kept.newton;
                frame.passes += kept.passes;
                frame.residual_work += kept.residual_work;
                frame.contact_work_bound += kept.contact_work_bound;
                frame.contacts = frame.contacts.max(kept.contacts);
                frame.gmres += kept.gmres;
                frame.unconverged += u32::from(!kept.converged);
                frame.friction_work += kept.friction;
                frame.contact_work += kept.work.0;
                frame.dissipated += kept.viscous;
                frame.active_work += kept.active;
                state.active_work += kept.active;
                frame.plastic_work += kept.plastic;
                frame.relaxation_heat += kept.relaxation;
                frame.crack_energy += kept.crack_energy;
                frame.fracture_work += kept.fracture_work;
                frame.damage_alternations += kept.damage_alternations;
                frame.damage_cycles += kept.damage_cycles;
                frame.damage_refusals += kept.damage_refusals;
                frame.damage_guard_refusals += kept.damage_guard_refusals;
                frame.damage_sign_ties += kept.damage_sign_ties;
                frame.damage_kkt = frame.damage_kkt.max(kept.damage_kkt);
                frame.damage_unresolved += kept.damage_unresolved;
                if kept.damage_error_bound > 0.0 {
                    frame.damage_error_ratio = frame
                        .damage_error_ratio
                        .max(kept.damage_error / kept.damage_error_bound);
                }
                frame.broken_compressed += kept.broken_compressed;
                state.crack_energy += kept.crack_energy;
                frame.relaxation_strain = frame.relaxation_strain.max(kept.relaxation_strain);
                frame.relaxation_beyond += kept.relaxation_beyond;
                frame.norton_iterations = frame.norton_iterations.max(kept.norton_iterations);
                frame.norton_slower += kept.norton_slower;
                frame.norton_faster += kept.norton_faster;
                frame.norton_tension += kept.norton_tension;
            }
            frame.steps += 1;
            frame.timing.add(&step.timing);
            frame.rejected += step.rejected;
            frame.rejected_unconverged += step.unconverged;
            frame.reaching += u32::from(step.reaching);
            frame.at_floor += u32::from(step.at_floor);
            frame.stagnated += step.stagnated;
            #[cfg(all(test, feature = "experimental"))]
            {
                frame.ledger_breaches += step.ledger_breaches;
            }
            // Once a contact held since the last flight has ended (in this
            // frame or an earlier one), the rest of the frame flown again
            // (`handoff`).
            state.held_since_flight |= step.contact;
            #[cfg(all(test, feature = "experimental"))]
            handoff::trace(|| {
                format!(
                    "step of {:.3e} s ends at {:.6}, contact {}, remaining {remaining:.3e} s, rejected {} (unconverged {}), at floor {}, reaching {}, next {:.3e} s",
                    step.dt,
                    now + length - remaining,
                    step.contact,
                    step.rejected,
                    step.unconverged,
                    step.at_floor,
                    step.reaching,
                    step.next
                )
            });
            let free = state.cache.as_ref().is_some_and(|c| c.contacts.is_empty());
            if handoff && state.held_since_flight && free && remaining > 4.0 * f64::EPSILON * length
            {
                let at = now + length - remaining;
                let (reach, change) = self.fly_as_far_as_clear(
                    &mut state,
                    (&planes, gravity, flight_budget),
                    (at, now + length),
                );
                if reach > at {
                    frame.flown += reach - at;
                    frame.modal_energy_bound += flight_budget;
                    flown_change += change;
                    remaining = now + length - reach;
                    state.held_since_flight = false;
                }
            }
        }
        #[cfg(all(test, feature = "experimental"))]
        let before_deposit = books(&state);
        let heat = state
            .cache
            .as_mut()
            .map(LagrangianCache::take_heat)
            .unwrap_or_default();
        self.deposit_total_lagrangian_heat(&mut state, &heat);
        #[cfg(all(test, feature = "experimental"))]
        if std::env::var_os("EMERGE_PROBE_STEP_LEDGER").is_some() {
            let after_deposit = books(&state);
            println!(
                "frame books: steps' changes summed {steps_change:+.3e}, start to before the deposit {:+.3e}, the deposit {:+.3e}, heat taken {:.9e}",
                before_deposit - frame_start_books,
                after_deposit - before_deposit,
                heat.iter().sum::<f64>()
            );
        }
        // The pushed frame's work: a constant force over the frame does `m a
        // . (x_1 - x_0)` on each particle, exactly what the steps' nodal
        // forces `sum_p N_I m_p a_p` do on the grid's displacements.
        if let Some(from) = pushed_from {
            let work: f64 = (0..state.particles)
                .map(|p| state.mass[p] * state.applied[p].dot(state.x[p] - from[p]))
                .sum();
            state.external_work += work;
            frame.push_round_off = 0.5
                * f64::EPSILON
                * f64::from(frame.steps + 1)
                * (0..state.particles)
                    .map(|p| {
                        state.mass[p]
                            * state.applied[p].length()
                            * state.x[p].length().max(from[p].length())
                    })
                    .sum::<f64>();
            state.applied.clear();
        }
        frame.energy = self.total_lagrangian_energy(&state);
        // The linearisation's residual: the energy's change less the heat a
        // damped flight made (none otherwise, the heat's change then zero),
        // and less the work put in from outside since the last frame (a kick,
        // the muscles'), which the balance books on its own.
        if frame.modal || frame.modal_rest {
            // A rest's entry projection is its own category, not the
            // linearisation's (`TotalLagrangianFrame::rest_entry_loss`).
            frame.rest_entry_loss = std::mem::take(&mut state.rest_entry_loss);
            frame.modal_energy_change = frame.energy - state.frame.energy
                + (state.heat - state.frame.heat)
                - (state.external_work - state.frame.external_total)
                - (state.active_work - state.frame.active_total)
                + frame.rest_entry_loss;
        } else if frame.flown > 0.0 {
            frame.modal_energy_change = flown_change;
        }
        state.time += length;
        frame.parts = (0..state.particles).fold([0.0; 3], |[k, e, g], p| {
            [
                k + 0.5 * state.mass[p] * state.v[p].length_squared(),
                e + state.v0[p] * state.solids[p].energy(state.f[p]),
                g - state.mass[p] * gravity.dot(state.x[p]),
            ]
        });
        let total: f64 = state.mass[..state.particles].iter().sum();
        if total > 0.0 {
            let (centre, momentum) =
                (0..state.particles).fold((DVec2::ZERO, DVec2::ZERO), |(c, m), p| {
                    (
                        c + state.mass[p] * state.x[p],
                        m + state.mass[p] * state.v[p],
                    )
                });
            frame.momentum = momentum;
            let (centre, velocity) = (centre / total, momentum / total);
            for p in 0..state.particles {
                let arm = state.x[p] - centre;
                frame.angular_momentum += state.mass[p] * arm.perp_dot(state.v[p] - velocity);
                frame.moment_of_inertia += state.mass[p] * arm.length_squared();
            }
        }
        frame.heat = state.heat;
        frame.wall = framing.elapsed().as_secs_f64();
        frame.start_energy = state.start_energy;
        frame.start_momentum = state.start_momentum;
        (frame.modal_frames, frame.hand_backs) = (state.modal_frames, state.hand_backs);
        (frame.modal_rest_frames, frame.rest_hand_backs) =
            (state.modal_rest_frames, state.rest_hand_backs);
        [
            frame.modal_refused_law,
            frame.modal_refused_yielded,
            frame.modal_refused_bound,
        ] = state.modal_refused;
        frame.modal_refused = state.modal_refused.iter().sum();
        frame.modal_check_failed = state.modal_check_failed;
        frame.modal_energy_refused = state.modal_energy_refused;
        frame.modal_rest_refused = state.modal_rest_refused;
        frame.rest_beyond_record = state.rest_beyond_record;
        frame.rest_waiting = state.rest_waiting;
        frame.tolerance_energy = state.tolerance_energy;
        frame.active_total = state.active_work;
        frame.external_total = state.external_work;
        frame.crack_total = state.crack_energy;
        frame.model_gap = state.model_gap;
        frame.stall = state.stall;
        frame.balance = frame.energy + frame.heat
            - frame.start_energy
            - frame.active_total
            - frame.external_total;
        // The per-frame ledger check (`EMERGE_PROBE_FRAME_LEDGER`, test
        // builds): this frame's balance change against this frame's own
        // allowance plus round-off, printed where it fails. The tests'
        // cumulative check sums every frame's allowance, so earlier modal
        // budgets can hide a later stepped frame's loss.
        #[cfg(all(test, feature = "experimental"))]
        if crate::spacetime::total_lagrangian::hooks::frame_ledger_check() {
            let change = frame.balance - state.frame.balance;
            let round_off = 64.0
                * f64::EPSILON
                * (frame.parts.iter().map(|e| e.abs()).sum::<f64>()
                    + frame.heat.abs()
                    + frame.start_energy.abs());
            let allowed = frame.ledger_allowance() + round_off;
            if change.abs() > allowed {
                let line = format!(
                    "per-frame ledger breach: change {change:+.3e} J/m against {allowed:.3e} (residual {:.2e} contact {:.2e} modal {:.2e} push {:.2e} round-off {:.2e}), modal {} rest {}, steps {} rejected {}",
                    frame.residual_work,
                    frame.contact_work_bound,
                    frame.modal_energy_bound,
                    frame.push_round_off,
                    round_off,
                    frame.modal,
                    frame.modal_rest,
                    frame.steps,
                    frame.rejected
                );
                let before = &state.frame;
                let line = format!(
                    "{line} | this frame: energy {:.9e} start_energy {:.9e} heat {:.9e} hand_backs {} rest_hand_backs {} modal_refused {} | previous frame: balance {:+.3e} modal {} rest {} modal change {:+.3e} modal bound {:.3e} rest entry loss {:+.3e} energy {:.9e} heat {:.9e} steps {}",
                    frame.energy,
                    frame.start_energy,
                    frame.heat,
                    frame.hand_backs,
                    frame.rest_hand_backs,
                    frame.modal_refused,
                    before.balance,
                    before.modal,
                    before.modal_rest,
                    before.modal_energy_change,
                    before.modal_energy_bound,
                    before.rest_entry_loss,
                    before.energy,
                    before.heat,
                    before.steps
                );
                // A breach fails its test, unless `EMERGE_PROBE_FRAME_LEDGER=
                // print` asks for a report only.
                if std::env::var("EMERGE_PROBE_FRAME_LEDGER").as_deref() == Ok("print") {
                    println!("{line}");
                } else {
                    panic!("{line}");
                }
            }
        }
        state.frame = frame;
        // A kept probe (`EMERGE_PROBE_STATE_HASH`, experimental builds only):
        // the bit-identity gate of a change meant to be lossless, an FNV-1a
        // hash of the state's bits and the frame's counts, printed per frame.
        #[cfg(feature = "experimental")]
        if std::env::var_os("EMERGE_PROBE_STATE_HASH").is_some() {
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let mut eat = |word: u64| {
                for byte in word.to_le_bytes() {
                    hash ^= u64::from(byte);
                    hash = hash.wrapping_mul(0x0100_0000_01b3);
                }
            };
            for p in 0..state.particles {
                for value in [state.x[p].x, state.x[p].y, state.v[p].x, state.v[p].y] {
                    eat(value.to_bits());
                }
                for value in state.f[p].to_cols_array() {
                    eat(value.to_bits());
                }
            }
            for value in [state.frame.energy, state.frame.heat, state.frame.balance] {
                eat(value.to_bits());
            }
            println!(
                "state hash: frame {} {hash:016x} steps {} rejected {} passes {} newton {} gmres {}",
                self.frame_index,
                state.frame.steps,
                state.frame.rejected,
                state.frame.passes,
                state.frame.newton,
                state.frame.gmres
            );
        }
        self.write_total_lagrangian_particles(&state);
        #[cfg(all(test, feature = "experimental"))]
        handoff::frame_report(&state, self.frame_index);
        #[cfg(all(test, feature = "experimental"))]
        pressure_wave_energy::frame_end(&state, self.frame_index);
        self.total_lagrangian = Some(state);
        self.frame_index = self.frame_index.saturating_add(1);
    }

    /// The particles' `f32` copies of the path's state, for the renderer, the
    /// queries and the GPU.
    fn write_total_lagrangian_particles(&mut self, state: &TotalLagrangianState) {
        let units = GridUnits::of(&self.config);
        for p in 0..state.particles {
            let host_writes::Written {
                x,
                position_residual,
                v,
                velocity_gradient,
                deformation_gradient,
                volume,
                density,
            } = host_writes::written_particle(&units, state, p);
            self.particles.x[p] = x;
            self.particles.position_residual[p] = position_residual;
            self.particles.v[p] = v;
            self.particles.velocity_gradient[p] = velocity_gradient;
            self.particles.deformation_gradient[p] = deformation_gradient;
            self.particles.volume[p] = volume;
            if let Some(density) = density {
                self.particles.density[p] = density;
            }
        }
    }

    /// One frame of a lone body's flight carried by its modes, when it may
    /// fly (`flight`): no contact held at the last step, no turning, and
    /// every contact point provably clear of the walls to the frame's end.
    /// False hands the frame to the step, the flight (if any) ended there.
    fn fly_total_lagrangian_frame(
        state: &mut TotalLagrangianState,
        (planes, gravity): (&[Plane], DVec2),
        (length, budget): (f64, f64),
    ) -> bool {
        #[cfg(all(test, feature = "experimental"))]
        if let Some(flown) = exponential_flight::fly_frame(state, (planes, gravity), length) {
            return flown;
        }
        let (t0, t1) = (state.time, state.time + length);
        if state.flight.is_none() {
            let free = state.outlines.len() == 1
                && state.cache.as_ref().is_some_and(|c| c.contacts.is_empty());
            if !free {
                return false;
            }
            if state.modes.is_none() {
                let grid = &state.cache.as_ref().expect("checked above").grid;
                let modes = body_modes(
                    grid,
                    (&state.mass, &state.v0, &state.solids),
                    (state.particles, state.x.len()),
                );
                state.modes = Some(modes);
            }
            let Some(Some(modes)) = &state.modes else {
                state.modal_refused[0] += 1;
                return false;
            };
            let started = Flight::start(state, modes, (t0, length));
            #[cfg(all(test, feature = "experimental"))]
            let started = handoff::probe_start(state, started, (planes, gravity), (t0, t1));
            match started {
                Err(flight::Refusal::Yielded) => state.modal_refused[1] += 1,
                Err(flight::Refusal::Bound) => state.modal_refused[2] += 1,
                _ => {}
            }
            state.flight = started.ok();
            #[cfg(all(test, feature = "experimental"))]
            if let (Some(flight), Some(Some(modes))) = (&state.flight, &state.modes) {
                pressure_wave_energy::at_flight_start(flight, modes, state);
            }
        }
        let Some(mut flight) = state.flight.take() else {
            return false;
        };
        if !flight.clear(gravity, planes, (t0, t1)) {
            #[cfg(all(test, feature = "experimental"))]
            handoff::trace(|| format!("t {t0:.6}: whole frame not clear"));
            state.hand_backs += 1;
            return false;
        }
        let Some(Some(modes)) = state.modes.take() else {
            return false;
        };
        let start = (state.x.clone(), state.v.clone(), state.f.clone());
        let (before, solids) = (solids_energy(state, gravity), state.solids.clone());
        if !flight.rebuild(&modes, gravity, t1, state) {
            state.modes = Some(Some(modes));
            state.modal_check_failed += 1;
            state.hand_backs += 1;
            return false;
        }
        // A frame whose rebuilt state does not keep the angular momentum is
        // stepped instead, from the frame's start (`flight`).
        #[cfg(all(test, feature = "experimental"))]
        handoff::trace_angular(&flight, &modes, state, (t0, t1));
        if !flight.keeps_angular_momentum(state) {
            #[cfg(all(test, feature = "experimental"))]
            if handoff::tracing() {
                let (rebuilt, own, tolerance) = flight.angular_parts(state);
                handoff::trace(|| {
                    format!(
                        "t {t0:.6}: whole frame: angular momentum not kept: excess {:.3e} = {:.3} of the tolerance",
                        (rebuilt - own).abs(),
                        (rebuilt - own).abs() / tolerance.max(f64::MIN_POSITIVE)
                    )
                });
            }
            (state.x, state.v, state.f) = start;
            state.modes = Some(Some(modes));
            state.hand_backs += 1;
            return false;
        }
        flight.carry_branches(&modes, state, &start.2);
        if !flown_energy_kept(state, gravity, (before, &flight.heat), budget) {
            (state.x, state.v, state.f) = start;
            state.solids = solids;
            state.modes = Some(Some(modes));
            state.hand_backs += 1;
            return false;
        }
        state.modes = Some(Some(modes));
        state.flight = Some(flight);
        state.modal_frames += 1;
        true
    }

    /// Friction's heat into the particles' temperatures, banked until a
    /// rise survives `f32` (the explicit path's `transfer::friction_heat`
    /// rule), counted in the energy balance whether or not a material
    /// declares a heat capacity.
    fn deposit_total_lagrangian_heat(&mut self, state: &mut TotalLagrangianState, heat: &[f64]) {
        for (p, &made) in heat.iter().enumerate().take(state.particles) {
            // Every share counted, whatever its sign: the ledger is the
            // heat the step made, not the part a temperature can show.
            state.heat += made;
            if made <= 0.0 || state.mass[p] <= 0.0 {
                continue;
            }
            // J/m over kg/m: J/kg, SI already.
            let specific_si = (made / state.mass[p]) as f32;
            let c_p = self
                .materials
                .get(self.particles.material_id[p])
                .specific_heat_j_kg_k();
            let rise = temperature_rise_from_dissipation(specific_si, c_p);
            if rise <= 0.0 {
                continue;
            }
            state.heat_debt[p] += rise;
            if state.heat_debt[p] >= MIN_APPLIED_TEMPERATURE_RISE_K {
                self.particles.temperature[p] += state.heat_debt[p];
                state.heat_debt[p] = 0.0;
            }
        }
    }

    /// Encloses an incompressible fluid of density `fluid_density_kg_m3` in
    /// the closed polygon through the particles `points`, in order,
    /// counter-clockwise: the fluid holds the polygon's area, its pressure
    /// whatever holding it takes (`total_lagrangian::Enclosure`), as the
    /// coelomic fluid of a segment of an earthworm, which can neither
    /// escape nor be compressed (Quillin, J. Exp. Biol. 202 (1999), after
    /// Newell 1950). The total Lagrangian path only, before its first
    /// frame.
    pub fn add_total_lagrangian_enclosure(&mut self, points: Vec<usize>, fluid_density_kg_m3: f64) {
        assert!(
            self.config.total_lagrangian.is_some(),
            "an enclosed fluid is carried by the total Lagrangian path only"
        );
        assert!(
            self.total_lagrangian.is_none(),
            "an enclosed fluid is added before the path's first frame"
        );
        assert!(
            points.iter().all(|&p| p < self.particles.len()),
            "an enclosure's points are particles"
        );
        assert!(
            fluid_density_kg_m3.is_finite() && fluid_density_kg_m3 >= 0.0,
            "a fluid's density is finite and not negative, got {fluid_density_kg_m3}"
        );
        self.total_lagrangian_enclosures
            .push((points, fluid_density_kg_m3));
    }

    /// Each enclosed fluid's pressure at the last step's end, Pa, in the
    /// order they were added; empty before the path's first step.
    pub fn total_lagrangian_enclosure_pressures(&self) -> Vec<f64> {
        self.total_lagrangian
            .as_ref()
            .and_then(|state| state.cache.as_ref())
            .map(|cache| cache.enclosure_pressures.clone())
            .unwrap_or_default()
    }

    /// Each enclosed fluid's area now over the one it holds, minus one.
    pub fn total_lagrangian_enclosure_strains(&self) -> Vec<f64> {
        self.total_lagrangian
            .as_ref()
            .map_or_else(Vec::new, |state| {
                state
                    .enclosures
                    .iter()
                    .map(|e| e.gap(|q| state.x[q]) / e.rest_area)
                    .collect()
            })
    }

    /// The last frame on the total Lagrangian solid path, when it is on.
    /// Gives every particle of the body tagged `tag` the velocity change
    /// `dv`, m/s, at once: an impulse from outside, as a hand's flick
    /// (`kick_total_lagrangian_particles`).
    pub fn kick_total_lagrangian_body(&mut self, tag: u32, dv: DVec2) {
        let own: Vec<usize> = (0..self.particles.len())
            .filter(|&p| self.particles.user_tag[p] == tag)
            .collect();
        self.kick_total_lagrangian_particles(&own, dv);
    }

    /// Gives the particles `which` the velocity change `dv`, m/s, at once
    /// (`kick_total_lagrangian_each` with one velocity change for all).
    pub fn kick_total_lagrangian_particles(&mut self, which: &[usize], dv: DVec2) {
        let kicks: Vec<(usize, DVec2)> = which.iter().map(|&p| (p, dv)).collect();
        self.kick_total_lagrangian_each(&kicks);
    }

    /// An impulse from outside, as a hand pulling or pushing part of a
    /// body: each particle `p` of `kicks` is asked for the velocity change
    /// `dv`, m/s (a particle listed twice takes its last). The impulse acts
    /// as every force does in this discretisation, through the grid: its
    /// nodal impulse `sum_p N_I m_p dv_p`, the velocity change it gives the
    /// grid (the step's own projection, `start_velocity_field`), and that
    /// field's value at every point, particles and contact points alike. So
    /// the velocity stays a field the grid carries; set on the particles
    /// directly, its part the grid cannot represent would be kinetic energy
    /// in the ledger that moves nothing (the step updates particle
    /// velocities by the grid's increments), lost when a rest projects it
    /// out. Its work, the kinetic energy it adds, `sum_p m_p (v_p . dv_p +
    /// |dv_p|^2 / 2)` with the field's `dv_p`, is booked as energy put in
    /// (`TotalLagrangianFrame::external_total`), so the ledger still closes.
    /// A modal flight or rest under way ends: the step carries the bodies
    /// from their new velocity. Before the path's first frame the
    /// particles' start velocity changes instead (the start energy then
    /// holds it).
    pub fn kick_total_lagrangian_each(&mut self, kicks: &[(usize, DVec2)]) {
        assert!(
            kicks.iter().all(|(_, dv)| dv.is_finite()),
            "a kick must be finite"
        );
        assert!(
            kicks.iter().all(|&(p, _)| p < self.particles.len()),
            "a kicked particle must exist"
        );
        // A write made before this kick is judged on the state it was made on.
        if let Some(state) = &self.total_lagrangian {
            self.assert_total_lagrangian_unwritten(state);
        }
        let layout = self.total_lagrangian_layout();
        let settings = self
            .config
            .total_lagrangian
            .map(|path| path.settings)
            .unwrap_or_default();
        let Some(state) = self.total_lagrangian.as_mut() else {
            let units = GridUnits::of(&self.config);
            for &(p, dv) in kicks {
                self.particles.v[p] += units.velocity_to_grid(dv);
            }
            return;
        };
        let mut wanted = vec![DVec2::ZERO; state.x.len()];
        for &(p, dv) in kicks {
            wanted[p] = dv;
        }
        let field = start_velocity_field(
            &layout,
            &state.reference,
            (&state.mass, &state.v0, &wanted),
            &settings,
        );
        let (mut work, mut own) = (0.0, 0.0);
        for (p, &dv) in field.iter().enumerate() {
            if p < state.particles {
                work += state.mass[p] * (state.v[p].dot(dv) + 0.5 * dv.length_squared());
                own += 0.5 * state.mass[p] * dv.length_squared();
            }
            state.v[p] += dv;
        }
        // The particles' copies follow at once, as the frame writes them.
        let units = GridUnits::of(&self.config);
        for (p, v) in self
            .particles
            .v
            .iter_mut()
            .enumerate()
            .take(state.particles)
        {
            *v = host_writes::written_particle(&units, state, p).v;
        }
        state.external_work += work;
        // The kick's own kinetic energy, `sum_p m_p |dv|^2 / 2` (invariant
        // under the frame's choice, as `tolerance_energy`'s terms), joins the
        // scale the step tolerance is relative to: energy put in from
        // outside, which the start could not know (a body at rest without
        // gravity, then flicked, would otherwise have none).
        state.tolerance_energy += own;
        if state.flight.take().is_some() {
            state.hand_backs += 1;
        }
        if let Some(rest) = state.rest.take() {
            state.rest_basis = Some(rest.basis);
            state.rest_hand_backs += 1;
        }
        // The held set's stability starts again: the time a rest's entry
        // counts the modes' decay over (`rest_dissipation`) is the time since
        // the last disturbance, and a rest starts only after the step has
        // carried the bodies again (two stepped frames on the same set).
        state.held_stable_frames = 0;
        state.last_held.clear();
    }

    /// A force from outside held over the coming frame, as a hand pushes:
    /// each particle `p` of `forces` is given the acceleration `a`, m/s^2,
    /// constant over the frame (a particle listed twice takes its last),
    /// beside gravity. It acts as gravity does, a nodal force `sum_p N_I m_p
    /// a_p` in every step of the frame, so it excites the bodies' modes only
    /// as much as a force over the frame does (`kick_total_lagrangian_each`,
    /// the same impulse at once, excites every mode the grid carries). Its
    /// work, `sum_p m_p a_p . (x_1 - x_0)` over the frame, is booked as energy
    /// put in (`TotalLagrangianFrame::external_total`). A modal flight or rest
    /// under way ends, and the held set's stability restarts. The path's
    /// state exists from its first frame on: a push before it is refused.
    pub fn push_total_lagrangian_each(&mut self, forces: &[(usize, DVec2)]) {
        assert!(
            forces.iter().all(|(_, a)| a.is_finite()),
            "a pushing force must be finite"
        );
        assert!(
            forces.iter().all(|&(p, _)| p < self.particles.len()),
            "a pushed particle must exist"
        );
        let frame = f64::from(self.config.dt);
        let state = self
            .total_lagrangian
            .as_mut()
            .expect("a push acts from the path's first frame on");
        if forces.is_empty() {
            return;
        }
        state.applied = vec![DVec2::ZERO; state.particles];
        for &(p, a) in forces {
            state.applied[p] = a;
        }
        // The impulse's own kinetic energy, `sum_p m_p |a T|^2 / 2`, joins
        // the tolerance's scale, as a kick's does.
        state.tolerance_energy += (0..state.particles)
            .map(|p| 0.5 * state.mass[p] * (state.applied[p] * frame).length_squared())
            .sum::<f64>();
        if state.flight.take().is_some() {
            state.hand_backs += 1;
        }
        if let Some(rest) = state.rest.take() {
            state.rest_basis = Some(rest.basis);
            state.rest_hand_backs += 1;
        }
        state.held_stable_frames = 0;
        state.last_held.clear();
    }

    /// Gives the precise path's solid particles phase-field damage, intact
    /// (`d = 0`), by the strength-based model (Kamarei, Kumar and
    /// Lopez-Pamies 2024): the crack's measured critical energy release rate
    /// `gc` (J/m^2), the material's measured `strength` (uniaxial tensile
    /// and hydrostatic, Pa), the regularisation length `eps` (m) and its
    /// coefficient `delta` (calibrated per `eps`). Their stored energy is
    /// degraded as the damage grows (`Elastic::with_damage`; the corotated
    /// law only), the fracture work is turned into the particles' heat, and
    /// the damaged bodies are always stepped (no modal flight nor rest). The
    /// grid is built by the first step, so call this after one. Returns the
    /// particle domains a knot line cuts and the nodes no particle's centre
    /// reaches (`LagrangianCache::enable_damage`; both expected 0).
    pub fn enable_total_lagrangian_damage(
        &mut self,
        (gc, strength): (f64, crate::matter::materials::solid::phase_field::Strength),
        (eps, delta): (f64, f64),
    ) -> Result<(usize, usize), &'static str> {
        let state = self
            .total_lagrangian
            .as_mut()
            .ok_or("not on the total Lagrangian path")?;
        let TotalLagrangianState {
            reference,
            v0,
            solids,
            particles,
            cache,
            ..
        } = state;
        let cache = cache
            .as_mut()
            .ok_or("the grid is built by the first step: step once first")?;
        for p in 0..*particles {
            if v0[p] > 0.0 {
                solids[p] = solids[p].with_damage(0.0)?;
            }
        }
        cache.enable_damage((reference, v0, solids), (gc, strength), (eps, delta))
    }

    /// Particle `p`'s Lame moduli on the precise path, `(lambda, mu)` in Pa
    /// (`lambda = bulk - mu`, the plane-strain law's), as its crack's
    /// strength energies read them; `None` off the path or past its
    /// particles.
    pub fn total_lagrangian_lame(&self, p: usize) -> Option<(f64, f64)> {
        let state = self.total_lagrangian.as_ref()?;
        (p < state.particles).then(|| state.solids[p].lame())
    }

    /// Each particle's committed phase-field damage, `d` in `[0, 1]` (0 for
    /// a particle without damage), in the particles' order; `None` off the
    /// precise path. A reading for display and diagnostics.
    pub fn total_lagrangian_damage(&self) -> Option<Vec<f64>> {
        let state = self.total_lagrangian.as_ref()?;
        Some(
            state.solids[..state.particles]
                .iter()
                .map(|s| s.damage.map_or(0.0, |d| d.d0))
                .collect(),
        )
    }

    /// The ledger restarted at the present state, after a test placed the
    /// bodies by hand between frames (`rest::Rest::settle`): an initial
    /// condition, before any measured frame, so its energy change is not a
    /// step's.
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn rebase_total_lagrangian_ledger(&mut self) {
        let mut state = self.total_lagrangian.take().expect("on the path");
        let energy = self.total_lagrangian_energy(&state);
        state.start_energy = energy + state.heat - state.active_work - state.external_work;
        state.frame.balance = 0.0;
        self.total_lagrangian = Some(state);
    }

    pub fn total_lagrangian_frame(&self) -> Option<TotalLagrangianFrame> {
        self.total_lagrangian.as_ref().map(|s| s.frame)
    }
}

mod equilibrium;
pub use equilibrium::{AtRest, SettleRefused};
mod flight;
mod handoff;
mod host_writes;
mod walls;
use flight::Flight;
mod rest;
use rest::Rest;

/// Whether a flown span kept the energy within the step's own allowance:
/// the rebuilt state's energy plus the heat the span's branches made, less
/// the span's start, is the linear modes' residual (the law's nonlinearity,
/// `flight`), which nothing else bounds. A span is flown only when that
/// residual is within `budget`, the error energy the controller allows one
/// step (`(rho tol)^2 E0`), so the flight's energy error falls with the
/// tolerance as the step's error does; otherwise the step takes the span.
/// The modal rest's rule (gated by its linearisation error), applied to the
/// flight.
fn flown_energy_kept(
    state: &TotalLagrangianState,
    gravity: DVec2,
    (before, heat): (f64, &[f64]),
    budget: f64,
) -> bool {
    let residual = solids_energy(state, gravity) + heat.iter().sum::<f64>() - before;
    // A count, test builds only: the derived first-order bound,
    // `2 rho tol sqrt(E E0) + (rho tol)^2 E0` with `rho tol sqrt(E0) =
    // sqrt(budget)`, beside the committed one.
    #[cfg(all(test, feature = "experimental"))]
    crate::spacetime::total_lagrangian::hooks::add_modal_budget(
        residual.abs() <= budget,
        residual.abs() <= 2.0 * budget.sqrt() * before.abs().sqrt() + budget,
    );
    residual.abs() <= budget
}

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/cap.rs"]
mod cap;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/vibration.rs"]
mod vibration;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/modal_flight.rs"]
mod modal_flight;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/impact.rs"]
mod impact;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/hard_frame.rs"]
mod hard_frame;

#[cfg(test)]
#[path = "total_lagrangian_solids/probes/outline_velocity_tests.rs"]
mod outline_velocity_tests;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/at_rest_tests.rs"]
mod at_rest_tests;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/muscle_any_law_tests.rs"]
mod muscle_any_law_tests;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/enclosure_tests.rs"]
mod enclosure_tests;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/damped_rest_tests.rs"]
mod damped_rest_tests;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/contact_gallery_tests.rs"]
mod contact_gallery_tests;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/impact_anatomy_probes.rs"]
mod impact_anatomy_probes;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/equilibrium_tests.rs"]
mod equilibrium_tests;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/fracture_tests.rs"]
mod fracture_tests;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/probes.rs"]
mod probes;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/effectivity.rs"]
mod effectivity;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/water.rs"]
mod water;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/cost_profile.rs"]
mod cost_profile;
#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/explicit_baseline.rs"]
mod explicit_baseline;
#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/exponential_flight.rs"]
mod exponential_flight;
#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/exponential_flight_probes.rs"]
mod exponential_flight_probes;
#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/factor_count_probes.rs"]
mod factor_count_probes;
#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/impact_local.rs"]
mod impact_local;
#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/multi_body_probes.rs"]
mod multi_body_probes;
#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/pressure_wave_energy.rs"]
mod pressure_wave_energy;
#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/realtime_harness_probes.rs"]
mod realtime_harness_probes;

#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/attack.rs"]
mod attack;
#[cfg(all(test, feature = "experimental"))]
#[path = "total_lagrangian_solids/probes/step_sweep.rs"]
mod step_sweep;
