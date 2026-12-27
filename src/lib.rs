//! emerge: a two-dimensional matter engine.
//!
//! Two solver paths are driven through `Simulation`:
//!
//! - The precise path (`spacetime::total_lagrangian`, switched on with
//!   `SimConfig::with_total_lagrangian`): a conserving implicit step in SI units and double
//!   precision, with exact energy accounting. It is the solver the project is moving to.
//! - The explicit MLS-MPM step (`Simulation::step` without that switch): in maintenance, with
//!   no new features or materials. It still carries what the precise path does not have yet:
//!   fluids other than liquid water, sand, snow, rods and the GPU path.
//!
//! Quick start on the precise path (`examples/cpu/tl_live.rs` is the full program):
//!
//! ```rust
//! # extern crate emerge_engine as emerge;
//! use emerge::prelude::*;
//!
//! let config = SimConfig::earth(40, 0.01, 1.0 / 60.0)
//!     .with_total_lagrangian(TotalLagrangianConfig::new(1e-1));
//! let mut sim = Simulation::empty(config);
//! let props = Elastic { e_pa: 1.0e6, nu: 0.3, rho_kg_m3: 1000.0 };
//! let id = sim
//!     .register_material(Box::new(CorotatedMaterial::from_physical(&props, &config)))
//!     .0;
//! sim.add_body(
//!     SpawnRegion::for_sim(&config)
//!         .box_of(IVec2::new(8, 4))
//!         .at(Vec2::new(20.0, 16.0))
//!         .spacing(0.5)
//!         .material(id)
//!         .mass_from(&props, &config),
//! );
//! sim.step();
//! let frame = sim.total_lagrangian_frame().expect("the path is on");
//! ```
//!
//! The explicit solver's quick start is in `src/spacetime/solver/README.md`. Each top-level
//! module is one domain of physics, and each folder has a `README.md` that says what it owns:
//!
//! - `matter`: what a substance is: particle state and constitutive laws
//! - `forces`: what acts on matter from outside, and the laws of walls and contact
//! - `energy`: how energy moves and changes form
//! - `spacetime`: how the laws are discretised and solved (both solver paths, grid, transfers,
//!   rods)
//! - `information`: controllers and measures
//! - `runtime`: fixed-step timing
//! - `systems`: GPU, rendering and diagnostics (no physical law)
//!
//! Feature-gated: `gpu`, `render` (both in systems), `experimental` (acoustics,
//! electromagnetics, orbital, measures).

// ── Core ─────────────────────────────────────────────────────────────────────
pub mod energy;
pub mod forces;
pub mod information;
pub mod matter;
pub mod runtime;
pub mod spacetime;
pub mod systems;
pub(crate) mod tensor_algebra;

// Domain folders re-export their contents at the old crate-root paths --
// every existing internal `crate::x::` path and every downstream `emerge::x::` path
// keeps resolving unchanged. See each domain's `mod.rs` doc for why.
#[cfg(feature = "experimental")]
pub use energy::acoustics;
#[cfg(feature = "experimental")]
pub use energy::orbital;
pub use energy::thermodynamics;
pub use forces::boundary;
pub use forces::fields;
pub use information::control;
#[cfg(feature = "experimental")]
pub use information::measures;
pub use matter::materials;
pub use matter::particle;
pub use spacetime::diff;
pub use spacetime::grains;
pub use spacetime::grid;
pub use spacetime::rod;
pub use spacetime::solver;
pub use spacetime::transfer;
pub use systems::diagnostics;
#[cfg(feature = "gpu")]
pub use systems::gpu;
#[cfg(feature = "render")]
pub use systems::render;

// ── Prelude -- common imports for game and application consumers ───────────────────────────
pub mod prelude;

// ── Flat re-exports ───────────────────────────────────────────────────────────
// `use emerge::Simulation` instead of `use emerge::solver::Simulation`.

// Solver core
pub use grid::{Cell, Grid};
pub use particle::{Particle, Particles};
pub use solver::Simulation;
pub use solver::config::{SimConfig, SpawnRegion, SpawnShape};
pub use solver::handle::{MaterialHandle, ParticleGroup};
pub use solver::total_lagrangian_solids::{
    AtRest, SettleRefused, TotalLagrangianConfig, TotalLagrangianFrame,
};
#[cfg(any(test, feature = "research-diagnostics"))]
pub use solver::{BoundaryImpulseExperiment, BoundaryImpulseReport};

// Materials
pub use fields::drag::stokes_drag_rate_from_si;
pub use materials::{
    BinghamFluidMaterial, BinghamProps, BoilingMixtureMaterial, BrittleProps, CavitatingEosParams,
    CavitatingEosTable, CavitatingFluidMaterial, CavitatingFluidMaterialParams, ConstitutiveModel,
    CorotatedMaterial, DruckerPragerMaterial, DuctileProps, Elastic, Elastoplastic, Fluid,
    FluidGranular, FromSI, GranularFluidMaterial, GranularProps, IdealGasMaterial,
    IdealGasPhysicalParams, IsothermalCavitatingFluidMaterial,
    IsothermalCavitatingFluidMaterialParams, LiquidWaterMaterial, MAX_MATERIAL_SLOTS,
    MaterialModel, MaterialParams, MaterialRegistry, MixturePhase, MuIRheologyMaterial,
    NaccMaterial, NaccMaterialParams, NaccProps, NeoHookeanMaterial, NewtonianFluidMaterial,
    NoCompression, NoCompressionMaterial, ParticleMass, PlasticityModel, Pressurized,
    RankineMaterial, StomakhinMaterial, Viscoelastic, ViscoelasticMaterial, VonMisesMaterial,
    WithLatentHeat, WithLatentHeatTable, WithMixturePhase, WithPreStress, lame_from_young,
    rankine_damage_estimate,
};
pub use solver::config::gravity_to_grid;

// Boundary conditions
pub use boundary::{
    BoundaryCondition, DirectionalContactGrip, FrictionBoundary, HeightmapBoundary,
    KinematicCircleBoundary, RatchetFrictionBoundary, SlipBoundary, StaticBoxBoundary,
};

// Force fields
pub use fields::Field;
pub use fields::{
    BuoyancyField, CoriolisField, CoulombField, GravityWellField, LinearDragField,
    NBodyGravityField, RotatingSlice, SpatialDragField, UniformElectricField, UniformMagneticField,
};

// State queries + density export for rendering
pub use control::{ChemotaxisSensor, Lnn};
pub use solver::body_state::BodyState;
pub use solver::density::compute_density_grid;

/// Build a `Vec<Particle>` from a `SpawnRegion` -- the primary way to construct
/// initial particle regions for `GpuSimulation::new` or to merge multiple regions.
///
/// Respects `SpawnRegion::shape` (box or disk), jitter, and material assignment.
/// Initial volume is always measured from the particles' own packing, the same
/// contract `Simulation::new` and `add_body` follow, so a body is the same body
/// whichever path built it. `GpuSimulation::new` subsequently runs each
/// registered material's initializer; strict WC-MPM liquids establish
/// `V0=m/rho0` there and must not use a kernel-density estimate as EOS state,
/// which is why that measurement can be overwritten for them rather than
/// skipped here.
///
/// Typical pattern:
/// ```rust,no_run
/// # extern crate emerge_engine as emerge;
/// # use emerge::{SimConfig, SpawnRegion, build_particles, NewtonianFluidMaterial};
/// # use glam::Vec2;
/// # let config = SimConfig::standard(64, 0.05, Vec2::NEG_Y * 0.3);
/// let mut particles = build_particles(&config,
///     SpawnRegion::for_sim(&config).at(Vec2::new(20.0, 32.0)).disk(10.0).spacing(0.5).material(0));
/// particles.extend(build_particles(&config,
///     SpawnRegion::for_sim(&config).at(Vec2::new(44.0, 32.0)).disk(10.0).spacing(0.5).material(1)));
/// ```
pub fn build_particles(config: &SimConfig, spawn: SpawnRegion) -> Vec<Particle> {
    use crate::solver::LcgRng;
    let mut rng = LcgRng::new(spawn.rng_seed);
    let mut particles = crate::solver::initialize_particles(config, spawn, &mut rng);
    estimate_particle_volumes(&mut particles, config.grid_res);
    particles
}

/// Estimate initial particle volumes from a P2G density measurement.
///
/// Use for solid/plastic particle sets whose material model consumes that
/// measurement. This low-level helper has no material registry and therefore
/// must not be applied to strict WC-MPM liquid particles: their EOS state is
/// initialized from conserved mass and rest density by `GpuSimulation::new`.
pub fn estimate_particle_volumes(particles: &mut Vec<Particle>, grid_res: usize) {
    use crate::solver::density::estimate_particle_volumes as density_estimate;
    let mut soa = Particles::from(std::mem::take(particles));
    let mut grid = Grid::new(grid_res);
    let n = soa.len();
    density_estimate(&mut soa, &mut grid, None, n, true);
    *particles = soa.to_vec();
}

// Thermodynamics
pub use thermodynamics::{
    GranularFluidityConfig, GranularFluidityField, ScalarDiffusionConfig, ScalarDiffusionField,
    ThermalConfig, ThermalDiffusion, saturating_uptake,
};

// Diagnostics + plugin system
pub use diagnostics::{
    ActivationStatsPlugin,
    DiagnosticsFrame,
    // Plugin infrastructure
    DiagnosticsPlugin,
    DiagnosticsRegistry,
    // Snapshot + health
    FrameLogger,
    MaterialCountPlugin,
    // Per-material stats + logging
    MaterialStats,
    RollingPlugin,
    SiSnapshot,
    SimSnapshot,
    StabilityStatus,
    StabilityThresholds,
    StepTiming,
    ThermalStatsPlugin,
    collect_snapshot,
    collect_snapshot_particles_only,
    evaluate_stability,
    log_frame_full,
    log_frame_gpu,
    per_material_stats,
    per_material_stats_of,
};

// Runtime
pub use runtime::{FixedStepConfig, FixedStepController};

// GPU backend
#[cfg(feature = "gpu")]
pub use gpu::{GpuFieldEntry, GpuFieldsParams, GpuSimulation, MAX_FORCE_FIELDS, field_type};

// Render backend
#[cfg(feature = "render")]
pub use render::{
    ColorMode, GridVolumeSource, OpticalCoefficientsError, OpticalCoefficientsSi,
    PhysicalRenderContract, PhysicalRenderContractError, PhysicalRenderContractParams, Renderer,
    beer_lambert_transmittance,
};
