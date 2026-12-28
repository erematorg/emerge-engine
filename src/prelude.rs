//! Common imports for game and application consumers.
//!
//! ```rust,no_run
//! # extern crate emerge_engine as emerge;
//! use emerge::prelude::*;
//! ```
//!
//! Covers: solver, materials, force fields, boundary conditions, thermodynamics,
//! diagnostics, runtime, and the precise path's configuration and frame record
//! (`TotalLagrangianConfig`, `TotalLagrangianFrame`). Does not include experimental or
//! GPU-backend types.

pub use crate::{
    ActivationStatsPlugin,
    // Materials -- all eighteen (*Material types only)
    BinghamFluidMaterial,
    BinghamProps,
    // Queries + density field export
    BodyState,
    BoilingMixtureMaterial,
    // Boundary conditions
    BoundaryCondition,
    BrittleProps,
    BuoyancyField,
    CavitatingFluidMaterial,
    // Chemical-gradient sensing (Keller-Segel drift velocity)
    ChemotaxisSensor,
    CoriolisField,
    CorotatedMaterial,
    CoulombField,
    DiagnosticsFrame,
    DiagnosticsPlugin,
    // Diagnostics
    DiagnosticsRegistry,
    DruckerPragerMaterial,
    DuctileProps,
    // Physical property families + trait
    Elastic,
    Elastoplastic,
    // Force fields
    Field,
    // Runtime
    FixedStepConfig,
    FixedStepController,

    Fluid,
    FluidGranular,
    // Per-material stats + logging
    FrameLogger,
    FrictionBoundary,
    FromSI,
    GranularFluidMaterial,
    GranularProps,
    GravityWellField,
    HeightmapBoundary,

    IdealGasMaterial,
    IsothermalCavitatingFluidMaterial,
    // Kinematically driven moving obstacle (not a rigid body), with two-way
    // momentum exchange; see its doc.
    KinematicCircleBoundary,
    LiquidWaterMaterial,
    // Creature locomotion controller
    Lnn,
    MaterialCountPlugin,
    MaterialHandle,
    MaterialModel,
    MaterialParams,
    MaterialProps,
    MaterialStats,
    MuIRheologyMaterial,
    NBodyGravityField,
    NaccMaterial,
    NaccProps,
    NeoHookeanMaterial,
    NewtonianFluidMaterial,
    NoCompression,
    NoCompressionMaterial,
    Particle,
    ParticleGroup,
    ParticleMass,
    Particles,

    PlasticityModel,
    Pressurized,
    RankineMaterial,
    RatchetFrictionBoundary,
    RollingPlugin,
    ScalarDiffusionConfig,
    ScalarDiffusionField,

    SimConfig,
    SimSnapshot,

    // Solver
    Simulation,
    SlipBoundary,
    SpawnRegion,
    SpawnShape,
    StabilityStatus,
    StabilityThresholds,
    StaticBoxBoundary,
    StepTiming,
    StomakhinMaterial,
    // Thermodynamics
    ThermalConfig,
    ThermalDiffusion,
    ThermalStatsPlugin,
    TotalLagrangianConfig,
    // The precise path's per-step record
    TotalLagrangianFrame,
    UniformElectricField,
    UniformMagneticField,

    Viscoelastic,
    ViscoelasticMaterial,
    VonMisesMaterial,
    WithLatentHeat,
    WithLatentHeatTable,
    WithPreStress,
    // Particle construction helpers
    build_particles,
    collect_snapshot,
    collect_snapshot_particles_only,
    evaluate_stability,
    gravity_to_grid,
    lame_from_young,
    log_frame_full,
    log_frame_gpu,
    per_material_stats,
    per_material_stats_of,
    rankine_damage_estimate,
};

// Math types -- re-exported so consumers don't need a separate glam dependency.
pub use glam::{DMat2, DVec2, IVec2, Mat2, Vec2};
