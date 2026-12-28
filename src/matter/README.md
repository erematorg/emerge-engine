# Matter

**What things are made of.**

Every bit of simulated matter is a particle carrying its own mass, temperature,
and how much it has been squashed or stretched. What makes water behave like
water and sand like sand is one thing only: the equation that says how hard it
pushes back when you deform it. That equation is the "material model", and
there are eighteen of them here (see Core API), each taken from a published
paper and saying so in the code.

Also here: what each substance does to light and heat -- its measured
absorption spectrum, its heat capacity. Those are properties of the substance,
so they live with the substance, never in the renderer or the thermal solver.

In the language of the field: per-particle state and the constitutive models
that turn strain into stress.

## Core API

- `Particle` (`particle/mod.rs`) -- 128 bytes, `repr(C)`, GPU-uploadable via `bytemuck::Pod`. See [Particle fields](#particle-fields).
- `Particles` (`particle/soa.rs`) -- SoA container; the long-term storage form `Simulation` operates on.
- `MaterialModel` trait (`materials/`) -- `kirchhoff_stress` + `update_particle`, one impl per constitutive law. A substance also declares what it is beyond mechanics: `optical_properties()` (measured absorption and scattering, `m^-1`), `specific_heat_j_kg_k()`, `luminous_emission_w_m3()`. Each defaults to "undeclared", so a material carries only what is actually known about it.
- `kinematics/` -- how matter moves and deforms, whatever it is made of: the deformation gradient `F` and its exact update `F(t+dt) = exp(dt L) F(t)`, the volume ratio `J = det F`, the polar decomposition `F = R U`, the Hencky (logarithmic) strain. Kept apart from the material models the way continuum mechanics keeps kinematics apart from constitutive theory (Gurtin, Fried & Anand 2010, part III). Material models use these; they never redefine them.
- `optical.rs` -- measured optical constants of real substances, with the band averaging that collapses a spectrum onto three channels. Pure water's absorption spectrum ([Pope & Fry 1997](https://doi.org/10.1364/AO.36.008710), 140 points, 380-727 nm). The colour of water comes from this spectrum, not from a chosen value.
- `heat_capacity.rs` -- measured specific heat capacities of real substances (ice Ih, alpha quartz, copper, natural rubber), each at its stated temperature and with its source. A material carries one only when its caller declares it.
- The material models: see [The models](#the-models).
- `grain_contact_law` -- Cundall & Strack 1979 / Luding 2008 / Ai et al. 2011 discrete-element contact force law (normal/tangential/rolling spring-dashpot, Coulomb + rolling-friction caps). Not a `MaterialModel` -- a portable, self-contained function of local `GrainContactState` pairs, consumed by `spacetime::grains`.
- `cosserat` -- micropolar (Cosserat) grain kinematics + constitutive relation, the root-cause fix candidate for sand's self-arrest/repose-angle gap.
- `MaterialRegistry`, `MaterialParams` (112-byte GPU-uploadable union, carrying each substance's own `specific_heat_j_kg_k` alongside its mechanical parameters), `registry.rs` -- material-slot dispatch shared by CPU and GPU paths.

## The models

18 material models: the types that implement `MaterialModel` and are re-exported
by `mod.rs`. `FallbackMaterial` and the `With*` wrappers are not counted.

| Group | Models |
|---|---|
| Elastic solids | `NeoHookeanMaterial` (finite-strain), `CorotatedMaterial` (stiffer, corotated-linear), `ViscoelasticMaterial` (Kelvin-Voigt) |
| Fluids | `NewtonianFluidMaterial` (Tait EOS + viscosity), `BinghamFluidMaterial` (adds a yield stress: mud, not water); both have a `surface_tension_coeff` field |
| Liquid, vapour and water | `CavitatingFluidMaterial` and `IsothermalCavitatingFluidMaterial` (a liquid that turns to vapour at low pressure; the first follows the particle's temperature), `BoilingMixtureMaterial` (a particle part way through boiling), `LiquidWaterMaterial` (liquid water from IAPWS SR6-08, run by the precise path only) |
| Gas | `IdealGasMaterial` (isentropic ideal gas, CPU only) |
| Snow and granular | `StomakhinMaterial` (snow), `DruckerPragerMaterial` and `MuIRheologyMaterial` (two sand models), `GranularFluidMaterial` (granular-fluid mixture) |
| Plastic and failure | `VonMisesMaterial` (ductile), `RankineMaterial` (brittle, damage softening), `NaccMaterial` (Cam-Clay soil) |
| Tension only | `NoCompressionMaterial` (cables, membranes, tendons) |

Main constructors and presets:

| Type | Constructor or preset |
|---|---|
| `NeoHookeanMaterial` | `from_young_modulus(E, nu)` |
| `CorotatedMaterial` | `from_young_modulus(E, nu)` |
| `ViscoelasticMaterial` | `near_incompressible(E, viscosity)`, `moderately_compressible(E, viscosity)` |
| `NewtonianFluidMaterial` | `low_viscosity(density, stiffness)` |
| `BinghamFluidMaterial` | `low_yield`, `high_yield`, each `(density, stiffness)` |
| `StomakhinMaterial` | `from_young_modulus(E, nu)` |
| `DruckerPragerMaterial` | `cohesionless`, `low_friction`, `dilatant`, each `(E, nu)` |
| `MuIRheologyMaterial` | `small_grain(E, nu)`, `dense_packed(E, nu)` |
| `VonMisesMaterial` | `from_young_modulus(E, nu, yield_stress)` |
| `RankineMaterial` | `stiff_brittle(E, nu)`, `high_tensile(E, nu)` |
| `NaccMaterial` | `from_young_modulus(E, nu, friction, cohesion, hardening_factor)`, `kaolin(E, nu)` |
| `GranularFluidMaterial` | `saturated_loam(E, nu)`, `cytoplasmic(E, nu)` |
| `NoCompressionMaterial` | `FromSI<Elastic>` |
| `IdealGasMaterial` | `air(rho_kg_m3, temperature_k, &config)` |

Hooks and wrappers:

- `MaterialModel::activation_scale()`: scales the activation-driven deviatoric
  stress (muscle, active matter). Default 0.0: each material opts in.
- `MaterialModel::pressure_scale()`: scales the internal pre-stress (turgor, or
  any internally pressurised body). Default 0.0.
- `MixturePhase` (`SOLID` / `FLUID`): the role in two-phase mixture coupling,
  Darcy drag between interpenetrating phases ([Tampubolon et al.
  2017](https://doi.org/10.1145/3072959.3073651)).
- `WithLatentHeat<M>`, `WithMixturePhase<M>`, `WithPreStress<M>`: wrappers that
  add one behaviour to any `MaterialModel` without rewriting it.

## Adding a material model

New materials are written for the precise path (`src/spacetime/total_lagrangian`),
not for the explicit solver, which is in maintenance (see
[the two solver paths](../README.md#solver-paths)). A material on that path needs:

1. A law in `src/matter/materials/<state>/<name>.rs`: its stored energy and its
   stress in `f64` and SI units, with the source it comes from in the file. Each
   state's `mod.rs` says what belongs there.
2. A variant of `ElasticLaw` in `src/spacetime/total_lagrangian/elastic.rs`, the
   way the laws already there are wired (corotated, neo-Hookean, Ogden, Hencky J2,
   barotropic liquid). The path refuses the other laws, with the reason.
3. A test that checks a conservation law or a known limit case (see
   [CONTRIBUTING.md](../../CONTRIBUTING.md)).

To fix or understand a material on the explicit solver, follow its
`ConstitutiveModel` value: the `MaterialModel` implementation in Rust, then the
`switch` in `p2g.wgsl` (stress) and in `particles_update.wgsl` (plasticity) under
`src/systems/gpu/shaders/`. A material without a GPU law says so in
`gpu_unsupported_reason`, and `GpuSimulation` refuses it.

## Sources

Before changing numerical constants or plasticity return-mapping, check the source paper:

| Module | Reference |
|---|---|
| NeoHookean / Corotated | Stomakhin et al. 2012, [*Energetically Consistent Invertible Elasticity*](https://doi.org/10.2312/SCA/SCA12/025-032) |
| Snow | Stomakhin et al. 2013, [*A Material Point Method for Snow Simulation*](https://doi.org/10.1145/2461912.2461948) |
| Sand (DP) | Klar et al. 2016, [*Drucker-Prager Elastoplasticity for Sand Animation*](https://doi.org/10.1145/2897824.2925906) |
| SandMuI (µ(I)) | Dunatunga & Kamrin 2015, [*Continuum modelling and simulation of granular flows through their many phases*](https://doi.org/10.1017/jfm.2015.383); the µ(I) form goes back to [Jop, Forterre & Pouliquen 2006](https://doi.org/10.1038/nature04801) |
| GranularFluid | This engine's composition: Tait-form EOS bulk pressure, corotated deviatoric stress and the SVD plasticity of `StomakhinMaterial`. Not Dunatunga & Kamrin 2015, whose pressure (their Eq. 2.7) and hypoelastic stress update differ |
| Rankine | Rankine 1876 (original criterion); [Wolper et al. 2019](https://doi.org/10.1145/3306346.3322949) (MPM brittle fracture) |
| NACC | [Wolper et al. 2019](https://doi.org/10.1145/3306346.3322949), supplemental document, Algorithm 2 (NACC plasticity) |
| Surface tension | ziran2020 reference code, [`SurfaceTension.h`](https://github.com/penn-graphics-research/ziran2020) (ψ = γ·J) |
| Viscoelastic | Fung 1993, [*Biomechanics: Mechanical Properties of Living Tissues*](https://doi.org/10.1007/978-1-4757-2257-4) (Kelvin-Voigt) |

## Particle fields

`Particle` is `repr(C)`, 128 bytes. The WGSL shaders mirror this layout byte for
byte, so new fields go at the end.

| Field | Type | Meaning |
|---|---|---|
| `x` | `Vec2` | position (grid coords) |
| `v` | `Vec2` | velocity |
| `velocity_gradient` | `Mat2` | APIC affine matrix C, ∂v/∂x |
| `deformation_gradient` | `Mat2` | F |
| `mass`, `initial_volume`, `volume`, `density` | `f32` | standard MPM state |
| `material_id` | `u32` | slot index into `MaterialRegistry` |
| `plastic_volume_ratio` | `f32` | Jₚ = det(Fₚ) |
| `hardening_scale` | `f32` | h = exp(ξ(1−Jₚ)) |
| `friction_hardening` | `f32` | shared plasticity scratch: DP `q` / Von Mises `κ` / Rankine damage / µ(I). One particle runs one material, so one field serves all of them |
| `log_volume_strain` | `f32` | DP εᵥ |
| `temperature` | `f32` | used by thermal diffusion and phase rules |
| `user_tag` | `u32` | caller-owned (for example body ownership); no engine meaning |
| `activation` | `f32` | [0,1] active-matter drive (muscle contraction) |
| `activation_dir` | `Vec2` | muscle fiber direction, material frame |
| `muscle_group_id` | `u32` | tags a subset of particles for independent activation control |
| `contact_group` | `u32` | 0 = ordinary particle; nonzero = opts into multi-field frictional contact ([Bardenhagen 2001](https://doi.org/10.3970/cmes.2001.002.509) + [Nairn/Hammerquist/Smith 2020](https://doi.org/10.1016/j.cma.2020.112859)). Zero cost when unused |
| `sleeping` | `u32` | active/sleeping partition flag |
| `pinned` | `u32` | Dirichlet anchor: forces v=0 and velocity_gradient=0 in G2P. The CPU path also holds the grid nodes around it; the GPU path resets the particle only |
| `scalar_field` | `f32` | second scalar carrier beside `temperature` (resource level, pheromone, morphogen) |
| `internal_pressure` | `f32` | pre-stress pressure, already converted to grid units |

## Scope & Limits

- 2D only, throughout.
- Kinematics lives in `kinematics/`, constitutive laws in `materials/`: each material's `update_particle` calls the shared kinematic update, then applies its own law.
- `grain_contact_law` and `cosserat` are portable/self-contained (no dependency on solver-side state) -- that's why they live here rather than in `spacetime`. `RodMaterial` also lives here (`materials/rod_material.rs`); `spacetime::rod` re-exports it.

## Status

The status of each solver is in [the two solver paths](../README.md#solver-paths). Every material model above appears in at least one test (see `matter/materials/*_tests.rs`, `tests/accuracy.rs` and the rest of `tests/`). `GranularFluidMaterial::consolidated_clay` preset has a documented, unresolved residual instability (5-10x improved, not fully settled).
