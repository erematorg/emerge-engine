# materials

**Level:** law. **Status:** used by both paths.

What a substance is: how it pushes back on its own deformation, and its measured
properties. Each law sits in the folder of the state of matter it describes
(`solid/`, `liquid/`, `gas/`, `granular/`, `mixture/`). The files at this level are
shared by all of them.

How each path reads a law:
- the explicit solver through the `MaterialModel` trait, in `f32` grid units;
- the precise path through each law's `f64` energy and stress, dispatched in
  `spacetime/total_lagrangian/elastic.rs`. It has these forms for some laws only
  (corotated, neo-Hookean, J2 on Hencky, Ogden, barotropic liquid); it refuses the
  others, with the reason.

**Derives from:** measurements and sources, cited at each law. Nothing here knows about
grids or steps.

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
| `BinghamFluidMaterial` | `low_yield`, `medium_yield`, `high_yield`, each `(density, stiffness)` |
| `StomakhinMaterial` | `from_young_modulus(E, nu)`, `low_cohesion(E, nu)` |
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
not for the explicit solver, which is in maintenance (see [ARCHITECTURE.md](../../../ARCHITECTURE.md)).
Read [`src/spacetime/total_lagrangian/README.md`](../../spacetime/total_lagrangian/README.md)
first. A material on that path needs:

1. A law in `src/matter/materials/<state>/<name>.rs`: its stored energy and its
   stress in `f64` and SI units, with the source it comes from in the file.
2. A variant of `ElasticLaw` in `src/spacetime/total_lagrangian/elastic.rs`, the
   way the laws already there are wired (corotated, neo-Hookean, Ogden, Hencky J2,
   barotropic liquid).
3. A test that checks a conservation law or a known limit case (see [CONTRIBUTING.md](../../../CONTRIBUTING.md)).

### The explicit solver's wiring (fixes only)

The four places below are how the existing materials reach the explicit solver
and the GPU shaders. Use them to fix or to understand a material there. Do not
add a new material this way.

#### 1. `src/matter/materials/<state>/<name>.rs`

Put the file in the folder of the state its law describes (`solid/`,
`liquid/`, `gas/`, `granular/` or `mixture/`; each folder's `mod.rs` says what
belongs there), declare it in that `mod.rs`, and implement the
`MaterialModel` trait:

All methods have default implementations (an elastic-only material can override just
`kirchhoff_stress`). The signatures below are copied from the trait's current
definition (`src/matter/materials/mod.rs`). Re-check them against the trait before
relying on this page; it can drift:

```rust
pub struct MyMaterial { /* parameters */ }

impl MaterialModel for MyMaterial {
    fn kirchhoff_stress(&self, particles: &Particles, i: usize) -> Mat2 { ... }
    fn stress_volume(&self, particles: &Particles, i: usize) -> f32 { ... }
    // Disjoint per-field borrows (`ParticleUpdateCtx`), not `&mut Particles, i` --
    // this shape is what lets G2P run every particle's update in parallel.
    fn update_particle(&self, ctx: &mut ParticleUpdateCtx, dt: f32) { ... }
    // Seeds per-particle plastic state at spawn time -- takes a single `Particle`,
    // not the `Particles` collection (called once per particle, before it's in the SoA).
    fn init_particle(&self, particle: &mut Particle) { ... }
    // CFL bound -- plain scalars (not &Particles, i), so both the CPU (SoA) and
    // GPU (AoS) CFL scans can call it without either needing the other's layout.
    fn timestep_bound(
        &self,
        density: f32,
        hardening_scale: f32,
        cell_width: f32,
        material_cfl: f32,
        viscous_cfl: f32,
    ) -> f32 { ... }
    fn needs_cpu_update(&self) -> bool { false }
    // `Some(reason)` makes `GpuSimulation` refuse this material.
    fn gpu_unsupported_reason(&self) -> Option<&'static str> { None }
}
```

#### 2. `src/matter/materials/mod.rs`

Add a variant to `ConstitutiveModel`. The discriminant must be the next consecutive `u32`, and a matching compile-time ABI assertion is required:

```rust
#[repr(u32)]
pub enum ConstitutiveModel {
    // ... existing variants ...
    MyMaterial = 14,  // next free discriminant: `Gas = 13` is the last one today
}

// in the assert block:
assert!(ConstitutiveModel::MyMaterial as u32 == 14);
```

Re-export from `mod.rs` and add to `src/prelude.rs`.

#### 3. `src/systems/gpu/shaders/p2g.wgsl`

Add `case 14u` to the Kirchhoff stress `switch`. If the material has no GPU law yet, leave the shaders alone and override `gpu_unsupported_reason` in Rust instead: `GpuSimulation` then refuses to start with it rather than running another law in its place.

#### 4. `src/systems/gpu/shaders/particles_update.wgsl`

Add `case 14u` to the plasticity update `switch`. CPU-only materials can leave this as a no-op.

## Physics references

Before changing numerical constants or plasticity return-mapping, check the source paper:

| Module | Reference |
|---|---|
| MLS-APIC transfer | Hu et al. 2018, [*A Moving Least Squares Material Point Method with Displacement Discontinuity and Two-Way Rigid Body Coupling*](https://doi.org/10.1145/3197517.3201293) |
| NeoHookean / Corotated | Stomakhin et al. 2012, [*Energetically Consistent Invertible Elasticity*](https://doi.org/10.2312/SCA/SCA12/025-032) |
| Snow | Stomakhin et al. 2013, [*A Material Point Method for Snow Simulation*](https://doi.org/10.1145/2461912.2461948) |
| Sand (DP) | Klar et al. 2016, [*Drucker-Prager Elastoplasticity for Sand Animation*](https://doi.org/10.1145/2897824.2925906) |
| SandMuI (µ(I)) | Dunatunga & Kamrin 2015, [*Continuum modelling and simulation of granular flows through their many phases*](https://doi.org/10.1017/jfm.2015.383); the µ(I) form goes back to [Jop, Forterre & Pouliquen 2006](https://doi.org/10.1038/nature04801) |
| GranularFluid | This engine's composition: Tait-form EOS bulk pressure, corotated deviatoric stress and the SVD plasticity of `StomakhinMaterial`. Not Dunatunga & Kamrin 2015, whose pressure (their Eq. 2.7) and hypoelastic stress update differ |
| Rankine | Rankine 1876 (original criterion); [Wolper et al. 2019](https://doi.org/10.1145/3306346.3322949) (MPM brittle fracture) |
| NACC | [Wolper et al. 2019](https://doi.org/10.1145/3306346.3322949), supplemental document, Algorithm 2 (NACC plasticity) |
| Surface tension | ziran2020 reference code, [`SurfaceTension.h`](https://github.com/penn-graphics-research/ziran2020) (ψ = γ·J) |
| N-body gravity | Barnes & Hut 1986, [*A hierarchical O(N log N) force-calculation algorithm*](https://doi.org/10.1038/324446a0) |
| Viscoelastic | Fung 1993, [*Biomechanics: Mechanical Properties of Living Tissues*](https://doi.org/10.1007/978-1-4757-2257-4) (Kelvin-Voigt) |
| Rod (`spacetime::rod`) | Bergou, Wardetzky, Robinson, Audoly, Grinspun 2008, [*Discrete Elastic Rods*](https://doi.org/10.1145/1360612.1360662) (SIGGRAPH); modern discrete form of Cosserat rod theory (Cosserat brothers, 1909) |
