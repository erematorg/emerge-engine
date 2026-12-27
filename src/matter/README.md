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
- 18 material models, the types that implement `MaterialModel` and are re-exported by `materials/mod.rs`: `NeoHookeanMaterial`, `CorotatedMaterial`, `ViscoelasticMaterial`, `VonMisesMaterial`, `RankineMaterial`, `NaccMaterial` (Cam-Clay), `NoCompressionMaterial`, `NewtonianFluidMaterial`, `BinghamFluidMaterial`, `LiquidWaterMaterial`, `StomakhinMaterial` (snow), `DruckerPragerMaterial` (sand), `MuIRheologyMaterial` (µ(I) dense granular flow), `GranularFluidMaterial`, `CavitatingFluidMaterial`, `IsothermalCavitatingFluidMaterial`, `BoilingMixtureMaterial`, `IdealGasMaterial`. `FallbackMaterial` and the `With*` wrappers are not counted. The GPU shaders switch on `ConstitutiveModel`, which has 13 values besides `Fallback`: several types share one. See [materials/README.md](materials/README.md) for the groups, preset constructors and sources.
- `grain_contact_law` -- Cundall & Strack 1979 / Luding 2008 / Ai et al. 2011 discrete-element contact force law (normal/tangential/rolling spring-dashpot, Coulomb + rolling-friction caps). Not a `MaterialModel` -- a portable, self-contained function of local `GrainContactState` pairs, consumed by `spacetime::grains`.
- `cosserat` -- micropolar (Cosserat) grain kinematics + constitutive relation, the root-cause fix candidate for sand's self-arrest/repose-angle gap.
- `MaterialRegistry`, `MaterialParams` (112-byte GPU-uploadable union, carrying each substance's own `specific_heat_j_kg_k` alongside its mechanical parameters), `registry.rs` -- material-slot dispatch shared by CPU and GPU paths.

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

The solver status is in the root `README.md`: the precise path is the target, the explicit solver is in maintenance. Every material model above appears in at least one test (see `matter/materials/*_tests.rs`, `tests/accuracy.rs` and the rest of `tests/`). `GranularFluidMaterial::consolidated_clay` preset has a documented, unresolved residual instability (5-10x improved, not fully settled).
