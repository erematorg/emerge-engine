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

- `Particle` (`particle/mod.rs`) -- 128 bytes, `repr(C)`, GPU-uploadable via `bytemuck::Pod`. Position, velocity, APIC velocity gradient, deformation gradient, mass/volume/density, material ID, plasticity state (`plastic_volume_ratio`, `hardening_scale`, `friction_hardening`, `log_volume_strain`), temperature, `user_tag`, activation + muscle fields, `contact_group`, `sleeping`, `pinned`, `scalar_field`, `internal_pressure`.
- `Particles` (`particle/soa.rs`) -- SoA container; the long-term storage form `Simulation` operates on.
- `MaterialModel` trait (`materials/`) -- `kirchhoff_stress` + `update_particle`, one impl per constitutive law. A substance also declares what it is beyond mechanics: `optical_properties()` (measured absorption and scattering, `m^-1`), `specific_heat_j_kg_k()`, `luminous_emission_w_m3()`. Each defaults to "undeclared", so a material carries only what is actually known about it.
- `kinematics/` -- how matter moves and deforms, whatever it is made of: the deformation gradient `F` and its exact update `F(t+dt) = exp(dt L) F(t)`, the volume ratio `J = det F`, the polar decomposition `F = R U`, the Hencky (logarithmic) strain. Kept apart from the material models the way continuum mechanics keeps kinematics apart from constitutive theory (Gurtin, Fried & Anand 2010, part III). Material models use these; they never redefine them.
- `optical.rs` -- measured optical constants of real substances, with the band averaging that collapses a spectrum onto three channels. Pure water's absorption spectrum (Pope & Fry 1997, 140 points, 380-727 nm).
- `heat_capacity.rs` -- measured specific heat capacities of real substances (ice Ih, alpha quartz, copper, natural rubber), each at its stated temperature and with its source. A material carries one only when its caller declares it.
- 18 material models, the types that implement `MaterialModel` and are re-exported by `materials/mod.rs`: `NeoHookeanMaterial`, `CorotatedMaterial`, `ViscoelasticMaterial`, `VonMisesMaterial`, `RankineMaterial`, `NaccMaterial` (Cam-Clay), `NoCompressionMaterial`, `NewtonianFluidMaterial`, `BinghamFluidMaterial`, `LiquidWaterMaterial`, `StomakhinMaterial` (snow), `DruckerPragerMaterial` (sand), `MuIRheologyMaterial` (µ(I) dense granular flow), `GranularFluidMaterial`, `CavitatingFluidMaterial`, `IsothermalCavitatingFluidMaterial`, `BoilingMixtureMaterial`, `IdealGasMaterial`. `FallbackMaterial` and the `With*` wrappers are not counted. The GPU shaders switch on `ConstitutiveModel`, which has 13 values besides `Fallback`: several types share one. See the root `README.md`'s materials table for citations and preset constructors.
- `grain_contact_law` -- Cundall & Strack 1979 / Luding 2008 / Ai et al. 2011 discrete-element contact force law (normal/tangential/rolling spring-dashpot, Coulomb + rolling-friction caps). Not a `MaterialModel` -- a portable, self-contained function of local `GrainContactState` pairs, consumed by `spacetime::grains`.
- `cosserat` -- micropolar (Cosserat) grain kinematics + constitutive relation, the root-cause fix candidate for sand's self-arrest/repose-angle gap.
- `MaterialRegistry`, `MaterialParams` (112-byte GPU-uploadable union, carrying each substance's own `specific_heat_j_kg_k` alongside its mechanical parameters), `registry.rs` -- material-slot dispatch shared by CPU and GPU paths.

## Scope & Limits

- 2D only, throughout.
- Kinematics lives in `kinematics/`, constitutive laws in `materials/`: each material's `update_particle` calls the shared kinematic update, then applies its own law.
- `grain_contact_law` and `cosserat` are portable/self-contained (no dependency on solver-side state) -- that's why they live here rather than in `spacetime`, unlike e.g. `RodMaterial`, which reaches directly into `spacetime::rod`'s own `RodPoints` and stays there.

## Status

The solver status is in the root `README.md`: the precise path is the target, the explicit solver is in maintenance. Every material model above appears in at least one test (see `matter/materials/*_tests.rs`, `tests/accuracy.rs` and the rest of `tests/`). `GranularFluidMaterial::consolidated_clay` preset has a documented, unresolved residual instability (5-10x improved, not fully settled).
