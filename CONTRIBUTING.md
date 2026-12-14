# Contributing to emerge

emerge is a 2D MLS-MPM continuum physics engine in pure Rust, built for real-time simulation of fluids, granular materials, elastic solids, and active matter.

---

## Issues

Bug reports and questions are welcome via GitHub issues. This is a solo-maintained project; response time is best-effort, not guaranteed. Include a minimal repro (a failing test or example is ideal) where possible; it's the fastest path to a fix.

---

## Quick start

```sh
cargo check                        # verify it compiles
cargo test                         # run all unit + integration tests
cargo clippy -- -D warnings        # must be clean before any PR
cargo run --example headless       # smoke test, no feature flags needed
```

---

## Architecture

Domain-taxonomy layout: each top-level directory mirrors one universe-scale domain,
not an implementation layer:

```
src/
  matter/            particle/ (Particle, repr(C) 128 B GPU-uploadable · Grain ·
                     RodPoints · Particles SoA)
    kinematics/       deformation gradient · volume ratio · polar decomposition ·
                      Hencky strain (shared by every material)
    materials/        MaterialModel trait · registry · SI conversions ·
                      optical data · heat capacities · one folder per state of
                      matter: solid/ · liquid/ · gas/ · granular/ · mixture/
  spacetime/          how the laws are discretised and solved
    total_lagrangian/  the precise path, the target: the conserving implicit
                       step (f64, SI units)
    solver/            Simulation · SimConfig · SpawnRegion · spatial hash ·
                       body_state; total_lagrangian_solids/ runs the precise
                       path frame by frame, the rest is the shared host and
                       the explicit solver
    grid/              Grid · Cell · kernel · contact (multi-field, Bardenhagen) ·
                       friction · pressure · mixture/ ·
                       mac/ [feature=experimental] staggered grid
    transfer/          P2G scatter + G2P gather (MLS-APIC), friction-heat transfer
    return_mapping.rs  integration of plasticity laws (Simo & Hughes)
    artificial_viscosity.rs  von Neumann & Richtmyer shock term (numerical)
    integration.rs     time integration shared by rods and grains
    diff.rs, diff/     differentiable/gradient-trainable stepping
    rod/               Rod · RodMaterial · build_straight_rod ·
                       coupling.rs (scatter/gather to the shared Grid)
    grains/            DEM grain dynamics: population/coupling/oracle
                       (state lives in matter::particle::Grain)
  forces/             boundary/ (Slip / StaticBox / Heightmap / KinematicCircle /
                      Signorini-Coulomb wall law /
                      friction/ [Friction / RatchetFriction / directional contact]) ·
                      fields/ (NBody / GravityWell / Coulomb / uniform E / gyroscopic
                      [magnetic, Coriolis] / buoyancy / drag) ·
                      interphase.rs (momentum exchange between mixture phases) ·
                      electromagnetics.rs [feature=experimental]
  energy/             thermodynamics/ (ThermalDiffusion · ScalarDiffusionField ·
                      enthalpy · frictional heating) ·
                      radiation/ (blackbody · Beer-Lambert · Fresnel · spectra) ·
                      acoustics/, electromagnetics/, orbital.rs [feature=experimental]
  information/        control/ (Lnn neural locomotion controller · ChemotaxisSensor) ·
                      measures/ [feature=experimental]
  runtime/            FixedStepController
  tensor_algebra/     SVD · Frobenius product · symmetric eigenvalues (pure math)
  systems/            gpu/ [feature=gpu] GpuSimulation + WGSL shaders ·
                      render/ [feature=render] instanced particle renderer ·
                      diagnostics/ plugin system · health · per-material stats
```

Each top-level folder under `src/` has a `README.md` saying what it owns. Read it before adding code there.

The target solver is the precise path (`spacetime/total_lagrangian`, run frame by
frame by `spacetime/solver/total_lagrangian_solids`): a conserving implicit step in
SI units and double precision, with exact energy accounting. The explicit MPM solver
(`Simulation::step`, P2G, grid update, G2P) is in maintenance: bug fixes and
documentation, no new features and no new materials. It still carries fluids, sand,
snow, rods and the GPU path, which the precise path does not have yet. The details
are in [`src/spacetime/README.md`](src/spacetime/README.md).

Every domain root is a `mod.rs` inside its own folder (`energy/mod.rs`, not a
sibling `energy.rs`). This keeps `lib.rs` the only file at the top level
and each domain self-contained in its own directory.

Feature flags: `gpu` | `render` (requires `gpu`) | `experimental`

---

## Adding a material model

New materials are written for the precise path (`src/spacetime/total_lagrangian`),
not for the explicit solver, which is in maintenance (see Architecture above).
Read [`src/spacetime/total_lagrangian/README.md`](src/spacetime/total_lagrangian/README.md)
first. A material on that path needs:

1. A law in `src/matter/materials/<state>/<name>.rs`: its stored energy and its
   stress in `f64` and SI units, with the source it comes from in the file.
2. A variant of `ElasticLaw` in `src/spacetime/total_lagrangian/elastic.rs`, the
   way the laws already there are wired (corotated, neo-Hookean, Ogden, Hencky J2,
   barotropic liquid).
3. A test that checks a conservation law or a known limit case (see Pull requests).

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

---

## Code conventions

- Zero warnings. Fix the root cause; never `#[allow(...)]`.
- Comments explain why, not what. Good reasons: a physical invariant, a numerical workaround, a paper citation. Skip everything else.
- Material names follow the constitutive model (`NeoHookeanMaterial`, `GranularFluidMaterial`), not the phenomenon (`mud`, `water`, `rock`).
- Use `SimConfig::standard()` for real simulations. The bare `default()` has `project_invalid_state: false`, which allows J to go negative.
- No game logic in the engine. Policy decisions (splitting thresholds, adhesion rules, phase boundaries) belong in the caller.
- Core stays pure Rust. No Bevy or game-engine dependencies in `src/`. Optional integrations go behind feature flags.
- YAGNI. No abstractions beyond what the current codebase needs.

---

## Physics references

Before changing numerical constants or plasticity return-mapping, check the source paper:

| Module | Reference |
|---|---|
| MLS-APIC transfer | Hu et al. 2018, [*A Moving Least Squares Material Point Method with Displacement Discontinuity and Two-Way Rigid Body Coupling*](https://doi.org/10.1145/3197517.3201293) |
| NeoHookean / Corotated | Stomakhin et al. 2012, [*Energetically Consistent Invertible Elasticity*](https://doi.org/10.2312/SCA/SCA12/025-032) |
| Snow | Stomakhin et al. 2013, [*A Material Point Method for Snow Simulation*](https://doi.org/10.1145/2461912.2461948) |
| Sand (DP) | Klar et al. 2016, [*Drucker-Prager Elastoplasticity for Sand Animation*](https://doi.org/10.1145/2897824.2925906) |
| SandMuI (µ(I)) | Dunatunga & Kamrin 2015, [*Continuum modelling and simulation of granular flows through their many phases*](https://doi.org/10.1017/jfm.2015.383) |
| GranularFluid | This engine's composition: Tait-form EOS bulk pressure, corotated deviatoric stress and the SVD plasticity of `StomakhinMaterial`. Not Dunatunga & Kamrin 2015, whose pressure (their Eq. 2.7) and hypoelastic stress update differ |
| Rankine | Rankine 1876 (original criterion); [Wolper et al. 2019](https://doi.org/10.1145/3306346.3322949) (MPM brittle fracture) |
| NACC | [Wolper et al. 2019](https://doi.org/10.1145/3306346.3322949), supplemental document, Algorithm 2 (NACC plasticity) |
| Surface tension | ziran2020 reference code, [`SurfaceTension.h`](https://github.com/penn-graphics-research/ziran2020) (ψ = γ·J) |
| N-body gravity | Barnes & Hut 1986, [*A hierarchical O(N log N) force-calculation algorithm*](https://doi.org/10.1038/324446a0) |
| Viscoelastic | Fung 1993, [*Biomechanics: Mechanical Properties of Living Tissues*](https://doi.org/10.1007/978-1-4757-2257-4) (Kelvin-Voigt) |
| Rod (`spacetime::rod`) | Bergou, Wardetzky, Robinson, Audoly, Grinspun 2008, [*Discrete Elastic Rods*](https://doi.org/10.1145/1360612.1360662) (SIGGRAPH); modern discrete form of Cosserat rod theory (Cosserat brothers, 1909) |

---

## Running tests

```sh
cargo test                             # all tests
cargo test --test physics_correctness  # physics-specific
cargo test --test accuracy             # quantitative accuracy (slow)
cargo test --features gpu              # GPU path (requires wgpu-compatible GPU)
```

`tests/accuracy.rs` documents known numerical gaps. Read the test comments before treating a failure as a bug.

`--all-features --tests` (or `cargo test --all-features`) can crash the linker
(`STATUS_STACK_BUFFER_OVERRUN` from `rustc.exe`/the linker, not an emerge bug) on
machines with limited memory: building every integration test binary with
`gpu`+`render`+`experimental` all at once, fully parallel, exhausts a real resource.
Confirmed fix: cap build parallelism:

```sh
cargo test --all-features -j 2
```

`cargo test --features gpu` alone (no `render`/`experimental`) is unaffected; only
the full `--all-features` combination needs the `-j 2` cap.

### Tests the CI does not run

GPU tests need real hardware. Software adapters (lavapipe, D3D12 WARP) give
verdicts that differ from real GPUs, so CI does not judge the GPU path. Run these
by hand on a machine with a real GPU:

```sh
cargo test --profile quick --features gpu --test gpu -- --test-threads=1
cargo test --profile quick --features render --lib -- --ignored systems::render::tests systems::gpu::solver::device_lost_tests
cargo test --profile quick --features gpu --test solver -- --ignored gpu
```

Slow tests run on demand. Long-horizon correctness tests that would push a CI
shard past its 45-minute limit in the debug profile are marked
`#[ignore = "slow: ..."]`. The `slow tests` workflow (Actions tab, "Run workflow")
runs them in the quick profile; the exact list lives in
`.github/workflows/slow-tests.yml` and can be run locally the same way.

Diagnostic probes (`tests/probes/`, one test binary with a module per
probe) are kept for reruns and are all ignored; run one with
`cargo test --test probes <module>:: -- --ignored --nocapture`.

---

## Benchmarks

```sh
cargo bench --bench scaling                    # all groups
cargo bench --bench scaling -- step_scaling    # single group
```

Reports go to `target/criterion/<group>/report/index.html`.

---

## Commits

The history is part of what this repository publishes: someone reading
`git log --oneline` should understand what happened without opening a diff.

Subject: `type(scope): imperative summary`, following
[Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/):

- At most **7 words after the prefix** (`type(scope):` itself does not count).
- Whole line near 50 characters, imperative mood, no trailing period.
- Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `chore`, `ci`, `style`.
- Scopes are areas: `gpu`, `render`, `engine`, `materials`, `solver`, `grains`, `diag`.

Body: write one only when the commit carries what a diff cannot show: a
root cause, a measurement, or an alternative that was tried and rejected. A
one-line fix needs none. Wrap at 72 columns (Git's own convention, Pro Git
ch. 5.2).

- Put real numbers in, with what they were measured on: `336 -> 72us, dam
  break, 2912 particles`, not "significantly faster".
- Cite the source for anything taken from the literature.
- Record what was tried and did NOT work when it cost real time; that is what
  stops the next person repeating it.
- Short bullets over prose paragraphs.

Avoid restating the diff, self-justification and filler adjectives ("robust",
"comprehensive").

Splitting: one commit per logical unit, including under deadline
pressure: a root-cause fix, a performance pass and a new feature are three
commits. When one file legitimately carries two of them, say so in the body
rather than merging the commits.

## Pull requests

- One logical change per PR.
- All clippy warnings resolved.
- New material models need at least one physics test in `tests/physics_correctness.rs` (conservation law, known limit case, or regression against reference data).
- If your material has `needs_cpu_update = true`, document it in the struct's doc comment.

Notable changes are listed in [CHANGELOG.md](CHANGELOG.md), which follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Labels

Labels have a prefix: `kind/`, `area/`, `solver/`, `impact/`, `status/`, `difficulty/`, `priority/`, `meta/` and `platform/`.
The issue forms add `status/needs-triage`; triage replaces it with the labels that apply, so you do not need to set any.
A `platform/` label means the issue is limited to that platform; no `platform/` label means all platforms.
Names, colours and meanings are in [`.github/labels.tsv`](.github/labels.tsv).
