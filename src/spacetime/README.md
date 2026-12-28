# Spacetime

**How matter moves.**

The laws of `matter`, `forces` and `energy` say what is true. This folder turns them
into motion, one step at a time.

Two solvers do it. The precise path follows each solid on a grid tied to its own shape
at rest, and keeps its energy exactly. The older explicit solver is a Material Point
Method: at every step the particles hand their mass and momentum to a background grid,
the grid works out how everything moves, and the particles read the answer back.

"Spacetime" here means the discretised space and time the balance laws are
solved over, the established numerical-PDE sense. Nothing relativistic: this
world is flat and Newtonian.

## Where to read

| Folder | Status |
|---|---|
| `total_lagrangian/`, `solver/total_lagrangian_solids/` | **the precise path, the target**: the step, and its frame loop |
| `solver/`: `step.rs`, `cfl.rs`, `projection.rs`, `density.rs`, `boundary_diagnostics.rs`, `implicit_corotated.rs` | the deprecated explicit solver |
| `solver/` (the rest) | the shared host: bodies, queries, units, configuration |
| `grid/`, `transfer/`, `return_mapping`, `artificial_viscosity` | the deprecated explicit solver |
| `grid/mac/` | experimental: pressure projection for incompressible liquids |
| `rod/`, `grains/`, `integration` | second solvers for slender bodies and discrete grains, coupled to the explicit grid, and their shared time integration |
| `diff/` | differentiable stepping for offline training |

The files of the precise path, in `total_lagrangian/`:

| File | What it is |
|---|---|
| `step.rs`, `solve.rs` | one step with its contact passes, and Newton on its equations |
| `krylov.rs`, `band.rs` | the linear solves and their preconditioner |
| `basis.rs` | this path's own grid: quadratic B-splines on the reference configuration |
| `elastic.rs`, `relaxation.rs` | the solid on the step: discrete-gradient stress, relaxation branches |
| `contact.rs`, `weighted_gap.rs`, `multipliers.rs` | where surfaces touch, and the multipliers that hold them |
| `step_control.rs` | how long each step is, from its estimated error |
| `modes.rs` | the body's vibration modes, for flight and rest |

`probes/` and `research/` are compiled in test builds only and change nothing in the
engine. Once its question is answered, a probe becomes engine code with its own tests,
is kept as a test, or is removed.

What each solver carries, and when the explicit one goes, is in
[the two solver paths](../README.md#solver-paths).

## Core API

Unless it says otherwise, this list describes the explicit solver.

- `grid` -- `Grid`/`Cell`, the sparse Eulerian background grid + quadratic B-spline kernel. `ContactCell`/`ContactCellMap` (multi-field frictional contact, Bardenhagen 2001 + Nairn/Hammerquist/Smith 2020), `MixtureCell`/`MixtureCellMap` (N-phase mixture coupling) each add their own `impl Grid` block from a sibling file.
- `solver` -- `Simulation`, `SimConfig`, `SpawnRegion`: owns the substep loop (P2G → grid update → G2P), adaptive CFL-bound timestep, spatial hash, phase rules, body-state queries (`body_state.rs`).
- `transfer` -- P2G/G2P kernels (MLS-APIC), the actual particle↔grid bridge every substep. CPU P2G is thread-local-fold + reduce parallelized (rayon); contact/mixture scatter paths stay serial.
- `transfer::friction_heat` -- carries the energy a frictional boundary dissipated back to the particles with the same stencil G2P uses. The transfer is exact: node mass is by construction `m_i = sum_p w_ip m_p`, so the energy the particles receive equals the energy the nodes lost.
- `return_mapping` -- the algorithm that integrates a plasticity law over one step by returning a trial stress to the yield surface (Simo & Hughes 1998). Each material keeps its own yield function; only the integration method lives here.
- `artificial_viscosity` -- the von Neumann & Richtmyer (1950) term that spreads a shock over a few cells so the solver can step through it. A numerical device, not a property of the material.
- `solver::cfl` -- the Courant-Friedrichs-Lewy time-step bounds, including the elastic wave bound `elastic_wave_dt`.
- `solver::config` -- also holds the conversions from SI units to grid units (`lame_from_si`, `gravity_to_grid`, `stress_from_si`, ...): they depend on the cell size, so they belong to the discretization.
- `diff` -- a separate forward+reverse MLS-MPM implementation for gradient-based offline controller training; hand-derived adjoints, cross-checked against finite differences.
- `rod` -- 1D discrete elastic rod sub-solver (Cosserat-rod family, Bergou et al. 2008) for slender bodies, coupled through the same shared `Grid` ordinary particles use. `RodMaterial` (EA/EI stiffness) lives in `matter/materials/rod_material.rs`; `spacetime::rod` re-exports it.
- `grains` -- discrete-element grain **dynamics**: `population` (`GrainPopulation` container + its own semi-implicit-Euler step), `coupling` (grid scatter/gather, mirrors `rod::coupling`), `oracle` (packing-fraction signal, Yue/Smith/Chen/Kamrin/Grinspun 2018 "Hybrid Grains"). `Grain` (state) and the contact force law live in `matter` -- this directory only holds how grains move and couple, not what a grain is.

## Using the explicit solver

The explicit solver, in grid units:

```rust
use emerge::prelude::*;

const WATER: u32 = 1;

let config = SimConfig::standard(64, 0.05, Vec2::NEG_Y);

let mut sim = Simulation::empty(config)
    .with_default_material(Box::new(NeoHookeanMaterial::new(400.0, 200.0)))
    .with_material(WATER, Box::new(NewtonianFluidMaterial::low_viscosity(1000.0, 1e4)))
    .with_boundary(Box::new(SlipBoundary::new(2)));

let _ = sim.add_body(SpawnRegion {
    box_size: IVec2::new(12, 12),
    box_center: Vec2::new(24.0, 40.0),
    ..SpawnRegion::for_sim(&config)
});

let _ = sim.add_body(SpawnRegion {
    box_size: IVec2::new(12, 8),
    box_center: Vec2::new(40.0, 36.0),
    material_id: WATER,
    ..SpawnRegion::for_sim(&config)
});

sim.step_n(60);

let state = sim.region_state(Vec2::new(40.0, 36.0), 10.0);
println!("avg speed: {:.3}", state.avg_speed);
```

Other calls, on the same `sim`:

```rust
// Spawn a body later, mid-run
let body_id = sim.add_body(SpawnRegion::for_sim(&config));

// Carve a shape out of one continuous lattice. Do not stack separately spawned
// SpawnRegions edge to edge: the seams can come apart.
sim.retain_particles(|p| /* keep predicate */ true);

// Phase transitions
sim.phase_transition(|p| p.temperature > 373.0, STEAM_ID);
sim.add_phase_rule(|p| if p.material_id == WATER && p.temperature < 273.0 { Some(ICE) } else { None });

// Neighbor queries
for idx in sim.particles_near(center, radius) { .. }
let n = sim.count_near(center, radius, FOOD_ID);

// Impulses (explicit solver only: the precise path refuses them)
sim.apply_impulse(center, radius, force);
sim.apply_radial_impulse(center, radius, strength);

// Queries
sim.material_state(material_id) -> BodyState
sim.region_state(center, radius) -> BodyState
sim.particles() / particles_mut()
sim.diagnostics_snapshot() -> SimSnapshot   // min/max_deformation_j, total_kinetic_energy, max_pinned_particle_speed, ...
```

### Stepping

- **Adaptive substeps.** One `Simulation::step()` covers `config.dt`, split into as
  many CFL-safe substeps as needed. This is physics, not a tuning knob.
  `max_substeps_per_step` caps the work of one call: if it runs out, the time not
  advanced is reported, and a strict liquid panics instead.
- **Phase rules.** `add_phase_rule(Fn(&Particle) -> Option<u32>)` changes a
  particle's `material_id` (freezing, melting, evaporation), by default at every
  substep.
- **Sleep.** A flag-based active/sleeping partition, not memory compaction.
  Particles: `SimConfig::sleep_threshold`, each swapped into a sleeping tail. A rod
  sleeps as one body: `SimConfig::rod_sleep_threshold`.

## Extension seams

These are the seams of the explicit solver. The precise path does not take outside
materials, forces or walls yet: it refuses what it does not carry, with the reason.

| Seam | Trait or type | Applied |
|---|---|---|
| Constitutive response | `MaterialModel` | P2G stress |
| External body forces | `Field` | after G2P |
| Grid boundaries | `BoundaryCondition` | grid update |
| Multi-field contact | `Particle::contact_group` (opt-in, not a trait) | grid update |
| Scalar transport | `ScalarDiffusionField` | once per step |
| Phase change | phase rules (`Fn(&Particle) -> Option<u32>`) | per substep |
| Observation | `DiagnosticsRegistry` plugins | when the caller collects |

`MaterialModel`, `Field` and `BoundaryCondition` each open with a short example to copy.
`tests/extensibility.rs` implements a `MaterialModel`, a `Field`, a
`BoundaryCondition`, a `DiagnosticsPlugin` and a phase rule from outside the crate,
against `emerge::prelude::*` alone.

## Scope & Limits

- Rods and grains run on the CPU only: a solver is made correct there before it is ported to the GPU.
- The packing-fraction signal of `grains` does not create or remove grains yet.
- `rod/gravitropism.rs`, `growth.rs`, `secondary_growth.rs` and `plasticity.rs` hold laws that belong outside `spacetime`. They stay here until the folders are brought in line.
- An implicit rod (`use_implicit_integration`) is not coupled to the grid yet.
- Several of `grid/mac/gates/` test the precise solid step, for historical reasons.
- `diff`'s adjoint chain covers the main MPM path only, not rod/grains.
- Multi-field contact and mixture coupling are opt-in (zero-cost when unused): a particle only enters a second velocity field via `contact_group`, or a mixture phase via `MixturePhase`.

## Sources

| What | Reference |
|---|---|
| MLS-APIC transfer | Hu et al. 2018, [*A Moving Least Squares Material Point Method with Displacement Discontinuity and Two-Way Rigid Body Coupling*](https://doi.org/10.1145/3197517.3201293) |
| Rod | Bergou, Wardetzky, Robinson, Audoly, Grinspun 2008, [*Discrete Elastic Rods*](https://doi.org/10.1145/1360612.1360662) |
