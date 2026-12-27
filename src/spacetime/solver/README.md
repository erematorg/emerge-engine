# solver

**Level:** discretization and host. **Status:** mixed, by file.

`Simulation` lives here, and `Simulation::step` picks the path:
`SimConfig::total_lagrangian` set runs the precise path, otherwise the explicit
solver runs.

| Files | Status | What they are |
|---|---|---|
| `mod.rs`, `lifecycle.rs`, `particles.rs`, `queries.rs`, `handle.rs`, `body_state.rs`, `spatial_hash.rs`, `grid_units.rs`, `config/` | shared host | the world: bodies, queries, units, configuration |
| `total_lagrangian_solids.rs`, `total_lagrangian_solids/` | **precise path** | the frame loop on `Simulation` |
| `step.rs`, `cfl.rs`, `projection.rs`, `density.rs`, `boundary_diagnostics.rs`, `implicit_corotated.rs` | **deprecated** | the explicit MPM solver: maintenance only, see `spacetime/README.md` |

## API reference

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

## Stepping (explicit solver)

- **Adaptive substeps.** One `Simulation::step()` covers `config.dt`, split into as
  many CFL-safe substeps as needed. This is physics, not a tuning knob.
  `max_substeps_per_step` caps the work of one call: if it runs out, the time not
  advanced is reported, and a strict liquid panics instead.
- **Phase rules.** `add_phase_rule(Fn(&Particle) -> Option<u32>)` changes a
  particle's `material_id` (freezing, melting, evaporation), by default at every
  substep.
- **Sleep.** A flag-based active/sleeping partition, not memory compaction.
  Particles: `SimConfig::sleep_threshold`, each swapped into a sleeping tail. Rods:
  see [rod/README.md](../rod/README.md).

## Extension seams

These are the seams of the explicit solver; the precise path refuses what it does
not carry, with the reason.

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
