# Architecture

This page describes how `src/` is laid out, what each folder owns, which solver paths exist and where new code goes. Each folder directly under `src/` has a `README.md` with its details; the folders below it are described there and at the head of their `mod.rs`. Read it before adding code there.

## Layout

Each top-level folder under `src/` is a domain of physics, not a layer of software. Four domains hold physical laws: `matter`, `forces`, `energy` and `spacetime`. The other folders are infrastructure.

```
src/
  matter/             what a substance is: per-particle state and constitutive laws
    particle/           Particle (repr(C), 128 bytes) · Particles (SoA) · Grain · RodPoints
    kinematics/         deformation gradient, volume ratio, polar decomposition, Hencky strain
    materials/          MaterialModel trait · registry · parameters · optical data · heat capacities
      solid/ liquid/ gas/ granular/ mixture/    one folder per state of matter
  forces/             what acts on matter from outside, and the laws of walls and contact
    fields/             body forces: N-body gravity, gravity well, Coulomb, uniform electric,
                        gyroscopic (magnetic, Coriolis), buoyancy, drag
    boundary/           walls: slip, static box, heightmap, kinematic circle,
                        Signorini-Coulomb wall law, friction/
    interphase.rs       momentum exchange between the phases of a mixture
    electromagnetics.rs [experimental] field-query math
  energy/             how energy moves and changes form
    thermodynamics/     conduction, scalar diffusion, enthalpy, frictional heating
    radiation/          blackbody, Beer-Lambert attenuation, Fresnel, spectra
    acoustics/ electromagnetics/ orbital.rs    [experimental]
  spacetime/          how the laws are discretised and solved
    total_lagrangian/   the precise path: one conserving implicit step (f64, SI units)
    solver/             Simulation, SimConfig, SpawnRegion, spatial hash, body state;
                        total_lagrangian_solids/ runs the precise path frame by frame
    grid/               Grid, Cell, kernel, multi-field contact, friction, pressure,
                        mixture/, mac/ [experimental] staggered grid
    transfer/           P2G and G2P (MLS-APIC), friction-heat transfer
    return_mapping.rs   integration of plasticity laws
    artificial_viscosity.rs   von Neumann-Richtmyer shock term (numerical)
    integration.rs      time integration shared by rods and grains
    rod/                discrete elastic rods, coupled through the shared grid
    grains/             discrete-element grain dynamics
    diff.rs, diff/      differentiable stepping for controller training
  information/        control/ (Lnn controller, ChemotaxisSensor), measures/ [experimental]
  runtime/            FixedStepController
  systems/            gpu/ [gpu] · render/ [render] · diagnostics/
  tensor_algebra/     SVD, Frobenius product, symmetric eigenvalues (no physical law)
```

`tensor_algebra` is private to the crate. Features: `gpu`, `render` (requires `gpu`), `experimental` and `research-diagnostics`.

Every domain root is a `mod.rs` inside its own folder (`energy/mod.rs`, not a sibling `energy.rs`). `lib.rs` is the only source file at the top level.

## What each folder owns

- `matter`: what a substance is. Constitutive laws (strain to stress), per-particle state, and measured properties of a substance such as its absorption spectrum and heat capacity. How a material resists its own deformation lives here and nowhere else.
- `forces`: what acts on matter from outside (body forces), and the laws of walls and contact (no penetration, friction). The split is the momentum balance: the divergence of the internal stress is `matter`; external forces and boundary conditions are `forces`.
- `energy`: how energy moves and changes form. Conduction, radiation, light, sound, dissipated work becoming heat.
- `spacetime`: how those laws are discretised and solved. The grid, the transfers between particles and grid, time stepping, and the enforcement of constraints on discrete unknowns.
- `information`, `runtime`, `systems`, `tensor_algebra`: control and measurement, frame pacing, GPU, rendering and diagnostics, and plain mathematics. None of them defines a physical law. `systems` uses physics and does not own any: the renderer applies Beer-Lambert absorption, but the law is in `energy` and the coefficients are in `matter`.

A piece of code lives where its concept belongs, not where it happens to be used.

## Solver paths

There are two, and they differ in status.

- The precise path is `src/spacetime/total_lagrangian`, run frame by frame by `src/spacetime/solver/total_lagrangian_solids`. It is a conserving implicit step in SI units and double precision, with exact energy accounting. It carries elastic and J2-plastic solids and liquid water. `LiquidWaterMaterial`, muscle records, the relaxation spectrum of `CorotatedMaterial` and Norton flow in `VonMisesMaterial` run on this path only. It is the target: new materials and behaviours are written for it first.
- The explicit MPM solver is `Simulation::step` (particles to grid, grid update, grid to particles). It is in maintenance: bug fixes and documentation, no new features and no new materials. It still carries what the precise path does not have yet: fluids, sand, snow, rods and the GPU path. It will be removed only when the main materials match on the precise path, a GPU strategy exists, and the code that depends on it has moved. It has no `#[deprecated]` attribute yet, so that dependent builds stay free of warnings.

Units differ between the two. The precise path works in SI. The explicit solver works in grid units, and the conversions are in `src/spacetime/solver/config`. The CPU path is the reference for correctness; a material with no GPU law is refused by `GpuSimulation` (see `gpu_unsupported_reason` in `src/matter/materials/`).

## Where code goes

Decide the domain first, then read that folder's `README.md`. A file in the wrong folder is a layout bug.

A physical law (what is true, with its source) lives in its domain folder. Its discretisation (how a given solver enforces it on grid or particle unknowns) lives in `spacetime`. A solver path that needs a wall or a contact law uses the one in `forces`. For example, the precise path enforces the Signorini-Coulomb law from `src/forces/boundary/signorini_coulomb.rs` in `src/spacetime/total_lagrangian/contact.rs` and `weighted_gap.rs`.

## One definition per physical concept

Each physical law, constant and numerical method has one definition with its source. A second solver path reuses or extends it and does not write its own. Search for an existing definition before adding one.

One exception is known: the wall has three definitions. The explicit solver's `BoundaryCondition` models in `src/forces/boundary/` define a wall by grid-node label. The precise path turns the domain walls from there into contact planes. `src/spacetime/grid/mac/solid.rs` defines walls as a signed distance. Unifying them is open.
