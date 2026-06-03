# Energy

Energy conservation, thermodynamics, electromagnetism, and wave mechanics for physics simulations.

## Core Principles

- Tracks energy in joules via an accounting ledger; conservation is enforced where modeled.
- Thermodynamics, EM, and waves modules are present but remain partial implementations.
- Uses consistent sim units (SI-style); couple to time/space steps used by the broader sim.

## Scope & Limits

- Thermodynamics and EM use explicit approximations: pairwise interactions, cutoffs, and quasi-static assumptions for performance.
- Wave solvers use finite differences and simplified damping models; energy coupling is partial.
- Thermal energy uses constant heat capacity and clamps temperatures at 0 K; phase change and EOS are deferred.

## Status

**FROZEN** — no new features. MPM blocker is resolved: [emerge](https://github.com/erematorg/emerge)
is the physics engine and owns the particle temperature field (`Particle::temperature`).

What survives in the host application: the energy ledger (conservation accounting, transaction tracking).
What migrates: thermodynamics computation will wire to `emerge::Particle::temperature` directly.
Wave/EM energy accounting remains partial and is low priority until emerge integration matures.
