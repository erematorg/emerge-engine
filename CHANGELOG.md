# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Removed

- Material presets nothing used, not tied to a measurement or only in part: `StomakhinMaterial::low_cohesion` and `high_cohesion`, `BinghamFluidMaterial::medium_yield` and `viscous_high_yield`, `ViscoelasticMaterial::rubber_damper`, `VonMisesMaterial::soft_ductile`, `FluidGranular::consolidated_clay_preset` and `cytoplasmic_preset`. Build the material from its measured properties instead.
- `apply_mass_scaling_for_target_dt`, which raised the real mass of a rod to allow a longer step, and `SimConfig::unsafe_defaults`.
- Functions nothing used that repeated another one or a public field: `Simulation::with_registered_material`, `MaterialRegistry::constitutive_model_of`, `group_state_of`, `Particle::sync_volume_and_density`, `Grid::active_cells_mut`, `Grid::has_friction_activity`, `grid_kinetic_energy`.

### Fixed

- Precise path: a change to the particles or their materials that the path would lose between two frames now panics with the particle and the field, instead of being silently overwritten or ignored (#90).
- Explicit solver: a material that states its rest density now gives each particle the volume `m / rho0` at spawn, on every spawn path. The estimate from the grid read low density at a free surface, so thin and small elastic bodies were too stiff (a two-cell bar carried elastic waves 12 % too fast). Scenes built from SI properties are softer at their surfaces than before.
