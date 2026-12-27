# rod

**Level:** discretization, a second solver for slender bodies. **Status:** CPU only,
coupled to the explicit solver's grid (`coupling.rs`), not to the precise path.

Discrete elastic rods ([Bergou et al. 2008](https://doi.org/10.1145/1360612.1360662))
for bodies whose length far exceeds their width, such as a blade of grass or a
fishing line. The bending stiffness `EI` is a direct input, instead of emerging from
a cross-section carved out of particles. An explicit rod uses the same grid as the
particles, so rods and particles exchange momentum; an implicit rod
(`use_implicit_integration`) is not coupled to the grid yet.

| Type or function | Meaning |
|---|---|
| `rod::Rod` | a rod embedded in a `Simulation`: `points` (`RodPoints`), `material`, `wind_velocity` / `wind_drag_coeff`, `push_center` / `push_strength` / `push_radius` (read every substep), `sleeping` |
| `rod::RodPoints` | its own storage: `x`, `v`, `mass`, `pinned`, `rest_edge_length`, `rest_curvature`, ... |
| `rod::RodMaterial` | `EA` / `EI`: `from_young_modulus_rectangular(E, width, thickness, axial_damping, bending_damping)`, `critical_damping(l0, mass, ea, ei)` |
| `rod::build_straight_rod(start, end, n_points, linear_density, dx_meters)` | builds a straight `RodPoints` |
| `rod::rod_cfl_dt(&points, &material, safety)` | stable time step from a Gershgorin bound. An explicit rod sub-cycles within it; it limits the whole substep only while the rod touches other matter |
| `Simulation::add_rod`, `with_rod`, `rods()`, `rods_mut()` | lifecycle |

Self-weight buckling (Euler/Greenhill) follows from `EA` / `EI`, with no separate
stability model; `add_rod` warns when a rod is past its critical height.

**Sleep.** A rod's points are elastically coupled, so it sleeps as one body:
`SimConfig::rod_sleep_threshold` (0.0 = disabled). A sleeping rod skips
scatter, gather and force integration, and does not limit the substep. This is what
keeps many settled rods (a grass field) cheap. It wakes on a push, on wind, or on
grid activity nearby (for example something landing on it).

**Derives from:** `matter/materials/rod_material.rs` (`EA`, `EI` from measured
properties), `matter/particle/` (`RodPoints`).

`gravitropism.rs`, `growth.rs`, `secondary_growth.rs` and `plasticity.rs` hold laws
that belong outside `spacetime`: they stay here until the folders are brought in line.
