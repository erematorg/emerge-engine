# Validation

This page lists what the engine is checked against. Every row is a test that
runs in the regular suite. The bound is the one the test asserts. Run the
suite with `cargo test --all-features`. A `(exp)` mark means the test needs
the `experimental` feature.

"Balance" means energy balance: kinetic, stored and gravity energy, plus heat,
minus work put in, against the start. "Solve bound" means the error the
solver's own tolerances allow.

## Precise path (total Lagrangian)

| Claim | Reference | Test | Bound asserted |
|---|---|---|---|
| A block resting on the floor keeps its energy | Conservation law | `tests/total_lagrangian_path.rs`, `a_block_resting_on_the_floor_keeps_its_energy` | Balance < 1e-6 of weight x one cell; sinks < 0.5 cell |
| A dropped block bounces with its energy kept | Conservation law | `tests/total_lagrangian_path.rs`, `a_dropped_block_bounces_with_its_energy_kept` | Balance < 1e-6; penetration <= one step's travel at impact |
| Two blocks collide with energy and momentum kept | Conservation law | `tests/total_lagrangian_path.rs`, `two_blocks_collide_with_their_energy_and_momentum_kept` | Balance < 1e-6; momentum drift within solve bound plus f64 round-off; no pass-through beyond one step's travel |
| Free fall gains g t of speed | Exact solution | `tests/total_lagrangian_path.rs`, `a_falling_block_gains_g_t_in_si` | Relative error < 1e-5 |
| A block sliding on a Coulomb floor stops after v0^2 / (2 mu g) | Rigid-body Coulomb friction | `tests/total_lagrangian_path.rs`, `a_sliding_block_stops_after_v0_squared_over_2_mu_g` | Within 1 % |
| A flat drop does not turn the block | Symmetry, bound derived in the test | `tests/total_lagrangian_path.rs`, `a_flat_drop_does_not_turn_the_block` | On mirror lines, spin <= steps x solve tolerances; elsewhere spin and tilt at least halve with the cell size |
| A scene moved by 1 m steps the same | Translation invariance | `tests/total_lagrangian_path.rs`, `a_scene_moved_by_a_metre_steps_the_same` | Same step sequence; positions within f32 rounding |
| Plastic work turns into heat and area is kept | Conservation law; Love and Sulsky 2005 | `tests/total_lagrangian_path.rs`, `a_ductile_block_splats_and_its_plastic_work_becomes_heat` | Area change <= bound derived from stored energy and bulk modulus |
| A viscoplastic (Norton) drop books its plastic work as heat | Conservation law | `tests/norton.rs`, `a_dropped_norton_block_flows_and_its_plastic_work_becomes_heat` | Heat equals plastic work to 1e-9; balance within solve bound |
| A damped bar rings down at the exact rate | Exact generalised Zener solution | `tests/zener_gates/ringing.rs`, `a_zener_bar_rings_down_at_the_exact_rate_and_its_energy_becomes_heat` | Period and decrement within 5 %; balance < 1e-8 |
| A confined damped slab rings at the exact P-wave rate | Exact generalised Zener solution | `tests/zener_gates/ringing.rs`, `a_confined_zener_slab_rings_down_in_uniaxial_strain_at_the_exact_p_wave_rate` | Period and decrement within 5 %; balance < 1e-8 |
| A damped rod leaves a wall with the exact restitution | Exact generalised Zener solution | `tests/zener_gates/rods.rs`, `a_zener_rod_in_its_records_band_leaves_with_the_exact_restitution` | Within 5 % at 0.5 cm cells |
| A Kelvin-Voigt bar damps at the exact rate | zeta = eta omega / E; omega = pi c / L | `tests/kelvin_voigt_bar.rs`, `a_kelvin_voigt_bar_rings_down_at_the_exact_rate_and_its_energy_becomes_heat` | Both within 5 %; balance < 1e-8 |
| Elastic waves travel at their speed at any density | Plane-strain bar speed, derived in the test | `tests/wave_transit_density.rs`, `elastic_waves_travel_at_their_speed_on_the_total_lagrangian_path` | Speed within 5 %; density scaling within 2 % |
| A rod hits a wall and stays for 2 L / c | Doyen, Ern and Piperno 2011, sec. 3.1 | `src/spacetime/total_lagrangian/probes/axisymmetric_dynamic.rs`, `a_rod_without_lateral_strain_leaves_a_wall_at_its_speed` (exp) | Contact time and take-off within 2 %; momentum error <= 1e-6 |
| The step stress carries the exact energy change | Identity S : dC / 2 = dW | `src/spacetime/total_lagrangian/probes/tests.rs`, `the_algorithmic_stress_carries_the_exact_energy_change` (exp) | Relative 1e-12 |
| A released water block rings and keeps its energy | Conservation law | `src/spacetime/total_lagrangian/probes/tests.rs`, `a_released_water_block_keeps_its_energy` (exp) | Balance within solve bound plus round-off |
| A settled confined layer matches the linear offset | Linear theory | `src/spacetime/solver/total_lagrangian_solids/probes/equilibrium_tests.rs`, `a_confined_layer_settles_on_its_linear_offset` (exp) | Position difference <= 1e-4 of the offset |

## Explicit solver

| Claim | Reference | Test | Bound asserted |
|---|---|---|---|
| Elastic waves travel at their speed at any density | Plane-strain bar speed, derived in the test | `tests/wave_transit_density.rs`, `elastic_waves_travel_at_their_speed_on_the_explicit_path` | Speed within 5 %; density scaling within 2 % |
| A declared density fixes each particle's volume on every spawn path | V0 = m / rho0 | `tests/spawn_contract.rs`, `a_declared_density_fixes_the_initial_volume_on_every_path` | 1e-6 |
| Sound travels at sqrt(K / rho) in a fluid | Analytic sound speed | `tests/wave_transit_density.rs`, `sound_travels_at_its_speed_in_a_fluid` | Speed within 5 %; density scaling within 2 % |
| A column sags by rho g h / 2E at any spacing and density | Analytic strain | `tests/physics_correctness.rs`, `self_weight_strain_is_spacing_independent` | Ratio 0.6 to 1.4; spread across the sweep < 1.3 |
| An impact holds at 1.8 times the default step factor and breaks at 2.4 times | Energy that nothing can add | `tests/explicit_scene_claims.rs`, `an_impact_holds_well_above_the_default_step_factor` | Gain < 10 % of the drop's energy; J in 0.25 to 4 |
| Water under tension stops at its vapour pressure | Saturation pressure at 20, 60 and 90 C | `tests/explicit_scene_claims.rs`, `water_under_tension_stops_at_its_vapour_pressure` | Within 2 % |
| Overconsolidated clay settles less | Cam-Clay (`NaccMaterial`); kaolin of Muir Wood, Mackenzie and Chan 1992 | `tests/explicit_scene_claims.rs`, `overconsolidated_clay_settles_less` | Ordering of three samples |
| Water runs the ice, steam, ice cycle | Latent heats of water, both over 20 | `tests/solver.rs`, `water_runs_the_ice_steam_ice_cycle_both_ways` | Each phase reached, both ways |
| A branched rod settles standing under its own weight | Cantilever under an end moment; Euler and Greenhill loads | `tests/rod_network_branching.rs`, `y_branch_settles_standing_under_its_own_weight` | Offset between the two bounds of the test |
| A settled column carries its own weight | Vertical stress rho g h | `tests/spawn_contract.rs`, `a_settled_column_carries_its_own_weight` | Within 35 % (coarse grid) |
| The fluid pre-stress at spawn matches the hydrostatic profile | Tait hydrostatic solution | `tests/physics_correctness.rs`, `fluid_geostatic_prestress_init_matches_rho_g_h_exactly` | Mean relative error < 0.001, first frame only |
| Rigid translation creates no velocity gradient | Kinematics | `tests/physics_correctness.rs`, `a_rigid_translation_reads_no_velocity_gradient` | < 1e-4 of the drift speed |
| Higher yield stress leaves a taller slump | Ordering required of a yield-stress fluid | `tests/physics_correctness.rs`, `yield_stress_columns_slump_in_order_of_their_yield_stress` | Heights ordered; stiffest keeps > 50 %, weakest < 25 % |
| Orbits keep Kepler's laws at eccentricity 0.2 | Kepler's laws | `tests/orbital_laws.rs`, `kepler_laws_hold_at_eccentricity_0_2` (exp) | Shape and period 1e-3; areal 5e-4; centred energy 1e-3 |
| Orbital periods follow T^2 ~ a^3 | Kepler's third law | `tests/orbital_mechanics.rs`, `earth_and_mars_orbital_periods_satisfy_keplers_third_law` (exp) | Within 0.15 % |
| N-body keeps momentum and energy over 30 days | Conservation law | `tests/orbital_mechanics.rs`, `full_solar_system_conserves_momentum_and_energy` (exp) | Momentum drift < 1 %; energy drift < 5 % |

## Walls and contact

| Claim | Reference | Test | Bound asserted |
|---|---|---|---|
| A contact pushes and never pulls | Signorini condition | `src/forces/boundary/signorini_coulomb.rs`, `a_contact_pushes_but_never_pulls` | Zero force when separating, exact |
| Friction never does positive work | Coulomb friction | `src/forces/boundary/signorini_coulomb.rs`, `friction_never_does_positive_work` | Force x slide <= 0 |
| A wall reduces tangential speed by mu x normal speed | Coulomb friction | `src/forces/boundary/mod.rs`, `coulomb_wall_reduces_tangential_speed_by_exactly_mu_times_normal_speed` | 1e-5 |
| A sliding grain slows by mu g t | Coulomb friction | `src/spacetime/grains/coupling.rs`, `a_grain_sliding_on_a_friction_boundary_slows_by_mu_g_t` | Within 1 % of the start speed |
| Two bodies slip at low friction and stick at high friction | Bardenhagen et al. 2001 | `tests/physics_correctness.rs`, `multi_field_contact_produces_real_coulomb_slip_and_stick` | From 3.0: stays > 1.0 without friction, falls < 0.5 with it |
| The contact normal at a corner is recovered | Nairn 2020, Fig. 3C | `src/spacetime/grid/contact_normal.rs`, `nairn_fig3c_corner_case_recovers_horizontal_normal` | Horizontal component of the normal < 0.1 |

## Materials

| Claim | Reference | Test | Bound asserted |
|---|---|---|---|
| Neo-Hookean reduces to Hooke's law at small strain | Linear elasticity | `src/matter/materials/solid/elastic/elastic_tests.rs`, `small_uniaxial_strain_matches_hookes_law` | Relative error < 1e-3 |
| Stress is the derivative of the stored energy | S = 2 dW/dC | `src/matter/materials/solid/neo_hookean.rs`, `the_stress_is_twice_the_energy_derivative` | Relative 1e-8 |
| Ogden pure shear follows the closed form | Ogden's closed form | `src/matter/materials/solid/ogden/tests.rs`, `pure_shear_and_plane_strain_compression_follow_the_closed_form` | Relative 1e-13 |
| Norton flow and relaxation converge to closed forms | Derived in the test | `src/matter/materials/solid/j2_hencky/tests.rs`, `norton_transient_and_relaxation_follow_their_closed_forms` | Finest error < 1e-3; observed order 0.8 to 1.2 |
| RP-1 compression follows its measured law | Hernandez et al. 2023, Table 3 (published data) | `src/matter/materials/solid/j2_hencky/tests.rs`, `rp1_uniaxial_compression_follows_its_measured_power_law` | Within 6.4 %; elastic slope within 1 % |
| Cam-Clay compression cap projects onto p0 | Identity derived in the test | `src/matter/materials/solid/nacc.rs`, `compression_cap_projects_exactly_to_p0` | 1e-2 |
| Bingham stress above yield | Bingham formula | `src/matter/materials/liquid/bingham.rs`, `above_yield_matches_bingham_formula_exactly` | 1e-3 |
| Liquid water properties match the IAPWS release tables | IF97 region 1, Table 5 | `src/matter/materials/liquid/liquid_water/if97_region1.rs`, `region_1_reproduces_the_release_verification_table` | Half a unit of the last printed digit |
| A disc on a wall follows line-contact theory | Gerl and Zippelius, eq. 56 | `src/matter/materials/granular/disc_contact.rs`, `a_disc_on_a_wall_follows_gerl_and_zippelius_eq_56` | Relative 1e-5 |
| A fully damaged bar nucleates at its tensile strength | Kamarei condition | `src/spacetime/total_lagrangian/damage.rs`, `the_bar_nucleates_at_its_tensile_strength_for_every_eps` | Gap <= 1e-10 |

## Rods

| Claim | Reference | Test | Bound asserted |
|---|---|---|---|
| Cantilever tip deflection matches Euler-Bernoulli | delta = F L^3 / (3 E I) | `tests/accuracy.rs`, `cantilever_tip_deflection_matches_euler_bernoulli` | Relative error < 5 % |
| Tip growth follows the logistic curve | Closed-form logistic solution | `tests/rod_growth.rs`, `tip_segment_growth_matches_logistic_curve` | Within 2 % |
| Rod and particles keep momentum through the grid | Conservation law | `tests/rod_grid_coupling.rs`, `rod_and_particles_momentum_conserved_zero_gravity` | Drift < 5 % |

## Grains

| Claim | Reference | Test | Bound asserted |
|---|---|---|---|
| Mass ratio 100 gives 31 collisions | Galperin's pi count | `tests/grains_pi_collisions.rs`, `mass_ratio_100_gives_31_collisions` | Exactly 31 |
| Mass ratio 10000 gives 314 collisions | Galperin's pi count | `tests/grains_pi_collisions.rs`, `mass_ratio_10000_gives_314_collisions_at_a_finer_step` | Exactly 314 |
| A grain stack reaches the equilibrium overlap | overlap = weight / stiffness | `src/spacetime/grains/implicit.rs`, `n_grain_stack_converges_to_closed_form_equilibrium_overlap` | Relative error < 2 % |
| A disc collision keeps momentum and restitution | Schwager and Poschel, eq. 21 | `src/spacetime/grains/population.rs`, `a_disc_contract_collision_keeps_momentum_and_restitution` | Momentum 1e-4; restitution within 5 % |
| Grain and particles keep momentum through the grid | Conservation law | `tests/grains_grid_coupling.rs`, `grain_and_particles_momentum_conserved_zero_gravity` | Drift < 5 % |

## Energy

| Claim | Reference | Test | Bound asserted |
|---|---|---|---|
| Planck peak follows Wien's law | Wien displacement law | `src/energy/radiation/blackbody.rs`, `planck_peak_matches_wien_displacement_law` | Relative 1e-3 |
| Planck integral gives Stefan-Boltzmann | Stefan-Boltzmann law | `src/energy/radiation/blackbody.rs`, `planck_integral_matches_stefan_boltzmann` | Relative 1e-3 |
| Illuminant A has its defined colour | CIE illuminant A | `src/energy/radiation/spectrum.rs`, `reproduces_cie_illuminant_a_chromaticity` | x and y within 0.006 |
| Water and glass reflect the textbook share | Published normal-incidence values | `src/energy/radiation/fresnel.rs`, `normal_incidence_matches_published_values` | 0.001 |
| A hot slab cools as Stefan-Boltzmann says | Stefan-Boltzmann law | `tests/solver.rs`, `radiative_cooling_matches_stefan_boltzmann_for_the_stated_slab` | Within 2 % |
| Diffusion of a peak matches the analytic solution | Variance grows as 2 D t | `tests/subsystem_time_steps.rs`, `gate1_the_diffusion_of_a_peak_matches_the_analytic` | Variance and peak 5 %; total 1e-3; decay 5e-3 |
| Logistic regrowth of a scalar field | Verhulst 1838 closed form | `tests/accuracy.rs`, `resource_regrowth_matches_logistic_curve` | Within 5 % |
| Water saturation pressure at the triple point | IAPWS reference value | `src/energy/thermodynamics/water_saturation.rs`, `reproduces_the_real_triple_point_pressure_exactly` | 0.5 Pa |
| A gyroscopic force does no work | Rotation keeps speed | `src/forces/fields/gyroscopic.rs`, `boris_rotation_keeps_speed_where_explicit_update_creates_energy` | Speed within 1e-3 over 1000 steps |

## Ignored or slow checks

These are not part of the run above. The reason is the one written in the
test's `ignore` attribute.

| Check | Test | Reason |
|---|---|---|
| Damped slab settles to the exact self-weight compression (5 %) | `tests/settled_slab.rs`, `a_damped_slab_settles_to_the_exact_self_weight_compression` | Long: about 10 minutes |
| Ductile slab settles to the exact uniaxial compression (5 %) | `tests/plastic_slab.rs`, `a_ductile_slab_settles_to_the_exact_uniaxial_strain_compression` | Long: hours at 0.5 cm |
| Sand column runout against Lube et al. 2005 (ratio 0.5 to 2.0) | `tests/accuracy.rs`, `sand_column_collapse_runout_against_lube_2005` | Slow: about 7 minutes, runs in the slow-tests workflow |
| The same runout on the GPU | `tests/gpu.rs`, `gpu_sand_column_collapse_runout_against_lube_2005` | Real GPU only; fails until the GPU has a friction wall |
| A collapsed sand pile has an angle of 15 to 50 degrees | `tests/accuracy.rs`, `sand_angle_of_repose_is_physical` | Open accuracy gap: settles at 26.3 degrees, below the 30 to 35 of dry sand |
| A slowly poured sand pile holds its angle | `tests/accuracy.rs`, `sand_pile_built_by_patient_pour_matching_real_creep_timescale` | Open gap; see KNOWN_LIMITATIONS.md |
| A pre-stressed water column stays at equilibrium | `tests/physics_correctness.rs`, `fluid_geostatic_prestress_drifts_from_true_equilibrium_open_gap` | Real, open gap |
| Deeper soil preconsolidates more | `tests/physics_correctness.rs`, `nacc_preconsolidates_more_under_deeper_self_weight` | Known failure; see KNOWN_LIMITATIONS.md |

## Not validated

- **Whole scenes against laboratory experiments.** No test in the regular run
  does this. The RP-1 row checks a material law against a published fit, not a
  filmed or instrumented scene.
- **Hydrostatic pressure on the explicit solver.** The test
  `hydrostatic_pressure_matches_rho_g_h` is ignored: the column is still moving
  after 30 s and its depth-band mean pressure reads 0.79 to 1.49 of rho g h.
- **GPU path.** CI does not run the GPU tests. They run by hand on real
  hardware.
