# Examples

Run every command from the repository root. A debug build is enough to read the
code. For smoother frames, add `--profile quick`. The window examples draw with
wgpu and winit directly.

The files in `gui_common/` and `scenes/`, and `cpu/bingham_slump_scene.rs` and
`cpu/vonmises_clay_scene.rs`, are shared code. They are not examples.

## Precise path

These use `SimConfig::total_lagrangian`. The window examples use `--release`, as
their source files do.

| Example | What it shows | Command | Window |
|---|---|---|---|
| `tl_window_lawful` | A dropped Plasticine block you can pull with the mouse. | `cargo run --release --example tl_window_lawful --features render` | yes |
| `tl_window_muscle` | A block with a muscle and an enclosed fluid, driven by keys. | `cargo run --release --example tl_window_muscle --features render` | yes |
| `tl_window_soil` | A slab of Plasticine on the floor to dig into. | `cargo run --release --example tl_window_soil --features render` | yes |
| `tl_window_fracture` | A stretched bar breaking, coloured by damage, in slow motion. | `cargo run --release --example tl_window_fracture --features render` | yes |

| Example | What it shows | Command | Window |
|---|---|---|---|
| `tl_live` | The same solid path run frame by frame, with each frame timed. | `cargo run --example tl_live` | no |

## Explicit solver: window demos

| Example | What it shows | Command | Window |
|---|---|---|---|
| `basic_sand` | Sand: push, pull, pour, gravity slider. | `cargo run --example basic_sand --features render` | yes |
| `basic_fluids` | Water dam break with push, pull and digging. | `cargo run --example basic_fluids --features render` | yes |
| `basic_snow` | Two snowballs colliding. | `cargo run --example basic_snow --features render` | yes |
| `basic_jellies` | Three elastic blobs: neo-Hookean, corotated, viscoelastic. | `cargo run --example basic_jellies --features render` | yes |
| `basic_corotated` | Stiff elastic solids that return to their shape. | `cargo run --example basic_corotated --features render` | yes |
| `basic_viscoelastic` | An elastic block against a damped one. | `cargo run --example basic_viscoelastic --features render` | yes |
| `basic_vonmises` | Clay blobs of three consistencies that keep their dents. | `cargo run --example basic_vonmises --features render` | yes |
| `basic_bingham` | The slump test of a yield-stress fluid. | `cargo run --example basic_bingham --features render` | yes |
| `basic_granular_fluid` | The granular-fluid mixture material. | `cargo run --example basic_granular_fluid --features render` | yes |
| `basic_mui_rheology` | Rate-dependent friction, coarse against fine grains. | `cargo run --example basic_mui_rheology --features render` | yes |
| `basic_oedometer` | Clay remembers the heaviest load it has carried. | `cargo run --example basic_oedometer --features render` | yes |
| `basic_membrane` | A tension-only block hanging from one point. | `cargo run --example basic_membrane --features render` | yes |
| `basic_gas` | Ideal-gas air pockets at five densities. | `cargo run --example basic_gas --features render` | yes |
| `basic_boiling` | Boiling water takes more room. | `cargo run --example basic_boiling --features render` | yes |
| `basic_cavitation` | Hot water tears under a gentler pull. | `cargo run --example basic_cavitation --features render` | yes |
| `basic_showcase` | Sand, water and an elastic blob together. | `cargo run --example basic_showcase --features render` | yes |
| `basic_creature` | A soft body crawling by muscle waves and directional friction. | `cargo run --example basic_creature --features render` | yes |
| `basic_plant` | A pinned stalk bending in wind and under the cursor. | `cargo run --example basic_plant --features render` | yes |
| `basic_orbital` | Sun, Earth and Mars under a gravity well. | `cargo run --example basic_orbital --features render` | yes |
| `basic_solar_system` | The Sun and eight planets with mutual gravity. | `cargo run --example basic_solar_system --features render` | yes |
| `basic_energy` | Electric potential field and dielectric breakdown. No particles. | `cargo run --example basic_energy --features "render experimental"` | yes |
| `channel_flow` | Water driven down a channel by a drag field. | `cargo run --example channel_flow --features render` | yes |
| `kinematic_obstacle_in_water` | A cursor-driven circle moving through water. | `cargo run --example kinematic_obstacle_in_water --features render` | yes |
| `slip_hopper` | The spring-loaded inverted pendulum hopping model. | `cargo run --example slip_hopper --features render` | yes |
| `snake_on_terrain` | A snake crawling on sand, with two-body contact. | `cargo run --example snake_on_terrain --features render` | yes |
| `grass_field` | A crawling body pushing through grass blades. | `cargo run --example grass_field --features render` | yes |
| `rock_fracture` | Four rock types struck side by side. | `cargo run --example rock_fracture --features render` | yes |
| `soil_horizons` | Four layers of soil. | `cargo run --example soil_horizons --features render` | yes |
| `permafrost` | Frozen ground that thaws and softens. | `cargo run --example permafrost --features render` | yes |
| `fire_spread` | Ignition and heat-driven spread across materials. | `cargo run --example fire_spread --features render` | yes |
| `phase_states_gui` | Ice, water and steam driven by a temperature slider. | `cargo run --example phase_states_gui --features "render experimental"` | yes |
| `trophic_predation_demo` | A predator consuming prey at a density-limited rate. | `cargo run --example trophic_predation_demo --features render` | yes |
| `sand_repose_angle` | Whether sand holds or reaches a 30 degree slope. | `cargo run --example sand_repose_angle --features render` | yes |
| `sand_collapse_settle_demo` | A column collapses, then settles and holds. | `cargo run --example sand_collapse_settle_demo --features render` | yes |
| `sand_compaction` | Friction that rises as sand is packed. | `cargo run --example sand_compaction --features render` | yes |
| `sand_water_saturation` | Water wetting a sand pile and changing its behaviour. | `cargo run --example sand_water_saturation --features render` | yes |
| `sand_ngf_collapse` | A column collapse with and without nonlocal granular fluidity. | `cargo run --example sand_ngf_collapse --features render` | yes |
| `grain_rolling_closeup` | A few grains rolling, seen close. | `cargo run --example grain_rolling_closeup --features render` | yes |
| `grain_newtons_cradle` | Newton's cradle with steel balls. | `cargo run --example grain_newtons_cradle --features render` | yes |
| `rod_blade_and_root` | Rod grass blades and a root, pushable with the cursor. | `cargo run --example rod_blade_and_root --features render` | yes |
| `fluid_pressure_projection` | Pressure projection for water at a wall. **Does not run:** it panics on the first frame (see KNOWN_LIMITATIONS.md). | `cargo run --example fluid_pressure_projection --features render` | yes |

## Explicit solver: headless

| Example | What it shows | Command | Window |
|---|---|---|---|
| `headless` | The integration API for a host program. Writes `headless_run.ndjson`. Start here. | `cargo run --example headless` | no |
| `phase_states_headless` | The ice, water, steam cycle, both directions. | `cargo run --example phase_states_headless` | no |
| `latent_heat` | Water freezing with a latent heat exchange. | `cargo run --example latent_heat` | no |
| `rod_blade_of_grass` | One rod grass blade under weight and wind. | `cargo run --example rod_blade_of_grass` | no |
| `rod_y_branch` | A branching rod settling under gravity. | `cargo run --example rod_y_branch` | no |
| `diff_neohookean_toy` | Gradient descent with the analytic stress adjoint. | `cargo run --example diff_neohookean_toy` | no |
| `stability_harness` | Each material stays finite and settles. Modes: `-- sweep`, `-- perf`, `-- scenario`. | `cargo run --example stability_harness` | no |
| `fluid_pressure_projection_parity_check` | CPU side of the CPU/GPU pressure projection comparison. | `cargo run --example fluid_pressure_projection_parity_check` | no |
| `fluid_pressure_projection_droplet_landing_check` | A droplet landing on a pool with pressure projection. | `cargo run --example fluid_pressure_projection_droplet_landing_check` | no |

## Explicit solver: measurement probes

These print numbers about cost or behaviour. Use `--release` when you quote a
timing.

| Example | What it shows | Command | Window |
|---|---|---|---|
| `cfl_margin_probe` | Cost and margin of the sound-speed step factor. | `cargo run --example cfl_margin_probe` | no |
| `cfl_impact_probe` | Where that factor breaks on a hard impact. | `cargo run --example cfl_impact_probe` | no |
| `bingham_slump_probe` | The yield stress read back from the slump scene. | `cargo run --example bingham_slump_probe` | no |
| `bingham_cost_probe` | Frame time by phase for the slump scene. | `cargo run --example bingham_cost_probe` | no |
| `corotated_cost_probe` | Frame cost of the stiff elastic scene. | `cargo run --example corotated_cost_probe` | no |
| `viscoelastic_cost_probe` | Frame cost of the damping scene. | `cargo run --example viscoelastic_cost_probe` | no |
| `mui_cost_probe` | Frame cost of the rate-dependent friction scene. | `cargo run --example mui_cost_probe` | no |
| `oedometer_cost_probe` | Cost and behaviour of the oedometer scene. | `cargo run --example oedometer_cost_probe` | no |
| `boiling_cost_probe` | Cost and rest volume of the boiling columns. | `cargo run --example boiling_cost_probe` | no |
| `cavitation_cost_probe` | Cost and pressure floor of cavitating water. | `cargo run --example cavitation_cost_probe` | no |
| `soil_horizons_cost_probe` | Affordable frame time of the soil layers scene. | `cargo run --example soil_horizons_cost_probe` | no |
| `nacc_law_probe` | What the Cam-Clay law does in the soil and permafrost scenes. | `cargo run --example nacc_law_probe` | no |

## GPU

These need a GPU. The `render` feature includes `gpu`.

| Example | What it shows | Command | Window |
|---|---|---|---|
| `basic_fluids_gpu` | Water dam break on the GPU. | `cargo run --example basic_fluids_gpu --features render` | yes |
| `basic_jellies_gpu` | Three elastic solids on the GPU. | `cargo run --example basic_jellies_gpu --features render` | yes |
| `basic_snow_gpu` | Snowballs colliding on the GPU. | `cargo run --example basic_snow_gpu --features render` | yes |
| `basic_sand_grid_gpu` | Sand with three rendering modes. | `cargo run --example basic_sand_grid_gpu --features render` | yes |
| `basic_showcase_gpu` | Sand, water and an elastic blob on the GPU. | `cargo run --example basic_showcase_gpu --features render` | yes |
| `material_sandbox_gpu` | Paint materials with the mouse. | `cargo run --example material_sandbox_gpu --features render` | yes |
| `render_physics` | Colour from absorption and blackbody emission. | `cargo run --example render_physics --features render` | yes |
| `day_night_thermal_gpu` | Ground heating and cooling over a day-night cycle. | `cargo run --example day_night_thermal_gpu --features render` | yes |
| `resource_regrowth_gpu` | A resource field consumed and regrowing. | `cargo run --example resource_regrowth_gpu --features render` | yes |
| `snake_on_terrain_gpu` | The snake on sand, on the GPU. | `cargo run --example snake_on_terrain_gpu --features render` | yes |
| `wind_around_obstacle_gpu` | Dust carried by potential flow around a cylinder. | `cargo run --example wind_around_obstacle_gpu --features render` | yes |
| `stress_realtime_scaling` | Particle count ramp until the frame rate drops. | `cargo run --example stress_realtime_scaling --features render` | yes |
| `stress_cfl_scan_50k` | About 50 000 sand particles, paced to the display. | `cargo run --example stress_cfl_scan_50k --features render` | yes |
| `render_modes_snapshot` | Renders each mode to an image file, offscreen. | `cargo run --example render_modes_snapshot --features render` | no |
| `regional_substep_feasibility_check` | Whether per-region time steps could help the dam break. | `cargo run --example regional_substep_feasibility_check --features gpu` | no |
| `fluid_pressure_projection_gpu_check` | GPU side of the pressure projection comparison. | `cargo run --example fluid_pressure_projection_gpu_check --features gpu` | no |
