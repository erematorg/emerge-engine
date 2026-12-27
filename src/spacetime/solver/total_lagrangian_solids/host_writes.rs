//! What a host writes into the particles while the total Lagrangian path runs.
//! The path holds the bodies' state itself, in `f64`, and the particles' arrays
//! are its output, written at the end of each frame: a change made from
//! outside in between would be lost, so it is refused at the next frame.
//! (Reading the arrays back instead would round the state to `f32` each frame,
//! an energy nobody booked.) Nothing is compared unless a call that can write
//! the particles or the materials was made since the last frame.

use std::collections::BTreeMap;

use glam::{Mat2, Vec2};

use super::TotalLagrangianState;
use crate::particle::Particles;
use crate::spacetime::solver::Simulation;
use crate::spacetime::solver::grid_units::GridUnits;
use crate::spacetime::total_lagrangian::Elastic;

/// What the path records at its first frame to tell a host's write from its
/// own state.
#[derive(Clone, Default)]
pub(super) struct HostGuard {
    /// Such a call was made since the last frame.
    pub(super) written: bool,
    /// The scene's units, the state being in SI.
    units: Option<GridUnits>,
    /// The particles as the path read them.
    first: Particles,
    /// Each material's law then.
    laws: BTreeMap<u32, Elastic>,
}

/// What a frame writes into one particle, in grid units.
pub(super) struct Written {
    pub(super) x: Vec2,
    pub(super) position_residual: Vec2,
    pub(super) v: Vec2,
    pub(super) velocity_gradient: Mat2,
    pub(super) deformation_gradient: Mat2,
    pub(super) volume: f32,
    /// `None` for an element with no positive area: the density is left as it
    /// was.
    pub(super) density: Option<f32>,
}

/// Particle `p`'s copy of the path's state.
pub(super) fn written_particle(
    units: &GridUnits,
    state: &TotalLagrangianState,
    p: usize,
) -> Written {
    let f = state.f[p];
    let volume = state.v0[p] * f.determinant();
    Written {
        x: units.position_to_grid(state.x[p]),
        position_residual: Vec2::ZERO,
        v: units.velocity_to_grid(state.v[p]),
        velocity_gradient: Mat2::ZERO,
        deformation_gradient: f.as_mat2(),
        volume: units.area_to_grid(volume),
        density: (volume > 0.0).then(|| units.density_to_grid(state.mass[p] / volume)),
    }
}

/// Added to the refusal of the fields a phase transition restarts.
const RESTARTS: &str = "(phase_transition restarts a particle's strain, which the path holds: to change only its surface, write material_id)";

impl Simulation {
    /// A call that can write the particles or the materials was made: the next
    /// frame compares them with the path's state.
    pub(crate) const fn note_host_write(&mut self) {
        if let Some(state) = &mut self.total_lagrangian {
            state.host.written = true;
        }
    }

    pub(super) fn total_lagrangian_host_guard(&self) -> HostGuard {
        let mut laws = BTreeMap::new();
        for &id in &self.particles.material_id {
            laws.entry(id)
                .or_insert_with(|| self.total_lagrangian_material(id));
        }
        HostGuard {
            written: false,
            units: Some(GridUnits::of(&self.config)),
            first: self.particles.clone(),
            laws,
        }
    }

    /// Particle `p`'s reference area, m^2: its mass over its material's
    /// density, `V0 = m / rho` (what the particle stands for), not the
    /// explicit path's packing estimate: that one grows up to 2.56 times the
    /// lattice area on a body's free surface, and a thin body's stiffness with
    /// it (measured: a 2-cell-thick bar's mean 0.36 cell^2 against its lattice
    /// 0.25, its first mode 18 percent above `pi c / L`; issue #41). A
    /// material built from grid units declares no density:
    /// `SimConfig::grid_density` then.
    pub(super) fn total_lagrangian_reference_area(&self, units: &GridUnits, p: usize) -> f64 {
        let density = self
            .materials
            .get(self.particles.material_id[p])
            .rest_density()
            .unwrap_or(self.config.grid_density);
        units.area(self.particles.mass[p] / density)
    }

    /// Panics on a change the path would lose, naming the particle and the
    /// field. The one place where the fields of `Particles` are sorted by what
    /// a write into them does on this path.
    pub(super) fn assert_total_lagrangian_unwritten(&self, state: &TotalLagrangianState) {
        let units = GridUnits::of(&self.config);
        assert!(
            state.host.units.is_none_or(|first| first == units),
            "the total Lagrangian path does not support a change of dx_meters or of the mass unit after its first frame"
        );
        // A changed count has its own message (`step_total_lagrangian_solids`).
        if !state.host.written || state.particles != self.particles.len() {
            return;
        }
        // Every field named, no `..`: a field added to `Particles` does not
        // compile until it is sorted here.
        let Particles {
            // Held by the path and written back each frame: refused.
            x,
            position_residual,
            v,
            velocity_gradient,
            deformation_gradient,
            volume,
            density,
            // Fixed at the first frame: refused. The material's law and rest
            // density are fixed too; its surface, muscle and heat capacity are
            // read each frame.
            mass,
            material_id,
            // Stepped by the explicit path's laws for the materials carried
            // here, which keeps its own or none: refused.
            initial_volume,
            hardening_scale,
            friction_hardening,
            // Read each frame: a write acts (the heat adds to temperature).
            temperature: _,
            activation: _,
            activation_dir: _,
            // Refused at every frame (`assert_total_lagrangian_supported`);
            // internal_pressure only for a material that would read it.
            contact_group: _,
            pinned: _,
            internal_pressure: _,
            // Set by sleep_tag and wake_tag alone, which refuse on this path.
            sleeping: _,
            // A label: a call that takes a tag reads it as it is, the bodies
            // stay as they were spawned.
            user_tag: _,
            // No law of a material carried here reads these on either path:
            // the value written is kept.
            temperature_residual: _,
            plastic_volume_ratio: _,
            log_volume_strain: _,
            eps_pl_vol_pradhana: _,
            scalar_field: _,
            muscle_group_id: _,
        } = &self.particles;
        let first = &state.host.first;
        let pair = |a: Vec2| a.to_array().map(f32::to_bits);
        let four = |a: Mat2| a.to_cols_array().map(f32::to_bits);
        let mut laws = BTreeMap::new();
        for p in 0..state.particles {
            let id = material_id[p];
            let law = *laws
                .entry(id)
                .or_insert_with(|| self.total_lagrangian_material(id));
            assert!(
                state.host.laws.get(&first.material_id[p]) == Some(&law),
                "particle {p}: its material's law was changed (material_id, phase_transition or set_material), and the path reads each law at its first frame; only a change to a material with the same law is supported"
            );
            let now = written_particle(&units, state, p);
            let moved = "no call moves a particle after the first frame";
            let follows = "it follows from the mass and the deformation gradient";
            let own = "the path keeps its own plastic state";
            // Per field: unchanged, what to do instead, and whether a phase
            // transition writes it.
            let fields = [
                ("x", pair(x[p]) == pair(now.x), moved, false),
                (
                    "v",
                    pair(v[p]) == pair(now.v),
                    "use kick_total_lagrangian_each (a velocity change per particle, in m/s)",
                    false,
                ),
                (
                    "deformation_gradient",
                    four(deformation_gradient[p]) == four(now.deformation_gradient),
                    "no call changes it",
                    true,
                ),
                (
                    "velocity_gradient",
                    four(velocity_gradient[p]) == four(now.velocity_gradient),
                    "the path keeps none",
                    false,
                ),
                (
                    "position_residual",
                    pair(position_residual[p]) == pair(now.position_residual),
                    "the path keeps none",
                    false,
                ),
                (
                    "mass",
                    mass[p].to_bits() == first.mass[p].to_bits(),
                    "it is fixed at the first frame",
                    false,
                ),
                (
                    "initial_volume",
                    initial_volume[p].to_bits() == first.initial_volume[p].to_bits(),
                    "the path takes its reference area from the mass and the rest density",
                    true,
                ),
                (
                    "volume",
                    volume[p].to_bits() == now.volume.to_bits(),
                    follows,
                    true,
                ),
                (
                    "density",
                    now.density
                        .is_none_or(|d| density[p].to_bits() == d.to_bits()),
                    follows,
                    true,
                ),
                (
                    "hardening_scale",
                    hardening_scale[p].to_bits() == first.hardening_scale[p].to_bits(),
                    own,
                    false,
                ),
                (
                    "friction_hardening",
                    friction_hardening[p].to_bits() == first.friction_hardening[p].to_bits(),
                    own,
                    false,
                ),
            ];
            if let Some((field, _, instead, restarted)) = fields.into_iter().find(|f| !f.1) {
                let hint = if restarted { RESTARTS } else { "" };
                panic!(
                    "particle {p}: {field} was changed from outside, and the total Lagrangian path would lose it; {instead} {hint}"
                );
            }
            assert!(
                self.total_lagrangian_reference_area(&units, p).to_bits() == state.v0[p].to_bits(),
                "particle {p}: its material's rest density was changed (material_id or set_material), and the path fixes each reference area at its first frame"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::materials::physical_props::Elastic as ElasticProps;
    use crate::matter::materials::solid::hill_muscle::HillMuscle;
    use crate::spacetime::solver::Simulation;
    use crate::{
        CorotatedMaterial, FromSI, NeoHookeanMaterial, SimConfig, SpawnRegion,
        TotalLagrangianConfig,
    };
    use glam::{DVec2, IVec2, Mat2, Vec2};

    const PROPS: ElasticProps = ElasticProps {
        e_pa: 1.0e5,
        nu: 0.3,
        rho_kg_m3: 1000.0,
    };

    fn config() -> SimConfig {
        SimConfig::earth(26, 0.01, 1.0 / 60.0)
            .with_total_lagrangian(TotalLagrangianConfig::new(1e-2))
    }

    fn corotated(e_pa: f32, rho_kg_m3: f32) -> Box<CorotatedMaterial> {
        let props = ElasticProps {
            e_pa,
            rho_kg_m3,
            ..PROPS
        };
        Box::new(CorotatedMaterial::from_physical(&props, &config()))
    }

    fn block(config: &SimConfig, id: u32) -> SpawnRegion {
        SpawnRegion::for_sim(config)
            .box_of(IVec2::splat(4))
            .at(Vec2::splat(13.0))
            .spacing(0.5)
            .material(id)
    }

    /// A 4 x 4 cell square in free flight, squeezed by `stretch`, one frame
    /// taken; and its material and its tag.
    fn square_of(config: SimConfig, stretch: f32) -> (Simulation, u32, u32) {
        let mut sim = Simulation::empty(config);
        let id = sim.register_material(corotated(PROPS.e_pa, 1000.0)).0;
        let mut spawn = block(&config, id);
        spawn.initial_deformation_gradient = Mat2::from_diagonal(Vec2::splat(stretch));
        let tag = sim.add_body(spawn);
        sim.step();
        (sim, id, tag)
    }

    fn square() -> (Simulation, u32, u32) {
        square_of(config(), 1.0)
    }

    fn step_after(write: impl FnOnce(&mut Simulation, u32)) {
        let (mut sim, id, _) = square();
        write(&mut sim, id);
        sim.step();
    }

    #[test]
    #[should_panic(expected = "particle 3: x was changed")]
    fn a_written_position_is_refused() {
        step_after(|sim, _| sim.particles_mut().x[3].y += 0.1);
    }

    #[test]
    #[should_panic(expected = "use kick_total_lagrangian_each")]
    fn a_written_velocity_is_refused() {
        step_after(|sim, _| sim.particles_mut().v[3].x += 1.0);
    }

    #[test]
    #[should_panic(expected = "particle 3: deformation_gradient was changed")]
    fn a_written_deformation_gradient_is_refused() {
        step_after(|sim, _| sim.particles_mut().deformation_gradient[3] = Mat2::IDENTITY * 1.1);
    }

    #[test]
    #[should_panic(expected = "particle 3: velocity_gradient was changed")]
    fn a_written_velocity_gradient_is_refused() {
        step_after(|sim, _| sim.particles_mut().velocity_gradient[3] = Mat2::IDENTITY);
    }

    #[test]
    #[should_panic(expected = "particle 3: position_residual was changed")]
    fn a_written_position_residual_is_refused() {
        step_after(|sim, _| sim.particles_mut().position_residual[3] = Vec2::splat(1.0e-7));
    }

    #[test]
    #[should_panic(expected = "particle 3: mass was changed")]
    fn a_written_mass_is_refused() {
        step_after(|sim, _| sim.particles_mut().mass[3] *= 2.0);
    }

    #[test]
    #[should_panic(expected = "particle 3: initial_volume was changed")]
    fn a_written_initial_volume_is_refused() {
        step_after(|sim, _| sim.particles_mut().initial_volume[3] *= 2.0);
    }

    #[test]
    #[should_panic(expected = "particle 3: volume was changed")]
    fn a_written_volume_is_refused() {
        step_after(|sim, _| sim.particles_mut().volume[3] *= 2.0);
    }

    #[test]
    #[should_panic(expected = "particle 3: density was changed")]
    fn a_written_density_is_refused() {
        step_after(|sim, _| sim.particles_mut().density[3] *= 2.0);
    }

    #[test]
    #[should_panic(expected = "particle 3: hardening_scale was changed")]
    fn a_written_hardening_scale_is_refused() {
        step_after(|sim, _| sim.particles_mut().hardening_scale[3] = 2.0);
    }

    #[test]
    #[should_panic(expected = "particle 3: friction_hardening was changed")]
    fn a_written_friction_hardening_is_refused() {
        step_after(|sim, _| sim.particles_mut().friction_hardening[3] = 0.1);
    }

    #[test]
    #[should_panic(expected = "its material's law was changed")]
    fn a_written_material_of_another_law_is_refused() {
        step_after(|sim, _| {
            let softer = sim.register_material(corotated(5.0e4, 1000.0)).0;
            sim.particles_mut().material_id[3] = softer;
        });
    }

    #[test]
    #[should_panic(expected = "its material's law was changed")]
    fn a_transition_to_another_law_is_refused() {
        step_after(|sim, _| {
            let softer = sim.register_material(corotated(5.0e4, 1000.0)).0;
            sim.phase_transition(|_| true, softer);
        });
    }

    #[test]
    #[should_panic(expected = "write material_id")]
    fn a_transition_that_would_restart_the_strain_is_refused() {
        let (mut sim, _, _) = square_of(config(), 0.95);
        let same = sim.register_material(corotated(PROPS.e_pa, 1000.0)).0;
        sim.phase_transition(|_| true, same);
        sim.step();
    }

    #[test]
    #[should_panic(expected = "its material's law was changed")]
    fn a_replaced_material_is_refused() {
        step_after(|sim, id| sim.set_material(id, corotated(5.0e4, 1000.0)));
    }

    #[test]
    #[should_panic(expected = "rest density was changed")]
    fn a_replaced_rest_density_is_refused() {
        step_after(|sim, id| sim.set_material(id, corotated(PROPS.e_pa, 2000.0)));
    }

    #[test]
    #[should_panic(expected = "its material's law was changed")]
    fn a_replaced_default_material_is_refused() {
        let config = config();
        let mut sim = Simulation::empty(config);
        sim.set_default_material(corotated(PROPS.e_pa, 1000.0));
        let _ = sim.add_body(block(&config, 0));
        sim.step();
        sim.set_default_material(corotated(5.0e4, 1000.0));
        sim.step();
    }

    #[test]
    #[should_panic(expected = "its material's law was changed")]
    fn materials_assigned_by_position_are_refused() {
        step_after(|sim, _| {
            let softer = sim.register_material(corotated(5.0e4, 1000.0)).0;
            sim.assign_particle_materials_by_position(|_| softer);
        });
    }

    #[test]
    #[should_panic(expected = "particle 0: volume was changed")]
    fn recomputed_volumes_are_refused() {
        let (mut sim, _, _) = square_of(config(), 0.95);
        sim.recompute_initial_volumes();
        sim.step();
    }

    #[test]
    #[should_panic(expected = "change of dx_meters")]
    fn a_change_of_cell_size_is_refused() {
        step_after(|sim, _| sim.config_mut().dx_meters *= 2.0);
    }

    #[test]
    #[should_panic(expected = "sleep_tag is not supported on the precise path")]
    fn sleeping_is_refused() {
        step_after(|sim, _| sim.sleep_tag(1));
    }

    #[test]
    #[should_panic(expected = "wake_tag is not supported on the precise path")]
    fn waking_is_refused() {
        step_after(|sim, _| sim.wake_tag(1));
    }

    #[test]
    #[should_panic(expected = "retain_particles is not supported")]
    fn retaining_a_part_is_refused() {
        step_after(|sim, _| sim.retain_particles(|p| p.x.x < 13.0));
    }

    #[test]
    #[should_panic(expected = "split_particles is not supported")]
    fn splitting_is_refused() {
        step_after(|sim, _| sim.split_particles(|_| true, 0.1));
    }

    #[test]
    #[should_panic(expected = "use kick_total_lagrangian_each")]
    fn a_kick_does_not_hide_an_earlier_write() {
        step_after(|sim, _| {
            sim.particles_mut().v[3].x += 1.0;
            sim.kick_total_lagrangian_each(&[(3, DVec2::new(0.1, 0.0))]);
        });
    }

    #[test]
    #[should_panic(expected = "use kick_total_lagrangian_each")]
    fn a_write_after_settling_is_refused() {
        let config = config();
        let mut sim = Simulation::empty(config);
        let id = sim.register_material(corotated(PROPS.e_pa, 1000.0)).0;
        let floor = config.boundary_thickness as f32;
        let _ = sim.add_body(block(&config, id).at(Vec2::new(13.0, floor + 2.0)));
        sim.settle_total_lagrangian_at_rest().expect("settles");
        sim.particles_mut().v[3].x += 1.0;
        sim.step();
    }

    /// Every public call that writes without being refused at once leaves the
    /// next frame to compare.
    #[test]
    fn each_public_write_is_marked() {
        let (mut sim, id, tag) = square();
        let writes: [fn(&mut Simulation, u32, u32); 11] = [
            |sim, _, _| {
                let _ = sim.particles_mut();
            },
            |sim, id, _| sim.phase_transition(|_| false, id),
            |sim, _, _| sim.settle_hydrostatic(),
            |sim, _, _| sim.recompute_initial_volumes(),
            |sim, _, _| sim.reinit_all_particle_state(),
            |sim, _, _| {
                let _ = sim.register_material(corotated(PROPS.e_pa, 1000.0));
            },
            |sim, _, _| sim.set_default_material(corotated(PROPS.e_pa, 1000.0)),
            |sim, id, _| sim.set_material(id, corotated(PROPS.e_pa, 1000.0)),
            |sim, _, tag| sim.set_group_activation(tag, 0.0),
            |sim, _, tag| sim.set_group_activation_fn(tag, |_| 0.0),
            |sim, _, tag| sim.set_group_temperature(tag, 300.0),
        ];
        let written = |sim: &Simulation| sim.total_lagrangian.as_ref().expect("on").host.written;
        for (k, write) in writes.into_iter().enumerate() {
            write(&mut sim, id, tag);
            assert!(written(&sim), "write {k} is not marked");
            sim.step();
            assert!(!written(&sim));
        }
        sim.set_group_contact_group(tag, 0);
        assert!(written(&sim));
    }

    #[test]
    fn fields_no_law_here_reads_and_a_change_of_surface_pass() {
        let (mut sim, _, _) = square_of(config(), 0.95);
        let same = sim.register_material(corotated(PROPS.e_pa, 1000.0)).0;
        let particles = sim.particles_mut();
        particles.material_id[3] = same;
        particles.user_tag[3] = 7;
        particles.temperature_residual[3] = 1.0e-6;
        particles.plastic_volume_ratio[3] = 0.9;
        particles.log_volume_strain[3] = 0.1;
        particles.eps_pl_vol_pradhana[3] = 0.1;
        particles.scalar_field[3] = 0.5;
        particles.muscle_group_id[3] = 2;
        sim.step();
        assert_eq!(sim.particles().material_id[3], same);
        assert_eq!(sim.particles().scalar_field[3], 0.5);
    }

    #[test]
    fn a_written_temperature_and_activation_act() {
        let config = config();
        let muscle = NeoHookeanMaterial {
            muscle: Some(HillMuscle::new(3.0e4, 0.010, 0.040, 0.0)),
            ..NeoHookeanMaterial::from_physical(&PROPS, &config)
        };
        let mut sim = Simulation::empty(config);
        let id = sim.register_material(Box::new(muscle)).0;
        let tag = sim.add_body(block(&config, id));
        sim.step();
        sim.set_group_temperature(tag, 300.0);
        let particles = sim.particles_mut();
        particles.activation.fill(0.5);
        particles.activation_dir.fill(Vec2::X);
        sim.step();
        assert!(sim.total_lagrangian_frame().expect("on").active_work != 0.0);
        assert!(sim.particles().temperature.iter().all(|&t| t >= 300.0));
    }

    /// The good way: a kick adds its impulse to the momentum and its work to
    /// the energy, both booked, and passes beside the writes that act.
    #[test]
    fn a_kick_between_two_frames_is_booked() {
        let (mut sim, _, _) = square();
        // Momentum, kinetic energy, work put in from outside, and particle 3's
        // mass and the body's, read on the path's own state.
        let books = |sim: &Simulation| {
            let state = sim.total_lagrangian.as_ref().expect("on");
            let n = state.particles;
            let momentum = (0..n).fold(DVec2::ZERO, |s, p| s + state.mass[p] * state.v[p]);
            let kinetic: f64 = (0..n)
                .map(|p| 0.5 * state.mass[p] * state.v[p].length_squared())
                .sum();
            let body: f64 = state.mass[..n].iter().sum();
            (
                momentum,
                kinetic,
                state.external_work,
                (state.mass[3], body),
            )
        };
        let (p0, k0, w0, (m3, body)) = books(&sim);
        let before = sim.particles().v[3];
        sim.particles_mut().temperature[0] = 300.0;
        let dv = DVec2::new(0.1, 0.0);
        sim.kick_total_lagrangian_each(&[(3, dv)]);
        let (p1, k1, w1, _) = books(&sim);
        let impulse = m3 * dv;
        assert!((p1 - p0 - impulse).length() <= 1.0e-10 * impulse.length());
        assert!(w1 > w0 && ((k1 - k0) - (w1 - w0)).abs() <= 1.0e-9 * (w1 - w0));
        assert!(sim.particles().v[3] != before);
        sim.particles_mut().temperature[0] = 301.0;
        sim.step();
        let frame = sim.total_lagrangian_frame().expect("on");
        assert_eq!(frame.external_total, w1);
        let fall = sim.total_lagrangian_gravity() * f64::from(sim.config().dt);
        let expected = p1 + body * fall;
        assert!((frame.momentum - expected).length() <= 1.0e-4 * impulse.length());
    }
}
