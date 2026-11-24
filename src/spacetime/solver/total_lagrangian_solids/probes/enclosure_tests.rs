//! An enclosed fluid on the total Lagrangian path (`Simulation::
//! add_total_lagrangian_enclosure`): a block whose muscle fiber pulls along
//! x, free of gravity and walls, its outermost ring of particles holding an
//! enclosed area. A mechanics test of the constraint, not a scene: the
//! fluid's polygon runs through the solid's own particles.
//!
//! Without the fluid the fiber shrinks the block's area; with it the area
//! stays within the step's tolerance, the block bulges across the fiber
//! instead, a positive pressure appears by itself, the momentum is kept and
//! the energy ledger closes within its bound.

use super::*;
use crate::materials::physical_props::Elastic as ElasticProps;
use crate::matter::materials::solid::hill_muscle::HillMuscle;
use crate::{FromSI, NeoHookeanMaterial, SimConfig};
use glam::IVec2;

/// The block's outermost ring of particles, counter-clockwise: those on
/// its lattice's first or last row or column, by angle about its centroid.
fn ring(sim: &Simulation) -> Vec<usize> {
    let x = &sim.particles().x;
    let (lo, hi) = x.iter().fold(
        (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(*p), hi.max(*p)),
    );
    let centre = 0.5 * (lo + hi);
    let edge = |a: f32, b: f32| (a - b).abs() < 1e-4;
    let mut ring: Vec<usize> = (0..x.len())
        .filter(|&p| {
            edge(x[p].x, lo.x) || edge(x[p].x, hi.x) || edge(x[p].y, lo.y) || edge(x[p].y, hi.y)
        })
        .collect();
    ring.sort_by(|&a, &b| {
        let angle = |p: usize| (x[p].y - centre.y).atan2(x[p].x - centre.x);
        angle(a).total_cmp(&angle(b))
    });
    ring
}

/// The block's extents along x and y, cells.
fn extents(sim: &Simulation) -> Vec2 {
    let x = &sim.particles().x;
    let (lo, hi) = x.iter().fold(
        (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(*p), hi.max(*p)),
    );
    hi - lo
}

/// The activated block, with or without the enclosed fluid (water's
/// density, 1000 kg/m^3, the order of a coelomic fluid's).
fn block(enclosed: bool) -> Simulation {
    let props = ElasticProps::ILLUSTRATIVE;
    let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    config.gravity = Vec2::ZERO;
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2));
    let mut sim = Simulation::empty(config);
    let id = sim
        .register_material(Box::new(NeoHookeanMaterial {
            muscle: Some(HillMuscle::new(3.0e5, 0.010, 0.040, 0.0)),
            ..NeoHookeanMaterial::from_physical(&props, &config)
        }))
        .0;
    let _block = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(8, 4))
            .at(Vec2::new(20.0, 20.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&props, &config),
    );
    let particles = sim.particles_mut();
    for p in 0..particles.len() {
        particles.activation[p] = 0.5;
        particles.activation_dir[p] = Vec2::X;
    }
    if enclosed {
        let points = ring(&sim);
        sim.add_total_lagrangian_enclosure(points, 1000.0);
    }
    sim
}

#[test]
fn an_enclosed_fluid_holds_its_area_against_a_muscle() {
    let mut free = block(false);
    let mut held = block(true);
    let start = extents(&held);
    let area_of = |sim: &Simulation, points: &[usize]| -> f64 {
        let x = &sim.particles().x;
        crate::spacetime::total_lagrangian::polygon_area(points, |p| {
            DVec2::new(f64::from(x[p].x), f64::from(x[p].y))
        })
    };
    let points = ring(&free);
    let free_start = area_of(&free, &points);
    let (mut worst, mut bound) = (0.0_f64, 0.0_f64);
    let mut momentum = DVec2::ZERO;
    for _ in 0..12 {
        free.step();
        held.step();
        let f = held.total_lagrangian_frame().expect("on the path");
        worst = worst.max(f.balance.abs());
        bound += f.residual_work + f.contact_work_bound;
        momentum = f.momentum;
    }
    let free_strain = area_of(&free, &points) / free_start - 1.0;
    let held_strain = held.total_lagrangian_enclosure_strains()[0];
    let pressure = held.total_lagrangian_enclosure_pressures()[0];
    let end = extents(&held);
    println!(
        "area strain: free {free_strain:+.3e}, held {held_strain:+.3e}; pressure {pressure:.4e} Pa; extents {start} -> {end}; |balance| {worst:.3e} (bound {bound:.3e})"
    );
    assert!(
        free_strain < -1e-4,
        "the fiber alone shrinks the area: {free_strain:e}"
    );
    assert!(
        held_strain.abs() < 1e-2 * free_strain.abs(),
        "the fluid holds the area: held {held_strain:e} against free {free_strain:e}"
    );
    assert!(
        pressure > 0.0,
        "the squeezed fluid pushes back: {pressure:e} Pa"
    );
    assert!(
        end.x < start.x && end.y > start.y,
        "it bulges across the fiber: {start} -> {end}"
    );
    assert!(
        worst <= bound,
        "|balance| {worst:.3e} within its bound {bound:.3e}"
    );
    assert!(
        momentum.length() <= 1e-9,
        "the momentum is kept: {momentum}"
    );
}

/// Count-only: the exact Jacobian's products against the step's on the
/// enclosed block (`EMERGE_PROBE_EXACT_CHECK`): the enclosure's push
/// derivative assembled exactly.
#[test]
#[ignore = "probe: run with EMERGE_PROBE_EXACT_CHECK=1 --ignored --nocapture"]
fn probe_enclosure_exact_jacobian() {
    use crate::spacetime::total_lagrangian::hooks;
    let mut held = block(true);
    let _ = hooks::take_exact_gaps();
    for frame in 1..=12 {
        held.step();
        let (compared, unassembled, gap) = hooks::take_exact_gaps();
        let (built, fallen) = hooks::take_exact_factors();
        println!(
            "enclosure frame {frame}: products compared {compared}, unassembled {unassembled}, largest relative gap {gap:.3e}; exact factors built {built}, fell back {fallen}"
        );
    }
}
