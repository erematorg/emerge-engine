//! A muscle fiber carried by any solid law (`MaterialModel::muscle`): the
//! same activated block, free of gravity and walls, on each law the path
//! runs. The fiber's stress adds to the law's own, so every law must
//! shorten the block along the fiber, keep its momentum, and book the
//! fiber's work in the energy balance.

use super::*;
use crate::materials::physical_props::Elastic as ElasticProps;
use crate::matter::materials::solid::hill_muscle::HillMuscle;
use crate::{CorotatedMaterial, FromSI, MaterialModel, NeoHookeanMaterial, SimConfig};
use glam::IVec2;

/// A test record, the check being the mechanics, not the muscle: a
/// maximal isometric stress of the order of vertebrate skeletal muscle and
/// Millard et al.'s default time constants (`hill_muscle` module doc).
fn test_muscle() -> HillMuscle {
    HillMuscle::new(3.0e5, 0.010, 0.040, 0.0)
}

/// The block's extent along x, cells.
fn extent_x(sim: &Simulation) -> f32 {
    let xs = sim.particles().x.iter().map(|x| x.x);
    let (lo, hi) = xs.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| {
        (lo.min(x), hi.max(x))
    });
    hi - lo
}

fn activated_block(material: Box<dyn MaterialModel>, props: &ElasticProps) -> Simulation {
    let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    config.gravity = Vec2::ZERO;
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2));
    let mut sim = Simulation::empty(config);
    let id = sim.register_material(material).0;
    let _block = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(8, 4))
            .at(Vec2::new(20.0, 20.0))
            .spacing(0.5)
            .material(id)
            .mass_from(props, &config),
    );
    let particles = sim.particles_mut();
    for p in 0..particles.len() {
        particles.activation[p] = 0.5;
        particles.activation_dir[p] = Vec2::X;
    }
    sim
}

#[test]
fn a_muscle_on_any_law_shortens_the_block_and_books_its_work() {
    let props = ElasticProps::ILLUSTRATIVE;
    let config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    let laws: [(&str, Box<dyn MaterialModel>); 2] = [
        (
            "corotated",
            Box::new(CorotatedMaterial {
                muscle: Some(test_muscle()),
                ..CorotatedMaterial::from_physical(&props, &config)
            }),
        ),
        (
            "neo-Hookean",
            Box::new(NeoHookeanMaterial {
                muscle: Some(test_muscle()),
                ..NeoHookeanMaterial::from_physical(&props, &config)
            }),
        ),
    ];
    for (name, material) in laws {
        let mut sim = activated_block(material, &props);
        let start = extent_x(&sim);
        let (mut worst, mut bound) = (0.0_f64, 0.0_f64);
        let mut active_total = 0.0;
        let mut momentum = DVec2::ZERO;
        for _ in 0..12 {
            sim.step();
            let f = sim.total_lagrangian_frame().expect("on the path");
            worst = worst.max(f.balance.abs());
            bound += f.residual_work + f.contact_work_bound;
            active_total = f.active_total;
            momentum = f.momentum;
        }
        let end = extent_x(&sim);
        assert!(
            end < start,
            "{name}: the fiber shortens the block, {start} -> {end} cells"
        );
        assert!(active_total != 0.0, "{name}: the fiber's work is booked");
        assert!(
            worst <= bound,
            "{name}: |balance| {worst:.3e} within the step's own bound {bound:.3e}"
        );
        assert!(
            momentum.length() <= 1e-9,
            "{name}: internal forces keep the momentum, got {momentum}"
        );
    }
}

/// Without gravity or muscle, a body at rest and unstrained has no energy
/// at all: the path steps it (nothing moves), and once flicked from outside
/// the kick's own energy gives the step its scale.
#[test]
fn a_body_at_rest_without_gravity_steps_and_steps_once_flicked() {
    let props = ElasticProps::ILLUSTRATIVE;
    let config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    let mut sim = activated_block(
        Box::new(NeoHookeanMaterial::from_physical(&props, &config)),
        &props,
    );
    for p in 0..sim.particles().len() {
        sim.particles_mut().activation[p] = 0.0;
    }
    let start: Vec<Vec2> = sim.particles().x.clone();
    for _ in 0..3 {
        sim.step();
    }
    assert_eq!(sim.particles().x, start, "nothing acts, nothing moves");
    let all: Vec<usize> = (0..sim.particles().len()).collect();
    sim.kick_total_lagrangian_particles(&all[..all.len() / 2], DVec2::new(0.1, 0.0));
    // The balance is counted from the start: it is held to the solves'
    // bounds accumulated over the frames, plus the round-off of the
    // energy's sums (`n eps` times their terms' sizes, the frame ledger's
    // own form).
    let count = sim.particles().len() as f64;
    let mut allowed = 0.0f64;
    for _ in 0..3 {
        sim.step();
        let f = sim.total_lagrangian_frame().expect("on the path");
        allowed += f.residual_work + f.contact_work_bound;
        let round_off = count
            * f64::EPSILON
            * (f.parts.iter().map(|e| e.abs()).sum::<f64>() + f.heat.abs() + f.start_energy.abs());
        assert!(
            f.balance.abs() <= allowed + round_off,
            "the kick's work is booked: balance {:.3e} beyond {:.3e} (solves) plus {:.3e} (sums)",
            f.balance,
            allowed,
            round_off
        );
    }
    assert!(sim.particles().x != start, "the flicked body moves");
}
