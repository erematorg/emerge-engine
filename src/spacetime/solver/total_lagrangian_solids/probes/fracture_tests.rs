//! Phase-field damage on the precise path (`Simulation::
//! enable_total_lagrangian_damage`): a bar stretched by its own motion, its
//! damage solved by alternate minimisation in each piece, its crack energy
//! booked in the frame's balance.

use super::*;
use crate::matter::materials::relaxation::ViscoelasticRecord;
use crate::spacetime::total_lagrangian::hooks;
use crate::{CorotatedMaterial, FromSI, SimConfig};
use glam::IVec2;

/// A Plasticine bar (its measured relaxed moduli and density, the corotated
/// law without its relaxation branches), 16 cells by 2, in free space, given
/// a velocity growing linearly from its centre, so it stretches. Test
/// constants, not a material's: `Gc = 20 J/m^2`, `l0 = 2` cells (Plasticine
/// has no measured toughness), chosen so the stretch's tension energy is of
/// the order of `Gc / l0` and the damage grows.
///
/// Checked:
/// - no step left unconverged, and the domains and nodes the field reports
///   (cut domains, unseen nodes) as counted;
/// - the frame's balance, the crack energy included, within the ledger's
///   allowance plus round-off, every frame;
/// - crack energy stored (the damage grew), never negative;
/// - in every step, the alternations' damage-side defect decreasing (a
///   stalling staggered scheme would show here first).
#[test]
fn a_stretched_bar_books_its_crack_energy() {
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let dx = 0.01f32;
    let mut config = SimConfig::earth(64, dx, 1.0 / 60.0);
    config.gravity = Vec2::ZERO;
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2));
    let material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    let mut sim = Simulation::empty(config);
    let id = sim.register_material(Box::new(material)).0;
    let _bar = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(16, 2))
            .at(Vec2::new(32.0, 32.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    sim.step();
    let (cut, unseen) = sim
        .enable_total_lagrangian_damage(20.0, 2.0 * f64::from(dx))
        .expect("the corotated bar takes damage");
    println!("damage field: {cut} cut domains, {unseen} unseen nodes");
    // The stretch, given through the engine's kick (its work booked as the
    // external work, the step tolerance's energy scale raised with it).
    let kicks: Vec<(usize, DVec2)> = {
        let state = sim.total_lagrangian.as_ref().expect("on the path");
        let centre = state.x[..state.particles]
            .iter()
            .fold(DVec2::ZERO, |sum, q| sum + *q)
            / state.particles as f64;
        (0..state.particles)
            .map(|p| (p, DVec2::new(40.0 * (state.x[p].x - centre.x), 0.0)))
            .collect()
    };
    sim.kick_total_lagrangian_each(&kicks);
    let _ = hooks::take_damage_defects();
    let mut allowed = 0.0;
    let mut stalled = 0;
    for frame in 1..=4 {
        sim.step();
        let f = sim.total_lagrangian_frame().expect("on the path");
        allowed += f.ledger_allowance();
        let round_off = 64.0
            * f64::EPSILON
            * (f.parts.iter().map(|e| e.abs()).sum::<f64>() + f.heat.abs() + f.start_energy.abs());
        let defects = hooks::take_damage_defects();
        let refusals = hooks::take_damage_refusals();
        println!(
            "frame {frame}: damage refusals (bound, cap, solver) {refusals:?}, at floor {}",
            sim.total_lagrangian_frame().map_or(0, |f| f.at_floor)
        );
        // Each step's sequence starts at its second alternation (1-based 2).
        let mut previous: Option<f64> = None;
        for (alternation, defect) in &defects {
            if *alternation == 2 {
                previous = None;
            }
            if let Some(p) = previous
                && defect.abs() > p.abs()
            {
                stalled += 1;
            }
            previous = Some(*defect);
        }
        let balance = f.balance;
        println!(
            "frame {frame}: balance {:+.3e} (allowed {:.3e}), crack total {:.3e}, unconverged {}, steps {} rejected {}, defects {:?}",
            balance,
            allowed + round_off,
            f.crack_total,
            f.unconverged,
            f.steps,
            f.rejected,
            defects
        );
        assert!(f.crack_total >= 0.0, "frame {frame}: negative crack energy");
        assert!(
            balance.abs() <= allowed + round_off,
            "frame {frame}: balance {:e} beyond {:e}",
            balance,
            allowed + round_off
        );
    }
    let f = sim.total_lagrangian_frame().expect("on the path");
    assert_eq!(f.unconverged, 0, "unconverged steps");
    assert!(f.crack_total > 0.0, "the stretch stored crack energy");
    assert_eq!(stalled, 0, "alternations whose defect grew");
}
