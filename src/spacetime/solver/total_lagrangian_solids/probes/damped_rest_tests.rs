//! Damped modal rest (`rest`, with relaxation branches): the Plasticine
//! record on a block small enough to rest inside its linear limit, the ordinary
//! 8 by 4 cell block, which rests beyond it (the record's range is reported, the gate is
//! the linear model's error), and a slab set down by the step, whose ringing
//! the rest turns into heat once its modes have decayed
//! (`TotalLagrangianConfig::rest_dissipation`).
//!
//! The 1 cm block is a test geometry kept from before the gate was the
//! linearisation's: a block of ordinary size at rest under its own weight is
//! beyond the record's measured range (4 cm: a static strain of 3.7e-5
//! against 1e-5), a declared gap of the record whose removal needs a loss
//! factor measured under static prestrain.

use super::rest::DampedModes;
use super::*;
use crate::matter::materials::relaxation::ViscoelasticRecord;
use crate::{CorotatedMaterial, FromSI, SimConfig};
use glam::IVec2;

/// How a test's body comes to the state its measurement starts from. The
/// list is open: a body arriving tilted, on a slope, in a hole, having passed
/// through or dropped from a height are further starts, not built yet
/// (registered with the existing ones).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Start {
    /// At rest under its weight, from the static equilibrium
    /// (`settle_total_lagrangian_at_rest`): a block that has been resting.
    Settled,
    /// Placed touching the floor unstrained, then released and stepped
    /// until it holds a contact: a block set down abruptly, its release
    /// transient included.
    SpawnDrop,
}

/// The starts every damped-rest gate runs from.
const STARTS: [Start; 2] = [Start::Settled, Start::SpawnDrop];

/// A Plasticine block `height` cells high (16 cells wide), cell `dx`, on
/// the floor, brought to its start (`Start`), then placed at its resting
/// compression (`rest::Rest::settle`) with `kick` of the loaded mode's offset
/// as its rate; modal rest on or off.
fn settled_plasticine(
    dx: f32,
    height: i32,
    kick: f64,
    (modal, start): (bool, Start),
) -> Simulation {
    settled_plasticine_at(dx, height, kick, (modal, 1e-2), start)
}

/// The same at step tolerance `tolerance`.
fn settled_plasticine_at(
    dx: f32,
    height: i32,
    kick: f64,
    (modal, tolerance): (bool, f64),
    start: Start,
) -> Simulation {
    settled_on(dx, height, kick, (modal, tolerance), 0.0, start).unwrap_or_else(|beyond| {
        panic!("the block ({start:?}) does not start a rest (beyond the limit: {beyond})")
    })
}

/// The same on walls of Coulomb friction `friction` (none at 0), or why its
/// rest did not start: `true` beyond the record's limit, `false` a held
/// multiplier outside its bounds. Two measurements; the settle between them
/// is a placement, not part of either.
fn settled_on(
    dx: f32,
    height: i32,
    kick: f64,
    (modal, tolerance): (bool, f64),
    friction: f32,
    start: Start,
) -> Result<Simulation, bool> {
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let mut config = SimConfig::earth(64, dx, 1.0 / 60.0);
    let path = TotalLagrangianConfig::new(tolerance);
    config.total_lagrangian = Some(if modal { path.with_modal_rest() } else { path });
    let mut material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    material.relaxation = Some(record.spectrum);
    let mut sim = Simulation::empty(config);
    if friction > 0.0 {
        sim.add_boundary_condition(Box::new(crate::boundary::FrictionBoundary::new(
            config.boundary_thickness,
            friction,
        )));
    }
    let id = sim.register_material(Box::new(material)).0;
    let floor = config.boundary_thickness as f32;
    let _block = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(16, height))
            .at(Vec2::new(32.0, floor + 0.5 * height as f32))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    match start {
        // At rest from the static equilibrium: no frame stepped before.
        Start::Settled => {
            sim.settle_total_lagrangian_at_rest()
                .unwrap_or_else(|refused| panic!("the block settles: {refused:?}"));
        }
        // Stepped 30 frames: spawned on the floor, it first chatters, and
        // its own damping settles it; then until its last step holds a
        // contact.
        Start::SpawnDrop => {
            // The drop's own ledger, frame by frame (`check_ledger`'s bar):
            // a rest flown during the drop keeps its linearisation's energy
            // change in the balance, within its own allowance.
            let mut allowed = 0.0;
            for k in 0..60 {
                sim.step();
                let f = sim.total_lagrangian_frame().expect("on the path");
                allowed += f.ledger_allowance();
                let round_off = f64::EPSILON
                    * sim.total_lagrangian.as_ref().map_or(0, |s| s.particles) as f64
                    * (f.parts.iter().map(|e| e.abs()).sum::<f64>()
                        + f.heat.abs()
                        + f.start_energy.abs());
                assert!(
                    f.balance.abs() <= allowed + round_off,
                    "the drop, frame {k}: balance {:e} beyond {:e}",
                    f.balance,
                    allowed + round_off
                );
                let state = sim.total_lagrangian.as_ref().expect("on the path");
                if k >= 30 && state.cache.as_ref().is_some_and(|c| !c.contacts.is_empty()) {
                    break;
                }
            }
        }
    }
    let (planes, walls_friction) = sim.total_lagrangian_walls();
    let gravity = sim.total_lagrangian_gravity();
    let length = f64::from(config.dt);
    let mut state = sim.total_lagrangian.take().expect("on the path");
    let cache = state.cache.as_ref().expect("stepped");
    let basis =
        rest::Basis::build(&state, (&cache.grid, &planes, walls_friction)).expect("a basis");
    let rest = rest::Rest::start_for_settling(
        basis,
        &state,
        (&cache.grid, &planes),
        (gravity, state.time, length),
    )
    .map_err(|refused| refused.beyond_linearisation)?;
    rest.settle(kick, &mut state);
    // The placement is the state the measurement starts from. A rest the
    // drop left under way would carry on from its own modal state and
    // overwrite it (measured: the kick then reached no mode, 8e-180 J/m
    // against Settled's 4.5e-11). It ends here, as it does for a kick from
    // outside (`kick_total_lagrangian_each`); the held set is the same, so
    // its basis is kept.
    if let Some(left) = state.rest.take() {
        state.rest_basis = Some(left.basis);
    }
    state.flight = None;
    sim.total_lagrangian = Some(state);
    sim.rebase_total_lagrangian_ledger();
    Ok(sim)
}

/// One run: the frame before it (the counters' baseline), then per frame
/// the frame record and the particles' positions (m), and the rest's
/// damped modes after the first rest frame (`Rest::damped_modes`).
type Frames = Vec<(TotalLagrangianFrame, Vec<DVec2>)>;
type Run = (TotalLagrangianFrame, Frames, Option<DampedModes>);

fn run(mut sim: Simulation, frames: usize) -> Run {
    let before = sim.total_lagrangian_frame().expect("on the path");
    let mut modes = None;
    let rows = (0..frames)
        .map(|_| {
            sim.step();
            let state = sim.total_lagrangian.as_ref().expect("on the path");
            let frame = sim.total_lagrangian_frame().expect("on the path");
            if frame.modal_rest && modes.is_none() {
                modes = state.rest.as_ref().and_then(|r| r.damped_modes());
            }
            (frame, state.x[..state.particles].to_vec())
        })
        .collect();
    (before, rows, modes)
}

/// `y' = A y` for a damped mode (`damped_propagator`'s `A`), integrated by
/// the classical fourth-order Runge-Kutta method in `steps` steps: the
/// exact constrained mode, independently of the matrix exponential.
fn integrated(omega: f64, memory: &[(f64, f64)], length: f64, y: &[f64], steps: usize) -> Vec<f64> {
    let n = y.len();
    let derivative = |y: &[f64]| -> Vec<f64> {
        let mut d = vec![0.0; n];
        d[0] = omega * y[1];
        d[1] = -omega * y[0];
        for (l, &(theta, kappa)) in memory.iter().enumerate() {
            d[1] -= omega * kappa.sqrt() * y[2 + l];
            d[2 + l] = omega * kappa.sqrt() * y[1] - theta * y[2 + l];
        }
        d
    };
    let h = length / steps as f64;
    let mut y = y.to_vec();
    for _ in 0..steps {
        let at = |y: &[f64], d: &[f64], s: f64| -> Vec<f64> {
            y.iter().zip(d).map(|(a, b)| a + s * b).collect()
        };
        let k1 = derivative(&y);
        let k2 = derivative(&at(&y, &k1, 0.5 * h));
        let k3 = derivative(&at(&y, &k2, 0.5 * h));
        let k4 = derivative(&at(&y, &k3, h));
        for e in 0..n {
            y[e] += h / 6.0 * (k1[e] + 2.0 * k2[e] + 2.0 * k3[e] + k4[e]);
        }
    }
    y
}

/// The balance within the solves' bound plus each modal frame's
/// linearisation residual and the sums' round-off, every frame
/// (`tests/modal_flight.rs`'s criterion); no frame's heat negative.
fn check_ledger(name: &str, frames: &[(TotalLagrangianFrame, Vec<DVec2>)]) {
    check_ledger_since(name, 0.0, frames);
}

/// `check_ledger` on the balance's change since `start`: for a scene that
/// `settle` placed after settling frames on a Coulomb floor, which leave a
/// vibration the placement drops outside any step (measured: -6.3e-8 J/m
/// on the 1 cm block, the same stepped or rested).
fn check_ledger_since(name: &str, start: f64, frames: &[(TotalLagrangianFrame, Vec<DVec2>)]) {
    let mut allowed = 0.0;
    for (k, (f, x)) in frames.iter().enumerate() {
        allowed += f.ledger_allowance();
        let round_off = x.len() as f64
            * f64::EPSILON
            * (f.parts.iter().map(|e| e.abs()).sum::<f64>() + f.heat.abs() + f.start_energy.abs());
        assert!(
            (f.balance - start).abs() <= allowed + round_off,
            "{name}, frame {}: balance {:e} beyond {:e}",
            k + 1,
            f.balance - start,
            allowed + round_off
        );
        assert!(f.relaxation_heat >= 0.0, "{name}: negative heat");
    }
}

/// The 1 cm block settled, kick 0,
/// rested against stepped over 30 frames. Criteria fixed before measuring:
/// every frame after the two the rest needs is rested (from the settled
/// state), no refusal, no
/// propagator check failing, the ledger closes; the difference to the
/// stepped run (positions, energy plus heat) is reported.
#[test]
fn a_damped_block_rests_by_its_constrained_modes() {
    for start in STARTS {
        a_damped_block_rests_from(start);
    }
}

fn a_damped_block_rests_from(start: Start) {
    const FRAMES: usize = 30;
    let (base, rested, _) = run(settled_plasticine(0.0025, 2, 0.0, (true, start)), FRAMES);
    let (_, stepped, _) = run(settled_plasticine(0.0025, 2, 0.0, (false, start)), FRAMES);
    let last = rested.last().expect("frames").0;
    let (rest_frames, hand_backs, refused) = (
        last.modal_rest_frames - base.modal_rest_frames,
        last.rest_hand_backs - base.rest_hand_backs,
        last.modal_rest_refused - base.modal_rest_refused,
    );
    let (mut largest, mut energy) = (0.0f64, 0.0f64);
    for ((fr, xr), (fs, xs)) in rested.iter().zip(&stepped) {
        for (a, b) in xr.iter().zip(xs) {
            largest = largest.max((*a - *b).length());
        }
        energy = energy.max((fr.energy + fr.heat - fs.energy - fs.heat).abs());
    }
    println!(
        "damped rest ({start:?}), kick 0: {} rest frames of {FRAMES}, {} hand-backs, {} refused, {} checks failed; against stepped: positions at most {largest:.3e} m apart, energy plus heat at most {energy:.3e} J/m apart; heat {:.3e} (rested) {:.3e} (stepped) J/m",
        rest_frames,
        hand_backs,
        refused,
        last.modal_check_failed,
        last.heat,
        stepped.last().expect("frames").0.heat
    );
    // From the start's balance: the drop's is checked on its own.
    check_ledger_since("damped rest", base.balance, &rested);
    assert_eq!((refused, hand_backs), (0, 0));
    assert_eq!(last.modal_check_failed, 0);
    assert!(
        rest_frames as usize >= FRAMES - 2,
        "{rest_frames} rest frames"
    );
}

/// The kicked block (0.1 of the loaded offset): its first rest frame, and
/// the most damped mode's state over it (`Rest::damped_modes`); the heat it
/// made, J/m, and the particles' positions at its end; the frames, and the
/// balance the start carries in (the drop's, checked on its own).
fn kicked_rest(start: Start) -> (f64, Vec<DVec2>, DampedModes, Frames, f64) {
    let (base, rested, modes) = run(settled_plasticine(0.0025, 2, 0.1, (true, start)), 6);
    assert!(rested[0].0.modal_rest, "the first frame rests");
    (
        rested[0].0.heat - base.heat,
        rested[0].1.clone(),
        modes.expect("a damped rest"),
        rested,
        base.balance,
    )
}

/// Gate 4: kicked (0.1 of the loaded offset), criteria fixed before
/// measuring:
/// - the mode that lost the most energy in the first rest frame against
///   the exact constrained mode from the same start (integrated apart by
///   Runge-Kutta, `integrated`), its energy lost within 2 %;
/// - the rest's heat over that frame against a stepped damped run that
///   resolves the loaded mode, within 5 %: the same 1/60 s covered by
///   frames of 1/6000 s from the same settled state. The positions at the
///   interval's end are reported.
///
/// Why the resolved reference: the frame-rate stepped run is not a
/// reference here (`probe_kicked_rest_heat_against_the_step_tolerance` and
/// the ignored `a_kicked_damped_block_rests_against_the_frame_rate_step`):
/// the kick's energy is about 4.5e-8 of the step tolerance's energy, so
/// the controller keeps one step per frame at any tolerance, and the loaded
/// mode (about 8.8e3 rad/s, `omega dt` near 147) is not resolved. The
/// exact-mode agreement above is the independent check that the rest is
/// right; the finer reference is the better approximation of the true
/// solution (the tolerance-scale gap, as in `tests/zener.rs`'s
/// `probe_plasticine_block_drop`).
#[test]
fn a_kicked_damped_block_rests_and_its_kick_becomes_heat() {
    for start in STARTS {
        a_kicked_damped_block_rests_from(start);
    }
}

fn a_kicked_damped_block_rests_from(start: Start) {
    let (h_rest, x_rest, (modes, memory), rested, carried) = kicked_rest(start);
    let energy = |y: &[f64]| 0.5 * y.iter().map(|e| e * e).sum::<f64>();
    let (omega, y0, y1) = modes
        .iter()
        .max_by(|a, b| (energy(&a.1) - energy(&a.2)).total_cmp(&(energy(&b.1) - energy(&b.2))))
        .expect("modes");
    let exact = integrated(*omega, &memory, 1.0 / 60.0, y0, 400_000);
    let (lost, lost_exact) = (energy(y0) - energy(y1), energy(y0) - energy(&exact));
    // The resolved reference: the rest's own start (the same drop, the same
    // placement, so the same branch memory: a drop stepped without the rest
    // leaves another), then the rest off and 100 frames of 1/6000 s.
    let mut sim = settled_plasticine(0.0025, 2, 0.1, (true, start));
    if let Some(path) = sim.config.total_lagrangian.as_mut() {
        path.modal_rest = false;
    }
    sim.config.dt = 1.0 / 6000.0;
    let base = sim.total_lagrangian_frame().expect("on the path").heat;
    let (mut steps, mut fine) = (0u32, None);
    for _ in 0..100 {
        sim.step();
        let f = sim.total_lagrangian_frame().expect("on the path");
        steps += f.steps;
        fine = Some(f);
    }
    let h_fine = fine.expect("frames").heat - base;
    let state = sim.total_lagrangian.as_ref().expect("on the path");
    let apart = x_rest
        .iter()
        .zip(&state.x)
        .map(|(a, b)| (*a - *b).length())
        .fold(0.0f64, f64::max);
    let period = std::f64::consts::TAU / omega;
    println!(
        "kicked damped rest ({start:?}): the most damped mode (omega {omega:.4e} rad/s) lost {lost:.6e} J/m against the exact {lost_exact:.6e} ({:.6}); the rest's heat {h_rest:.4e} J/m against the resolved step's {h_fine:.4e} ({:.4}), {steps} steps over 1/60 s ({:.1} per period of that mode); positions at most {apart:.3e} m apart",
        lost / lost_exact,
        h_rest / h_fine,
        f64::from(steps) * period * 60.0
    );
    // From the start's balance: the drop's is checked on its own.
    check_ledger_since("kicked damped rest", carried, &rested);
    assert!((lost / lost_exact - 1.0).abs() < 0.02);
    assert!(
        (h_rest / h_fine - 1.0).abs() < 0.05,
        "heat {h_rest:e} against the resolved {h_fine:e}"
    );
}

/// The gate as first written, kept as evidence: the rest's heat over its
/// first frame against the stepped damped run's over the same frame at the
/// frame rate, within 5 %. It fails under the tolerance-scale gap
/// (measured: the step's heat 7.0e-11, 1.2e-11 and 3.4e-14 J/m at
/// tolerances 1e-2, 1e-3 and 1e-4, one step per frame each, against the
/// rest's 8.452e-10, which the exact constrained mode confirms): the kick's
/// energy is about 4.5e-8 of the tolerance's energy and the loaded mode's
/// `omega dt` is near 147. Removal criterion: the tolerance's reference
/// scale resolved (option 3 of the gap), after which this gate must pass.
#[test]
#[ignore = "fails under the tolerance-scale gap: the frame-rate step does not resolve the kicked mode"]
fn a_kicked_damped_block_rests_against_the_frame_rate_step() {
    let (h_rest, _, _, _, _) = kicked_rest(Start::SpawnDrop);
    let (base, stepped, _) = run(
        settled_plasticine(0.0025, 2, 0.1, (false, Start::SpawnDrop)),
        1,
    );
    let h_step = stepped[0].0.heat - base.heat;
    println!("rest heat {h_rest:.4e} J/m against the frame-rate step's {h_step:.4e}");
    assert!(
        (h_rest / h_step - 1.0).abs() < 0.05,
        "heat {h_rest:e} against {h_step:e}"
    );
}

/// The ordinary Plasticine block (8 by 4 cells of 1 cm on the floor), resting
/// under its own weight, is beyond the record's measured linear range: the
/// rest carries it (the linear model's error is within the tolerance,
/// `Rest::linearisation_error`), every rest frame counted as beyond the
/// record (a report, as the step's), and the ledger closed. From the spawn
/// drop the step's ringing is not rested within these frames (the corner's
/// multiplier bound), so only the settled start is claimed here.
#[test]
fn an_ordinary_plasticine_block_rests_and_its_record_range_is_reported() {
    let start = Start::Settled;
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2).with_modal_rest());
    let mut material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    material.relaxation = Some(record.spectrum);
    let mut sim = Simulation::empty(config);
    let id = sim.register_material(Box::new(material)).0;
    let floor = config.boundary_thickness as f32;
    let _block = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(8, 4))
            .at(Vec2::new(20.0, floor + 2.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    if start == Start::Settled {
        sim.settle_total_lagrangian_at_rest()
            .unwrap_or_else(|refused| panic!("the E1 block settles: {refused:?}"));
    }
    for _ in 0..8 {
        sim.step();
    }
    let f = sim.total_lagrangian_frame().expect("on the path");
    println!(
        "Plasticine block at rest ({start:?}): {} rest frames, {} refused, {} beyond the record, balance {:e}",
        f.modal_rest_frames, f.modal_rest_refused, f.rest_beyond_record, f.balance
    );
    assert_eq!(f.modal_rest_frames, 8, "every frame rested");
    assert_eq!(f.modal_rest_refused, 0);
    assert_eq!(
        f.rest_beyond_record, f.modal_rest_frames,
        "each rest frame beyond the record's range is reported"
    );
    assert!(f.balance.abs() < 1e-12, "ledger {:e}", f.balance);
}

/// The kicked block's first frame stepped at tolerances 1e-2, 1e-3 and
/// 1e-4 from the settled state: its heat and steps against the rest's
/// (the exact constrained modes'). Whether the stepped heat's shortfall
/// is the step's (the loaded mode, near 8.8e3 rad/s, is not resolved at
/// one step per frame) or the rest's. A probe.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_kicked_rest_heat_against_the_step_tolerance() {
    let (base, rested, _) = run(
        settled_plasticine(0.0025, 2, 0.1, (true, Start::SpawnDrop)),
        1,
    );
    println!("rest: heat {:.4e} J/m", rested[0].0.heat - base.heat);
    for tolerance in [1e-2, 1e-3, 1e-4] {
        let (base, stepped, _) = run(
            settled_plasticine_at(0.0025, 2, 0.1, (false, tolerance), Start::SpawnDrop),
            1,
        );
        println!(
            "stepped at {tolerance:.0e}: heat {:.4e} J/m in {} steps ({} rejected)",
            stepped[0].0.heat - base.heat,
            stepped[0].0.steps,
            stepped[0].0.rejected
        );
    }
}

/// On a rough Coulomb floor (`mu` 1.0: the block needs at least 0.31 to stick
/// everywhere, its edges' cone ratio 1.04 at 0.3), the damped block rests by
/// its constrained modes with its contacts sticking: each
/// held condition keeps its tangential gap as well as its normal one, and
/// its friction inside the cone. The same gates as the frictionless rest,
/// and the modes against the held rows.
#[test]
fn a_damped_block_rests_on_a_coulomb_floor_by_its_constrained_modes() {
    const FRAMES: usize = 30;
    let rested_scene = settled_on(0.0025, 2, 0.0, (true, 1e-2), 1.0, Start::SpawnDrop)
        .expect("a rest on the Coulomb floor");
    let clock = std::time::Instant::now();
    let (base, rested, _) = run(rested_scene, FRAMES);
    let rested_s = clock.elapsed().as_secs_f64();
    let clock = std::time::Instant::now();
    let (_, stepped, _) = run(
        settled_on(0.0025, 2, 0.0, (false, 1e-2), 1.0, Start::SpawnDrop).expect("the stepped twin"),
        FRAMES,
    );
    let stepped_s = clock.elapsed().as_secs_f64();
    let last = rested.last().expect("frames").0;
    let (rest_frames, hand_backs, refused) = (
        last.modal_rest_frames - base.modal_rest_frames,
        last.rest_hand_backs - base.rest_hand_backs,
        last.modal_rest_refused - base.modal_rest_refused,
    );
    let mut largest = 0.0f64;
    for ((_, xr), (_, xs)) in rested.iter().zip(&stepped) {
        for (a, b) in xr.iter().zip(xs) {
            largest = largest.max((*a - *b).length());
        }
    }
    let rest_friction: f64 = rested
        .iter()
        .filter(|(f, _)| f.modal_rest)
        .map(|(f, _)| f.friction_work.abs())
        .sum();
    println!(
        "damped rest on a Coulomb floor: {rest_frames} rest frames of {FRAMES}, {hand_backs} hand-backs, {refused} refused, {} checks failed; friction work over the rest frames {rest_friction:.3e} J/m; largest position difference to the stepped run {largest:.3e} m; 30 frames {rested_s:.1} s at rest, {stepped_s:.1} s stepped",
        last.modal_check_failed
    );
    check_ledger_since("damped rest on a Coulomb floor", base.balance, &rested);
    assert_eq!((refused, hand_backs), (0, 0));
    assert_eq!(last.modal_check_failed, 0);
    assert!(
        rest_frames as usize >= FRAMES - 2,
        "{rest_frames} rest frames"
    );
    assert_eq!(rest_friction, 0.0, "a sticking rest does no friction work");
}

/// The rest's modes keep every held row, the tangential ones included, and
/// the start's friction is inside the cone (`|lambda_T| / (mu lambda_N)`,
/// reported).
#[test]
fn a_sticking_rest_keeps_its_held_rows_and_its_cone() {
    let sim = settled_on(0.0025, 2, 0.0, (true, 1e-2), 1.0, Start::SpawnDrop)
        .expect("a rest on the Coulomb floor");
    let state = sim.total_lagrangian.as_ref().expect("on the path");
    let config = sim.config();
    let (planes, friction) = sim.total_lagrangian_walls();
    let cache = state.cache.as_ref().expect("stepped");
    let basis = rest::Basis::build(state, (&cache.grid, &planes, friction)).expect("a basis");
    let residual = basis.held_rows_residual();
    let rest = rest::Rest::start_for_settling(
        basis,
        state,
        (&cache.grid, &planes),
        (
            sim.total_lagrangian_gravity(),
            state.time,
            f64::from(config.dt),
        ),
    )
    .unwrap_or_else(|_| panic!("the settled block starts a rest"));
    let ratios = rest.cone_ratios();
    println!("sticking rest: held rows residual {residual:.3e}; cone ratios {ratios:.3?}");
    assert!(residual < 1e-12, "a mode moves a held gap: {residual:e}");
    assert!(!ratios.is_empty() && ratios.iter().all(|&r| r < 1.0));
}

/// A floor of `mu = 1e-9` cannot hold the outward push of the block's bottom
/// under its own weight (Poisson), so no rest starts: the cone, not a tuned
/// value, refuses it.
#[test]
fn a_floor_that_cannot_grip_starts_no_rest() {
    assert!(matches!(
        settled_on(0.0025, 2, 0.0, (true, 1e-2), 1e-9, Start::SpawnDrop),
        Err(false)
    ));
}

/// The Coulomb floor's frame ledger from the settled block, stepped (no
/// modal rest) and rested, per frame: balance, the allowance so far and the
/// friction work, for `mu` 0.3 and 1.0. A diagnostic probe.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_coulomb_floor_settled_ledger() {
    for mu in [0.3f32, 1.0] {
        for modal in [false, true] {
            let Ok(sim) = settled_on(0.0025, 2, 0.0, (modal, 1e-2), mu, Start::SpawnDrop) else {
                println!("mu {mu}, modal {modal}: the settling rest did not start");
                continue;
            };
            let (base, frames, _) = run(sim, 5);
            let mut allowed = 0.0;
            for (k, (f, _)) in frames.iter().enumerate() {
                allowed += f.ledger_allowance();
                println!(
                    "mu {mu}, modal {modal}, frame {}: balance {:+.3e} J/m, allowed {:.3e}, friction work {:+.3e}, heat {:.3e}, modal rest {}, steps {}, rejected {}",
                    k + 1,
                    f.balance,
                    allowed,
                    f.friction_work,
                    f.heat,
                    f.modal_rest,
                    f.steps,
                    f.rejected
                );
            }
            let last = frames.last().expect("frames").0;
            println!(
                "mu {mu}, modal {modal}: rest frames {}, hand-backs {}",
                last.modal_rest_frames - base.modal_rest_frames,
                last.rest_hand_backs - base.rest_hand_backs
            );
        }
    }
}

/// A 32 by 4 cm Plasticine slab set down on the floor by the step (2 cm
/// cells, tolerance 1e-2): the step keeps its fast modes ringing, which no
/// rest's bound admits; with `rest_dissipation` the entry waits until every
/// constrained mode has decayed in the material's exact flow, then rests,
/// the ringing booked as heat. The ledger closes within its declared
/// allowance, nothing is left as an entry loss, and the slab stays at rest.
#[test]
fn a_set_down_slab_rests_once_its_ringing_has_decayed() {
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let cell = 0.02f32;
    let mut config = SimConfig::earth(40, cell, 1.0 / 60.0);
    config.total_lagrangian = Some(
        TotalLagrangianConfig::new(1e-2)
            .with_subframe_handoff()
            .with_rest_dissipation(),
    );
    let mut material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    material.relaxation = Some(record.spectrum);
    let mut sim = Simulation::empty(config);
    let id = sim.register_material(Box::new(material)).0;
    let floor = config.boundary_thickness as f32;
    let _slab = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(16, 2))
            .at(Vec2::new(20.0, floor + 1.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    let (mut allowed, mut lost, mut ringing) = (0.0, 0.0, 0.0f64);
    for k in 0..30 {
        sim.step();
        let f = sim.total_lagrangian_frame().expect("on the path");
        allowed += f.ledger_allowance();
        lost += f.rest_entry_loss;
        if !f.modal_rest {
            ringing = f.parts[0];
        }
        let round_off = f64::EPSILON
            * sim.total_lagrangian.as_ref().map_or(0, |s| s.particles) as f64
            * (f.parts.iter().map(|e| e.abs()).sum::<f64>() + f.heat.abs() + f.start_energy.abs());
        assert!(
            f.balance.abs() <= allowed + round_off,
            "frame {k}: balance {:e} beyond {:e}",
            f.balance,
            allowed + round_off
        );
    }
    let f = sim.total_lagrangian_frame().expect("on the path");
    println!(
        "set-down slab: {} rest frames of 30, {} waits, kinetic {:.3e} J/m before the rest, {:.3e} after; balance {:e}",
        f.modal_rest_frames, f.rest_waiting, ringing, f.parts[0], f.balance
    );
    assert!(
        ringing > 1e-6,
        "the step left the slab ringing ({ringing:e} J/m)"
    );
    assert!(f.modal_rest_frames >= 20, "the slab rests");
    assert!(
        f.rest_waiting > 0,
        "the entry waited for the modes to decay"
    );
    assert!(f.modal_rest, "and stays at rest");
    assert_eq!(lost, 0.0, "nothing left as an entry loss");
    assert!(
        f.parts[0] < 1e-20,
        "its ringing is gone ({:e} J/m)",
        f.parts[0]
    );
}

/// A block of Harbutt's Plasticine, freshly formed (its relaxed elasticity
/// and three Zener mechanisms measured by Crandall, Kurzweil, Nigam and
/// Remington 1970, `ViscoelasticRecord::plasticine_crandall_1970_fresh`),
/// 8 x 4 cells of 1 cm, slides at 1 m/s on a Coulomb floor of `mu = 0.3`
/// and stops. Damped, the vibration the sliding and the settling excite
/// becomes heat, so the block ends keeping no more than a block at rest can,
/// derived here (first law plus statics; no source beyond the record):
/// - the shear its base traction holds, at most `(mu M g)^2 H / (2 G W)`
///   (simple shear of a `W x H` block per metre of depth, `k_T = G W / H`);
/// - its self-weight energy, `W rho^2 g^2 H^3 (1 - nu^2) / (6 E)` (plane
///   strain, free sides, `sigma_yy = rho g (H - y)`);
/// - the kinetic energy of the translation left (its mean speed);
///
/// all with the relaxed modulus (the slowest state, the largest energies).
///
/// The run's length is derived, not chosen: the vibration left at the stop
/// decays at the rate the record's mechanisms give the block's own modes,
/// the lowest mode slowest (about as `omega^2` below every mechanism's
/// rate). At the stop (30 frames, asserted as before) the held set's
/// constrained modes are built from the state as the rest builds them
/// (`rest::Basis`; the run itself is unchanged), each with its state about
/// its static offset, memory included (`y`, `Rest::damped_modes`). Each `y`
/// is propagated exactly by the mode's own `damped_propagator`, frame by
/// frame, to the first frame where `sum |y|^2 / 2` fits the margin the bound
/// leaves beyond the stop's other energy (`bound - (left - E_vib)`). What
/// the modes do not carry (velocity outside their span, the branches' part
/// no mode holds) is taken as kept at its value at the stop: the derived
/// length leans on no decay but the modes'. The end check is the run's,
/// not the model's.
/// The run goes to that frame. Asserted: the ledger every frame, the stop,
/// and the end kinetic plus stored energy within the bound plus the
/// ledger's worst balance, the rest of `1/2 M v0^2` having become heat (the
/// ledger's identity).
#[test]
fn a_damped_block_slides_to_rest_and_its_energy_becomes_heat() {
    const CELL_M: f32 = 0.01;
    // Where the centre starts, cells: at 1 m/s on mu 0.3 it stops `v0^2 /
    // (2 mu g)` = 17 cells further, clear of the right wall.
    const SLIDE_START: f32 = 10.0;
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let mut config = SimConfig::earth(40, CELL_M, 1.0 / 60.0);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-1));
    let mut material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    material.relaxation = Some(record.spectrum);
    let mut sim = Simulation::empty(config);
    let id = sim.register_material(Box::new(material)).0;
    let floor = config.boundary_thickness as f32;
    let _block = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(8, 4))
            .at(Vec2::new(SLIDE_START, floor + 2.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    sim.add_boundary_condition(Box::new(crate::boundary::FrictionBoundary::new(
        config.boundary_thickness,
        0.3,
    )));
    let speed = 1.0 / CELL_M;
    let stopping = speed * speed / (2.0 * 0.3 * config.gravity.length());
    let (left_wall, right_wall) = (floor, config.grid_res as f32 - floor);
    assert!(
        SLIDE_START - 4.0 - left_wall >= 3.0 && right_wall - (SLIDE_START + stopping + 4.0) >= 3.0,
        "scene precondition: the block comes within 3 cells of a side wall"
    );
    for v in sim.particles_mut().v.iter_mut() {
        *v = Vec2::new(speed, 0.0);
    }
    let mut frames: Frames = Vec::new();
    let step = |sim: &mut Simulation, frames: &mut Frames| {
        sim.step();
        let state = sim.total_lagrangian.as_ref().expect("on the path");
        let frame = sim.total_lagrangian_frame().expect("on the path");
        frames.push((frame, state.x[..state.particles].to_vec()));
    };
    let mean_speed = |sim: &Simulation| -> f64 {
        let v = &sim.particles().v;
        f64::from(v.iter().map(|v| v.x).sum::<f32>() / v.len() as f32 * CELL_M)
    };
    for _ in 0..30 {
        step(&mut sim, &mut frames);
    }
    assert!(
        mean_speed(&sim).abs() < 0.05,
        "still sliding at {} m/s",
        mean_speed(&sim)
    );
    // The bound, SI per metre of depth.
    let unit = f64::from(config.grid_mass_unit_kg_per_m()) * f64::from(config.dx_meters).powi(2);
    let mass: f64 = sim.particles().mass.iter().map(|&m| f64::from(m)).sum();
    let kinetic0 = 0.5 * mass * f64::from(speed) * f64::from(speed) * unit;
    let (e, nu, rho) = (
        f64::from(record.relaxed.e_pa),
        f64::from(record.relaxed.nu),
        f64::from(record.relaxed.rho_kg_m3),
    );
    let (w, h, mu, g) = (
        0.08f64,
        0.04f64,
        0.3f64,
        f64::from(config.gravity.length() * CELL_M),
    );
    let m = 2.0 * kinetic0; // 1/2 m v0^2 with v0 = 1 m/s
    let shear = (mu * m * g).powi(2) * h / (2.0 * e / (2.0 * (1.0 + nu)) * w);
    let static_weight = w * rho * rho * g * g * h.powi(3) * (1.0 - nu * nu) / (6.0 * e);
    let translation = |sim: &Simulation| 0.5 * m * mean_speed(sim).powi(2);
    let kept = |f: &TotalLagrangianFrame| f.parts[0] + f.parts[1];
    // The stop's modes and the frames their vibration needs.
    let dt = f64::from(config.dt);
    let (vibration, needed) = {
        let state = sim.total_lagrangian.as_ref().expect("on the path");
        let cache = state.cache.as_ref().expect("stepped");
        let (planes, friction) = sim.total_lagrangian_walls();
        let basis = rest::Basis::build(state, (&cache.grid, &planes, friction)).expect("a basis");
        let rest = rest::Rest::start_for_settling(
            basis,
            state,
            (&cache.grid, &planes),
            (sim.total_lagrangian_gravity(), state.time, dt),
        )
        .unwrap_or_else(|_| panic!("the stopped block's held set gives no modes"));
        let (modes, memory) = rest.damped_modes().expect("a damped body");
        let energy = |ys: &[Vec<f64>]| -> f64 {
            ys.iter()
                .map(|y| 0.5 * y.iter().map(|e| e * e).sum::<f64>())
                .sum()
        };
        let propagators: Vec<Vec<f64>> = modes
            .iter()
            .map(|(omega, _, _)| {
                crate::spacetime::total_lagrangian::damped_propagator(*omega, &memory, dt)
            })
            .collect();
        let mut ys: Vec<Vec<f64>> = modes.iter().map(|(_, _, y)| y.clone()).collect();
        let vibration = energy(&ys);
        let outside = kept(&frames.last().expect("stepped").0) - translation(&sim) - vibration;
        let margin = shear + static_weight - outside;
        assert!(
            margin > 0.0,
            "the stop's energy outside the modes, {outside:e} J/m, is already beyond the bound's {:e}",
            shear + static_weight
        );
        let mut needed = 0usize;
        while energy(&ys) > margin {
            ys = ys
                .iter()
                .zip(&propagators)
                .map(|(y, p)| {
                    let n = y.len();
                    (0..n)
                        .map(|i| (0..n).map(|j| p[i * n + j] * y[j]).sum())
                        .collect()
                })
                .collect();
            needed += 1;
        }
        (vibration, needed)
    };
    for _ in 0..needed {
        step(&mut sim, &mut frames);
    }
    check_ledger("damped slide", &frames);
    let last = &frames.last().expect("stepped").0;
    let left = kept(last);
    let worst = frames
        .iter()
        .fold(0.0f64, |acc, (f, _)| acc.max(f.balance.abs()));
    let bound = shear + static_weight + translation(&sim);
    println!(
        "damped slide: the stop's vibration in its modes {vibration:.3e} J/m, {needed} frames more derived; heat {:.6} of 1/2 M v0^2, kinetic {:.3e}, stored {:.3e}, their sum {left:.3e} against the at-rest bound {bound:.3e} (shear {shear:.3e}, self-weight {static_weight:.3e}, translation {:.3e}) J/m, worst balance {worst:.2e}, end speed {:.3e} m/s",
        last.heat / kinetic0,
        last.parts[0],
        last.parts[1],
        translation(&sim),
        mean_speed(&sim)
    );
    assert!(
        mean_speed(&sim).abs() < 0.05,
        "sliding again at {} m/s",
        mean_speed(&sim)
    );
    assert!(
        left <= bound + worst,
        "the block keeps {left:e} J/m, beyond a block at rest's {bound:e}"
    );
}
