//! The one-solve error estimate's effectivity (`total_lagrangian::estimate`),
//! MEASURED beside the step controller's doubling on the gates' scenes: per
//! sampled pair of tries, the estimate of the whole step against its error
//! from a 64-substep reference, and the doubling's estimate of the halves
//! against theirs. Nothing here chooses a step: the user decides from these
//! numbers whether the estimate may.

use super::*;
use crate::materials::physical_props::Elastic as ElasticProps;
use crate::spacetime::total_lagrangian::hooks::{self, EffectivityRow};
use crate::{FromSI, SimConfig};
use glam::IVec2;

/// The Norton plasticine block of `tests/norton.rs` (E 30 MPa).
fn norton_block() -> Simulation {
    use crate::matter::materials::solid::viscoplastic_records::ViscoplasticRecord;
    let record = ViscoplasticRecord::technical_plasticine_sapozhnikov_2014();
    let rho = 119.0 * 0.453_592_37 / (0.3048f64 * 0.3048 * 0.3048);
    let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2));
    let props = ElasticProps {
        e_pa: record.e_pa as f32,
        nu: record.nu as f32,
        rho_kg_m3: rho as f32,
    };
    let mut sim = Simulation::empty(config);
    let id = sim
        .register_material(Box::new(record.material((record.e_pa, rho), &config)))
        .0;
    let floor = config.boundary_thickness as f32;
    let _block = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(8, 4))
            .at(Vec2::new(20.0, floor + 12.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&props, &config),
    );
    sim
}

/// The `q`-quantile of `v` (nearest rank), NaN when empty.
fn quantile(v: &[f64], q: f64) -> f64 {
    let mut v: Vec<f64> = v.iter().copied().filter(|e| e.is_finite()).collect();
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((q * (v.len() - 1) as f64).round() as usize).min(v.len() - 1)]
}

/// One scene's rows, by class: the effectivity indices' 5th percentile,
/// median and 95th percentile, and the halving checks' slopes; then how far
/// the kept halves' error is from the controller's target on the pairs it
/// accepted, and the halving samples whose index at `dt/8` is below 0.5.
fn report(scene: &str, rows: &[EffectivityRow]) {
    let kept: Vec<f64> = rows
        .iter()
        .filter(|r| r.compared <= r.target)
        .map(|r| r.halves_error / r.target)
        .collect();
    let over = kept.iter().filter(|&&e| e > 1.0).count();
    println!(
        "{scene}: accepted pairs' kept error / target: 5th {:.3}, median {:.3}, 95th {:.3}, largest {:.3}; above the target in {over} of {}",
        quantile(&kept, 0.05),
        quantile(&kept, 0.5),
        quantile(&kept, 0.95),
        kept.iter().copied().fold(0.0f64, f64::max),
        kept.len()
    );
    let flowing: Vec<f64> = rows
        .iter()
        .filter(|r| !r.switching && !r.held && r.plastic > 0.0)
        .map(|r| r.estimate / r.whole_error)
        .collect();
    let elastic: Vec<f64> = rows
        .iter()
        .filter(|r| !r.switching && !r.held && r.plastic <= 0.0)
        .map(|r| r.estimate / r.whole_error)
        .collect();
    for (name, v) in [
        ("flowing (adaptation 4 active)", &flowing),
        ("no plastic work", &elastic),
    ] {
        println!(
            "{scene}, smooth, no contact, {name}: estimate / whole step's error 5th {:.3}, median {:.3}, 95th {:.3} ({} pairs)",
            quantile(v, 0.05),
            quantile(v, 0.5),
            quantile(v, 0.95),
            v.len()
        );
    }
    for r in rows
        .iter()
        .filter(|r| r.halving.len() == 4 && r.halving[3].1 / r.halving[3].2 < 0.5)
    {
        println!(
            "{scene}: halving sample below 0.5 at dt/8: frame {}, dt {:.3e}, switching {}, held {}, speeds {:?}, plastic {:.3e}",
            r.frame, r.dt, r.switching, r.held, r.speeds, r.plastic
        );
    }
    for (class, switching, held) in [
        ("smooth, no contact held", false, false),
        ("smooth, a contact held", false, true),
        ("switching", true, true),
        ("switching, none held", true, false),
    ] {
        let set: Vec<&EffectivityRow> = rows
            .iter()
            .filter(|r| r.switching == switching && r.held == held)
            .collect();
        if set.is_empty() {
            println!("{scene}, {class}: no sampled pair");
            continue;
        }
        let index =
            |f: &dyn Fn(&EffectivityRow) -> f64| -> Vec<f64> { set.iter().map(|r| f(r)).collect() };
        let line = |name: &str, v: Vec<f64>| {
            println!(
                "{scene}, {class}, {name}: 5th {:.3}, median {:.3}, 95th {:.3} ({} pairs)",
                quantile(&v, 0.05),
                quantile(&v, 0.5),
                quantile(&v, 0.95),
                v.len()
            );
        };
        line(
            "estimate / whole step's error",
            index(&|r| r.estimate / r.whole_error),
        );
        line(
            "doubling / halves' error",
            index(&|r| r.doubling / r.halves_error),
        );
        // The same quantity for both: the whole step's error, which the
        // doubling estimates as `4/3 |halves - whole|` (`2^p (2^p - 1)^-1`,
        // `p = 2`).
        line(
            "doubling's whole-step estimate / whole step's error",
            index(&|r| 4.0 * r.doubling / r.whole_error),
        );
        line(
            "start speed / mean speed (largest, the contact alternation's count)",
            index(&|r| r.speeds[0] / r.speeds[1].max(f64::MIN_POSITIVE)),
        );
        line(
            "end speed / start speed",
            index(&|r| r.speeds[2] / r.speeds[0].max(f64::MIN_POSITIVE)),
        );
        for r in set.iter().filter(|r| !r.halving.is_empty()) {
            let h = &r.halving;
            let slope =
                |i: usize, f: &dyn Fn(&(f64, f64, f64)) -> f64| (f(&h[i]) / f(&h[i + 1])).log2();
            println!(
                "{scene}, {class}, halving from dt {:.3e}: estimate {:?}, error {:?}; log2 ratios estimate {:.2} {:.2} {:.2}, error {:.2} {:.2} {:.2}; effectivity {:.3} {:.3} {:.3} {:.3}",
                r.dt,
                h.iter().map(|e| format!("{:.3e}", e.1)).collect::<Vec<_>>(),
                h.iter().map(|e| format!("{:.3e}", e.2)).collect::<Vec<_>>(),
                slope(0, &|e| e.1),
                slope(1, &|e| e.1),
                slope(2, &|e| e.1),
                slope(0, &|e| e.2),
                slope(1, &|e| e.2),
                slope(2, &|e| e.2),
                h[0].1 / h[0].2,
                h[1].1 / h[1].2,
                h[2].1 / h[2].2,
                h[3].1 / h[3].2
            );
        }
    }
}

/// A scene: its name, its builder, the frames run, and the sampling (every
/// how many pairs, every how many samples the halving check).
type Scene = (&'static str, fn() -> Simulation, usize, (u32, u32));

/// The scenes, each sampled every `every`-th pair, the halving check on
/// every `halving`-th sample: the E2 clay drop (flight, impacts), the
/// Norton block (impact and its flowing ringing), the settled clay block
/// kicked (an enduring contact). The DEP bar runs through its own probe
/// with `EMERGE_PROBE_EFFECTIVITY` set. A probe.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_estimator_effectivity() {
    super::cap::capped("probe_estimator_effectivity", 6000, || {
        let scenes: [Scene; 3] = [
            ("E2 clay drop", super::hard_frame::e2, 40, (4, 5)),
            ("Norton block", norton_block, 16, (30, 8)),
            (
                "settled block kicked",
                || super::at_rest_tests::settled_block(1.0),
                10,
                (1, 3),
            ),
        ];
        for (name, build, frames, (every, halving)) in scenes {
            let mut sim = build();
            hooks::set_effectivity(every, halving);
            for k in 1..=frames {
                hooks::set_effectivity_frame(k as u32);
                sim.step();
            }
            hooks::set_effectivity(0, 0);
            report(name, &hooks::take_effectivity());
        }
    });
}

/// The two equal bars of `tests/total_lagrangian_path.rs`
/// (`two_equal_bars_meet_push_and_separate`): 24 x 2 cells, 6 cells apart,
/// the striker at 0.25 m/s, at tolerance `tolerance`; with which particles
/// are the striker's and the striker's speed in cells per second.
fn equal_bars(tolerance: f64) -> (Simulation, Vec<bool>, f32) {
    let cell = 0.01;
    let mut config = SimConfig::earth(80, cell, 1.0 / 60.0);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(tolerance));
    // `EMERGE_PROBE_FORECAST`: the demo's configuration (`forecast_activation`).
    if std::env::var_os("EMERGE_PROBE_FORECAST").is_some()
        && let Some(path) = config.total_lagrangian.as_mut()
    {
        path.settings.forecast_activation = true;
    }
    let mut sim = Simulation::empty(config);
    let props = ElasticProps::ILLUSTRATIVE;
    let id = sim
        .register_material(Box::new(CorotatedMaterial::from_physical(&props, &config)))
        .0;
    let floor = config.boundary_thickness as f32;
    let bar = |x: f32| {
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(24, 2))
            .at(Vec2::new(x, floor + 1.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&props, &config)
    };
    let striker_tag = sim.add_body(bar(20.0));
    let _struck = sim.add_body(bar(50.0));
    let speed = 0.25 / cell;
    let striker: Vec<bool> = sim
        .particles()
        .user_tag
        .iter()
        .map(|&t| t == striker_tag)
        .collect();
    for (v, &s) in sim.particles_mut().v.iter_mut().zip(&striker) {
        if s {
            *v = Vec2::new(speed, 0.0);
        }
    }
    (sim, striker, speed)
}

/// The striker's mean velocity along the bars, cells per second.
fn striker_velocity(sim: &Simulation, striker: &[bool]) -> f64 {
    let p = sim.particles();
    let (mut mass, mut momentum) = (0.0f64, 0.0f64);
    for ((&s, &m), v) in striker.iter().zip(&p.mass).zip(&p.v) {
        if s {
            mass += f64::from(m);
            momentum += f64::from(m) * f64::from(v.x);
        }
    }
    momentum / mass
}

/// The tolerance of the bars probes: `EMERGE_BARS_TOLERANCE`, 1e-2
/// otherwise.
fn bars_tolerance() -> f64 {
    std::env::var("EMERGE_BARS_TOLERANCE")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(1e-2)
}

/// The held rows' projection on the two equal bars
/// (`hooks::set_rows_check`): over every try pair with a held row, (a)
/// `E_rows <= E_kin` (a violation past round-off proves the projection
/// wrong) and (b) the particles' kinetic sum of the tries' difference
/// against `1/2 dv_g^T M_c dv_g`, and the rows' rates at the contact points
/// against `G dv_g`, both round-off when the projection's premise holds.
/// Counts only, nothing chosen.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_bars_rows_projection() {
    let tolerance = bars_tolerance();
    let (mut sim, striker, speed) = equal_bars(tolerance);
    hooks::set_rows_check(true);
    let (mut steps, mut at_floor) = (0u32, 0u32);
    for _ in 0..20 {
        sim.step();
        let frame = sim.total_lagrangian_frame().expect("the path is on");
        steps += frame.steps;
        at_floor += frame.at_floor;
    }
    println!("bars at floor: {at_floor} kept steps at the estimator's floor");
    let check = hooks::take_rows_check();
    let shares: Vec<f64> = check
        .shares
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .collect();
    let over = shares.iter().filter(|&&s| s > 1.0 + 1e-9).count();
    let worst = |v: &[f64]| v.iter().copied().fold(0.0f64, f64::max);
    println!(
        "bars rows projection at {tolerance:e}: striker {:.4} of V, {steps} steps; {} pairs with held rows, {} with S not positive definite",
        striker_velocity(&sim, &striker) / f64::from(speed),
        check.shares.len(),
        check.dependent
    );
    println!(
        "  (a) E_rows / E_kin: median {:.4e}, 95th {:.4e}, max {:.4e}; over 1 + 1e-9: {over}",
        quantile(&shares, 0.5),
        quantile(&shares, 0.95),
        worst(&shares)
    );
    println!(
        "  (b) kinetic gap (relative): median {:.3e}, max {:.3e}; rate gap at the contact points (relative): median {:.3e}, max {:.3e}",
        quantile(&check.kinetic_gaps, 0.5),
        worst(&check.kinetic_gaps),
        quantile(&check.rate_gaps, 0.5),
        worst(&check.rate_gaps)
    );
}

/// The estimate's effectivity by class on the two equal bars (`report`):
/// every `EMERGE_BARS_EVERY`-th pair (4 otherwise) against its 64-substep
/// reference, no halving check. Counts only.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_bars_effectivity() {
    let tolerance = bars_tolerance();
    let every = std::env::var("EMERGE_BARS_EVERY")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(4);
    let (mut sim, striker, speed) = equal_bars(tolerance);
    hooks::set_effectivity(every, 0);
    for k in 1..=20u32 {
        hooks::set_effectivity_frame(k);
        sim.step();
    }
    hooks::set_effectivity(0, 0);
    println!(
        "bars effectivity at {tolerance:e}: striker {:.4} of V",
        striker_velocity(&sim, &striker) / f64::from(speed)
    );
    report("equal bars", &hooks::take_effectivity());
}

/// The mass share a mass-free contact layer would move (Hager and
/// Wohlmuth 2009, condition Q1: no inertia on the support of the unknowns
/// the contact boundary reaches): on a block of `w x h` cells, the
/// particles that reach an unknown some contact point of the outline
/// reaches, by mass, for the whole outline and for the bottom face alone.
/// Counts only.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_contact_layer_mass_share() {
    use crate::spacetime::total_lagrangian::contact_grid;
    for (w, h) in [(8, 2), (8, 4), (16, 8), (24, 2)] {
        let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
        config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2));
        let mut sim = Simulation::empty(config);
        let props = ElasticProps::ILLUSTRATIVE;
        let id = sim
            .register_material(Box::new(CorotatedMaterial::from_physical(&props, &config)))
            .0;
        let floor = config.boundary_thickness as f32;
        let _block = sim.add_body(
            SpawnRegion::for_sim(&config)
                .box_of(IVec2::new(w, h))
                .at(Vec2::new(20.0, floor + 6.0 + h as f32 * 0.5))
                .spacing(0.5)
                .material(id)
                .mass_from(&props, &config),
        );
        sim.step();
        let layout = sim.total_lagrangian_layout();
        let settings = &config.total_lagrangian.as_ref().expect("on").settings;
        let state = sim.total_lagrangian.as_ref().expect("on");
        let grid = contact_grid(
            &layout,
            &state.reference,
            (&state.mass, &state.v0),
            settings,
        );
        let outline: Vec<usize> = state.outlines.iter().flatten().copied().collect();
        let (low, high) = outline
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, u), &o| {
                (l.min(state.reference[o].y), u.max(state.reference[o].y))
            });
        let bottom: Vec<usize> = outline
            .iter()
            .copied()
            .filter(|&o| state.reference[o].y <= low + 0.01 * (high - low))
            .collect();
        let share = |points: &[usize]| -> f64 {
            let mut contact = vec![false; grid.len];
            for &o in points {
                for a in 0..2 {
                    grid.visit(o, a, |k, weight, _| {
                        if weight != 0.0 {
                            contact[k] = true;
                        }
                    });
                }
            }
            let (mut moved, mut total) = (0.0, 0.0);
            for (p, &m) in state.mass.iter().enumerate().take(state.particles) {
                total += m;
                let mut reached = false;
                for a in 0..2 {
                    grid.visit(p, a, |k, weight, _| {
                        reached |= weight != 0.0 && contact[k];
                    });
                }
                if reached {
                    moved += m;
                }
            }
            moved / total.max(f64::MIN_POSITIVE)
        };
        println!(
            "contact layer, block {w} x {h} cells: mass share {:.3} for the whole outline, {:.3} for the bottom face ({} outline points, {} on the bottom)",
            share(&outline),
            share(&bottom),
            outline.len(),
            bottom.len()
        );
    }
}

/// The equal bars against their exact answer (two identical elastic bars,
/// the striker stops and the struck one leaves at the striker's speed:
/// striker 0 and struck 1 of `V` after the impact), at
/// `EMERGE_BARS_TOLERANCE`, 30 frames: the errors of both velocities and
/// the work counts, for a lever's comparison against the base at several
/// tolerances.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_equal_bars_exact() {
    let tolerance = bars_tolerance();
    let (mut sim, striker, speed) = equal_bars(tolerance);
    let mut counts = super::frame::LeverCounts::start();
    for _ in 0..30 {
        sim.step();
        counts.add(&sim.total_lagrangian_frame().expect("on the path"));
    }
    let struck: Vec<bool> = striker.iter().map(|&s| !s).collect();
    let (vs, vt) = (
        striker_velocity(&sim, &striker) / f64::from(speed),
        striker_velocity(&sim, &struck) / f64::from(speed),
    );
    let f = sim.total_lagrangian_frame().expect("on the path");
    println!(
        "equal bars exact at {tolerance:e}: striker {vs:+.6e} of V (exact 0), struck {vt:.9e} of V (exact 1), errors {:.3e} {:.3e}, balance {:+.3e}",
        vs.abs(),
        (vt - 1.0).abs(),
        f.balance
    );
    println!("{}", counts.line("equal bars", &f));
}
