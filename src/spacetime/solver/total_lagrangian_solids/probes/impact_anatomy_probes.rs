//! Count-only probes of a clay slab's impact against a side wall after a
//! brushed slide: the step controller's tries during the impact frames.

use super::TotalLagrangianConfig;
use crate::materials::relaxation::ViscoelasticRecord;
use crate::{CorotatedMaterial, FromSI, SimConfig, Simulation, SpawnRegion};
use glam::{DVec2, IVec2, Vec2};

/// The soil window's slab: 32 by 4 cm of Plasticine (Crandall 1970, fresh)
/// resting on the floor, 2 cm cells, tolerance 1e-2 (`EMERGE_PROBE_TOLERANCE`), the rest with
/// dissipation on (`examples/cpu/tl_window_soil.rs`).
fn soil_slab(refine: usize) -> Simulation {
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let mut config = SimConfig::earth(40 * refine, 0.02 / refine as f32, 1.0 / 60.0);
    config.total_lagrangian = Some(
        TotalLagrangianConfig::new(
            std::env::var("EMERGE_PROBE_TOLERANCE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1e-2),
        )
        .with_subframe_handoff()
        .with_rest_dissipation(),
    );
    // `EMERGE_PROBE_FORECAST`: the demo's configuration, a contact closing
    // within its step held from the step's start (`forecast_activation`).
    if std::env::var_os("EMERGE_PROBE_FORECAST").is_some()
        && let Some(path) = config.total_lagrangian.as_mut()
    {
        path.settings.forecast_activation = true;
        println!("knob active: forecast_activation");
    }
    let mut material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    material.relaxation = Some(record.spectrum);
    let mut sim = Simulation::empty(config);
    let id = sim.register_material(Box::new(material)).0;
    let floor = config.boundary_thickness as f32;
    let _slab = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(16 * refine as i32, 2 * refine as i32))
            .at(Vec2::new(20.0 * refine as f32, floor + refine as f32))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    sim
}

/// The lazy slope decides as the formed slope would (`solve`'s line search):
/// the soil slab's brushed slide and wall impact (`probe_impact_anatomy`'s
/// scene, frames 0 to 100), the slope formed at every trial beside the
/// bracket's decision. No decision differs; the smallest margin is printed.
/// A later change to GMRES or the residual that broke the bracket's equality
/// would show here.
#[test]
fn the_lazy_slope_decides_as_the_formed_slope() {
    use crate::spacetime::total_lagrangian::hooks;
    let mut sim = soil_slab(1);
    hooks::check_slope(true);
    let _ = hooks::take_slope();
    let _ = hooks::take_slope_margin();
    let cell = f64::from(sim.config().dx_meters);
    let frame = f64::from(sim.config().dt);
    let floor = sim.config().boundary_thickness as f32;
    let (left, right) = (12.0f32, 28.0f32);
    let radius = 0.015 / sim.config().dx_meters;
    let mut brushed: Option<Vec2> = None;
    for n in 0..=100usize {
        if (60..90).contains(&n) && sim.total_lagrangian_frame().is_some() {
            let along = (n - 60) as f32 / 29.0;
            let target = Vec2::new(left + along * (right - left), floor + 1.0);
            let velocity = brushed.map_or(DVec2::ZERO, |last| {
                (target - last).as_dvec2() * cell / frame
            });
            brushed = Some(target);
            let p = sim.particles();
            let forces: Vec<(usize, DVec2)> = (0..p.len())
                .filter(|&i| (p.x[i] - target).length() <= radius)
                .map(|i| (i, (velocity - p.v[i].as_dvec2() * cell) / frame))
                .collect();
            sim.push_total_lagrangian_each(&forces);
        }
        sim.step();
    }
    hooks::check_slope(false);
    let [decisions, formed, mismatches] = hooks::take_slope();
    println!(
        "lazy slope: {decisions} line searches, {formed} slopes formed, {mismatches} differing decisions, smallest margin {:.3e} half-widths",
        hooks::take_slope_margin()
    );
    assert!(decisions > 0, "no line search ran");
    assert_eq!(
        mismatches, 0,
        "a bracket decision differed from the formed slope's"
    );
}

/// The soil window's scripted brush (`--smoke-brush`): frames 60 to 89 a
/// 1.5 cm brush crosses the slab at mid-height, left to right, as a force
/// held over each frame; then the slab slides on and meets the right wall.
/// Every try of frames 0-5 (the settling) and 92-110 (the impact) is
/// printed with the anatomy hook's fields: `dt, error / goal, rows /
/// goal^2, rest / (divisor^2 goal^2), order, unclamped, held, reaching,
/// outcome` (outcome 0 kept, 1 refused on its error, 2 refused
/// unconverged), and per frame the tries by order and outcome.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_impact_anatomy() {
    use crate::spacetime::total_lagrangian::hooks;
    // `EMERGE_PROBE_REFINE`: cells per 2 cm (1, 2, 4), the same slab and
    // brush in metres.
    let refine: usize = std::env::var("EMERGE_PROBE_REFINE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let mut sim = soil_slab(refine);
    // `EMERGE_PROBE_SLOPE_CHECK`: the line search forms its slope at every
    // trial beside the bracket's decision and counts the differences
    // (`hooks::check_slope`); off, only the counts.
    hooks::check_slope(std::env::var_os("EMERGE_PROBE_SLOPE_CHECK").is_some());
    let _ = hooks::take_slope();
    let _ = hooks::take_slope_margin();
    let cell = f64::from(sim.config().dx_meters);
    let frame = f64::from(sim.config().dt);
    let floor = sim.config().boundary_thickness as f32;
    let (left, right) = (12.0 * refine as f32, 28.0 * refine as f32);
    let radius = 0.015 / sim.config().dx_meters;
    let mut brushed: Option<Vec2> = None;
    let mut impact_tries = 0u32;
    // Count R1: the responses' time over the impact, every try's and the
    // kept tries' (`hooks::count_responses`), and the frames' wall time.
    let (mut responses_all, mut responses_kept, mut impact_wall) = (0.0, 0.0, 0.0);
    let last: usize = std::env::var("EMERGE_PROBE_LAST_FRAME")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(110);
    let mut counts = super::frame::LeverCounts::start();
    let mut allowed = 0.0f64;
    for n in 0..=last {
        let recorded = n <= 5 || (92..=110).contains(&n);
        hooks::set_anatomy(recorded);
        if (60..90).contains(&n) && sim.total_lagrangian_frame().is_some() {
            let along = (n - 60) as f32 / 29.0;
            let target = Vec2::new(left + along * (right - left), floor + refine as f32);
            let velocity = brushed.map_or(DVec2::ZERO, |last| {
                (target - last).as_dvec2() * cell / frame
            });
            brushed = Some(target);
            let p = sim.particles();
            let forces: Vec<(usize, DVec2)> = (0..p.len())
                .filter(|&i| (p.x[i] - target).length() <= radius)
                .map(|i| (i, (velocity - p.v[i].as_dvec2() * cell) / frame))
                .collect();
            sim.push_total_lagrangian_each(&forces);
        }
        let _ = hooks::take_responses();
        let _ = hooks::take_band_builds();
        let _ = hooks::take_exact_gaps();
        let _ = hooks::take_exact_factors();
        let _ = hooks::take_band_reads();
        let _ = hooks::take_response_use();
        let _ = hooks::take_exact_misses();
        let clock = std::time::Instant::now();
        sim.step();
        let wall = clock.elapsed().as_secs_f64();
        let (all, kept) = hooks::take_responses();
        let tries = hooks::take_anatomy();
        hooks::set_anatomy(false);
        let f = sim.total_lagrangian_frame().expect("on the path");
        counts.add(&f);
        allowed += f.ledger_allowance();
        if std::env::var_os("EMERGE_PROBE_LEDGER_FRAMES").is_some() {
            println!(
                "ledger frame {n}: balance {:+.6e} allowed so far {:.6e} | this frame residual_work {:.3e} contact_work_bound {:.3e} modal_energy_bound {:.3e} push_round_off {:.3e} rest_entry_loss {:+.3e} modal {} modal_rest {} steps {} rejected {}",
                f.balance,
                allowed,
                f.residual_work,
                f.contact_work_bound,
                f.modal_energy_bound,
                f.push_round_off,
                f.rest_entry_loss,
                f.modal,
                f.modal_rest,
                f.steps,
                f.rejected
            );
        }
        if (92..=110).contains(&n) {
            impact_tries += f.steps + f.rejected;
            (responses_all, responses_kept, impact_wall) = (
                responses_all + all,
                responses_kept + kept,
                impact_wall + wall,
            );
            println!(
                "  impact frame {n} responses: {:.1} ms in all tries, {:.1} ms in the kept ones, frame {:.1} ms",
                1e3 * all,
                1e3 * kept,
                1e3 * wall
            );
            // Count the band factors' size and cost, Newton's and
            // GMRES's iterations, and the frame's time by part (`Timing`),
            // every try's.
            let b = hooks::take_band_builds();
            if b[0] > 0.0 {
                println!(
                    "  impact frame {n} band: {} builds, mean size {:.0} width {:.0}, mean assembly {:.3} ms factor {:.3} ms | Newton {} GMRES {} iterations",
                    b[0],
                    b[1] / b[0],
                    b[2] / b[0],
                    1e3 * b[4] / b[0],
                    1e3 * b[5] / b[0],
                    f.newton,
                    f.gmres
                );
            }
            // `EMERGE_PROBE_EXACT_CHECK`: the exact Jacobian's products
            // against the step's.
            let (built, fallen) = hooks::take_exact_factors();
            if built + fallen > 0 {
                println!("  impact frame {n} exact factors: {built} built, {fallen} fell back");
            }
            let (fresh, evicted) = hooks::take_exact_misses();
            if fresh + evicted > 0 {
                println!(
                    "  impact frame {n} exact cache misses: {fresh} systems never seen, {evicted} seen before but evicted"
                );
            }
            let (solved, read_by_newton) = hooks::take_response_use();
            println!(
                "  impact frame {n} responses solved {solved}, read by a multipliers' Newton step {read_by_newton}"
            );
            let (solves, read, unread_builds) = hooks::take_band_reads();
            if solves > 0 {
                println!(
                    "  impact frame {n} approximate band: {solves} solves, {read} read its values, {unread_builds} builds never read"
                );
            }
            let (compared, unassembled, gap) = hooks::take_exact_gaps();
            if compared + unassembled > 0 {
                println!(
                    "  impact frame {n} exact Jacobian: {compared} products compared, largest relative gap {gap:.3e}, {unassembled} with no assembled form"
                );
            }
            let t = f.timing;
            println!(
                "  impact frame {n} parts (ms): residual {:.1} jacobian {:.1} (responses' {:.1}, push {:.1}) linearisation {:.1} band build {:.1} band solve {:.1} gmres {:.1} responses {:.1} contact {:.1} multipliers {:.1} grid {:.1} finishing {:.1} controller {:.1} | evaluations {} factorizations {}",
                1e3 * t.residual,
                1e3 * t.jacobian,
                1e3 * t.responses_jacobian,
                1e3 * t.push_derivative,
                1e3 * t.linearisation,
                1e3 * t.preconditioner_build,
                1e3 * t.preconditioner_solve,
                1e3 * t.gmres,
                1e3 * t.responses,
                1e3 * t.contact,
                1e3 * t.multipliers,
                1e3 * t.grid,
                1e3 * t.finishing,
                1e3 * t.controller,
                t.internal_evaluations,
                t.factorizations
            );
            println!(
                "  impact frame {n}: tries {} contacts {} kinetic {:.16e} J/m heat {:.16e} J/m relaxation heat {:.16e} balance {:+.16e}",
                f.steps + f.rejected,
                f.contacts,
                f.parts[0],
                f.heat,
                f.relaxation_heat,
                f.balance
            );
        }
        if n == last {
            println!("{}", counts.line("impact", &f));
            let (gap, compared) = hooks::take_collapse();
            if compared > 0 {
                println!(
                    "collapse check: {compared} directions compared, largest relative gap {gap:.3e}"
                );
            }
            println!(
                "R1: responses over frames 92-110 {:.1} ms, {:.1} ms in kept tries ({:.0} % in tries no kept one carries), frames {:.1} ms",
                1e3 * responses_all,
                1e3 * responses_kept,
                100.0 * (1.0 - responses_kept / responses_all.max(f64::MIN_POSITIVE)),
                1e3 * impact_wall
            );
            println!(
                "summary: tries over frames 92-110 {impact_tries}, kinetic at frame {n} {:.4} J/m, heat {:.6e} J/m, balance {:+.3e} J/m, rest frames {}, rest entry losses so far counted in balance",
                f.parts[0], f.heat, f.balance, f.modal_rest_frames
            );
            // The same at full precision (shortest round-trip form): the
            // identity check of a bit-identical lever.
            let p = sim.particles();
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            for (x, v) in p.x.iter().zip(&p.v) {
                for value in [x.x, x.y, v.x, v.y] {
                    hash = (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3);
                }
            }
            println!(
                "bits: kinetic {:?} heat {:?} balance {:?} state {hash:016x}",
                f.parts[0], f.heat, f.balance
            );
            let [decisions, formed, mismatches] = hooks::take_slope();
            println!(
                "lazy slope: {decisions} line searches, {formed} slopes formed, {mismatches} bracket decisions differing from the formed slope's, smallest margin {:.3e} half-widths",
                hooks::take_slope_margin()
            );
        }
        if !recorded {
            continue;
        }
        // Per order (0, 1, 2 and others) and outcome (kept, refused on its
        // error, refused unconverged).
        let mut table = [[0u32; 3]; 4];
        let mut rows_over = 0u32;
        // The refused tries' rows' energy split (`hooks::set_rows_split`):
        // summed over the refusals, and the refusals the held-through rows
        // alone would refuse (their part over a quarter of the goal).
        let (mut through, mut released, mut stuck, mut admitted, mut predicted) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut non_reaching = 0u32;
        // Refusals in which each class alone is over a quarter of the goal.
        let mut over = [0u32; 4];
        for t in &tries {
            let order = (t[4].max(0.0) as usize).min(3);
            let outcome = if t[8].is_nan() {
                0
            } else {
                (t[8] as usize).min(2)
            };
            table[order][outcome] += 1;
            if outcome == 1 && t[2] > 0.25 {
                rows_over += 1;
            }
            // Non-reaching refusals only: in a reaching pair the rows' part
            // decides nothing (`step_control`'s reaching branch).
            if outcome == 1 && t[7] == 0.0 {
                through += t[9];
                released += t[10];
                stuck += t[11];
                admitted += t[12];
                predicted += t[13];
                non_reaching += 1;
                for (k, part) in t[9..13].iter().enumerate() {
                    if *part > 0.25 {
                        over[k] += 1;
                    }
                }
            }
        }
        println!(
            "frame {n} rows split over the non-reaching refusals ({non_reaching}; sums of / goal^2): held through {through:.3e} (4 K_rows {predicted:.3e}), released {released:.3e}, not held at the start with start gap <= 0 {stuck:.3e}, with start gap > 0 {admitted:.3e}; refusals each alone exceeds a quarter in [through, released, gap <= 0, gap > 0]: {over:?}"
        );
        println!(
            "frame {n}: {} tries, kept {} refused {} | by order [kept, refused, unconverged]: 0 {:?} 1 {:?} 2 {:?} other {:?} | refused with rows / goal^2 > 1/4: {rows_over} | contacts {} | kinetic {:.3e} J/m",
            tries.len(),
            f.steps,
            f.rejected,
            table[0],
            table[1],
            table[2],
            table[3],
            f.contacts,
            f.parts[0]
        );
        for t in tries.iter().take(12) {
            println!(
                "    try dt {:.3e} error/goal {:.3e} rows/goal^2 {:.3e} rest {:.3e} order {} unclamped {:.3e} held {} reaching {} outcome {}",
                t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8]
            );
        }
    }
}
