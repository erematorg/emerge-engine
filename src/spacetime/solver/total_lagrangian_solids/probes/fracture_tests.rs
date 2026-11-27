//! Phase-field damage on the precise path (`Simulation::
//! enable_total_lagrangian_damage`, the strength-based model): a bar
//! stretched by its own motion, its damage solved by alternate minimisation
//! in each piece, its fracture work turned into heat in the frame's
//! balance.

use super::*;
use crate::matter::materials::relaxation::ViscoelasticRecord;
use crate::matter::materials::solid::phase_field::{
    Strength, corotated_uniaxial_energy, kamarei_fitted_delta,
};
use crate::{CorotatedMaterial, FromSI, SimConfig};
use glam::IVec2;

/// What one run of the stretched bar ends with: the fracture work (per
/// frame and in all), the surface functional, the particles fully broken,
/// the frames' counts, and the frame the model gap stopped it in (none: all
/// four ran).
struct BarRun {
    frame_fracture: Vec<f64>,
    /// Each frame's kinetic energy at its end, and its rejected tries.
    frame_kinetic: Vec<f64>,
    frame_rejected: Vec<u32>,
    /// At the first frame's end, the broken zones (`d >= 0.99`) as ranges
    /// of the reference `x` (m) of their particles, joined where columns
    /// are next to each other.
    first_zones: Vec<(f64, f64)>,
    gap: Option<u32>,
    fracture: f64,
    surface: f64,
    broken: usize,
    unconverged: u32,
    steps: u32,
}

/// A Plasticine bar (its measured relaxed moduli and density, the corotated
/// law without its relaxation branches), 16 cells by 2, in free space,
/// given a velocity growing linearly from its centre, so it stretches, run
/// four frames at the controller's `tolerance`.
///
/// Test constants, not a material's (Plasticine has no measured strength
/// nor toughness): the tensile strength at 2 % of the law's `2 mu`, the
/// hydrostatic one 3/2 of it (Kamarei's PDMS ratio), `Gc = 75 J/m^2`
/// (Kamarei's Table 1), `eps = 2` cells, `delta` Kamarei's fitted eq. 25
/// (the declared start until the engine's own pure-shear calibration).
///
/// `damage_keep_broken` is on: the uniformly overstressed bar breaks a
/// whole zone at once whatever the step (a uniform state past its strength
/// is unstable), so refusing a step that reaches `d = 1` halves it to the
/// floor. Whether keeping it converges in `dt` is what
/// `the_bar_fracture_converges_in_dt` measures, before the default may
/// change.
///
/// Checked every frame: the balance (the fracture work counted as heat)
/// within the ledger's allowance plus round-off; the fracture work never
/// negative; no structural guard firing; every kept damage error within its
/// a priori bound. Broken matter keeps its compressive volume stiffness
/// (`Damage`); were a broken zone still crushed through zero volume (the
/// declared model gap), the run would stop there, reported
/// (`TotalLagrangianFrame::model_gap`), and the frames after it not run.
fn stretched_bar(tolerance: f64) -> BarRun {
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let dx = 0.01f32;
    let mut config = SimConfig::earth(64, dx, 1.0 / 60.0);
    config.gravity = Vec2::ZERO;
    let mut path = TotalLagrangianConfig::new(tolerance);
    path.settings.damage_keep_broken = true;
    config.total_lagrangian = Some(path);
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
    let (lambda, mu) = sim.total_lagrangian.as_ref().expect("on the path").solids[0].lame();
    let tensile = 2.0 * mu * 0.02;
    let strength = Strength {
        tensile,
        hydrostatic: 1.5 * tensile,
    };
    let (gc, eps) = (75.0, 2.0 * f64::from(dx));
    let w_ts = corotated_uniaxial_energy(tensile, lambda, mu).expect("below the peak stress");
    let delta = kamarei_fitted_delta(strength, w_ts, gc, eps);
    let (cut, unseen) = sim
        .enable_total_lagrangian_damage((gc, strength), (eps, delta))
        .expect("the corotated bar takes damage");
    println!(
        "tolerance {tolerance:e}: damage field {cut} cut domains, {unseen} unseen nodes, delta {delta:.3}"
    );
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
    let (mut allowed, mut fracture, mut steps) = (0.0, 0.0, 0);
    let mut counts = super::frame::LeverCounts::start();
    let (mut frame_fracture, mut gap) = (Vec::new(), None);
    let (mut frame_kinetic, mut frame_rejected) = (Vec::new(), Vec::new());
    let mut first_zones: Vec<(f64, f64)> = Vec::new();
    for frame in 1..=4 {
        sim.step();
        let f = sim.total_lagrangian_frame().expect("on the path");
        allowed += f.ledger_allowance();
        fracture += f.fracture_work;
        frame_fracture.push(f.fracture_work);
        counts.add(&f);
        frame_kinetic.push(f.parts[0]);
        frame_rejected.push(f.rejected);
        if frame == 1 {
            let state = sim.total_lagrangian.as_ref().expect("on the path");
            let mut xs: Vec<f64> = (0..state.particles)
                .filter(|&p| state.solids[p].damage.is_some_and(|d| d.d0 >= 0.99))
                .map(|p| state.reference[p].x)
                .collect();
            xs.sort_by(f64::total_cmp);
            let column = 0.5 * f64::from(dx);
            for x in xs {
                match first_zones.last_mut() {
                    Some((_, end)) if x - *end <= 1.5 * column => *end = x,
                    _ => first_zones.push((x, x)),
                }
            }
        }
        steps += f.steps;
        let round_off = 64.0
            * f64::EPSILON
            * (f.parts.iter().map(|e| e.abs()).sum::<f64>() + f.heat.abs() + f.start_energy.abs());
        println!(
            "frame {frame}: balance {:+.3e} (allowed {:.3e}), fracture work {:.3e}, surface functional {:.3e}, alternations {}, cycles {}, refusals {} (guard {}), sign ties {}, broken compressed {}, error / bound {:.3e}, KKT {:.2e}, unresolved {}, unconverged {}, steps {} rejected {}, at floor {}, model gap {}, heat total {:.6e}, energy {:.6e}",
            f.balance,
            allowed + round_off,
            f.fracture_work,
            f.crack_total,
            f.damage_alternations,
            f.damage_cycles,
            f.damage_refusals,
            f.damage_guard_refusals,
            f.damage_sign_ties,
            f.broken_compressed,
            f.damage_error_ratio,
            f.damage_kkt,
            f.damage_unresolved,
            f.unconverged,
            f.steps,
            f.rejected,
            f.at_floor,
            f.model_gap,
            f.heat,
            f.energy
        );
        assert!(
            f.fracture_work >= 0.0,
            "frame {frame}: negative fracture work"
        );
        assert_eq!(f.damage_guard_refusals, 0, "frame {frame}: the guard fired");
        assert!(f.damage_error_ratio <= 1.0, "frame {frame}");
        assert!(
            f.balance.abs() <= allowed + round_off,
            "frame {frame}: balance {:e} beyond {:e}",
            f.balance,
            allowed + round_off
        );
        if f.model_gap {
            gap = Some(frame);
            break;
        }
    }
    let f = sim.total_lagrangian_frame().expect("on the path");
    println!("{}", counts.line("stretched bar", &f));
    let state = sim.total_lagrangian.as_ref().expect("on the path");
    let broken = state.solids[..state.particles]
        .iter()
        .filter(|s| s.damage.is_some_and(|d| d.d0 == 1.0))
        .count();
    BarRun {
        frame_fracture,
        frame_kinetic,
        frame_rejected,
        first_zones,
        gap,
        fracture,
        surface: f.crack_total,
        broken,
        unconverged: f.unconverged,
        steps,
    }
}

/// The closed crack: the fracture tests' bar with a band two particles
/// wide across its middle broken beforehand (`d = 1` on every node it
/// reaches), then pushed together from both ends (velocity growing linearly
/// from the centre, inward, 10 1/s). Broken matter keeps its compressive
/// volume stiffness (`Damage`), so the band carries the compression: no
/// model gap, its particles' volume stays bounded away from zero, and every
/// frame's balance closes within the ledger's allowance plus round-off.
#[test]
fn a_closed_crack_carries_compression() {
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let dx = 0.01f32;
    let mut config = SimConfig::earth(64, dx, 1.0 / 60.0);
    config.gravity = Vec2::ZERO;
    let mut path = TotalLagrangianConfig::new(1e-2);
    path.settings.damage_keep_broken = true;
    config.total_lagrangian = Some(path);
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
    let (lambda, mu) = sim.total_lagrangian.as_ref().expect("on the path").solids[0].lame();
    let tensile = 2.0 * mu * 0.02;
    let strength = Strength {
        tensile,
        hydrostatic: 1.5 * tensile,
    };
    let (gc, eps) = (75.0, 2.0 * f64::from(dx));
    let w_ts = corotated_uniaxial_energy(tensile, lambda, mu).expect("below the peak stress");
    sim.enable_total_lagrangian_damage(
        (gc, strength),
        (eps, kamarei_fitted_delta(strength, w_ts, gc, eps)),
    )
    .expect("the corotated bar takes damage");
    // The band: the particles within one cell of the bar's centre line.
    let (band, kicks): (Vec<usize>, Vec<(usize, DVec2)>) = {
        let state = sim.total_lagrangian.as_ref().expect("on the path");
        let centre = state.x[..state.particles]
            .iter()
            .fold(DVec2::ZERO, |sum, q| sum + *q)
            / state.particles as f64;
        let band = (0..state.particles)
            .filter(|&p| (state.x[p].x - centre.x).abs() < 0.5 * f64::from(dx))
            .collect();
        let kicks = (0..state.particles)
            .map(|p| (p, DVec2::new(-10.0 * (state.x[p].x - centre.x), 0.0)))
            .collect();
        (band, kicks)
    };
    {
        let state = sim.total_lagrangian.as_mut().expect("on the path");
        let cache = state.cache.as_mut().expect("stepped once");
        cache
            .damage
            .as_mut()
            .expect("damage enabled")
            .break_particles(&cache.grid, &band);
    }
    sim.kick_total_lagrangian_each(&kicks);
    let mut allowed = 0.0;
    let mut least_j = f64::INFINITY;
    for frame in 1..=4 {
        sim.step();
        let f = sim.total_lagrangian_frame().expect("on the path");
        allowed += f.ledger_allowance();
        let round_off = 64.0
            * f64::EPSILON
            * (f.parts.iter().map(|e| e.abs()).sum::<f64>() + f.heat.abs() + f.start_energy.abs());
        let state = sim.total_lagrangian.as_ref().expect("on the path");
        let band_j = band
            .iter()
            .map(|&p| state.f[p].determinant())
            .fold(f64::INFINITY, f64::min);
        least_j = least_j.min(band_j);
        let broken = band
            .iter()
            .filter(|&&p| state.solids[p].damage.is_some_and(|d| d.d0 >= 0.99))
            .count();
        println!(
            "closed crack frame {frame}: balance {:+.3e} (allowed {:.3e}), band's least det F {band_j:.4}, band particles broken {broken}/{}, fracture work {:.3e}, model gap {}, unconverged {}",
            f.balance,
            allowed + round_off,
            band.len(),
            f.fracture_work,
            f.model_gap,
            f.unconverged
        );
        assert!(!f.model_gap, "frame {frame}: the closed crack collapsed");
        assert!(
            f.balance.abs() <= allowed + round_off,
            "frame {frame}: balance {:e} beyond {:e}",
            f.balance,
            allowed + round_off
        );
    }
    assert!(least_j > 0.0, "the band inverted: least det F {least_j}");
}

/// The stretched bar's ledger closes every frame with the fracture
/// work as heat, and the stretch does fracture work.
#[test]
fn a_stretched_bar_books_its_fracture_work() {
    let _ = crate::spacetime::total_lagrangian::hooks::take_damage_stops();
    let run = stretched_bar(1e-2);
    let [first_order, step_zero, round_off] =
        crate::spacetime::total_lagrangian::hooks::take_damage_stops();
    println!(
        "stretched bar: damage solves ended at first order {first_order}, on a zero model step {step_zero}, on round-off {round_off} (shared counter: run this test alone)"
    );
    println!(
        "stretched bar: fracture work {:.4e} (per frame {:?}), surface functional {:.4e}, broken particles {}, steps {}, model gap in frame {:?}",
        run.fracture, run.frame_fracture, run.surface, run.broken, run.steps, run.gap
    );
    assert_eq!(run.unconverged, 0, "unconverged steps");
    assert!(run.fracture > 0.0, "the stretch did fracture work");
    // Broken matter resists compaction: the broken band no longer collapses
    // through zero volume (it did, frame 2, before it kept its bulk).
    assert_eq!(run.gap, None, "the run stopped on the model gap");
}

/// The stretched bar in `dt`: the same bar at the controller's tolerance halved twice
/// (its steps shorten with it). Measured, not asserted beyond the ledger: the
/// first frame's fracture work (before the broken zone is crushed, the
/// model gap), and its successive differences (they must shrink for the
/// kept `d = 1` steps to converge in `dt`; if they do not, the refusal
/// stays the default).
#[test]
fn the_bar_fracture_converges_in_dt() {
    let runs: Vec<(f64, BarRun)> = [1e-2, 5e-3, 2.5e-3]
        .into_iter()
        .map(|tolerance| (tolerance, stretched_bar(tolerance)))
        .collect();
    for (tolerance, run) in &runs {
        println!(
            "stretched bar in dt: tolerance {tolerance:e}: first frame's fracture work {:.6e}, in all {:.6e}, surface functional {:.6e}, broken {}, steps {}, model gap in frame {:?}",
            run.frame_fracture[0], run.fracture, run.surface, run.broken, run.steps, run.gap
        );
    }
    let gaps: Vec<f64> = runs
        .windows(2)
        .map(|pair| (pair[1].1.frame_fracture[0] - pair[0].1.frame_fracture[0]).abs())
        .collect();
    println!(
        "stretched bar in dt: fracture work differences {gaps:?}, ratio {:.3}",
        gaps[0] / gaps[1]
    );
    for (_, run) in &runs {
        assert_eq!(run.unconverged, 0);
    }
}

/// A matter change under damage stops with a reported model gap: the
/// field's nodes are those of the matter it was enabled on, and nothing
/// carries them to the rebuilt grid yet (`controlled_step`'s guard).
#[test]
fn a_matter_change_under_damage_reports_a_model_gap() {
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
            .box_of(IVec2::new(8, 2))
            .at(Vec2::new(32.0, 32.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    sim.step();
    let (lambda, mu) = sim.total_lagrangian.as_ref().expect("on the path").solids[0].lame();
    let tensile = 2.0 * mu * 0.02;
    let strength = Strength {
        tensile,
        hydrostatic: 1.5 * tensile,
    };
    let (gc, eps) = (75.0, 2.0 * f64::from(dx));
    let w_ts = corotated_uniaxial_energy(tensile, lambda, mu).expect("below the peak stress");
    sim.enable_total_lagrangian_damage(
        (gc, strength),
        (eps, kamarei_fitted_delta(strength, w_ts, gc, eps)),
    )
    .expect("the corotated bar takes damage");
    sim.step();
    let f = sim.total_lagrangian_frame().expect("on the path");
    assert!(!f.model_gap, "no matter change, no gap");
    sim.total_lagrangian.as_mut().expect("on the path").mass[0] *= 0.5;
    sim.step();
    let f = sim.total_lagrangian_frame().expect("on the path");
    assert!(f.model_gap, "the matter changed under damage without a gap");
}

/// The data of an offline animation: the fracture tests' bar, longer and
/// wider (24 cells by 4), with a notch (the two lowest particle rows of its
/// two middle columns broken beforehand, `d = 1`), its two end quarters
/// thrown outward at `v` (1.2 m/s, `EMERGE_PROBE_SPEED`): each sends a
/// tension wave of strain about `v / c0` inward, below the strength alone,
/// and where the two meet, in the middle, the tension doubles past it (a
/// spall). Recorded every 1/6000 s: each particle's position and damage,
/// the fracture work so far and the energy, written as JSON to
/// `EMERGE_PROBE_OUT`. The same test constants as `stretched_bar` (not a
/// measured material's strength nor toughness).
#[test]
#[ignore = "offline animation data: run with --ignored --nocapture, EMERGE_PROBE_OUT set"]
fn probe_bar_fracture_frames() {
    let out = std::env::var("EMERGE_PROBE_OUT").expect("EMERGE_PROBE_OUT names the JSON file");
    let frames: usize = std::env::var("EMERGE_PROBE_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let speed: f64 = std::env::var("EMERGE_PROBE_SPEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.2);
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let dx = 0.01f32;
    let frame_s = 1.0 / 6000.0;
    let mut config = SimConfig::earth(64, dx, frame_s as f32);
    config.min_dt = config.min_dt.min(config.dt);
    config.gravity = Vec2::ZERO;
    let mut path = TotalLagrangianConfig::new(1e-2);
    path.settings.damage_keep_broken = true;
    config.total_lagrangian = Some(path);
    let material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    let mut sim = Simulation::empty(config);
    let id = sim.register_material(Box::new(material)).0;
    let _bar = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(24, 4))
            .at(Vec2::new(32.0, 32.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    sim.step();
    let (lambda, mu) = sim.total_lagrangian.as_ref().expect("on the path").solids[0].lame();
    let tensile = 2.0 * mu * 0.02;
    let strength = Strength {
        tensile,
        hydrostatic: 1.5 * tensile,
    };
    let (gc, eps) = (75.0, 2.0 * f64::from(dx));
    let w_ts = corotated_uniaxial_energy(tensile, lambda, mu).expect("below the peak stress");
    sim.enable_total_lagrangian_damage(
        (gc, strength),
        (eps, kamarei_fitted_delta(strength, w_ts, gc, eps)),
    )
    .expect("the corotated bar takes damage");
    let (notch, kicks): (Vec<usize>, Vec<(usize, DVec2)>) = {
        let state = sim.total_lagrangian.as_ref().expect("on the path");
        let n = state.particles;
        let centre = state.x[..n].iter().fold(DVec2::ZERO, |sum, q| sum + *q) / n as f64;
        let bottom = state.x[..n]
            .iter()
            .map(|q| q.y)
            .fold(f64::INFINITY, f64::min);
        let h = 0.5 * f64::from(dx);
        let half = state.x[..n]
            .iter()
            .map(|q| (q.x - centre.x).abs())
            .fold(0.0, f64::max);
        let notch = (0..n)
            .filter(|&p| (state.x[p].x - centre.x).abs() < h && state.x[p].y < bottom + 1.5 * h)
            .collect();
        let kicks = (0..n)
            .filter(|&p| (state.x[p].x - centre.x).abs() > 0.5 * half)
            .map(|p| {
                (
                    p,
                    DVec2::new(speed * (state.x[p].x - centre.x).signum(), 0.0),
                )
            })
            .collect();
        (notch, kicks)
    };
    {
        let state = sim.total_lagrangian.as_mut().expect("on the path");
        let cache = state.cache.as_mut().expect("stepped once");
        cache
            .damage
            .as_mut()
            .expect("damage enabled")
            .break_particles(&cache.grid, &notch);
    }
    sim.kick_total_lagrangian_each(&kicks);
    let snapshot = |sim: &Simulation, t: f64, fracture: f64| -> String {
        let state = sim.total_lagrangian.as_ref().expect("on the path");
        let n = state.particles;
        let xs: Vec<String> = state.x[..n]
            .iter()
            .map(|q| format!("[{:.6e},{:.6e}]", q.x, q.y))
            .collect();
        let ds: Vec<String> = state.solids[..n]
            .iter()
            .map(|s| format!("{:.4}", s.damage.map_or(0.0, |d| d.d0)))
            .collect();
        let energy = sim.total_lagrangian_frame().map_or(0.0, |f| f.energy);
        format!(
            "{{\"t\":{t:.6e},\"fracture\":{fracture:.6e},\"energy\":{energy:.6e},\"x\":[{}],\"d\":[{}]}}",
            xs.join(","),
            ds.join(",")
        )
    };
    let mut records = vec![snapshot(&sim, 0.0, 0.0)];
    let mut fracture = 0.0;
    for frame in 1..=frames {
        sim.step();
        let f = sim.total_lagrangian_frame().expect("on the path");
        fracture += f.fracture_work;
        println!(
            "animation frame {frame}: fracture work {:.4e} J/m in all, balance {:+.3e}, model gap {}",
            fracture, f.balance, f.model_gap
        );
        let gap = f.model_gap;
        records.push(snapshot(&sim, frame as f64 * frame_s, fracture));
        if gap {
            break;
        }
    }
    let json = format!(
        "{{\"cell\":{},\"speed\":{speed},\"notch\":{:?},\"frames\":[{}]}}",
        f64::from(dx),
        notch,
        records.join(",")
    );
    std::fs::write(&out, json).expect("the JSON file is writable");
    println!("animation: {} frames written to {out}", records.len());
}

/// The stretched bar in `dt` at one more halving of the controller's
/// tolerance (`1.25e-3`), beside `the_bar_fracture_converges_in_dt`'s three:
/// the first frame's fracture work, to see whether the successive
/// differences keep shrinking by the same ratio.
#[test]
#[ignore = "convergence probe: run with --ignored --nocapture"]
fn probe_bar_fracture_at_the_fourth_tolerance() {
    let run = stretched_bar(1.25e-3);
    println!(
        "stretched bar in dt: tolerance 1.25e-3: first frame's fracture work {:.6e}, in all {:.6e}, steps {}, model gap in frame {:?}, unconverged {}",
        run.frame_fracture[0], run.fracture, run.steps, run.gap, run.unconverged
    );
}

/// The stretched bar at fixed steps, the controller taken out: the longest
/// step set by `EMERGE_PROBE_LARGEST` (s) and a tolerance no step fails, so
/// each step is taken at that length (a refused damage solve still halves
/// one; the frame's rejected count says how often). Run once per step length
/// (1e-4, 5e-5, 2.5e-5, 1.25e-5): if the first frame's fracture work
/// converges here and not under the controller, the controller does not
/// see the damage; if not, the event's time discretisation or the path is
/// at fault.
///
/// Measured (kept halves 5e-5, 2.5e-5, 1.25e-5, 6.25e-6 s, none rejected):
/// first frame's fracture work 4.6795, 4.8870, 4.5820, 4.6340 J/m and its
/// end kinetic energy 5.6593, 5.4117, 5.7639, 5.7298 J/m, alternating in
/// sign, not converging. One broken zone each time, centred, its width a
/// whole number of particle columns: 16, 14, 16, 16 (the 14-column run the
/// outlier); the three same-width runs still alternate. The uniformly
/// stretched bar is past its strength everywhere at once, an unstable
/// state, so it is not a convergence test (an open observation, not a
/// conclusion); `probe_notched_spall_in_dt` is.
#[test]
#[ignore = "convergence probe: run with --ignored --nocapture, EMERGE_PROBE_LARGEST set"]
fn probe_bar_fracture_at_fixed_steps() {
    let largest: f64 = std::env::var("EMERGE_PROBE_LARGEST")
        .ok()
        .and_then(|v| v.parse().ok())
        .expect("EMERGE_PROBE_LARGEST names the step length");
    let run = stretched_bar(1e6);
    println!(
        "stretched bar at fixed steps {largest:e} s (kept halves of {:e} s): first frame's fracture work {:.9e}, its end kinetic energy {:.9e}, rejected {}, in all {:.6e}, steps {}, model gap in frame {:?}, unconverged {}",
        0.5 * largest,
        run.frame_fracture[0],
        run.frame_kinetic[0],
        run.frame_rejected[0],
        run.fracture,
        run.steps,
        run.gap,
        run.unconverged
    );
    println!(
        "stretched bar at fixed steps {largest:e} s: frame 1 broken zones (reference x, m) {:?}",
        run.first_zones
    );
}

/// The notched spall bar (`probe_bar_fracture_frames`'s scene) in `dt`:
/// frames of 5e-4 s over 10 ms, at the controller's tolerance
/// `EMERGE_PROBE_SPALL_TOLERANCE` (1e-2 by default; `1e6` with
/// `EMERGE_PROBE_LARGEST` set gives fixed steps). Recorded: the fracture
/// work so far and the kinetic energy at each frame's end, the first frame
/// in which a particle outside the notch is fully broken, and the broken
/// zones at the end (reference `x`, m), the kinetic energy averaged over
/// 8-10 ms, each fragment's centre-of-mass velocity at 10 ms (free of the
/// ringing's phase; a spall experiment measures the free surface's), and
/// the steps and rejected tries of the first frame, where the break starts.
/// Here the notch and the meeting of the two tension waves fix where the
/// bar breaks, so the run is a convergence test, unlike the uniformly
/// stretched bar. The fracture work converges at first order in `dt`, as
/// expected: the damage is solved at each step's end (a backward-Euler
/// update in `d`), so its time error is `O(dt)` even though the mechanics'
/// midpoint step is second order. Measured at fixed steps (kept halves
/// 5e-5, 2.5e-5, 1.25e-5, 6.25e-6 s): the fracture work at 10 ms 2.5618,
/// 2.4810, 2.4690, 2.4637 J/m (ratios of the differences 6.7, 2.3); the
/// fragments' separation velocity 1.13168, 1.13625, 1.14149, 1.14135 m/s;
/// the same zone (10 columns) and the first break in the first 0.5 ms in
/// every run. Under the controller (tolerance 1e-2 to 1.25e-3) the
/// separation velocity is within 0.3 % of the fixed steps' finest, and the
/// steps in the first frame grow 12, 16, 22, 28.
#[test]
#[ignore = "convergence probe: run with --ignored --nocapture"]
fn probe_notched_spall_in_dt() {
    let tolerance: f64 = std::env::var("EMERGE_PROBE_SPALL_TOLERANCE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1e-2);
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let dx = 0.01f32;
    let frame_s = 5e-4;
    let mut config = SimConfig::earth(64, dx, frame_s as f32);
    config.min_dt = config.min_dt.min(config.dt);
    config.gravity = Vec2::ZERO;
    let mut path = TotalLagrangianConfig::new(tolerance);
    path.settings.damage_keep_broken = true;
    config.total_lagrangian = Some(path);
    let material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    let mut sim = Simulation::empty(config);
    let id = sim.register_material(Box::new(material)).0;
    let _bar = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(24, 4))
            .at(Vec2::new(32.0, 32.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    sim.step();
    let (lambda, mu) = sim.total_lagrangian.as_ref().expect("on the path").solids[0].lame();
    let tensile = 2.0 * mu * 0.02;
    let strength = Strength {
        tensile,
        hydrostatic: 1.5 * tensile,
    };
    let (gc, eps) = (75.0, 2.0 * f64::from(dx));
    let w_ts = corotated_uniaxial_energy(tensile, lambda, mu).expect("below the peak stress");
    sim.enable_total_lagrangian_damage(
        (gc, strength),
        (eps, kamarei_fitted_delta(strength, w_ts, gc, eps)),
    )
    .expect("the corotated bar takes damage");
    let speed = 1.2;
    let (notch, kicks): (Vec<usize>, Vec<(usize, DVec2)>) = {
        let state = sim.total_lagrangian.as_ref().expect("on the path");
        let n = state.particles;
        let centre = state.x[..n].iter().fold(DVec2::ZERO, |sum, q| sum + *q) / n as f64;
        let bottom = state.x[..n]
            .iter()
            .map(|q| q.y)
            .fold(f64::INFINITY, f64::min);
        let h = 0.5 * f64::from(dx);
        let half = state.x[..n]
            .iter()
            .map(|q| (q.x - centre.x).abs())
            .fold(0.0, f64::max);
        let notch = (0..n)
            .filter(|&p| (state.x[p].x - centre.x).abs() < h && state.x[p].y < bottom + 1.5 * h)
            .collect();
        let kicks = (0..n)
            .filter(|&p| (state.x[p].x - centre.x).abs() > 0.5 * half)
            .map(|p| {
                (
                    p,
                    DVec2::new(speed * (state.x[p].x - centre.x).signum(), 0.0),
                )
            })
            .collect();
        (notch, kicks)
    };
    {
        let state = sim.total_lagrangian.as_mut().expect("on the path");
        let cache = state.cache.as_mut().expect("stepped once");
        cache
            .damage
            .as_mut()
            .expect("damage enabled")
            .break_particles(&cache.grid, &notch);
    }
    sim.kick_total_lagrangian_each(&kicks);
    let (mut fracture, mut steps, mut rejected) = (0.0, 0, 0);
    let mut first_break = None;
    let mut frames_out = Vec::new();
    let mut first_frame = (0, 0);
    for frame in 1..=20 {
        sim.step();
        let f = sim.total_lagrangian_frame().expect("on the path");
        fracture += f.fracture_work;
        steps += f.steps;
        rejected += f.rejected;
        frames_out.push((fracture, f.parts[0]));
        if frame == 1 {
            first_frame = (f.steps, f.rejected);
        }
        let state = sim.total_lagrangian.as_ref().expect("on the path");
        if first_break.is_none()
            && (0..state.particles).any(|p| {
                !notch.contains(&p) && state.solids[p].damage.is_some_and(|d| d.d0 >= 0.99)
            })
        {
            first_break = Some(frame);
        }
        assert!(!f.model_gap, "frame {frame}: model gap");
    }
    let state = sim.total_lagrangian.as_ref().expect("on the path");
    let mut xs: Vec<f64> = (0..state.particles)
        .filter(|&p| state.solids[p].damage.is_some_and(|d| d.d0 >= 0.99))
        .map(|p| state.reference[p].x)
        .collect();
    xs.sort_by(f64::total_cmp);
    let mut zones: Vec<(f64, f64)> = Vec::new();
    for x in xs {
        match zones.last_mut() {
            Some((_, end)) if x - *end <= 0.75 * f64::from(dx) => *end = x,
            _ => zones.push((x, x)),
        }
    }
    let at = |k: usize| frames_out[k - 1];
    let ke_mean = (16..=20).map(|k| at(k).1).sum::<f64>() / 5.0;
    let centre_ref = state.reference[..state.particles]
        .iter()
        .map(|q| q.x)
        .sum::<f64>()
        / state.particles as f64;
    let fragment = |left: bool| {
        let (mut m, mut mv) = (0.0, 0.0);
        for p in 0..state.particles {
            if (state.reference[p].x < centre_ref) == left {
                m += state.mass[p];
                mv += state.mass[p] * state.v[p].x;
            }
        }
        mv / m
    };
    let (v_left, v_right) = (fragment(true), fragment(false));
    println!(
        "notched spall, tolerance {tolerance:e}, largest {:?}: kinetic energy averaged over 8-10 ms {ke_mean:.9e}, fragments' velocities {v_left:.9e} {v_right:.9e} m/s (separation {:.9e}), first frame steps {} rejected {}",
        std::env::var("EMERGE_PROBE_LARGEST").ok(),
        v_right - v_left,
        first_frame.0,
        first_frame.1
    );
    println!(
        "notched spall, tolerance {tolerance:e}, largest {:?}: fracture work at 2.5/5/10 ms {:.9e} {:.9e} {:.9e}, kinetic energy at 10 ms {:.9e}, first break outside the notch in frame {:?} (of 0.5 ms), zones {:?}, steps {steps}, rejected {rejected}",
        std::env::var("EMERGE_PROBE_LARGEST").ok(),
        at(5).0,
        at(10).0,
        at(20).0,
        at(20).1,
        first_break,
        zones
    );
}
