//! The real-time harness: tests/replay_ledger.rs's block and replay writer, copied
//! unchanged except for the configuration (`EMERGE_RT_CONFIG`: `stepped`, `modal` flight,
//! `handoff` sub-frame) and the header's build label
//! (`EMERGE_REPLAY_BUILD`). In-crate because its knobs exist only in the
//! library's test build.

use super::TotalLagrangianConfig;
use crate::materials::MaterialModel;
use crate::materials::physical_props::Elastic;
use crate::materials::relaxation::ViscoelasticRecord;
use crate::materials::solid::viscoplastic_records::ViscoplasticRecord;
use crate::{CorotatedMaterial, FromSI, SimConfig, Simulation, SpawnRegion};
use glam::{IVec2, Vec2};

/// The 8 x 4 cm block of the material `made` builds, `props`' density,
/// dropped `lift` cells, at the step tolerance `tolerance`, its free frames
/// flown by its modes when `modal`.
fn block(
    (tolerance, configuration): (f64, &str),
    lift: f32,
    made: &dyn Fn(&SimConfig) -> Box<dyn MaterialModel>,
    props: &Elastic,
) -> Simulation {
    // N cells through the block's 4 cm, h = 4/n
    // cm, the physical scene unchanged; n = 4 is today's block bit for bit.
    let n = cells_across();
    let cell_m = match n {
        1 => 0.04,
        2 => 0.02,
        4 => 0.01,
        8 => 0.005,
        _ => 0.04 / n as f32,
    };
    let lift = lift * n as f32 / 4.0;
    let mut config = SimConfig::earth(10 * n as usize, cell_m, 1.0 / 60.0);
    let path = TotalLagrangianConfig::new(tolerance);
    // The engine's modal rest asked for on
    // the configuration (`EMERGE_RT_MODAL_REST`), nothing else changed.
    let mut path = if std::env::var_os("EMERGE_RT_MODAL_REST").is_some() {
        println!("knob active: modal rest");
        path.with_modal_rest()
    } else {
        path
    };
    // Acary's forecast activation (RR-7151, eqs.
    // 16e and 18, gamma 1) asked for (`EMERGE_RT_FORECAST`).
    if std::env::var_os("EMERGE_RT_FORECAST").is_some() {
        println!("knob active: forecast activation (gamma 1)");
        path.settings.forecast_activation = true;
    }
    config.total_lagrangian = Some(match configuration {
        "stepped" => path,
        "modal" => path.with_modal_flight(),
        "handoff" => path.with_subframe_handoff(),
        other => panic!("EMERGE_RT_CONFIG {other}: stepped, modal or handoff"),
    });
    let mut sim = Simulation::empty(config);
    // A Coulomb floor (`EMERGE_PROBE_FLOOR_FRICTION`, its coefficient; default
    // the frictionless walls): every wall then takes it, as the path takes one
    // coefficient for every contact.
    if let Some(mu) = std::env::var("EMERGE_PROBE_FLOOR_FRICTION")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
    {
        println!("knob active: Coulomb walls, friction coefficient {mu}");
        sim.add_boundary_condition(Box::new(crate::boundary::FrictionBoundary::new(
            config.boundary_thickness,
            mu,
        )));
    }
    let id = sim.register_material(made(&config)).0;
    let floor = config.boundary_thickness as f32;
    let _block = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(2 * n, n))
            .at(Vec2::new(5.0 * n as f32, floor + lift + n as f32 / 2.0))
            .spacing(0.5)
            .material(id)
            .mass_from(props, &config),
    );
    sim
}

/// One frame of the replay: the format of `total_lagrangian_path.rs`
/// (time, positions m, speeds m/s, energy, heat, balance J/m, contacts) and
/// the ledger, J/m: the energy's parts (kinetic, stored, gravity's), this
/// frame's heat by origin (plastic work, relaxation branches, dashpots;
/// friction's work), the walls' normal work, the bound the solves allow on
/// the balance accumulated to this frame; the steps and rejected tries,
/// whether the frame was flown by the modes, and its wall time, ms.
fn frame_json(sim: &Simulation, time: f64, allowed: f64) -> String {
    let dx = f64::from(sim.config().dx_meters);
    let p = sim.particles();
    let f = sim.total_lagrangian_frame().expect("the path is on");
    let positions: Vec<String> =
        p.x.iter()
            .map(|q| format!("[{:.6},{:.6}]", f64::from(q.x) * dx, f64::from(q.y) * dx))
            .collect();
    let speeds: Vec<String> =
        p.v.iter()
            .map(|v| format!("{:.5}", f64::from(v.length()) * dx))
            .collect();
    let ledger = format!(
        "{{\"kinetic\":{:.9e},\"stored\":{:.9e},\"gravity\":{:.9e},\"plastic_heat\":{:.6e},\"relaxation_heat\":{:.6e},\"dashpot_heat\":{:.6e},\"friction_work\":{:.6e},\"contact_work\":{:.6e},\"allowed\":{:.3e}}}",
        f.parts[0],
        f.parts[1],
        f.parts[2],
        f.plastic_work,
        f.relaxation_heat,
        f.dissipated,
        f.friction_work,
        f.contact_work,
        allowed
    );
    format!(
        "{{\"time\":{time:.6},\"positions\":[{}],\"speed_m_s\":[{}],\"energy\":{:.9e},\"heat\":{:.9e},\"balance\":{:.3e},\"contacts\":{},\"ledger\":{ledger},\"steps\":{},\"rejected\":{},\"modal\":{},\"wall_ms\":{:.3}}}",
        positions.join(","),
        speeds.join(","),
        f.energy,
        f.heat,
        f.balance,
        f.contacts,
        f.steps,
        f.rejected,
        f.modal,
        1e3 * f.wall
    )
}

/// The particles' layout at the start, measured, not assumed: the distinct
/// columns and rows of their positions, and whether consecutive particles
/// run down a column (`column-major`) or along a row.
fn layout(sim: &Simulation) -> String {
    let x = &sim.particles().x;
    let distinct = |mut values: Vec<f32>| {
        values.sort_by(f32::total_cmp);
        values.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
        values.len()
    };
    let columns = distinct(x.iter().map(|q| q.x).collect());
    let rows = distinct(x.iter().map(|q| q.y).collect());
    let order = if x.len() > 1 && (x[1].x - x[0].x).abs() < 1e-4 {
        "column-major"
    } else {
        "row-major"
    };
    format!("{{\"columns\":{columns},\"rows\":{rows},\"order\":\"{order}\"}}")
}

/// What a scene's header says of it: the tolerance, the material, and what
/// the controller was measured to honour of the tolerance.
struct Labels<'a> {
    tolerance: f64,
    material: &'a str,
    honoured: &'a str,
}

/// Runs `frames` frames and writes `name.json` in `EMERGE_REPLAY_DIR`; the
/// header carries the scene, its labels, the particles' layout, whether
/// frames may fly by the body's modes and how many did, the frame's
/// budget, the wall times and the machine label.
fn record(name: &str, mut sim: Simulation, frames: usize, labels: &Labels<'_>) {
    let frame_s = f64::from(sim.config().dt);
    let grid = layout(&sim);
    let modal = sim
        .config()
        .total_lagrangian
        .is_some_and(|path| path.modal_flight);
    let mut out = Vec::with_capacity(frames);
    let mut allowed = 0.0;
    let mut walls = Vec::with_capacity(frames);
    let mut breakdown = Vec::with_capacity(frames);
    let mut ledger_breaches = 0;
    crate::spacetime::total_lagrangian::hooks::take_parts();
    let rest = REST.with(|r| r.get());
    for k in 1..=frames {
        sim.step();
        if super::handoff::tracing() {
            vibration_count(&sim, k);
        }
        if rest || super::handoff::tracing() {
            rest_sample(&sim, k);
        }
        let f = sim.total_lagrangian_frame().expect("the path is on");
        allowed += f.residual_work + f.contact_work_bound;
        ledger_breaches += f.ledger_breaches;
        if f.ledger_breaches > 0 {
            println!(
                "frame {k}: {} kept steps broke their energy identity at the floor, balance {:+.4e} J/m",
                f.ledger_breaches, f.balance
            );
        }
        walls.push(1e3 * f.wall);
        out.push(frame_json(&sim, frame_s * k as f64, allowed));
        breakdown.push(breakdown_json(&f));
        // The controller's tries by class and
        // outcome, per frame (`EMERGE_PROBE_TRIES`).
        if tries_knob() {
            let t = crate::spacetime::total_lagrangian::hooks::take_tries();
            if t.iter().any(|&c| c > 0) {
                println!(
                    "TRIES frame {k}: kept {}/{}, rejected on the error {}/{}, unconverged {}/{} (smooth/switching)",
                    t[0], t[1], t[2], t[3], t[4], t[5]
                );
            }
            let r = crate::spacetime::total_lagrangian::hooks::take_reach_lengths();
            if r[0] > 0 {
                println!(
                    "REACH frame {k}: {} lists, mean expanded {:.1}, mean merged {:.1}",
                    r[0],
                    r[1] as f64 / r[0] as f64,
                    r[2] as f64 / r[0] as f64
                );
            }
            let s = crate::spacetime::total_lagrangian::residual_split::take();
            if s[0] > 0.0 {
                let us = |t: f64| 1e6 * t / s[0];
                println!(
                    "RESIDUAL frame {k}: {} samples, {:.0} points; per serial evaluation {:.1} us reads, {:.1} us base law, {:.1} us branches, {:.1} us step stress, {:.1} us scatter, {:.1} us whole",
                    s[0],
                    s[1] / s[0],
                    us(s[2]),
                    us(s[3]),
                    us(s[4]),
                    us(s[5]),
                    us(s[6]),
                    us(s[7])
                );
            }
            let b = crate::spacetime::total_lagrangian::hooks::take_band_builds();
            if b[0] > 0.0 {
                println!(
                    "BANDS frame {k}: {} builds, mean n {:.0}, mean width {:.0}; per build {:.3} ms ordering, {:.3} ms assembly, {:.3} ms factor",
                    b[0],
                    b[1] / b[0],
                    b[2] / b[0],
                    1e3 * b[3] / b[0],
                    1e3 * b[4] / b[0],
                    1e3 * b[5] / b[0]
                );
            }
        }
    }
    if rest {
        rest_report();
    }
    // The turning flight's own accounting.
    if super::exponential_flight::knob().on {
        let state = sim.total_lagrangian.as_ref().expect("the path is on");
        super::exponential_flight_probes::summary(name, &state.exponential_log);
    }
    // The cost breakdown: a sidecar file, so the replay itself is unchanged.
    if let Some(dir) = std::env::var_os("EMERGE_REPLAY_DIR") {
        let path = std::path::Path::new(&dir).join(format!("{name}_breakdown.json"));
        std::fs::write(
            &path,
            format!(
                "[
{}
]
",
                breakdown.join(
                    ",
"
                )
            ),
        )
        .expect("the replay directory is writable");
    }
    if crate::spacetime::total_lagrangian::observed_order::on() {
        println!(
            "{name}: observed order: {}",
            crate::spacetime::total_lagrangian::observed_order::report()
        );
    }
    if crate::spacetime::total_lagrangian::end_gap_refund::refund_on() {
        println!(
            "{name}: end-gap refund: {}",
            crate::spacetime::total_lagrangian::end_gap_refund::report()
        );
    }
    if crate::spacetime::total_lagrangian::ledger_guard::on() {
        let balance = sim.total_lagrangian_frame().map_or(0.0, |f| f.balance);
        println!(
            "{name}: ledger guard: {ledger_breaches} kept steps broke their energy identity at the floor; balance {balance:+.4e} J/m; the checks took {:.1} ms of {:.1} ms",
            1e3 * crate::spacetime::total_lagrangian::ledger_guard::spent(),
            walls.iter().sum::<f64>()
        );
    }
    let flown = sim.total_lagrangian_frame().map_or(0, |f| f.modal_frames);
    let mut sorted = walls.clone();
    sorted.sort_by(f64::total_cmp);
    let budget = 1e3 * frame_s;
    let over = walls.iter().filter(|&&w| w > budget).count();
    let config = sim.config();
    let header = format!(
        "{{\"scene\":\"{name}\",\"material\":\"{}\",\"dx_m\":{},\"frame_s\":{},\"gravity_m_s2\":{},\"floor_y_m\":{},\"path\":\"total Lagrangian, weighted-gap contact, Acary step doubling\",\"tolerance\":{:e},\"tolerance_honoured\":\"{}\",\"grid\":{grid},\"modal_flight\":{modal},\"modal_frames\":{flown},\"budget_ms\":{budget:.3},\"wall_ms_median\":{:.3},\"wall_ms_largest\":{:.3},\"frames_over_budget\":{over},\"build\":\"{}\",\"machine\":\"{}\",\"precomputed\":true}}",
        labels.material,
        config.dx_meters,
        config.dt,
        config.gravity.length() * config.dx_meters,
        config.boundary_thickness as f32 * config.dx_meters,
        labels.tolerance,
        labels.honoured,
        sorted[sorted.len() / 2],
        sorted[sorted.len() - 1],
        std::env::var("EMERGE_REPLAY_BUILD")
            .unwrap_or_else(|_| "test profile (optimized + debuginfo)".into()),
        std::env::var("EMERGE_REPLAY_LOAD").unwrap_or_else(|_| "not labelled".into())
    );
    let dir = std::env::var_os("EMERGE_REPLAY_DIR")
        .expect("EMERGE_REPLAY_DIR names the output directory");
    let path = std::path::Path::new(&dir).join(format!("{name}.json"));
    let body = format!(
        "{{\"header\":{header},\"frames\":[\n{}\n]}}\n",
        out.join(",\n")
    );
    std::fs::write(&path, body).expect("the replay directory is writable");
    println!(
        "{name}: {frames} frames written to {}; {flown} flown by the modes; wall median {:.1} ms, largest {:.1} ms, {over} of {frames} frames over the {budget:.1} ms budget",
        path.display(),
        sorted[sorted.len() / 2],
        sorted[sorted.len() - 1]
    );
}

/// Whether `EMERGE_PROBE_TRIES` asks for the tries' split; says so once.
fn tries_knob() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("EMERGE_PROBE_TRIES").is_some();
        if on {
            crate::spacetime::total_lagrangian::hooks::take_tries();
            println!("knob active: the controller's tries by class and outcome per frame");
        }
        on
    })
}

/// One frame's cost breakdown: the frame report's timing parts (s), its
/// kept steps, rejected tries, kept Newton iterations and GMRES iterations,
/// and the snapshot's solve counters (`hooks::take_parts`) summed over every solve
/// of the frame (discarded and rejected tries included): Newton iterations,
/// solves, Jacobian products, linearisations, residual evaluations, the
/// solves' wall time.
fn breakdown_json(f: &super::TotalLagrangianFrame) -> String {
    let t = &f.timing;
    let p = crate::spacetime::total_lagrangian::hooks::take_parts();
    format!(
        "{{\"wall_ms\":{:.3},\"steps\":{},\"rejected\":{},\"newton_kept\":{},\"gmres_kept\":{},\"modal\":{},\"contacts\":{},\"newton_all\":{},\"solves_all\":{},\"products_all\":{},\"linearisations_all\":{},\"residuals_all\":{},\"solve_wall_ms\":{:.3},\"ms\":{{\"residual\":{:.3},\"jacobian\":{:.3},\"linearisation\":{:.3},\"push_derivative\":{:.3},\"responses_jacobian\":{:.3},\"preconditioner_build\":{:.3},\"preconditioner_solve\":{:.3},\"gmres\":{:.3},\"responses\":{:.3},\"contact\":{:.3},\"multipliers\":{:.3},\"grid\":{:.3},\"finishing\":{:.3},\"controller\":{:.3}}},\"internal_evaluations\":{},\"factorizations\":{},\"relaxation_heat\":{:.9e},\"relaxation_strain\":{:.3e},\"relaxation_beyond\":{}}}",
        1e3 * f.wall,
        f.steps,
        f.rejected,
        f.newton,
        f.gmres,
        f.modal,
        f.contacts,
        p[9],
        p[7],
        p[0],
        p[5],
        p[6],
        1e3 * p[8],
        1e3 * t.residual,
        1e3 * t.jacobian,
        1e3 * t.linearisation,
        1e3 * t.push_derivative,
        1e3 * t.responses_jacobian,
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
        t.factorizations,
        f.relaxation_heat,
        f.relaxation_strain,
        f.relaxation_beyond
    )
}

/// `EMERGE_RT_CELLS_ACROSS` (default 4): the cells through the block's
/// thickness.
fn cells_across() -> i32 {
    static N: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("EMERGE_RT_CELLS_ACROSS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        println!("knob active: cells across {n}");
        n
    })
}

#[test]
#[ignore = "real-time harness: run with --ignored --nocapture and EMERGE_REPLAY_DIR, EMERGE_RT_CONFIG set"]
fn realtime_harness() {
    harness();
}

/// The same block resting from `F = I` (no
/// lift), the harness's configurations, cells, materials and tolerance; per frame
/// the centroid's sag and the volume-mean `sigma_yy` against the exact
/// static answer (`rest_sample`), and over frames 31-60 their means and
/// spreads.
#[test]
#[ignore = "rest harness: run with --ignored --nocapture and EMERGE_REPLAY_DIR, EMERGE_RT_CONFIG set"]
fn realtime_rest() {
    REST.with(|r| r.set(true));
    harness();
}

thread_local! {
    /// The rest scene (`realtime_rest`) and its samples `(sag, sigma_yy)` over the
    /// exact ones, frame by frame.
    static REST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SAMPLES: std::cell::RefCell<Vec<(f64, f64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The block's lift above the floor in quarter-thickness cells: the drop's
/// 10, none in the rest scene.
fn lift() -> f32 {
    if REST.with(|r| r.get()) { 0.0 } else { 10.0 }
}

/// After frame `k`, the centroid's sag (from its
/// start in the rest scene, from the floor plus half the thickness
/// otherwise) and the volume-mean Cauchy `sigma_yy` (`F S F^T / J`, `S` the
/// solid's own `second_pk`), each over the exact static answer (the rest check's,
/// derived there): `s = rho g H^2 / (3 E'')`, `E'' = 4 mu (lambda + mu) /
/// (lambda + 2 mu)`, mean `sigma_yy = -rho g H / 2`, from the run's own
/// moduli, density, gravity and thickness.
fn rest_sample(sim: &Simulation, k: usize) {
    let Some(state) = sim.total_lagrangian.as_ref() else {
        return;
    };
    let n = state.particles;
    let mass: f64 = state.mass[..n].iter().sum();
    let volume: f64 = state.v0[..n].iter().sum();
    let rho = mass / volume;
    let g = sim.total_lagrangian_gravity().y.abs();
    let (lambda, mu) = state.solids[0].lame();
    let thickness = f64::from(cells_across()) * f64::from(sim.config().dx_meters);
    let plane_modulus = 4.0 * mu * (lambda + mu) / (lambda + 2.0 * mu);
    let exact_sag = rho * g * thickness * thickness / (3.0 * plane_modulus);
    let exact_sigma = -rho * g * thickness / 2.0;
    let centroid = (0..n).map(|p| state.mass[p] * state.x[p].y).sum::<f64>() / mass;
    let floor = sim
        .total_lagrangian_walls()
        .0
        .iter()
        .filter(|plane| plane.axis == 1 && plane.inward > 0.0)
        .map(|plane| plane.at)
        .fold(f64::NEG_INFINITY, f64::max);
    // The rest scene's sag is from the start's own centroid:
    // the reference configuration is the start.
    let reference = if REST.with(|r| r.get()) {
        (0..n)
            .map(|p| state.mass[p] * state.reference[p].y)
            .sum::<f64>()
            / mass
    } else {
        floor + 0.5 * thickness
    };
    let (mut kirchhoff, mut current) = (0.0, 0.0);
    for p in 0..n {
        let f = state.f[p];
        let s = state.solids[p].second_pk(f.transpose() * f);
        kirchhoff += state.v0[p] * (f * s * f.transpose()).y_axis.y;
        current += state.v0[p] * f.determinant();
    }
    let sag = (reference - centroid) / exact_sag;
    let sigma = kirchhoff / current / exact_sigma;
    // Beside: the sag from the floor plus half the thickness, and the start's
    // own offset from it, both over the exact sag.
    let from_floor = (floor + 0.5 * thickness - centroid) / exact_sag;
    let start = (0..n)
        .map(|p| state.mass[p] * state.reference[p].y)
        .sum::<f64>()
        / mass;
    let start_offset = (start - floor - 0.5 * thickness) / exact_sag;
    println!(
        "REST frame {k}: sag over the exact {sag:+.4e} (exact {exact_sag:.4e} m), mean sigma_yy over the exact {sigma:+.4e} (exact {exact_sigma:.4e} Pa); from the floor {from_floor:+.4e}, the start's offset {start_offset:+.4e}"
    );
    SAMPLES.with(|v| v.borrow_mut().push((sag, sigma)));
}

/// The rest scene's frames 31-60: each ratio's mean and the standard
/// deviation of its samples.
fn rest_report() {
    SAMPLES.with(|v| {
        let v = v.borrow();
        let window: Vec<&(f64, f64)> = v.iter().skip(30).take(30).collect();
        if window.is_empty() {
            return;
        }
        let stats = |f: &dyn Fn(&(f64, f64)) -> f64| {
            let n = window.len() as f64;
            let mean = window.iter().map(|w| f(w)).sum::<f64>() / n;
            let spread = (window.iter().map(|w| (f(w) - mean).powi(2)).sum::<f64>() / n).sqrt();
            (mean, spread)
        };
        let (sag, sag_spread) = stats(&|w| w.0);
        let (sigma, sigma_spread) = stats(&|w| w.1);
        println!(
            "REST frames 31-60: sag over the exact mean {sag:.4e}, standard deviation {sag_spread:.4e}; mean sigma_yy over the exact mean {sigma:.4e}, standard deviation {sigma_spread:.4e}"
        );
    });
}

fn harness() {
    let configuration =
        std::env::var("EMERGE_RT_CONFIG").expect("EMERGE_RT_CONFIG names the configuration");
    println!("knob active: real-time harness configuration {configuration}");
    let illustrative = Elastic::ILLUSTRATIVE;
    // The configuration's step tolerance (`EMERGE_RT_TOLERANCE`,
    // default 1e-1, the harness's own) for the damped reference.
    let tolerance = std::env::var("EMERGE_RT_TOLERANCE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1e-1);
    if tolerance != 1e-1 {
        println!("knob active: step tolerance {tolerance:e}");
    }
    let clay_labels = Labels {
        tolerance,
        material: "medium clay, corotated, E 11.25 MPa, nu 0.3, 1700 kg/m3 (elastic: no heat)",
        honoured: "kept local error about 2.31 times the tolerance (median; 95th 3.26, largest 4.72): probe_estimator_effectivity, 2026-10-20",
    };
    let name = match configuration.as_str() {
        "stepped" => "clay_drop_e2",
        "modal" => "clay_drop_e2_modal",
        _ => "clay_drop_e2_handoff",
    };
    // The long run (`EMERGE_RT_FRAMES`, default
    // 40) and the dissipative clay (`EMERGE_RT_MATERIAL=norton`: the
    // plasticine record of tests/norton.rs at E 30 MPa, its stand-in
    // density) in the same cell.
    let frames = std::env::var("EMERGE_RT_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    if frames != 40 {
        println!("knob active: {frames} frames");
    }
    // Roma Plastilina's measured law (`EMERGE_RT_MATERIAL=rp1`), its density
    // from the same papers; Poisson's ratio `EMERGE_RT_NU` (default the
    // record's, assumed), and the speed at touch `EMERGE_RT_IMPACT_SPEED`
    // (m/s, default the fall's) by a start velocity.
    if std::env::var("EMERGE_RT_MATERIAL").as_deref() == Ok("rp1") {
        println!("knob active: Roma Plastilina record (Hernandez 2023)");
        let mut illustrative = ViscoplasticRecord::roma_plastilina_hernandez_2023();
        if let Ok(nu) = std::env::var("EMERGE_RT_NU") {
            println!("knob active: nu {nu}");
            illustrative.nu = nu.parse().expect("EMERGE_RT_NU: a number");
        }
        let rho = 1529.0;
        let props = Elastic {
            e_pa: illustrative.e_pa as f32,
            nu: illustrative.nu as f32,
            rho_kg_m3: rho as f32,
        };
        let labels = Labels {
            tolerance,
            material: "Roma Plastilina No. 1, Hernandez 2023 Table 3, 1529 kg/m3, nu assumed",
            honoured: "not measured for this record",
        };
        let mut sim = block(
            (labels.tolerance, configuration.as_str()),
            lift(),
            &|config| Box::new(illustrative.material((illustrative.e_pa, rho), config)),
            &props,
        );
        if let Ok(speed) = std::env::var("EMERGE_RT_IMPACT_SPEED") {
            println!("knob active: speed at touch {speed} m/s");
            let touch: f64 = speed.parse().expect("EMERGE_RT_IMPACT_SPEED: m/s");
            let config = *sim.config();
            let fall =
                f64::from(lift()) * f64::from(cells_across()) / 4.0 * f64::from(config.dx_meters);
            let start = (touch * touch - 2.0 * 9.81 * fall).sqrt();
            let grid_speed = start as f32 / config.dx_meters;
            for v in sim.particles_mut().v.iter_mut() {
                v.y = -grid_speed;
            }
        }
        record(&format!("{name}_rp1"), sim, frames, &labels);
        return;
    }
    if std::env::var("EMERGE_RT_MATERIAL").as_deref() == Ok("norton") {
        println!("knob active: Norton plasticine record");
        let plasticine = ViscoplasticRecord::technical_plasticine_sapozhnikov_2014();
        let (e_pa, rho) = (30.0e6, 119.0 * 0.453_592_37 / (0.3048 * 0.3048 * 0.3048));
        let props = Elastic {
            e_pa: e_pa as f32,
            nu: plasticine.nu as f32,
            rho_kg_m3: rho as f32,
        };
        let labels = Labels {
            tolerance,
            material: "technical plasticine, Norton record (Sapozhnikov 2014), E 30 MPa, stand-in density",
            honoured: "not measured for this record",
        };
        record(
            &format!("{name}_norton"),
            block(
                (labels.tolerance, configuration.as_str()),
                lift(),
                &|config| Box::new(plasticine.material((e_pa, rho), config)),
                &props,
            ),
            frames,
            &labels,
        );
        return;
    }
    // Crandall et al.'s Plasticine, the record whole
    // (`ViscoelasticRecord::plasticine_crandall_1970_fresh`: its relaxed
    // moduli, Poisson's ratio, density and relaxation spectrum), the same
    // drop.
    if std::env::var("EMERGE_RT_MATERIAL").as_deref() == Ok("plasticine") {
        println!("knob active: Crandall Plasticine record (fresh)");
        let plasticine = ViscoelasticRecord::plasticine_crandall_1970_fresh();
        let labels = Labels {
            tolerance,
            material: "Harbutt's Plasticine, Crandall et al. 1970 record, fresh state: relaxed E 20.2 MPa, nu 0.434, 1906 kg/m3, three Zener mechanisms (loss factor 0.225, 100-3000 Hz)",
            honoured: "not measured for this record",
        };
        record(
            &format!("{name}_plasticine"),
            block(
                (labels.tolerance, configuration.as_str()),
                lift(),
                &|config| {
                    let mut material =
                        CorotatedMaterial::from_physical(&plasticine.relaxed, config);
                    material.relaxation = Some(plasticine.spectrum);
                    Box::new(material)
                },
                &plasticine.relaxed,
            ),
            frames,
            &labels,
        );
        return;
    }
    record(
        name,
        block(
            (clay_labels.tolerance, configuration.as_str()),
            lift(),
            &|config| Box::new(CorotatedMaterial::from_physical(&illustrative, config)),
            &illustrative,
        ),
        frames,
        &clay_labels,
    );
}

thread_local! {
    /// The body's free modes, built once (the grid stays on the reference).
    static MODES: std::cell::RefCell<Option<crate::spacetime::total_lagrangian::Modes>> =
        const { std::cell::RefCell::new(None) };
}

/// Each free elastic mode's kinetic
/// energy in the body frame after frame `k` (`q_i' = sum_p m_p v_p.
/// phi_i(X_p)`, the rigid translation and the spin `L / I` removed as
/// `Flight::start` does, `q_i'^2 / 2`, J/m), and once, each mode's
/// frequency with the loss factor the solid's relaxation spectrum gives
/// there (`M / M_r = a + i b`, `a = 1 + sum kappa omega^2 / (theta^2 +
/// omega^2)`, `b = sum kappa omega theta / (theta^2 + omega^2)`, `eta = b /
/// a`: the record's modulus, Blanc et al. eq. 10). Printed only; nothing
/// is changed.
fn vibration_count(sim: &Simulation, k: usize) {
    use crate::spacetime::total_lagrangian::{RIGID_MODES, body_modes};
    use glam::{DMat2, DVec2};
    let Some(state) = sim.total_lagrangian.as_ref() else {
        return;
    };
    let Some(cache) = state.cache.as_ref() else {
        return;
    };
    let n = state.particles;
    MODES.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = body_modes(
                &cache.grid,
                (&state.mass, &state.v0, &state.solids),
                (n, state.x.len()),
            );
            if let Some(modes) = slot.as_ref() {
                let spectrum = state.solids[0].relaxation.proportional();
                let line: Vec<String> = modes
                    .omega
                    .iter()
                    .enumerate()
                    .skip(RIGID_MODES)
                    .map(|(i, &w)| {
                        let eta = spectrum.map_or(0.0, |(mechanisms, _)| {
                            let (a, b) = mechanisms.iter().fold((1.0, 0.0), |(a, b), m| {
                                let d = m.theta * m.theta + w * w;
                                (
                                    a + m.kappa_shear * w * w / d,
                                    b + m.kappa_shear * w * m.theta / d,
                                )
                            });
                            b / a
                        });
                        format!("{i}:{:.1}Hz/eta{eta:.4}", w / (2.0 * std::f64::consts::PI))
                    })
                    .collect();
                println!("VIB modes {}", line.join(" "));
            }
        }
        let Some(modes) = slot.as_ref() else {
            return;
        };
        let total: f64 = state.mass[..n].iter().sum();
        let (sum_x, sum_v) = (0..n).fold((DVec2::ZERO, DVec2::ZERO), |(a, b), p| {
            (
                a + state.mass[p] * state.x[p],
                b + state.mass[p] * state.v[p],
            )
        });
        let (centre, velocity) = (sum_x / total, sum_v / total);
        let origin =
            (0..n).fold(DVec2::ZERO, |a, p| a + state.mass[p] * state.reference[p]) / total;
        let (momentum, inertia) = (0..n).fold((0.0, 0.0), |(l, i), p| {
            let arm = state.x[p] - centre;
            (
                l + state.mass[p] * arm.perp_dot(state.v[p] - velocity),
                i + state.mass[p] * arm.length_squared(),
            )
        });
        let spin = momentum / inertia.max(f64::MIN_POSITIVE);
        let a = (0..n).fold(DMat2::ZERO, |a, p| {
            let (r, s) = (state.x[p] - centre, state.reference[p] - origin);
            a + state.mass[p] * DMat2::from_cols(r * s.x, r * s.y)
        });
        let back = DMat2::from_angle(-(a.x_axis.y - a.y_axis.x).atan2(a.x_axis.x + a.y_axis.y));
        let energies: Vec<f64> = modes
            .at
            .iter()
            .skip(RIGID_MODES)
            .map(|at| {
                let rate: f64 = (0..n)
                    .map(|p| {
                        let arm = state.x[p] - centre;
                        let v = back * (state.v[p] - velocity - spin * arm.perp());
                        state.mass[p] * v.dot(at[p])
                    })
                    .sum();
                0.5 * rate * rate
            })
            .collect();
        let line: Vec<String> = energies.iter().map(|e| format!("{e:.3e}")).collect();
        println!(
            "VIB frame {k}: kinetic {:.6e} J/m [{}]",
            energies.iter().sum::<f64>(),
            line.join(" ")
        );
    });
}

/// One frame's controller counts for the K counts: kept steps, refusals,
/// steps at the estimator's floor, Newton, and the tries by branch (free,
/// held, reaching) and outcome (kept, refused on error, refused
/// unconverged, kept at the floor), `hooks::take_try_classes`.
fn k_frame_line(sim: &Simulation, frame: usize) -> (u32, String) {
    let f = sim.total_lagrangian_frame().expect("the path is on");
    let c = crate::spacetime::total_lagrangian::hooks::take_try_classes();
    let tries: u32 = c.iter().map(|k| k[0] + k[1] + k[2]).sum();
    (
        tries,
        format!(
            "frame {frame}: kept {}, refused {}, at floor {}, Newton {}; free {:?}, held {:?}, reaching {:?}",
            f.steps, f.rejected, f.at_floor, f.newton, c[0], c[1], c[2]
        ),
    )
}

/// Counts only: per frame, the controller's tries by branch and outcome, on the
/// thrown block of `tests/total_lagrangian_path.rs`
/// (`a_thrown_block_keeps_its_ledger_closed`: tolerance 1e-1, 8 x 4 cells,
/// kicked at frame 10) and on the window drop (`window_drop`: Plasticine, 2
/// cells through, 10 cm, forecast activation, sub-frame handoff, tolerance
/// 1e-2). Frames with one try or fewer are not printed.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_tries_by_branch() {
    use glam::DVec2;
    crate::spacetime::total_lagrangian::hooks::take_try_classes();
    let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-1));
    let mut sim = Simulation::empty(config);
    let elastic = Elastic::ILLUSTRATIVE;
    let id = sim
        .register_material(Box::new(CorotatedMaterial::from_physical(
            &elastic, &config,
        )))
        .0;
    let floor = config.boundary_thickness as f32;
    let tag = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(8, 4))
            .at(Vec2::new(20.0, floor + 1.0 + 2.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&elastic, &config),
    );
    let mut totals = [0u32; 2];
    for frame in 1..=50 {
        if frame == 11 {
            sim.kick_total_lagrangian_body(tag, DVec2::new(0.3, 0.6));
        }
        sim.step();
        let (tries, line) = k_frame_line(&sim, frame);
        totals[0] += tries;
        if tries > 1 {
            println!("thrown block {line}");
        }
    }
    println!("thrown block: {} tries over 50 frames", totals[0]);

    let (thickness, drop, across) = (0.04f32, 0.10f32, 2i32);
    let cell = thickness / across as f32;
    let mut config = SimConfig::earth(10 * across as usize, cell, 1.0 / 60.0);
    let mut path = TotalLagrangianConfig::new(1e-2);
    path.settings.forecast_activation = true;
    config.total_lagrangian = Some(path.with_subframe_handoff());
    let mut sim = Simulation::empty(config);
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let mut material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    material.relaxation = Some(record.spectrum);
    let id = sim.register_material(Box::new(material)).0;
    let floor = config.boundary_thickness as f32;
    let _block = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(2 * across, across))
            .at(Vec2::new(
                5.0 * across as f32,
                floor + drop / cell + across as f32 / 2.0,
            ))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    for frame in 1..=90 {
        sim.step();
        let (tries, line) = k_frame_line(&sim, frame);
        totals[1] += tries;
        if tries > 1 {
            println!("window drop {line}");
        }
    }
    println!("window drop: {} tries over 90 frames", totals[1]);
}

/// The window drop: an 8 x 4 cm block of Plasticine (Crandall 1970, fresh),
/// 2 cells through, dropped 10 cm, forecast activation and the sub-frame
/// handoff, at `tolerance`.
///
/// Measured at tolerance 1e-2 over 420 frames: the first touch reaches
/// 0.06 mm below the floor, the block rests on it within 0.001 mm, and the
/// energy ledger closes to 1.1e-8 J/m. The rebound, 0.058, is converged in
/// the tolerance but is the two-cell mesh's (0.046 to 0.049 mesh-converged).
/// The first-touch frame took about 9 s of compute, the others 14 to 16 ms.
fn window_drop(tolerance: f64) -> Simulation {
    let (thickness, drop, across) = (0.04f32, 0.10f32, 2i32);
    let cell = thickness / across as f32;
    let mut config = SimConfig::earth(10 * across as usize, cell, 1.0 / 60.0);
    let mut path = TotalLagrangianConfig::new(tolerance);
    path.settings.forecast_activation = true;
    // `EMERGE_WINDOW_NEWTON`, a measurement knob: Newton's end tolerance.
    if let Some(newton) = std::env::var("EMERGE_WINDOW_NEWTON")
        .ok()
        .and_then(|t| t.parse().ok())
    {
        path.settings.newton_tolerance = newton;
    }
    config.total_lagrangian = Some(path.with_subframe_handoff());
    let mut sim = Simulation::empty(config);
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let mut material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    material.relaxation = Some(record.spectrum);
    let id = sim.register_material(Box::new(material)).0;
    let floor = config.boundary_thickness as f32;
    let _block = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(2 * across, across))
            .at(Vec2::new(
                5.0 * across as f32,
                floor + drop / cell + across as f32 / 2.0,
            ))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    sim
}

/// The settling of the window drop, counts only:
/// (a) every try pair of frames
/// 13 to 29 against its 64-substep reference (`hooks::set_effectivity`), the
/// raw rows printed for the class split; (b) the state at frames 30 and 90:
/// the centroid's height above the floor, the energy, the heat, and the
/// tries. Tolerance `EMERGE_WINDOW_TOLERANCE` (1e-2 otherwise); the
/// effectivity is sampled only when `EMERGE_WINDOW_EFFECTIVITY` is set.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_window_settling() {
    let tolerance = std::env::var("EMERGE_WINDOW_TOLERANCE")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(1e-2);
    let sample = std::env::var_os("EMERGE_WINDOW_EFFECTIVITY").is_some();
    let hooks = crate::spacetime::total_lagrangian::hooks::take_effectivity;
    hooks();
    let mut sim = window_drop(tolerance);
    let (cell_m, floor_cells) = (
        f64::from(sim.config.grid_cell_size),
        sim.config.boundary_thickness as f64,
    );
    let mut tries = 0u32;
    for frame in 1..=90u32 {
        let on = sample && (13..=29).contains(&frame);
        crate::spacetime::total_lagrangian::hooks::set_effectivity(u32::from(on), 0);
        crate::spacetime::total_lagrangian::hooks::set_effectivity_frame(frame);
        sim.step();
        let f = sim.total_lagrangian_frame().expect("the path is on");
        tries += f.steps + f.rejected;
        // `EMERGE_WINDOW_EVERY_FRAME`: every frame's line, to find where two
        // tolerances part.
        if frame == 30 || frame == 90 || std::env::var_os("EMERGE_WINDOW_EVERY_FRAME").is_some() {
            let p = sim.particles();
            let (mut mass, mut y) = (0.0f64, 0.0f64);
            for (&m, x) in p.mass.iter().zip(&p.x) {
                mass += f64::from(m);
                y += f64::from(m) * f64::from(x.y);
            }
            let height = (y / mass - floor_cells) * cell_m;
            println!(
                "window settling at {tolerance:e}, frame {frame}: centroid {height:.9e} m above the floor, energy {:.9e} J/m, heat {:.9e} J/m, tries so far {tries}; parts kinetic {:.6e} stored {:.6e} gravity {:.6e}; plastic {:.3e} relaxation {:.3e} contact work {:.3e}",
                f.energy,
                f.heat,
                f.parts[0],
                f.parts[1],
                f.parts[2],
                f.plastic_work,
                f.relaxation_heat,
                f.contact_work
            );
        }
    }
    crate::spacetime::total_lagrangian::hooks::set_effectivity(0, 0);
    for row in hooks() {
        println!(
            "settling row: frame {}, reaching {}, held {}, target {:.6e}, compared {:.6e}, halves_error {:.6e}",
            row.frame, row.switching, row.held, row.target, row.compared, row.halves_error
        );
    }
}

/// The window drop timed frame by frame (a TIMING run: only on a quiet
/// machine): per frame with more than one try, its wall time, tries, and the
/// path's own profile (`TotalLagrangianFrame::timing`).
#[test]
#[ignore = "timing probe: run alone on a quiet machine with --ignored --nocapture"]
fn probe_window_drop_timing() {
    let mut sim = window_drop(1e-2);
    let mut total = 0.0f64;
    for frame in 1..=30u32 {
        let clock = std::time::Instant::now();
        sim.step();
        let wall = clock.elapsed().as_secs_f64();
        total += wall;
        let f = sim.total_lagrangian_frame().expect("the path is on");
        let tries = f.steps + f.rejected;
        let walls = crate::spacetime::total_lagrangian::hooks::take_try_walls();
        if tries > 1 {
            println!(
                "window timing frame {frame}: wall {:.1} ms, tries {tries}, {:.2} ms per try, Newton {}, GMRES {}; whole tries {:.1} ms, halves {:.1} ms; profile {:?}",
                wall * 1e3,
                wall * 1e3 / f64::from(tries),
                f.newton,
                f.gmres,
                walls[0] * 1e3,
                walls[1] * 1e3,
                f.timing
            );
        }
    }
    println!("window timing: 30 frames in {:.1} ms", total * 1e3);
}

/// The internal force's evaluations of the window drop by caller
/// (`hooks::take_evaluations`), per frame with more than one try, against
/// the frame's own count (`Timing::internal_evaluations`): counts only.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_window_evaluations() {
    crate::spacetime::total_lagrangian::hooks::take_evaluations();
    let mut sim = window_drop(1e-2);
    for frame in 1..=30u32 {
        sim.step();
        let e = crate::spacetime::total_lagrangian::hooks::take_evaluations();
        let f = sim.total_lagrangian_frame().expect("the path is on");
        let tries = f.steps + f.rejected;
        if tries > 1 {
            println!(
                "window evaluations frame {frame}: tries {tries}, differenced tangents {}, total {} (counted {}), start {}, scale {}, starts compared {}, line search full {}, backtracked {}",
                crate::spacetime::total_lagrangian::hooks::take_differenced_tangents(),
                f.timing.internal_evaluations,
                e.iter().sum::<u64>(),
                e[0],
                e[1],
                e[2],
                e[3],
                e[4]
            );
        }
    }
}

/// A fingerprint of every frame's particle positions and velocities (their
/// bits) and the frame's energy, folded over the frames: two runs that agree
/// bit for bit print the same number.
fn fold_frame(hash: &mut u64, sim: &Simulation) {
    // The frame's observables and the controller's decisions, one line a
    // frame: two runs' lines compared show which observables moved and on
    // which frames a try was kept or refused differently (a lever of the
    // tolerance class is judged by both).
    if let Some(f) = sim.total_lagrangian_frame() {
        println!(
            "  frame: kept {} refused {} newton {} energy {:.12e} heat {:.12e} balance {:+.3e} kinetic {:.12e}",
            f.steps, f.rejected, f.newton, f.energy, f.heat, f.balance, f.parts[0]
        );
    }
    let mut mix = |bits: u64| {
        *hash ^= bits;
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    let p = sim.particles();
    for (x, v) in p.x.iter().zip(&p.v) {
        for value in [x.x, x.y, v.x, v.y] {
            mix(u64::from(value.to_bits()));
        }
    }
    let f = sim.total_lagrangian_frame().expect("the path is on");
    mix(f.energy.to_bits());
    mix(f.heat.to_bits());
}

/// The state fingerprints of the window drop (30 frames), the thrown
/// block (50 frames, kicked at 11) and the two equal bars (20 frames at
/// 1e-2), with the internal force evaluations each took: the identity check
/// of a bit-identical lever (run with and without its knob). Counts only.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_state_fingerprints() {
    use glam::DVec2;
    let basis = 0xcbf2_9ce4_8422_2325u64;
    let mut hash = basis;
    let mut evaluations = 0u64;
    // `EMERGE_PROBE_DROP_TOLERANCE`: the drop's tolerance (1e-2), for a
    // tight reference of the same scene.
    let mut sim = window_drop(
        std::env::var("EMERGE_PROBE_DROP_TOLERANCE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1e-2),
    );
    for _ in 0..30 {
        sim.step();
        evaluations += sim
            .total_lagrangian_frame()
            .expect("on")
            .timing
            .internal_evaluations;
        fold_frame(&mut hash, &sim);
    }
    println!("fingerprint window drop: {hash:016x}, internal evaluations {evaluations}");

    let (mut hash, mut evaluations) = (basis, 0u64);
    let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-1));
    let mut sim = Simulation::empty(config);
    let elastic = Elastic::ILLUSTRATIVE;
    let id = sim
        .register_material(Box::new(CorotatedMaterial::from_physical(
            &elastic, &config,
        )))
        .0;
    let floor = config.boundary_thickness as f32;
    let tag = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(8, 4))
            .at(Vec2::new(20.0, floor + 3.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&elastic, &config),
    );
    for frame in 1..=50 {
        if frame == 11 {
            sim.kick_total_lagrangian_body(tag, DVec2::new(0.3, 0.6));
        }
        sim.step();
        evaluations += sim
            .total_lagrangian_frame()
            .expect("on")
            .timing
            .internal_evaluations;
        fold_frame(&mut hash, &sim);
    }
    println!("fingerprint thrown block: {hash:016x}, internal evaluations {evaluations}");

    let (mut hash, mut evaluations) = (basis, 0u64);
    let mut config = SimConfig::earth(80, 0.01, 1.0 / 60.0);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2));
    let mut sim = Simulation::empty(config);
    let id = sim
        .register_material(Box::new(CorotatedMaterial::from_physical(
            &elastic, &config,
        )))
        .0;
    let floor = config.boundary_thickness as f32;
    let bar = |x: f32| {
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(24, 2))
            .at(Vec2::new(x, floor + 1.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&elastic, &config)
    };
    let striker = sim.add_body(bar(20.0));
    let _struck = sim.add_body(bar(50.0));
    let tags: Vec<u32> = sim.particles().user_tag.clone();
    for (v, &t) in sim.particles_mut().v.iter_mut().zip(&tags) {
        if t == striker {
            *v = Vec2::new(25.0, 0.0);
        }
    }
    for _ in 0..20 {
        sim.step();
        evaluations += sim
            .total_lagrangian_frame()
            .expect("on")
            .timing
            .internal_evaluations;
        fold_frame(&mut hash, &sim);
    }
    println!("fingerprint equal bars: {hash:016x}, internal evaluations {evaluations}");
}

/// The thrown block of `tests/total_lagrangian_path.rs` at tolerance
/// `EMERGE_THROWN_TOLERANCE` (1e-1 otherwise): its state at frame 50 (the
/// centroid in cells, its mean velocity, the energy and heat) and the tries,
/// the judge of a control change against a finer tolerance. Counts only.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_thrown_state() {
    use glam::DVec2;
    let tolerance = std::env::var("EMERGE_THROWN_TOLERANCE")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(1e-1);
    let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(tolerance));
    let mut sim = Simulation::empty(config);
    let elastic = Elastic::ILLUSTRATIVE;
    let id = sim
        .register_material(Box::new(CorotatedMaterial::from_physical(
            &elastic, &config,
        )))
        .0;
    let floor = config.boundary_thickness as f32;
    let tag = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(8, 4))
            .at(Vec2::new(20.0, floor + 3.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&elastic, &config),
    );
    let mut tries = 0u32;
    for frame in 1..=50 {
        if frame == 11 {
            sim.kick_total_lagrangian_body(tag, DVec2::new(0.3, 0.6));
        }
        sim.step();
        let f = sim.total_lagrangian_frame().expect("on");
        tries += f.steps + f.rejected;
    }
    let p = sim.particles();
    let (mut mass, mut x, mut v) = (0.0f64, DVec2::ZERO, DVec2::ZERO);
    for ((&m, xp), vp) in p.mass.iter().zip(&p.x).zip(&p.v) {
        let m = f64::from(m);
        mass += m;
        x += xp.as_dvec2() * m;
        v += vp.as_dvec2() * m;
    }
    let f = sim.total_lagrangian_frame().expect("on");
    println!(
        "thrown state at {tolerance:e}, frame 50: centroid ({:.9e}, {:.9e}) cells, velocity ({:.6e}, {:.6e}), energy {:.9e} J/m, heat {:.9e}, tries {tries}",
        x.x / mass,
        x.y / mass,
        v.x / mass,
        v.y / mass,
        f.energy,
        f.heat
    );
}

/// The thrown block's ledger frame by frame at `EMERGE_THROWN_TOLERANCE`
/// (1e-1 otherwise): the energy, the balance (`energy + heat - start -
/// active - external`), the external work, the frame's contact work, the
/// declared bound (residual work plus contact work bound), steps at the
/// floor, ledger breaches and reaching steps, and their sums. Counts only.
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_thrown_ledger() {
    use glam::DVec2;
    let tolerance = std::env::var("EMERGE_THROWN_TOLERANCE")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(1e-1);
    let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    // `EMERGE_THROWN_MODAL`: the modal flight with the sub-frame handoff.
    let path = TotalLagrangianConfig::new(tolerance);
    config.total_lagrangian = Some(if std::env::var_os("EMERGE_THROWN_MODAL").is_some() {
        path.with_subframe_handoff()
    } else {
        path
    });
    let mut sim = Simulation::empty(config);
    let elastic = Elastic::ILLUSTRATIVE;
    let id = sim
        .register_material(Box::new(CorotatedMaterial::from_physical(
            &elastic, &config,
        )))
        .0;
    let floor = config.boundary_thickness as f32;
    let tag = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(8, 4))
            .at(Vec2::new(20.0, floor + 3.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&elastic, &config),
    );
    let (mut contact, mut bound, mut floors, mut breaches) = (0.0f64, 0.0f64, 0u32, 0u32);
    for frame in 1..=50 {
        if frame == 11 {
            sim.kick_total_lagrangian_body(tag, DVec2::new(0.3, 0.6));
        }
        sim.step();
        let f = sim.total_lagrangian_frame().expect("on");
        contact += f.contact_work;
        bound += f.residual_work + f.contact_work_bound;
        floors += f.at_floor;
        breaches += f.ledger_breaches;
        println!(
            "thrown ledger {tolerance:e} frame {frame}: energy {:.9e}, heat {:.3e}, balance {:.6e}, external {:.6e}, contact work {:.6e}, bound {:.3e}, steps {}, at floor {}, breaches {}, reaching {}, modal {} (flown {:.3e} s, modal energy change {:.3e})",
            f.energy,
            f.heat,
            f.balance,
            f.external_total,
            f.contact_work,
            f.residual_work + f.contact_work_bound,
            f.steps,
            f.at_floor,
            f.ledger_breaches,
            f.reaching,
            f.modal,
            f.flown,
            f.modal_energy_change
        );
    }
    let f = sim.total_lagrangian_frame().expect("on");
    println!(
        "thrown ledger {tolerance:e} total: start {:.9e}, energy {:.9e}, balance {:.6e}, external {:.6e}, contact work sum {contact:.6e}, bound sum {bound:.6e}, at floor {floors}, breaches {breaches}",
        f.start_energy, f.energy, f.balance, f.external_total
    );
    println!(
        "thrown ledger {tolerance:e} modal: frames {}, hand backs {}, refused {} (law {}, yielded {}, bound {}), check failed {}",
        f.modal_frames,
        f.hand_backs,
        f.modal_refused,
        f.modal_refused_law,
        f.modal_refused_yielded,
        f.modal_refused_bound,
        f.modal_check_failed
    );
}

/// The cycling reading (`hooks::take_cycling`) on the window drop's 30
/// frames and the thrown block's 50 at 1e-2: counts only, the state
/// unchanged. Run with one test thread; a pool thread's last solve may stay
/// unfolded (a few solves at most).
#[test]
#[ignore = "diagnostic probe: run with --ignored --nocapture"]
fn probe_cycling_reading() {
    use glam::DVec2;
    let print = |scene: &str, c: [u64; 6]| {
        println!(
            "cycling {scene}: solves with a held contact {}, iterates {}, set changes {}, cycles {}, settled at the first iterate {} ({:.1} %), solves with a cycle {} ({:.2} %)",
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            100.0 * c[4] as f64 / c[0].max(1) as f64,
            c[5],
            100.0 * c[5] as f64 / c[0].max(1) as f64
        );
    };
    // Within one resolution: the pressed contacts and their stick status at
    // the end of each pass (`hooks::take_pass_sets`).
    let print_passes = |scene: &str, c: [u64; 15]| {
        println!(
            "passes {scene}: resolutions {}, passes {}, changes between passes {} (of the pressed contacts {}), cycles {}, resolutions with a cycle {}; by passes 1: {}, 2: {}, 3-5: {}, 6-10: {}, more: {}; at the cap {} (with a cycle {}); stick flips {} (near the cone's edge {})",
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
            c[6],
            c[7],
            c[8],
            c[9],
            c[10],
            c[11],
            c[12],
            c[13],
            c[14]
        );
    };
    let passes = |scene: &str| {
        print_passes(
            scene,
            crate::spacetime::total_lagrangian::hooks::take_pass_sets(),
        );
    };
    crate::spacetime::total_lagrangian::hooks::take_cycling();
    crate::spacetime::total_lagrangian::hooks::take_pass_sets();
    let unsettled = |scene: &str| {
        let u = crate::spacetime::total_lagrangian::hooks::take_unsettled();
        println!(
            "unsettled {scene}: cap exits {}, failed exits {}, largest deepest {:.3e}, kept unconverged {}",
            u.0, u.1, u.2, u.3
        );
    };
    crate::spacetime::total_lagrangian::hooks::take_unsettled();
    let mut sim = window_drop(1e-2);
    for _ in 0..30 {
        sim.step();
    }
    print(
        "window drop",
        crate::spacetime::total_lagrangian::hooks::take_cycling(),
    );
    let between = crate::spacetime::total_lagrangian::hooks::take_between();
    println!(
        "cycling window drop between solves: {} compared, {} with the first set changed",
        between[0], between[1]
    );
    passes("window drop");
    unsettled("window drop");
    let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2));
    let mut sim = Simulation::empty(config);
    let elastic = Elastic::ILLUSTRATIVE;
    let id = sim
        .register_material(Box::new(CorotatedMaterial::from_physical(
            &elastic, &config,
        )))
        .0;
    let floor = config.boundary_thickness as f32;
    let tag = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(8, 4))
            .at(Vec2::new(20.0, floor + 3.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&elastic, &config),
    );
    for frame in 1..=50 {
        if frame == 11 {
            sim.kick_total_lagrangian_body(tag, DVec2::new(0.3, 0.6));
        }
        sim.step();
    }
    print(
        "thrown block 1e-2",
        crate::spacetime::total_lagrangian::hooks::take_cycling(),
    );
    let between = crate::spacetime::total_lagrangian::hooks::take_between();
    println!(
        "cycling thrown block between solves: {} compared, {} with the first set changed",
        between[0], between[1]
    );
    passes("thrown block 1e-2");
    unsettled("thrown block 1e-2");
    let illustrative = |config: &SimConfig, sim: &mut Simulation| {
        sim.register_material(Box::new(CorotatedMaterial::from_physical(
            &Elastic::ILLUSTRATIVE,
            config,
        )))
        .0
    };
    let block = |config: &SimConfig, id: u32, (w, h): (i32, i32), x: f32| {
        SpawnRegion::for_sim(config)
            .box_of(IVec2::new(w, h))
            .at(Vec2::new(
                x,
                config.boundary_thickness as f32 + 0.5 * h as f32,
            ))
            .spacing(0.5)
            .material(id)
            .mass_from(&Elastic::ILLUSTRATIVE, config)
    };
    // A block sliding at 1 m/s on a Coulomb floor (mu 0.3) to rest: the
    // stick and slip statuses change across the passes, if anywhere, most
    // at the stop (`v0 / (mu g)` = 0.34 s, frame ~20): read frame by frame.
    for tolerance in [1e-1, 1e-2] {
        let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
        config.total_lagrangian = Some(TotalLagrangianConfig::new(tolerance));
        let mut sim = Simulation::empty(config);
        let id = illustrative(&config, &mut sim);
        let _block = sim.add_body(block(&config, id, (8, 4), 10.0));
        sim.add_boundary_condition(Box::new(crate::boundary::FrictionBoundary::new(
            config.boundary_thickness,
            0.3,
        )));
        for v in sim.particles_mut().v.iter_mut() {
            *v = Vec2::new(1.0 / 0.01, 0.0);
        }
        let mut total = [0u64; 15];
        crate::spacetime::total_lagrangian::hooks::take_pass_sets();
        for frame in 1..=40 {
            sim.step();
            let c = crate::spacetime::total_lagrangian::hooks::take_pass_sets();
            let speed = sim.particles().v.iter().map(|v| v.x).sum::<f32>()
                / sim.particles().len() as f32
                * 0.01;
            print_passes(
                &format!("sliding block {tolerance:e} frame {frame} (mean speed {speed:.3e} m/s)"),
                c,
            );
            let f = sim.total_lagrangian_frame().expect("the path is on");
            let kinetic: f64 = sim
                .particles()
                .v
                .iter()
                .zip(&sim.particles().mass)
                .map(|(v, &m)| 0.5 * f64::from(m) * f64::from(v.length_squared()))
                .sum();
            println!(
                "rest sliding block {tolerance:e} frame {frame}: kinetic {kinetic:.6e} (sim units), energy {:.9e}, heat {:.9e}, balance {:.3e}, flips per resolution {:.4}",
                f.energy,
                f.heat,
                f.balance,
                c[13] as f64 / c[0].max(1) as f64
            );
            for (t, x) in total.iter_mut().zip(c) {
                *t += x;
            }
        }
        print(
            &format!("sliding block {tolerance:e}"),
            crate::spacetime::total_lagrangian::hooks::take_cycling(),
        );
        crate::spacetime::total_lagrangian::hooks::take_between();
        print_passes(&format!("sliding block {tolerance:e} total"), total);
        unsettled(&format!("sliding block {tolerance:e}"));
    }
    // Two blocks meeting at 0.25 m/s on a frictionless floor: body-body
    // contact pairs.
    for tolerance in [1e-1, 1e-2] {
        let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
        config.total_lagrangian = Some(TotalLagrangianConfig::new(tolerance));
        let mut sim = Simulation::empty(config);
        let id = illustrative(&config, &mut sim);
        let left = sim.add_body(block(&config, id, (6, 4), 8.0));
        let _right = sim.add_body(block(&config, id, (6, 4), 18.0));
        let tags = sim.particles().user_tag.clone();
        for (v, &tag) in sim.particles_mut().v.iter_mut().zip(&tags) {
            if tag == left {
                *v = Vec2::new(0.25 / 0.01, 0.0);
            }
        }
        for _ in 0..30 {
            sim.step();
        }
        print(
            &format!("two blocks {tolerance:e}"),
            crate::spacetime::total_lagrangian::hooks::take_cycling(),
        );
        crate::spacetime::total_lagrangian::hooks::take_between();
        passes(&format!("two blocks {tolerance:e}"));
        unsettled(&format!("two blocks {tolerance:e}"));
    }
}

/// Count-only: the internal-force evaluations whose inputs repeat bit for
/// bit (`hooks::take_internal_repeats`), on the window drop's first-touch
/// frame and over its 30 frames, and on the thrown block.
#[test]
#[ignore = "probe: repeated internal-force evaluations, counts"]
fn probe_internal_repeats() {
    use crate::spacetime::total_lagrangian::hooks;
    hooks::set_repeats(true);
    let print = |scene: &str, c: [u64; 7]| {
        println!(
            "repeats {scene}: evaluations {}, repeated in the same solve {}, repeated from another solve {} ({:.2} % in all); solves {}, fully repeated {} ({} evaluations), partly {}",
            c[0],
            c[1],
            c[2],
            100.0 * (c[1] + c[2]) as f64 / c[0].max(1) as f64,
            c[3],
            c[4],
            c[6],
            c[5]
        );
    };
    let mut sim = window_drop(1e-2);
    hooks::take_internal_repeats();
    for frame in 1..=30 {
        sim.step();
        print(
            &format!("window drop frame {frame}"),
            hooks::take_internal_repeats(),
        );
        let l = hooks::take_linearise_repeats();
        println!(
            "linearisations window drop frame {frame}: {}, repeated in the same solve {}, repeated from another solve {} (as the solve's first linearisation {}, later {})",
            l[0], l[1], l[2], l[3], l[4]
        );
        println!(
            "repeats window drop frame {frame} by (first piece, repeating piece): {:?}",
            hooks::take_repeated_pieces()
        );
    }
}

/// Count-only: the reused halves (`hooks::take_reused`) per scene; with
/// `EMERGE_PROBE_SHADOW_REUSE` each reused try is also run and compared.
#[test]
#[ignore = "probe: reused halves and their shadow checks, counts"]
fn probe_reused_halves() {
    use crate::spacetime::total_lagrangian::hooks;
    hooks::set_repeats(true);
    use glam::DVec2;
    let print = |scene: &str| {
        let r = hooks::take_reused();
        let e = hooks::take_internal_repeats();
        println!(
            "reused {scene}: reused tries {}, shadow checks {}, state mismatches {}, factor mismatches {}, exact replays {}, guard fallbacks {}; evaluations {}",
            r[0], r[1], r[2], r[3], r[4], r[5], e[0]
        );
    };
    hooks::take_reused();
    hooks::take_internal_repeats();
    let mut sim = window_drop(1e-2);
    for frame in 1..=30 {
        sim.step();
        if frame == 9 {
            print("window drop frame 9");
        }
    }
    print("window drop frames 10-30");
    let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2));
    let mut sim = Simulation::empty(config);
    let elastic = Elastic::ILLUSTRATIVE;
    let id = sim
        .register_material(Box::new(CorotatedMaterial::from_physical(
            &elastic, &config,
        )))
        .0;
    let floor = config.boundary_thickness as f32;
    let tag = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(8, 4))
            .at(Vec2::new(20.0, floor + 3.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&elastic, &config),
    );
    for frame in 1..=50 {
        if frame == 11 {
            sim.kick_total_lagrangian_body(tag, DVec2::new(0.3, 0.6));
        }
        sim.step();
    }
    print("thrown block 1e-2");
    let block = |config: &SimConfig, sim: &mut Simulation, (w, h): (i32, i32), x: f32| {
        let id = sim
            .register_material(Box::new(CorotatedMaterial::from_physical(&elastic, config)))
            .0;
        sim.add_body(
            SpawnRegion::for_sim(config)
                .box_of(IVec2::new(w, h))
                .at(Vec2::new(
                    x,
                    config.boundary_thickness as f32 + 0.5 * h as f32,
                ))
                .spacing(0.5)
                .material(id)
                .mass_from(&elastic, config),
        )
    };
    let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2));
    let mut sim = Simulation::empty(config);
    let _block = block(&config, &mut sim, (8, 4), 10.0);
    sim.add_boundary_condition(Box::new(crate::boundary::FrictionBoundary::new(
        config.boundary_thickness,
        0.3,
    )));
    for v in sim.particles_mut().v.iter_mut() {
        *v = Vec2::new(1.0 / 0.01, 0.0);
    }
    for _ in 0..40 {
        sim.step();
    }
    print("sliding block 1e-2");
    let mut sim = Simulation::empty(config);
    let left = block(&config, &mut sim, (6, 4), 8.0);
    let _right = block(&config, &mut sim, (6, 4), 18.0);
    let tags = sim.particles().user_tag.clone();
    for (v, &t) in sim.particles_mut().v.iter_mut().zip(&tags) {
        if t == left {
            *v = Vec2::new(0.25 / 0.01, 0.0);
        }
    }
    for _ in 0..30 {
        sim.step();
    }
    print("two blocks 1e-2");
}

/// Count-only: the tries by branch (`hooks::take_try_classes`: free, held,
/// reaching; each kept, refused on its error, refused unconverged, kept at
/// the floor) on the window drop at 1e-2 and 1e-3 and the thrown block, to
/// see where the refusals sit.
#[test]
#[ignore = "probe: refusals by branch, counts"]
fn probe_refusals_by_branch() {
    use crate::spacetime::total_lagrangian::hooks;
    use glam::DVec2;
    let print = |scene: &str| {
        let c = hooks::take_try_classes();
        for (name, row) in ["free", "held", "reaching"].iter().zip(c) {
            println!(
                "refusals {scene} {name}: kept {}, refused on error {}, refused unconverged {}, kept at floor {}",
                row[0], row[1], row[2], row[3]
            );
        }
    };
    hooks::take_try_classes();
    for tolerance in [1e-2, 1e-3] {
        let mut sim = window_drop(tolerance);
        for _ in 0..90 {
            sim.step();
        }
        print(&format!("window {tolerance:e}"));
    }
    let mut config = SimConfig::earth(40, 0.01, 1.0 / 60.0);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2));
    let mut sim = Simulation::empty(config);
    let elastic = Elastic::ILLUSTRATIVE;
    let id = sim
        .register_material(Box::new(CorotatedMaterial::from_physical(
            &elastic, &config,
        )))
        .0;
    let floor = config.boundary_thickness as f32;
    let tag = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(8, 4))
            .at(Vec2::new(20.0, floor + 3.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&elastic, &config),
    );
    for frame in 1..=50 {
        if frame == 11 {
            sim.kick_total_lagrangian_body(tag, DVec2::new(0.3, 0.6));
        }
        sim.step();
    }
    print("thrown block 1e-2");
}

/// Count-only: every try of the window drop (90 frames, at 1e-2 and 1e-3)
/// written to `EMERGE_ANATOMY_OUT` (default the working directory's
/// `anatomy_<tolerance>.csv`), for the held refusals' anatomy: `dt,
/// error_over_goal, rows, rest, order, unclamped, held, reaching, outcome`.
#[test]
#[ignore = "probe: held refusals' anatomy, writes CSV"]
fn probe_held_anatomy() {
    use crate::spacetime::total_lagrangian::hooks;
    use std::io::Write;
    let dir = std::env::var("EMERGE_ANATOMY_OUT").unwrap_or_else(|_| ".".into());
    for tolerance in [1e-2, 1e-3] {
        hooks::set_anatomy(true);
        let mut sim = window_drop(tolerance);
        for _ in 0..90 {
            sim.step();
        }
        let rows = hooks::take_anatomy();
        hooks::set_anatomy(false);
        let path = format!("{dir}/anatomy_{tolerance:e}.csv");
        let mut out = std::fs::File::create(&path).expect("anatomy file");
        writeln!(
            out,
            "dt,error_over_goal,rows,rest,order,unclamped,held,reaching,outcome"
        )
        .expect("write");
        for r in &rows {
            let line: Vec<String> = r.iter().map(|x| format!("{x:e}")).collect();
            writeln!(out, "{}", line.join(",")).expect("write");
        }
        println!(
            "anatomy window {tolerance:e}: {} tries written to {path}",
            rows.len()
        );
    }
}

/// Count-only: the window's kept pairs classed reaching, per tolerance
/// (`EMERGE_REACHING_TOLERANCES`, comma separated): how many, how many with
/// no point free and approaching at the start, their deepest point beyond a
/// wall at the kept end and their kinetic part against the target.
#[test]
#[ignore = "probe: kept reaching pairs on the window, counts"]
fn probe_kept_reaching() {
    use crate::spacetime::total_lagrangian::hooks;
    let tolerances: Vec<f64> = std::env::var("EMERGE_REACHING_TOLERANCES")
        .unwrap_or_else(|_| "1e-2,1e-3".into())
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    hooks::set_kept_reaching(true);
    for tolerance in tolerances {
        hooks::take_kept_reaching();
        let mut sim = window_drop(tolerance);
        for _ in 0..90 {
            sim.step();
        }
        let rows = hooks::take_kept_reaching();
        let unexplained: Vec<&[f64; 6]> = rows.iter().filter(|r| r[4] == 0.0).collect();
        let deepest = |v: &[&[f64; 6]]| v.iter().map(|r| r[1]).fold(0.0f64, f64::max);
        let kinetic = |v: &[&[f64; 6]]| v.iter().map(|r| r[2]).fold(0.0f64, f64::max);
        let all: Vec<&[f64; 6]> = rows.iter().collect();
        println!(
            "kept reaching {tolerance:e}: {} pairs (deepest {:.3e} m, kinetic/target max {:.3e}); with no point approaching at the start {} (deepest {:.3e} m, kinetic/target max {:.3e}, longest dt {:.3e} s)",
            rows.len(),
            deepest(&all),
            kinetic(&all),
            unexplained.len(),
            deepest(&unexplained),
            kinetic(&unexplained),
            unexplained.iter().map(|r| r[0]).fold(0.0f64, f64::max)
        );
    }
}
