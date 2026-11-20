//! The engine's attack: scenes pushed past their comfort (stiff and soft
//! solids, high drops, fast throws, loose and tight tolerances, friction
//! from none to high, stacked and meeting bodies), each frame checked
//! against invariants that hold whatever the scene: the energy ledger
//! within its own bound, no particle below the floor, finite state, and
//! the counts of steps kept unconverged or at the estimator's floor. Then
//! relations that need no reference answer (metamorphic tests, after
//! Kanewala and Chen's survey and Raunak and Olsen's use for simulation
//! models): a scene run twice gives the same bits, its mirror image gives
//! the mirrored motion, and the same scene with gravity turned by a
//! quarter turn against the matching wall gives the same motion turned.
//! Count-only, no timing. No scene is cut short: the solver's own bound
//! ends every step (its estimator's floor, reported as kept at the floor),
//! so each scene runs to its end, and its wall time is reported as its
//! cost. `EMERGE_ATTACK_BUDGET_S` (unset by default) stops a scene early
//! only when asked, reported as such.

use super::*;
use crate::materials::physical_props::Elastic as ElasticProps;
use crate::materials::relaxation::ViscoelasticRecord;
use crate::{CorotatedMaterial, FromSI, NeoHookeanMaterial, SimConfig};
use glam::IVec2;

#[derive(Clone, Copy, Debug)]
enum Solid {
    /// The illustrative elastic solid with its Young's modulus scaled.
    Elastic(f32),
    /// The measured plasticine (Crandall, Kurzweil, Nigam and Remington 1970).
    Plasticine,
    /// The illustrative elastic solid's moduli, its Young's modulus scaled,
    /// on the compressible neo-Hookean law (Simo and Pister), whose energy
    /// grows without bound as the volume goes to zero.
    NeoHookean(f32),
}

#[derive(Clone, Copy, Debug)]
struct Scene {
    solid: Solid,
    /// Cells between the floor and the block's bottom at the start.
    drop: f32,
    /// Horizontal launch speed, m/s.
    throw: f32,
    tolerance: f64,
    friction: f32,
    /// Block size in cells.
    size: (i32, i32),
    /// A second identical block on top of the first.
    stacked: bool,
    /// Mirror the scene about the domain's vertical centre line.
    mirror: bool,
    /// Gravity along -x against the left wall instead of -y on the floor.
    sideways: bool,
}

const RES: usize = 40;
const CELL_M: f32 = 0.01;

struct Outcome {
    frames: u32,
    steps: u32,
    refused: u32,
    at_floor: u32,
    unconverged: u32,
    /// The largest |balance| against the summed per-frame bounds.
    worst_balance: f64,
    bound_sum: f64,
    /// The deepest particle beyond the wall gravity pushes against, cells.
    deepest: f32,
    finite: bool,
    out_of_budget: bool,
    /// The scene's wall time, s.
    seconds: f64,
    /// Final centroid, cells, along x and y.
    centroid: Vec2,
    fingerprint: u64,
}

/// `EMERGE_ATTACK_REFINE=k`: the same physical scene on cells `k` times
/// smaller (the domain, the block, the drop and the launch kept in metres),
/// for the convergence of a depth under refinement. The reported depth stays
/// in the refined cells.
fn refine() -> usize {
    std::env::var("EMERGE_ATTACK_REFINE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
}

fn build(scene: Scene) -> Simulation {
    let k = refine();
    let (res, cell_m) = (RES * k, CELL_M / k as f32);
    let scene = Scene {
        drop: scene.drop * k as f32,
        size: (scene.size.0 * k as i32, scene.size.1 * k as i32),
        ..scene
    };
    let mut config = SimConfig::earth(res, cell_m, 1.0 / 60.0);
    if scene.sideways {
        config.gravity = Vec2::new(config.gravity.y, 0.0);
    }
    let path = TotalLagrangianConfig::new(scene.tolerance);
    config.total_lagrangian = Some(if std::env::var_os("EMERGE_ATTACK_HANDOFF").is_some() {
        path.with_subframe_handoff()
    } else {
        path
    });
    let mut sim = Simulation::empty(config);
    let (id, mass_props): (u32, ElasticProps) = match scene.solid {
        Solid::Elastic(scale) => {
            let props = ElasticProps {
                e_pa: ElasticProps::ILLUSTRATIVE.e_pa * scale,
                ..ElasticProps::ILLUSTRATIVE
            };
            (
                sim.register_material(Box::new(CorotatedMaterial::from_physical(&props, &config)))
                    .0,
                props,
            )
        }
        Solid::NeoHookean(scale) => {
            let props = ElasticProps {
                e_pa: ElasticProps::ILLUSTRATIVE.e_pa * scale,
                ..ElasticProps::ILLUSTRATIVE
            };
            (
                sim.register_material(Box::new(NeoHookeanMaterial::from_physical(&props, &config)))
                    .0,
                props,
            )
        }
        Solid::Plasticine => {
            let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
            let mut material = CorotatedMaterial::from_physical(&record.relaxed, &config);
            material.relaxation = Some(record.spectrum);
            (sim.register_material(Box::new(material)).0, record.relaxed)
        }
    };
    if scene.friction > 0.0 {
        sim.add_boundary_condition(Box::new(crate::boundary::FrictionBoundary::new(
            config.boundary_thickness,
            scene.friction,
        )));
    }
    let wall = config.boundary_thickness as f32;
    let (w, h) = scene.size;
    let mid = res as f32 * 0.5;
    // Along gravity: the block's near face `drop` cells off the wall it
    // falls to; across: a quarter of the domain off the centre, mirrored on
    // request, so a throw has room.
    let across = if scene.mirror {
        mid + 0.25 * mid
    } else {
        mid - 0.25 * mid
    };
    let place = |k: i32| -> Vec2 {
        let along = wall + scene.drop + (k as f32 + 0.5) * h as f32;
        if scene.sideways {
            Vec2::new(along, across)
        } else {
            Vec2::new(across, along)
        }
    };
    let shape = if scene.sideways {
        IVec2::new(h, w)
    } else {
        IVec2::new(w, h)
    };
    let mut tags = Vec::new();
    for k in 0..if scene.stacked { 2 } else { 1 } {
        tags.push(
            sim.add_body(
                SpawnRegion::for_sim(&config)
                    .box_of(shape)
                    .at(place(k))
                    .spacing(0.5)
                    .material(id)
                    .mass_from(&mass_props, &config),
            ),
        );
    }
    let _ = tags;
    if scene.throw != 0.0 {
        // The launch, in cells per second, across gravity.
        let speed = scene.throw / cell_m * if scene.mirror { -1.0 } else { 1.0 };
        let v = if scene.sideways {
            Vec2::new(0.0, speed)
        } else {
            Vec2::new(speed, 0.0)
        };
        for p in sim.particles_mut().v.iter_mut() {
            *p = v;
        }
    }
    sim
}

fn run(scene: Scene, frames: u32) -> Outcome {
    let budget: Option<f64> = std::env::var("EMERGE_ATTACK_BUDGET_S")
        .ok()
        .and_then(|s| s.parse().ok());
    let clock = std::time::Instant::now();
    let mut sim = build(scene);
    let wall = sim.config.boundary_thickness as f32;
    let mut o = Outcome {
        frames: 0,
        steps: 0,
        refused: 0,
        at_floor: 0,
        unconverged: 0,
        worst_balance: 0.0,
        bound_sum: 0.0,
        deepest: 0.0,
        finite: true,
        out_of_budget: false,
        seconds: 0.0,
        centroid: Vec2::ZERO,
        fingerprint: 0,
    };
    // The budget also inside a frame (`hooks::set_deadline`): a frame
    // stalled at the estimator's floor never returns to the check below.
    let hooks_deadline = |at| crate::spacetime::total_lagrangian::hooks::set_deadline(at);
    hooks_deadline(budget.map(|b| clock + std::time::Duration::from_secs_f64(b)));
    for _ in 0..frames {
        let stepped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sim.step()));
        if let Err(panic) = stepped {
            let message = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied());
            if message.is_some_and(|m| {
                m.contains(crate::spacetime::total_lagrangian::hooks::DEADLINE_PANIC)
            }) {
                o.out_of_budget = true;
                break;
            }
            hooks_deadline(None);
            std::panic::resume_unwind(panic);
        }
        o.frames += 1;
        let f = sim.total_lagrangian_frame().expect("the path is on");
        o.steps += f.steps;
        o.refused += f.rejected;
        o.at_floor += f.at_floor;
        o.unconverged += f.unconverged;
        o.bound_sum += f.residual_work + f.contact_work_bound;
        o.worst_balance = o.worst_balance.max(f.balance.abs());
        o.finite &= f.energy.is_finite() && f.balance.is_finite();
        for x in &sim.particles().x {
            o.finite &= x.is_finite();
            let along = if scene.sideways { x.x } else { x.y };
            o.deepest = o.deepest.max(wall - along);
        }
        if budget.is_some_and(|b| clock.elapsed().as_secs_f64() > b) {
            o.out_of_budget = true;
            break;
        }
    }
    hooks_deadline(None);
    let p = sim.particles();
    let (mut mass, mut c) = (0.0f32, Vec2::ZERO);
    for (&m, x) in p.mass.iter().zip(&p.x) {
        mass += m;
        c += m * *x;
    }
    o.centroid = c / mass.max(f32::MIN_POSITIVE);
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for x in &p.x {
        x.x.to_bits().hash(&mut h);
        x.y.to_bits().hash(&mut h);
    }
    for v in &p.v {
        v.x.to_bits().hash(&mut h);
        v.y.to_bits().hash(&mut h);
    }
    o.fingerprint = h.finish();
    o.seconds = clock.elapsed().as_secs_f64();
    o
}

fn line(name: &str, scene: Scene, o: &Outcome) {
    // Flags: what an invariant says, with its numbers; the ledger's own
    // bound is the frame's (`TotalLagrangianFrame::residual_work` and
    // `contact_work_bound`), summed over the run.
    let mut flags = Vec::new();
    if !o.finite {
        flags.push("NON-FINITE".to_string());
    }
    if o.worst_balance > o.bound_sum + 1e-12 * o.bound_sum.max(1.0) {
        flags.push(format!(
            "LEDGER |balance| {:.3e} over its bound {:.3e}",
            o.worst_balance, o.bound_sum
        ));
    }
    // A particle starts half a spacing (a quarter cell) off the wall; any
    // depth beyond the wall is reported, ranked by size.
    if o.deepest > 0.0 {
        flags.push(format!("BEYOND WALL {:.3e} cells", o.deepest));
    }
    if o.at_floor > 0 {
        flags.push(format!("AT FLOOR {}", o.at_floor));
    }
    if o.unconverged > 0 {
        flags.push(format!("UNCONVERGED KEPT {}", o.unconverged));
    }
    if o.out_of_budget {
        flags.push(format!("OUT OF BUDGET after {} frames", o.frames));
    }
    println!(
        "attack {name} {:?}: frames {}, wall {:.1} s, steps {}, refused {}, |balance| max {:.3e} (bound {:.3e}), deepest {:.3e} cells, centroid ({:.4}, {:.4}) | {}",
        scene.solid,
        o.frames,
        o.seconds,
        o.steps,
        o.refused,
        o.worst_balance,
        o.bound_sum,
        o.deepest,
        o.centroid.x,
        o.centroid.y,
        if flags.is_empty() {
            "OK".to_string()
        } else {
            flags.join("; ")
        }
    );
}

fn base() -> Scene {
    Scene {
        solid: Solid::Elastic(1.0),
        drop: 2.0,
        throw: 0.0,
        tolerance: 1e-2,
        friction: 0.0,
        size: (8, 4),
        stacked: false,
        mirror: false,
        sideways: false,
    }
}

/// The invariant grid: every scene of the grid for 60 frames (1 s).
#[test]
#[ignore = "attack: invariants over extreme scenes, counts"]
fn probe_attack_invariants() {
    // `EMERGE_ATTACK_FROM`: start at that scene's number (a run resumed
    // after a scene diagnosed as unable to end).
    let from: u32 = std::env::var("EMERGE_ATTACK_FROM")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let solids = [
        Solid::Elastic(1e-2),
        Solid::Elastic(1.0),
        Solid::Elastic(1e2),
        Solid::Plasticine,
    ];
    let mut n = 0;
    for solid in solids {
        for (drop, throw) in [(0.0f32, 0.0f32), (2.0, 0.0), (20.0, 0.0), (2.0, 3.0)] {
            for tolerance in [1e-1, 1e-2, 1e-3] {
                for friction in [0.0f32, 0.3, 2.0] {
                    let scene = Scene {
                        solid,
                        drop,
                        throw,
                        tolerance,
                        friction,
                        ..base()
                    };
                    n += 1;
                    if n < from {
                        continue;
                    }
                    let o = run(scene, 60);
                    line(
                        &format!("#{n} drop {drop} throw {throw} tol {tolerance:e} mu {friction}"),
                        scene,
                        &o,
                    );
                }
            }
        }
    }
    for (solid, size) in [
        (Solid::Elastic(1.0), (2, 2)),
        (Solid::Elastic(1.0), (16, 2)),
        (Solid::Plasticine, (2, 2)),
    ] {
        let scene = Scene {
            solid,
            size,
            ..base()
        };
        n += 1;
        if n < from {
            continue;
        }
        line(&format!("#{n} size {size:?}"), scene, &run(scene, 60));
    }
    for solid in [Solid::Elastic(1.0), Solid::Plasticine] {
        for friction in [0.0f32, 0.3] {
            let scene = Scene {
                solid,
                friction,
                stacked: true,
                ..base()
            };
            n += 1;
            if n < from {
                continue;
            }
            line(
                &format!("#{n} stacked mu {friction}"),
                scene,
                &run(scene, 60),
            );
        }
    }
}

/// The relations: the same scene twice (bits), mirrored (motion mirrored),
/// and with gravity turned a quarter turn (motion turned).
#[test]
#[ignore = "attack: reproducibility, mirror and quarter-turn relations, counts"]
fn probe_attack_relations() {
    let scenes = [
        Scene {
            solid: Solid::Elastic(1.0),
            ..base()
        },
        Scene {
            solid: Solid::Plasticine,
            ..base()
        },
        Scene {
            solid: Solid::Elastic(1.0),
            throw: 3.0,
            friction: 0.3,
            ..base()
        },
        Scene {
            solid: Solid::Plasticine,
            drop: 20.0,
            friction: 0.3,
            ..base()
        },
    ];
    let mid = RES as f32 * 0.5;
    for (i, scene) in scenes.into_iter().enumerate() {
        let a = run(scene, 60);
        let b = run(scene, 60);
        let m = run(
            Scene {
                mirror: true,
                ..scene
            },
            60,
        );
        let s = run(
            Scene {
                sideways: true,
                ..scene
            },
            60,
        );
        // Mirror: x -> 2 mid - x, y unchanged. Quarter turn: the sideways
        // scene's (x, y) is the upright scene's (y, x).
        let mirror_gap = Vec2::new(
            m.centroid.x - (2.0 * mid - a.centroid.x),
            m.centroid.y - a.centroid.y,
        );
        let turn_gap = Vec2::new(s.centroid.y - a.centroid.x, s.centroid.x - a.centroid.y);
        println!(
            "relations #{} {:?} tol {:e} throw {} mu {}: reproducible {}, mirror centroid gap ({:.3e}, {:.3e}) cells, quarter-turn centroid gap ({:.3e}, {:.3e}) cells; steps upright {} mirror {} turned {}",
            i + 1,
            scene.solid,
            scene.tolerance,
            scene.throw,
            scene.friction,
            a.fingerprint == b.fingerprint,
            mirror_gap.x,
            mirror_gap.y,
            turn_gap.x,
            turn_gap.y,
            a.steps,
            m.steps,
            s.steps
        );
    }
}

/// One scene alone, frame by frame: `EMERGE_ATTACK_SCENE` =
/// `solid,drop,throw,tolerance,friction` (solid: an elastic scale on the
/// corotated law, `neo:` and a scale on the neo-Hookean law, or
/// `plasticine`), `EMERGE_ATTACK_FRAMES` frames (60 by default). Each
/// frame prints its counts and its wall time, so a scene that stalls shows
/// where and in what (steps, refusals, Newton, contact passes).
#[test]
#[ignore = "attack: one scene traced frame by frame, counts"]
fn probe_attack_one() {
    let spec = std::env::var("EMERGE_ATTACK_SCENE").expect("set EMERGE_ATTACK_SCENE");
    let f: Vec<&str> = spec.split(',').map(str::trim).collect();
    assert_eq!(f.len(), 5, "solid,drop,throw,tolerance,friction");
    let solid = if f[0] == "plasticine" {
        Solid::Plasticine
    } else if let Some(scale) = f[0].strip_prefix("neo:") {
        Solid::NeoHookean(scale.parse().expect("neo-Hookean scale"))
    } else {
        Solid::Elastic(f[0].parse().expect("elastic scale"))
    };
    let scene = Scene {
        solid,
        drop: f[1].parse().expect("drop"),
        throw: f[2].parse().expect("throw"),
        tolerance: f[3].parse().expect("tolerance"),
        friction: f[4].parse().expect("friction"),
        ..base()
    };
    let frames: u32 = std::env::var("EMERGE_ATTACK_FRAMES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(60);
    let mut sim = build(scene);
    let wall = sim.config.boundary_thickness as f32;
    let start = std::time::Instant::now();
    for frame in 0..frames {
        let clock = std::time::Instant::now();
        sim.step();
        let f = sim.total_lagrangian_frame().expect("the path is on");
        let min_det = sim
            .particles()
            .deformation_gradient
            .iter()
            .map(|g| g.determinant())
            .fold(f32::INFINITY, f32::min);
        println!("  min det F {min_det:.6e}");
        let deepest = sim
            .particles()
            .x
            .iter()
            .map(|x| wall - x.y)
            .fold(f32::NEG_INFINITY, f32::max);
        println!(
            "frame {frame}: {:.2} s (total {:.1} s), steps {}, refused {} (unconverged {}), at floor {}, reaching {}, newton {}, gmres {}, stagnated {}, passes {}, contacts {}, deepest {:.3e} cells, energy {:.6e}, balance {:.3e}",
            clock.elapsed().as_secs_f64(),
            start.elapsed().as_secs_f64(),
            f.steps,
            f.rejected,
            f.rejected_unconverged,
            f.at_floor,
            f.reaching,
            f.newton,
            f.gmres,
            f.stagnated,
            f.passes,
            f.contacts,
            deepest,
            f.energy,
            f.balance
        );
        if std::env::var_os("EMERGE_PROBE_END_ADMIT").is_some() {
            println!(
                "  end admissions: {}, Newton exits with no admissible trial: {}",
                crate::spacetime::total_lagrangian::hooks::take_end_admissions(),
                crate::spacetime::total_lagrangian::hooks::take_inadmissible_exits()
            );
        }
        if std::env::var_os("EMERGE_PROBE_REACH_CONTRACT").is_some() {
            let c = crate::spacetime::total_lagrangian::hooks::take_reach_contract();
            println!(
                "  reach contract: refused {}, kept at floor in breach {}, waived {}, order 2 {}, held points sunk {}",
                c[0], c[1], c[2], c[3], c[4]
            );
        }
    }
}
