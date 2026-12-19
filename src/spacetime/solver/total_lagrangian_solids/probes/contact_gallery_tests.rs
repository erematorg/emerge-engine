//! Contact gallery: a Plasticine block dropped on a Plasticine soil body
//! (Crandall et al.'s fresh record, relaxed moduli and spectrum, the
//! scene of `probe_block_on_soil`), built by one scene builder over its
//! axes (cell, face width, offset from the grid, drop, mirror, threads) and
//! judged by one checker. Each test names the defect it guards and where
//! its expected value comes from; the declared failures are listed in
//! `DECLARED` and fail the test if they stop failing. Every assertion is
//! either a law (or derived from one) or a regression pin, said at each.
//!
//! The depth and tilt bounds (`Landing::depth_bound`) are the ledger's
//! allowance read as a misplacement of the block, and they are loose: the
//! tolerance's energy `E0` carries gravity's potential from the grid's
//! corner (about 28-38 J/m here against a drop of 0.9-1.8 J/m), so the
//! depth bound is 1.4 to 2.4 mm and the tilt bound 1.7 to 4.6 degrees. A
//! sink within them (the 1 cm, gap-1 landing held 0.74 mm across its first
//! touch) is within the engine's accuracy; whether it is acceptable is a
//! standard above this one (the penetration converging to zero).

use super::impact_local::FRAME_S;
use super::*;
use crate::matter::materials::relaxation::ViscoelasticRecord;
use crate::{CorotatedMaterial, FromSI, SimConfig};
use glam::{IVec2, Vec2};

/// The step controller's tolerance of every cell (the path's default).
const TOLERANCE: f64 = 1e-2;

/// One cell of the gallery: the scene's axes.
#[derive(Clone, Copy, Debug)]
struct Scene {
    /// The grid cell, cm (the scene keeps its sizes in metres).
    cell_cm: i32,
    /// The block's face, cells; its left side where a 6 cm block's is.
    face_cells: i32,
    /// The block moved along x before the first frame, cells (off the
    /// grid's symmetry: an offset body).
    shift: f32,
    /// The block's bottom above the soil's top, cm.
    gap_cm: f32,
    /// The whole scene (floor, walls, bodies) moved by this many cells on
    /// both axes through the domain itself, not by moving particles.
    moved: usize,
    /// The bodies mirrored in x about the domain's middle.
    mirror: bool,
    /// Coulomb friction between the bodies, and the block's horizontal
    /// speed before the first frame, m/s.
    friction: Option<f64>,
    slide: f32,
    /// Frames stepped.
    frames: usize,
}

impl Scene {
    const fn pair(cell_cm: i32, face_cells: i32, shift: f32, gap_cm: f32) -> Self {
        Self {
            cell_cm,
            face_cells,
            shift,
            gap_cm,
            moved: 0,
            mirror: false,
            friction: None,
            slide: 0.0,
            frames: 60,
        }
    }
}

/// What the checker reads from a landing.
#[derive(Clone, Debug)]
struct Landing {
    /// The block's bottom face at the end: its least squares slope as an
    /// angle, rad, over the face's points clear of its two corners.
    tilt: f64,
    /// The face's width, m.
    face: f64,
    /// The least real gap of the block's bottom to the soil's top at the
    /// end (the outlines' polylines, not the contact's weighted gaps), m.
    rest_gap: f64,
    /// The least real gap at the first frame where it is not positive, m.
    first_touch_gap: Option<f64>,
    /// The heat at the end, J/m.
    heat: f64,
    /// The friction's work summed, J/m, and whether any frame's was
    /// negative.
    friction_heat: f64,
    friction_negative: bool,
    /// The block's centre's travel along x, m.
    travel: f64,
    /// The drop's energy, `m_block g gap`, J/m.
    drop_energy: f64,
    /// Frames whose stepping stopped on a stall.
    stalls: usize,
    /// Frames whose ledger left its bound.
    breaches: u32,
    /// The tolerance's energy `E0` and the largest kinetic plus stored
    /// energy any frame ended with, `E`, J/m.
    tolerance_energy: f64,
    peak_energy: f64,
    /// The block's mass, kg/m, and gravity, m/s^2.
    block_mass: f64,
    gravity: f64,
    /// The horizontal momentum's change over the run and what the solves
    /// allow it to drift by (`residual_impulse.x + impulse_round_off`
    /// summed), N s/m; `None` when the soil starts against a side wall
    /// (the wall's push then moves it).
    momentum: Option<(f64, f64)>,
    steps: Vec<u32>,
    /// The domain's width, m: the largest a stored position gets.
    extent: f64,
    /// The particles' positions and speeds, bit for bit.
    hash: u64,
}

/// Builds the scene and steps it, reading the landing.
fn land(scene: Scene) -> Landing {
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let coarse = scene.cell_cm;
    let (c, cell) = (coarse as f32, 0.01 * coarse as f32);
    let mut config = SimConfig::earth((48 / coarse) as usize, cell, FRAME_S as f32);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(TOLERANCE));
    config.grid_res += 2 * scene.moved;
    config.boundary_thickness += scene.moved;
    let mut sim = Simulation::empty(config);
    let mut material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    material.relaxation = Some(record.spectrum);
    let id = sim.register_material(Box::new(material)).0;
    let floor = config.boundary_thickness as f32;
    let left = scene.moved as f32 + 24.0 / c;
    let _soil = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(40 / coarse, 6 / coarse))
            .at(Vec2::new(left, floor + 3.0 / c))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    let soil_count = sim.particles().x.len();
    let six = 6 / coarse;
    let _block = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(scene.face_cells, 4 / coarse))
            .at(Vec2::new(
                left + 0.5 * (scene.face_cells - six) as f32,
                floor + (6.0 + scene.gap_cm + 2.0) / c,
            ))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    for x in &mut sim.particles_mut().x[soil_count..] {
        x.x += scene.shift;
    }
    if let Some(mu) = scene.friction {
        let surface = crate::boundary::Surface::Material(id);
        sim.set_surface_friction(surface, surface, mu);
    }
    for v in &mut sim.particles_mut().v[soil_count..] {
        v.x += scene.slide / cell;
    }
    let block_x = |sim: &Simulation| -> f64 {
        let xs = &sim.particles().x[soil_count..];
        xs.iter().map(|x| f64::from(x.x)).sum::<f64>() / xs.len() as f64 * f64::from(cell)
    };
    let start_x = block_x(&sim);
    if scene.mirror {
        let width = config.grid_res as f32;
        for x in &mut sim.particles_mut().x {
            x.x = width - x.x;
        }
    }
    let (mut first_touch_gap, mut stalls, mut breaches, mut steps) = (None, 0, 0, Vec::new());
    let (mut tolerance_energy, mut peak_energy, mut drift) = (0.0f64, 0.0f64, 0.0f64);
    // The soil's sides lie half a particle spacing (0.5 cell) outside its
    // outermost particles; the side walls at `floor` cells from each edge.
    let clear = {
        let xs = &sim.particles().x[..soil_count];
        let (low, high) = xs
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, h), x| (l.min(x.x), h.max(x.x)));
        low - 0.25 > floor && high + 0.25 < config.grid_res as f32 - floor
    };
    let momentum_of = |sim: &Simulation| -> f64 {
        let s = sim.total_lagrangian.as_ref().expect("on the path");
        (0..s.particles).map(|p| s.mass[p] * s.v[p].x).sum()
    };
    let mut momentum0 = None;
    let (mut friction_heat, mut friction_negative) = (0.0f64, false);
    for _ in 0..scene.frames {
        sim.step();
        let frame = sim.total_lagrangian_frame().expect("the path is on");
        stalls += usize::from(frame.stall.is_some());
        friction_heat += frame.friction_work;
        friction_negative |= frame.friction_work < 0.0;
        breaches += frame.ledger_breaches;
        steps.push(frame.steps);
        tolerance_energy = frame.tolerance_energy;
        peak_energy = peak_energy.max(frame.parts[0] + frame.parts[1]);
        drift += frame.residual_impulse.x + frame.impulse_round_off;
        if momentum0.is_none() {
            momentum0 = Some(momentum_of(&sim));
        }
        let state = sim.total_lagrangian.as_ref().expect("on the path");
        let (gap, _, _) = surfaces(state, scene.mirror);
        if first_touch_gap.is_none() && gap <= 0.0 {
            first_touch_gap = Some(gap);
        }
    }
    let frame = sim.total_lagrangian_frame().expect("the path is on");
    let state = sim.total_lagrangian.as_ref().expect("on the path");
    let (rest_gap, tilt, face) = surfaces(state, scene.mirror);
    let block_mass: f64 = (soil_count..state.particles).map(|p| state.mass[p]).sum();
    let g = sim.total_lagrangian_gravity().length();
    let drop_energy = block_mass * g * f64::from(scene.gap_cm) * 0.01;
    let momentum = clear.then(|| {
        (
            momentum_of(&sim) - momentum0.expect("at least one frame"),
            drift,
        )
    });
    let p = sim.particles();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for (x, v) in p.x.iter().zip(&p.v) {
        for value in [x.x, x.y, v.x, v.y] {
            hash = (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3);
        }
    }
    Landing {
        tilt,
        face,
        rest_gap,
        first_touch_gap,
        heat: frame.heat,
        friction_heat,
        friction_negative,
        travel: block_x(&sim) - start_x,
        drop_energy,
        stalls,
        breaches,
        tolerance_energy,
        peak_energy,
        block_mass,
        gravity: g,
        momentum,
        steps,
        extent: config.grid_res as f64 * f64::from(cell),
        hash,
    }
}

/// The block's bottom against the soil's top as the outlines sit: each
/// body's side facing the other as the polyline of its outline points, the
/// block's points' signed distance along y to the soil's polyline at their
/// x. Returns the least gap, m, and the bottom face's tilt, rad, and width,
/// m (the tilt's sign taken in the unmirrored frame).
fn surfaces(s: &TotalLagrangianState, mirror: bool) -> (f64, f64, f64) {
    let side = |b: usize, top: bool| -> Vec<DVec2> {
        let points: Vec<DVec2> = s.outlines[b].iter().map(|&q| s.x[q]).collect();
        let centre = points.iter().map(|p| p.y).sum::<f64>() / points.len() as f64;
        let mut chosen: Vec<DVec2> = points
            .into_iter()
            .filter(|p| (p.y > centre) == top)
            .collect();
        chosen.sort_by(|a, b| a.x.total_cmp(&b.x));
        chosen
    };
    let at = |line: &[DVec2], x: f64| -> Option<f64> {
        line.windows(2).find_map(|w| {
            (w[0].x <= x && x <= w[1].x && w[1].x > w[0].x)
                .then(|| w[0].y + (x - w[0].x) / (w[1].x - w[0].x) * (w[1].y - w[0].y))
        })
    };
    let (soil_top, bottom) = (side(0, true), side(1, false));
    let least = bottom
        .iter()
        .filter_map(|p| at(&soil_top, p.x).map(|y| p.y - y))
        .fold(f64::MAX, f64::min);
    // The face clear of its corners: the sides' lower points share the
    // corners' x, so the points strictly inside the corners' x.
    let (x0, x1) = (bottom[0].x, bottom[bottom.len() - 1].x);
    let inside = (x1 - x0) * 1e-3;
    let face: Vec<&DVec2> = bottom
        .iter()
        .filter(|p| p.x > x0 + inside && p.x < x1 - inside)
        .collect();
    let n = face.len() as f64;
    let (mx, my) = (
        face.iter().map(|p| p.x).sum::<f64>() / n,
        face.iter().map(|p| p.y).sum::<f64>() / n,
    );
    let slope = face.iter().map(|p| (p.x - mx) * (p.y - my)).sum::<f64>()
        / face.iter().map(|p| (p.x - mx).powi(2)).sum::<f64>();
    let tilt = if mirror { -slope.atan() } else { slope.atan() };
    (least, tilt, x1 - x0)
}

/// The same landing on a pool of `threads` threads.
fn land_on(threads: usize, scene: Scene) -> Landing {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("a thread pool")
        .install(|| land(scene))
}

impl Landing {
    /// The energy a scene's accepted frames may misplace: the ledger's
    /// allowance `2 tol sqrt(E E0) + tol^2 E0` (`E` the largest kinetic
    /// plus stored energy, `E0` the tolerance's), J/m.
    fn allowance(&self) -> f64 {
        2.0 * TOLERANCE * (self.peak_energy * self.tolerance_energy).sqrt()
            + TOLERANCE * TOLERANCE * self.tolerance_energy
    }

    /// The rest's depth bound, m. Adaptation: a vertical misplacement
    /// `delta` of the block moves its potential energy by `m g delta`, so
    /// the depth the engine's accuracy covers is the allowance over `m g`.
    /// Removal criterion: a derived residue bound for the weighted-gap
    /// multipliers.
    fn depth_bound(&self) -> f64 {
        self.allowance() / (self.block_mass * self.gravity)
    }

    /// Whether the block rests within the depth bound and flat within the
    /// tilt it allows, `tan theta <= 2 delta / W` (law / derived, through
    /// `depth_bound`'s adaptation).
    fn rests(&self) -> bool {
        let delta = self.depth_bound();
        self.rest_gap >= -delta && self.tilt.tan().abs() <= 2.0 * delta / self.face
    }

    /// Whether the heat is the drop's energy `m g h` within the allowance
    /// (law / derived: a plastic landing turns the drop into heat).
    fn heat_is_the_drop(&self) -> bool {
        (self.heat - self.drop_energy).abs() <= self.allowance()
    }

    /// The laws every cell keeps, declared failures included (law /
    /// derived): the ledger inside its bound each frame, no stall, the
    /// horizontal momentum within what the solves allow.
    fn keeps_the_laws(&self, cell: &str) {
        assert_eq!(self.breaches, 0, "{cell}: the ledger left its bound");
        assert_eq!(
            self.stalls, 0,
            "{cell}: a frame stopped on a stall (a stall stops the frame and the scene freezes)"
        );
        if let Some((change, allowed)) = self.momentum {
            assert!(
                change.abs() <= allowed,
                "{cell}: the horizontal momentum moved by {change:e} N s/m, the solves allow {allowed:e}"
            );
        }
    }

    fn report(&self, cell: &str) {
        println!(
            "{cell}: E0 {:.3e} J/m, E {:.3e} J/m, rest gap {:+.3e} m against {:.3e}, tilt {:+.4} deg against {:.4}, heat {:.5} against m g h {:.5} (allowance {:.3e}), first touch {:?} m, stalls {}, breaches {}, steps {}",
            self.tolerance_energy,
            self.peak_energy,
            self.rest_gap,
            self.depth_bound(),
            self.tilt.to_degrees(),
            (2.0 * self.depth_bound() / self.face).atan().to_degrees(),
            self.heat,
            self.drop_energy,
            self.allowance(),
            self.first_touch_gap,
            self.stalls,
            self.breaches,
            self.steps.iter().sum::<u32>()
        );
    }
}

/// The failures declared today: cell, cause, removal criterion. Each test
/// of a listed cell asserts it still fails.
const DECLARED: [(&str, &str, &str); 1] = [(
    // With friction 0.3 the same cell sinks for the same cause: the side
    // pair, near parallel to the member's normal, admitted on the sign of a
    // tilt of about 1e-3. Removal criterion unchanged.
    "corner",
    "a face of fewer than 6 cells at 2 cm: a soil member facing the block's side cancels the penetrating ones in the patch mean",
    "a multiplier space that sees the corner, this cell passing",
)];

/// The first touch's crossing, m, per cell at the commit introducing the
/// gallery (regression pin, not a correctness claim; removal criterion:
/// replaced by `|v_n| h_bar` once the step split at the event exists).
const FIRST_TOUCH_PINS: [(&str, f64); 3] = [
    ("off-grid pair", -0.0017836998653594366),
    ("corner", -0.0006073939866108741),
    ("six cells", -0.0017826695251796504),
];

fn pinned(cell: &str, landing: &Landing) {
    let pin = FIRST_TOUCH_PINS
        .iter()
        .find(|(name, _)| *name == cell)
        .expect("a pinned cell")
        .1;
    let crossing = landing.first_touch_gap.unwrap_or(0.0);
    // Regression pin, not a correctness claim. The pins were taken on
    // Windows; Ubuntu crosses 2.8e-17 m deeper on the off-grid and six-cell
    // pins (1.6e-14 relative, measured on CI). Allowance `eps / 2 (steps +
    // 1) extent`: the stored-position rounding bound of
    // `TotalLagrangianFrame::push_round_off`, adapted to a gap read from two
    // stored positions, with the domain's width as their largest size. The
    // measured difference is far inside it.
    let steps: u32 = landing.steps.iter().sum();
    let round_off = 0.5 * f64::EPSILON * f64::from(steps + 1) * landing.extent;
    assert!(
        crossing >= pin - round_off,
        "{cell}: the first touch crossed {crossing:e} m, past its pin {pin:e} m"
    );
}

fn declared(cell: &str) -> &'static str {
    DECLARED
        .iter()
        .find(|(name, ..)| *name == cell)
        .expect("a declared cell")
        .1
}

/// The off-grid pair: 1 cm cells, a 6-cell face moved 0.3 cell off the
/// grid, dropped 2 cm; it lands flat within the depth bound and its heat is
/// the drop's (law / derived). Guards the offset start (a body moved after
/// it was spawned started at its reference: the block landed elsewhere,
/// 3.7 mm deep, heat 1.36 against 0.90 J/m). Its mirror in x, 30 frames,
/// tilts the other way by the same angle and rests at the same depth
/// within the bound (law / derived).
#[test]
fn an_off_grid_pair_lands_flat_and_its_mirror_matches_it() {
    let cell = "off-grid pair";
    let scene = Scene::pair(1, 6, 0.3, 2.0);
    let landing = land(scene);
    landing.report(cell);
    landing.keeps_the_laws(cell);
    assert!(
        landing.rests(),
        "{cell}: the block does not rest flat within the depth bound"
    );
    assert!(
        landing.heat_is_the_drop(),
        "{cell}: the heat is not the drop's energy"
    );
    pinned(cell, &landing);
    let half = land(Scene {
        frames: 30,
        ..scene
    });
    let mirrored = land(Scene {
        frames: 30,
        mirror: true,
        ..scene
    });
    mirrored.report("mirrored");
    let delta = half.depth_bound();
    assert!(
        (half.rest_gap - mirrored.rest_gap).abs() <= delta
            && (half.tilt.tan() - mirrored.tilt.tan()).abs() <= 2.0 * delta / half.face,
        "the mirror rests apart: gap {:e} against {:e} m, tilt {:e} against {:e} rad",
        half.rest_gap,
        mirrored.rest_gap,
        half.tilt,
        mirrored.tilt
    );
}

/// Declared failure: a 3-cell face at 2 cm tilts onto its corner and sinks;
/// its heat then exceeds the drop's by the sink. The laws hold (law /
/// derived).
#[test]
fn a_three_cell_face_at_two_centimetres_sinks_on_its_corner() {
    let cell = "corner";
    let landing = land(Scene::pair(2, 3, 0.3, 2.0));
    landing.report(cell);
    landing.keeps_the_laws(cell);
    assert!(
        !landing.rests() && !landing.heat_is_the_drop(),
        "{cell} now rests: remove its declaration ({})",
        declared(cell)
    );
    pinned(cell, &landing);
}

/// The game's 2 cm cells with a 6-cell face: it lands flat within the
/// depth bound and its heat is the drop's (law / derived).
#[test]
fn a_six_cell_face_at_two_centimetres_lands_flat() {
    let cell = "six cells";
    let landing = land(Scene::pair(2, 6, 0.3, 2.0));
    landing.report(cell);
    landing.keeps_the_laws(cell);
    assert!(
        landing.rests(),
        "{cell}: the block does not rest flat within the depth bound"
    );
    assert!(
        landing.heat_is_the_drop(),
        "{cell}: the heat is not the drop's energy"
    );
    pinned(cell, &landing);
}

/// The off-grid pair moved by whole cells on both axes, floor and walls
/// with it: the grid, the basis and the discrete problem are the same, so
/// the tolerance's energy and the steps of every frame through the impact
/// are equal (law / derived, as `a_scene_moved_by_a_metre_steps_the_same`).
#[test]
fn the_pair_moved_by_whole_cells_steps_the_same() {
    let scene = Scene {
        frames: 10,
        ..Scene::pair(1, 6, 0.3, 2.0)
    };
    let here = land(scene);
    let there = land(Scene { moved: 10, ..scene });
    assert_eq!(
        here.tolerance_energy, there.tolerance_energy,
        "the tolerance's energy moved with the scene"
    );
    assert_eq!(
        here.steps, there.steps,
        "the step sequence moved with the scene"
    );
}

/// The off-grid pair's first 10 frames on 2 and 8 threads end bit for bit
/// the same. No past defect behind it: it guards the bit-identity across
/// thread counts the merged commits promise (law / derived: the reductions
/// are ordered).
#[test]
fn the_pair_lands_the_same_on_two_and_eight_threads() {
    let scene = Scene {
        frames: 10,
        ..Scene::pair(1, 6, 0.3, 2.0)
    };
    assert_eq!(
        land_on(2, scene).hash,
        land_on(8, scene).hash,
        "the thread count changed the state"
    );
}

/// The block set on the soil at 0.5 m/s with Coulomb friction 0.3 (2 cm
/// cells: the soil's sides rest on the side walls, so it stays put and the
/// slide is the textbook one): it stops after `v0^2 / (2 mu g)`, its kinetic
/// energy `m v0^2 / 2` all friction heat, each frame's friction work
/// non-negative (law / derived; a distance misplaced by `d` misplaces the
/// friction work `mu m g d`, so the distance is judged within the allowance
/// over `mu m g`, the same adaptation as `Landing::depth_bound`). Guards the
/// friction heat booked on sticking contacts (a frame's friction work
/// went negative).
#[test]
fn a_block_slides_on_the_soil_for_v0_squared_over_two_mu_g() {
    let cell = "slide";
    let (mu, v0) = (0.3f64, 0.5f32);
    let landing = land(Scene {
        friction: Some(mu),
        slide: v0,
        frames: 40,
        ..Scene::pair(2, 3, 0.3, 0.0)
    });
    let v0 = f64::from(v0);
    let weight = landing.block_mass * landing.gravity;
    let distance = v0 * v0 / (2.0 * mu * landing.gravity);
    let kinetic = 0.5 * landing.block_mass * v0 * v0;
    println!(
        "{cell}: travel {:.6e} m against {distance:.6e} (within {:.3e}), friction heat {:.6e} J/m against {kinetic:.6e} (within {:.3e})",
        landing.travel,
        landing.allowance() / (mu * weight),
        landing.friction_heat,
        landing.allowance()
    );
    landing.keeps_the_laws(cell);
    assert!(
        !landing.friction_negative,
        "{cell}: a frame's friction work was negative"
    );
    assert!(
        (landing.travel - distance).abs() <= landing.allowance() / (mu * weight),
        "{cell}: the block slid {:e} m, v0^2 / (2 mu g) is {distance:e} m",
        landing.travel
    );
    assert!(
        (landing.friction_heat - kinetic).abs() <= landing.allowance(),
        "{cell}: the friction heat {:e} J/m is not the slide's kinetic energy {kinetic:e}",
        landing.friction_heat
    );
}

/// The aligned pair (1 cm cells, a 6-cell face, dropped 2 cm) with Coulomb
/// friction 0.3 between the bodies lands as the frictionless pair does: no
/// stall, at rest within the depth bound, its heat the drop's (law /
/// derived, as the off-grid pair). Guards the friction couple divided by
/// `side x n` on a soil corner point facing the block's side: the scene
/// froze at its first touch (56 of 60 frames stalled, heat 0.006 against
/// 0.897 J/m).
#[test]
fn an_aligned_pair_lands_with_friction_as_without() {
    let cell = "friction landing";
    let landing = land(Scene {
        friction: Some(0.3),
        ..Scene::pair(1, 6, 0.0, 2.0)
    });
    landing.report(cell);
    landing.keeps_the_laws(cell);
    assert!(
        landing.rests(),
        "{cell}: the block does not rest flat within the depth bound"
    );
    assert!(
        landing.heat_is_the_drop(),
        "{cell}: the heat is not the drop's energy"
    );
}
