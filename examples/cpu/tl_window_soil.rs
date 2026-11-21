//! A slab of clay on the floor, live in a window on the precise path
//! (`SimConfig::total_lagrangian`), to dig into and play with by hand: the
//! first terrain-like body. Harbutt's Plasticine (Crandall et al. 1970,
//! fresh: relaxed E 20.2 MPa, nu 0.434, 1906 kg/m3, three measured Zener
//! mechanisms), a clay-based modelling material: a measured clay, declared as
//! such, not a natural soil (no natural soil law is carried on this path yet).
//!
//! The mouse holds the material as in `tl_window_lawful`: the left button pulls
//! the particle under the cursor (it digs, it tears a lump out only if the law
//! lets it, here it stretches back), the right button carries the whole slab.
//! The panel shows each frame's compute time against the budget: the slab's
//! size is the performance question this window measures.
//!
//! Declared, this scene's: one body (no fracture is carried, so a lump stays
//! attached); 2 cm cells; the floor is the domain's slip wall.
//!
//!   cargo run --release --example tl_window_soil --features render
//!   cargo run --release --example tl_window_soil --features render -- --smoke 60
//!   cargo run --release --example tl_window_soil --features render -- --width 64

extern crate emerge_engine as emerge;

#[path = "../gui_common/mod.rs"]
mod gui_common;

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use emerge::materials::relaxation::ViscoelasticRecord;
use emerge::render::{ColorMode, Renderer};
use emerge::spacetime::solver::total_lagrangian_solids::{
    TotalLagrangianConfig, TotalLagrangianFrame,
};
use emerge::{CorotatedMaterial, FromSI, Particle, SimConfig, Simulation, SpawnRegion};
use glam::{DVec2, IVec2, Vec2};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

/// Cells through the slab's thickness.
const ACROSS: i32 = 2;
/// The block's thickness, m, and the drop, m.
const THICKNESS_M: f32 = 0.04;
const DROP_M: f32 = 0.0;
const FRAME_S: f32 = 1.0 / 60.0;
/// The step tolerance (measured: converged between 1e-2 and 1e-3).
const TOLERANCE: f64 = 1e-2;
/// `--tolerance`: the step tolerance, `TOLERANCE` unless set.
static TOLERANCE_SET: std::sync::OnceLock<f64> = std::sync::OnceLock::new();

fn tolerance() -> f64 {
    *TOLERANCE_SET.get_or_init(|| TOLERANCE)
}
/// The particles' spacing, cells.
const SPACING: f32 = 0.5;
/// The renderer's grey palette entry: the only neutral one.
const NEUTRAL_ID: u32 = 14;
/// Each particle drawn as a disc 0.35 cells across, deformed by its own
/// deformation gradient, against a spacing of 0.5: the gaps show every
/// particle and how it moves (drawing only; the physics has no such size).
const DRAWN_SIZE: f32 = 0.35;
/// The slab's width, cells (`--width`, default 16: 32 cm), and the free cells
/// on each side of it.
static WIDTH: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
const MARGIN: u32 = 12;

/// `--modal-rest`: carry the slab's rest by its constrained modes
/// (`TotalLagrangianConfig::with_modal_rest`, off by default).
static MODAL_REST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
/// The rest entered once the decayed modes' content is the material's heat
/// (`TotalLagrangianConfig::with_rest_dissipation`): on in this window, so the
/// slab falls asleep and its cost per frame shows it; `--no-rest` steps every
/// frame (`--rest-dissipation` is kept as a no-op for the earlier logs).
static REST_DISSIPATION: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
/// The brush's radius, m: the size of the hand that drags the material
/// along the cursor's path, a fingertip's (a choice of this scene, not a
/// property of the material).
const BRUSH_RADIUS_M: f32 = 0.015;
/// The cursor's force field (`Grip::Field`): its radius, m, and the
/// acceleration it gives at its centre, m/s^2, falling linearly to zero at
/// its edge (the explicit windows' `apply_radial_impulse` falloff); the
/// tool's size and strength, a choice of this scene.
const FIELD_RADIUS_M: f32 = 0.05;
const FIELD_ACCELERATION: f64 = 30.0;
/// `--smoke-brush`: the smoke drags the brush across the slab (frames 60 to
/// 89), to measure the wake, the sleep that follows and their cost.
static SMOKE_BRUSH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
/// `--profile`: the smoke also prints each frame's time by part and its
/// solver counts (`TotalLagrangianFrame::timing`, every try's included).
static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn width_cells() -> u32 {
    *WIDTH.get_or_init(|| 8 * ACROSS as u32)
}

/// The scene: the block, its bottom `DROP_M` above the floor, and the
/// block's tag.
fn scene() -> (Simulation, u32) {
    let cell_m = THICKNESS_M / ACROSS as f32;
    let mut config = SimConfig::earth(grid_cells() as usize, cell_m, FRAME_S);
    let mut path = TotalLagrangianConfig::new(tolerance());
    path.settings.forecast_activation = true;
    path = path.with_subframe_handoff();
    if *MODAL_REST.get_or_init(|| false) {
        path = path.with_modal_rest();
    }
    if *REST_DISSIPATION.get_or_init(|| true) {
        path = path.with_rest_dissipation();
    }
    config.total_lagrangian = Some(path);
    let mut sim = Simulation::empty(config);
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let mut material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    material.relaxation = Some(record.spectrum);
    let id = sim.register_material(Box::new(material)).0;
    let floor = config.boundary_thickness as f32;
    let lift = DROP_M / cell_m;
    let tag = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(width_cells() as i32, ACROSS))
            .at(Vec2::new(
                grid_cells() as f32 / 2.0,
                floor + lift + ACROSS as f32 / 2.0,
            ))
            .spacing(SPACING)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    (sim, tag)
}

/// The mass-weighted centroid height above the floor, m.
fn centroid_height_m(particles: &[Particle], config: &SimConfig) -> f64 {
    let (mut mass, mut y) = (0.0f64, 0.0f64);
    for p in particles {
        mass += f64::from(p.mass);
        y += f64::from(p.mass) * f64::from(p.x.y);
    }
    (y / mass - config.boundary_thickness as f64) * f64::from(config.dx_meters)
}

/// The kinetic energy, J/m: the particles' `m |v|^2 / 2`, masses in grid
/// units (`reference_density_kg_m3 dx^2` kg/m each, as `SpawnRegion::mass_from`
/// sets them) and velocities in cells per second.
fn kinetic_j_m(particles: &[Particle], config: &SimConfig) -> f64 {
    let dx = f64::from(config.dx_meters);
    let unit = f64::from(config.reference_density_kg_m3) * dx * dx;
    particles
        .iter()
        .map(|p| 0.5 * unit * f64::from(p.mass) * f64::from(p.v.length_squared()) * dx * dx)
        .sum()
}

/// One finished frame, as the physics thread hands it to the window.
struct Snapshot {
    particles: Vec<Particle>,
    frame: Option<TotalLagrangianFrame>,
    index: u64,
    wall_ms: f64,
}

/// What the window asks of the physics thread.
enum Command {
    Pause(bool),
    Reset,
    /// The hand: while held, what it holds and the grid point that is
    /// brought to each frame; `None` once released.
    Hold(Option<(Grip, Vec2)>),
}

/// What the hand holds: one particle, the whole block (its centroid, offset
/// by where the hand took it), or every particle under the brush, dragged
/// along the cursor's path.
#[derive(Clone, Copy)]
enum Grip {
    Particle(usize),
    Block(Vec2),
    Brush,
    /// A force field around the cursor, as the explicit solver's windows
    /// have: `+1` pushes away, `-1` pulls in.
    Field(f32),
}

/// The physics thread: one step per 1/60 s deadline (no catch-up), each
/// finished frame sent; `busy` holds the running step's start.
fn physics(out: Sender<Snapshot>, commands: Receiver<Command>, busy: Arc<Mutex<Option<Instant>>>) {
    let (mut sim, mut tag) = scene();
    let (mut index, mut paused, mut deadline) = (0u64, false, Instant::now());
    let mut hand: Option<(Grip, Vec2)> = None;
    // The brush's position at the last frame, grid units: its velocity is
    // the path's.
    let mut brushed: Option<Vec2> = None;
    let budget = Duration::from_secs_f64(f64::from(FRAME_S));
    loop {
        for command in commands.try_iter() {
            match command {
                Command::Pause(p) => paused = p,
                Command::Reset => {
                    (sim, tag) = scene();
                    index = 0;
                    deadline = Instant::now();
                }
                Command::Hold(target) => {
                    if target.is_none() {
                        brushed = None;
                    }
                    hand = target;
                }
            }
        }
        let now = Instant::now();
        if paused || now < deadline {
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        if let Some(held) = hand {
            apply_hand(&mut sim, tag, held, &mut brushed);
        }
        *busy.lock().expect("the busy lock") = Some(now);
        sim.step();
        let wall_ms = 1e3 * now.elapsed().as_secs_f64();
        *busy.lock().expect("the busy lock") = None;
        deadline = (deadline + budget).max(Instant::now());
        index += 1;
        let snapshot = Snapshot {
            particles: sim.particles().iter().collect(),
            frame: sim.total_lagrangian_frame(),
            index,
            wall_ms,
        };
        if out.send(snapshot).is_err() {
            return;
        }
    }
}

/// The hand's impulse for one frame (`Grip`), booked by the kicks: what is
/// held is given the velocity that brings it to the hand over the frame,
/// the brush's particles the brush's own velocity along its path
/// (`brushed`, its last position).
fn apply_hand(
    sim: &mut Simulation,
    tag: u32,
    (grip, target): (Grip, Vec2),
    brushed: &mut Option<Vec2>,
) {
    // The velocity that brings what is held to the hand over this
    // frame, less its own: the hand's impulse.
    let cell = f64::from(sim.config().dx_meters);
    let frame = f64::from(FRAME_S);
    let p = sim.particles();
    match grip {
        Grip::Particle(i) => {
            let wanted = (target - p.x[i]).as_dvec2() * cell / frame;
            let dv = wanted - p.v[i].as_dvec2() * cell;
            sim.kick_total_lagrangian_particles(&[i], dv);
        }
        Grip::Brush => {
            // Every particle under the brush moves with it: the
            // velocity change that gives it the brush's velocity
            // along the path (zero on the first frame: the hand
            // lands still), booked like every kick.
            let velocity = brushed.map_or(DVec2::ZERO, |last| {
                (target - last).as_dvec2() * cell / frame
            });
            let radius = BRUSH_RADIUS_M / sim.config().dx_meters;
            let under: Vec<(usize, DVec2)> = (0..p.len())
                .filter(|&i| (p.x[i] - target).length() <= radius)
                .map(|i| (i, velocity - p.v[i].as_dvec2() * cell))
                .collect();
            sim.kick_total_lagrangian_each(&under);
            *brushed = Some(target);
        }
        Grip::Field(sign) => {
            // Each particle within the field's radius is accelerated along
            // the line from the cursor, for one frame.
            let radius = FIELD_RADIUS_M / sim.config().dx_meters;
            let pushed: Vec<(usize, DVec2)> = (0..p.len())
                .filter_map(|i| {
                    let d = p.x[i] - target;
                    let r = d.length();
                    (r > 1e-6 && r <= radius).then(|| {
                        let falloff = f64::from(1.0 - r / radius);
                        let dir = (d / r).as_dvec2();
                        (
                            i,
                            dir * f64::from(sign) * FIELD_ACCELERATION * falloff * frame,
                        )
                    })
                })
                .collect();
            sim.kick_total_lagrangian_each(&pushed);
        }
        Grip::Block(offset) => {
            let (mut mass, mut at, mut momentum) = (0.0f64, DVec2::ZERO, DVec2::ZERO);
            for i in 0..p.len() {
                let w = f64::from(p.mass[i]);
                mass += w;
                at += w * p.x[i].as_dvec2();
                momentum += w * p.v[i].as_dvec2();
            }
            let wanted = ((target - offset).as_dvec2() - at / mass) * cell / frame;
            sim.kick_total_lagrangian_body(tag, wanted - momentum / mass * cell);
        }
    }
}

/// `--smoke N`: N frames without a window.
fn smoke(frames: usize) {
    let (mut sim, tag) = scene();
    let floor = sim.config().boundary_thickness as f32;
    let (left, right) = (
        (grid_cells() - width_cells()) as f32 / 2.0,
        (grid_cells() + width_cells()) as f32 / 2.0,
    );
    let mut brushed: Option<Vec2> = None;
    let config = *sim.config();
    println!(
        "tl_window_soil smoke | forecast activation, controller throughout, tolerance {:e} | {} particles | {} threads",
        tolerance(),
        sim.particles().len(),
        rayon::current_num_threads()
    );
    for n in 0..frames {
        let clock = Instant::now();
        // `--smoke-brush`: frames 60 to 89 the brush crosses the slab at
        // mid-height, left to right (0.64 m/s for a 32 cm slab), then lets go.
        if *SMOKE_BRUSH.get_or_init(|| false) && (60..90).contains(&n) {
            let along = (n - 60) as f32 / 29.0;
            let target = Vec2::new(left + along * (right - left), floor + ACROSS as f32 / 2.0);
            apply_hand(&mut sim, tag, (Grip::Brush, target), &mut brushed);
        }
        sim.step();
        let wall = 1e3 * clock.elapsed().as_secs_f64();
        let f = sim.total_lagrangian_frame().expect("the path is on");
        let particles: Vec<Particle> = sim.particles().iter().collect();
        println!(
            "frame {n} | step {wall:.2} ms | kept steps {} rejected {} modal {} rest {} (frames {} hand-backs {} refused {} waiting {}) contacts {} | balance {:+.3e} J/m | entry loss {:.3e} J/m, linearisation {:+.3e} J/m, heat {:.6e} J/m (this frame's relaxation {:.3e}) | kinetic {:.3e} J/m | height {:.9} m",
            f.steps,
            f.rejected,
            f.modal,
            f.modal_rest,
            f.modal_rest_frames,
            f.rest_hand_backs,
            f.modal_rest_refused,
            f.rest_waiting,
            f.contacts,
            f.balance,
            f.rest_entry_loss,
            f.modal_energy_change,
            f.heat,
            f.relaxation_heat,
            kinetic_j_m(&particles, &config),
            centroid_height_m(&particles, &config)
        );
        if *PROFILE.get_or_init(|| false) {
            let t = &f.timing;
            println!(
                "  profile {n} | ms: residual {:.1} jacobian {:.1} (push {:.1}, responses {:.1}) linearisation {:.1} preconditioner build {:.1} solve {:.1} gmres {:.1} responses {:.1} contact {:.1} multipliers {:.1} grid {:.1} finishing {:.1} controller {:.1} | internal evaluations {} factorizations {} | newton {} gmres iterations {} passes {} unconverged {} refused unconverged {} stagnated {} reaching {} at floor {}",
                1e3 * t.residual,
                1e3 * t.jacobian,
                1e3 * t.push_derivative,
                1e3 * t.responses_jacobian,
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
                t.factorizations,
                f.newton,
                f.gmres,
                f.passes,
                f.unconverged,
                f.rejected_unconverged,
                f.stagnated,
                f.reaching,
                f.at_floor
            );
        }
    }
}

struct State {
    gfx: gui_common::Gfx,
    renderer: Renderer,
    config: SimConfig,
    snapshots: Receiver<Snapshot>,
    commands: Sender<Command>,
    busy: Arc<Mutex<Option<Instant>>>,
    last: Option<Snapshot>,
    /// Finished frames' wall times, ms: all of them, and the rest phase's
    /// (frames after the 100th).
    walls: Vec<f64>,
    paused: bool,
    /// The cursor, window pixels.
    cursor_pos: [f32; 2],
    /// The hold under way.
    held: Option<Grip>,
    /// Whether Shift and Ctrl are down (`press`).
    shift: bool,
    ctrl: bool,
    /// The finished frames carried asleep (by the rest), their compute times.
    asleep_walls: Vec<f64>,
}

fn grid_cells() -> u32 {
    width_cells() + 2 * MARGIN
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 2).copied().unwrap_or(0.0)
}

impl State {
    async fn new(window: Arc<Window>) -> Self {
        let gfx = gui_common::Gfx::new(&window).await;
        let size = window.inner_size();
        let (probe, _) = scene();
        let config = *probe.config();
        let mut renderer = Renderer::new(&gfx.device, probe.particles().len(), gfx.format);
        renderer.set_camera(
            &gfx.queue,
            grid_cells(),
            size.width,
            size.height,
            DRAWN_SIZE,
            true,
        );
        renderer.set_color_mode(ColorMode::ByMaterial);
        let (snapshot_tx, snapshots) = channel();
        let (commands, command_rx) = channel();
        let busy = Arc::new(Mutex::new(None));
        let shared = busy.clone();
        std::thread::spawn(move || physics(snapshot_tx, command_rx, shared));
        Self {
            gfx,
            renderer,
            config,
            snapshots,
            commands,
            busy,
            last: Some(Snapshot {
                particles: probe.particles().iter().collect(),
                frame: None,
                index: 0,
                wall_ms: 0.0,
            }),
            walls: Vec::new(),
            paused: false,
            cursor_pos: [0.0; 2],
            held: None,
            shift: false,
            ctrl: false,
            asleep_walls: Vec::new(),
        }
    }

    /// The cursor in grid units.
    fn cursor_grid(&self) -> Vec2 {
        gui_common::cursor_to_grid(
            self.cursor_pos,
            self.gfx.surface_config.width,
            self.gfx.surface_config.height,
            grid_cells() as usize,
        )
    }

    /// The block's mass-weighted centroid in the last frame, grid units.
    fn centroid(&self) -> Option<Vec2> {
        let last = self.last.as_ref()?;
        let (mass, at) = last
            .particles
            .iter()
            .fold((0.0f32, Vec2::ZERO), |(m, x), p| {
                (m + p.mass, x + p.mass * p.x)
            });
        Some(at / mass)
    }

    /// A press: the hold starts when the cursor is on the block (within its
    /// particles' extent), on the nearest particle (`whole` false) or on
    /// the whole block.
    fn press(&mut self, whole: bool) {
        let at = self.cursor_grid();
        let Some(last) = &self.last else {
            return;
        };
        // Left pushes and right pulls (the explicit windows' cursor); with
        // Shift, left drags the brush along the path and right carries the
        // block; with Ctrl, left pulls one particle.
        if !self.shift && !self.ctrl {
            self.held = Some(Grip::Field(if whole { -1.0 } else { 1.0 }));
            self.send_hand();
            return;
        }
        if self.shift && !whole {
            self.held = Some(Grip::Brush);
            self.send_hand();
            return;
        }
        let (lo, hi) = last.particles.iter().fold(
            (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
            |(lo, hi), p| (lo.min(p.x), hi.max(p.x)),
        );
        // Half a particle spacing beyond the outer particles' centres: the
        // block's edge.
        let edge = Vec2::splat(0.5 * SPACING);
        if !(at.cmpge(lo - edge).all() && at.cmple(hi + edge).all()) {
            return;
        }
        self.held = if whole {
            self.centroid().map(|c| Grip::Block(at - c))
        } else {
            last.particles
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (a.x - at)
                        .length_squared()
                        .total_cmp(&(b.x - at).length_squared())
                })
                .map(|(i, _)| Grip::Particle(i))
        };
        self.send_hand();
    }

    /// The hand's target for the physics thread: the cursor.
    fn send_hand(&self) {
        if let Some(grip) = self.held {
            let _ = self
                .commands
                .send(Command::Hold(Some((grip, self.cursor_grid()))));
        }
    }

    /// Where the hand holds the material in the last frame, grid units.
    fn held_point(&self) -> Option<Vec2> {
        match self.held? {
            Grip::Particle(i) => self.last.as_ref().map(|l| l.particles[i].x),
            Grip::Block(offset) => self.centroid().map(|c| c + offset),
            Grip::Brush | Grip::Field(_) => None,
        }
    }

    /// A release: what was held goes on with the velocity the hand gave it.
    fn release(&mut self) {
        if self.held.take().is_some() {
            let _ = self.commands.send(Command::Hold(None));
        }
    }

    fn resize(&mut self, w: u32, h: u32) {
        self.gfx.resize(w, h);
        if w > 0 && h > 0 {
            self.renderer
                .set_camera(&self.gfx.queue, grid_cells(), w, h, DRAWN_SIZE, true);
        }
    }

    fn reset(&mut self) {
        let _ = self.commands.send(Command::Reset);
        self.walls.clear();
        self.asleep_walls.clear();
    }

    fn update_and_render(&mut self, window: &Window) {
        for snapshot in self.snapshots.try_iter() {
            self.walls.push(snapshot.wall_ms);
            if snapshot.frame.is_some_and(|f| f.modal_rest) {
                self.asleep_walls.push(snapshot.wall_ms);
            }
            self.last = Some(snapshot);
        }
        let output = match self.gfx.surface.get_current_texture() {
            Ok(t) => t,
            Err(_) => return,
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let Some(last) = &self.last else {
            return;
        };
        let drawn: Vec<Particle> = last
            .particles
            .iter()
            .map(|p| Particle {
                material_id: NEUTRAL_ID,
                ..*p
            })
            .collect();
        self.renderer
            .render_slice(&self.gfx.device, &self.gfx.queue, &drawn, &view, true);
        let (w, h) = (
            self.gfx.surface_config.width,
            self.gfx.surface_config.height,
        );
        let ppp = self.gfx.egui_ctx.pixels_per_point();
        let floor = self.config.boundary_thickness as f32;
        let (x0, y0) = self.renderer.grid_to_screen_points(0.0, floor, w, h, ppp);
        let (x1, y1) = self
            .renderer
            .grid_to_screen_points(grid_cells() as f32, floor, w, h, ppp);
        let running =
            (*self.busy.lock().expect("the busy lock")).map(|t| t.elapsed().as_secs_f64());
        let height_mm = 1e3 * centroid_height_m(&last.particles, &self.config);
        let (index, wall_ms, frame) = (last.index, last.wall_ms, last.frame);
        let over = self
            .walls
            .iter()
            .filter(|&&w| w > 1e3 * f64::from(FRAME_S))
            .count();
        let worst = self.walls.iter().copied().fold(0.0f64, f64::max);
        let rest = if self.walls.len() > 100 {
            Some(median(&self.walls[100..]))
        } else {
            None
        };
        // The hold's line, from the point held on the block to the cursor,
        // in egui points.
        let drag_line = self.held_point().map(|from| {
            let (fx, fy) = self
                .renderer
                .grid_to_screen_points(from.x, from.y, w, h, ppp);
            [
                egui::pos2(fx, fy),
                egui::pos2(self.cursor_pos[0] / ppp, self.cursor_pos[1] / ppp),
            ]
        });
        // The brush's disc around the cursor while it drags, in egui points.
        let tool = match self.held {
            Some(Grip::Brush) => Some(BRUSH_RADIUS_M),
            Some(Grip::Field(_)) => Some(FIELD_RADIUS_M),
            _ => None,
        };
        let brush = tool.map(|radius_m| {
            let radius_cells = radius_m / self.config.dx_meters;
            let c = self.cursor_grid();
            let (cx, cy) = self.renderer.grid_to_screen_points(c.x, c.y, w, h, ppp);
            let (ex, _) = self
                .renderer
                .grid_to_screen_points(c.x + radius_cells, c.y, w, h, ppp);
            (egui::pos2(cx, cy), (ex - cx).abs())
        });
        let asleep_now = frame.is_some_and(|f| f.modal_rest);
        let asleep_median = (!self.asleep_walls.is_empty()).then(|| median(&self.asleep_walls));
        let awake_walls: Vec<f64> = self.walls.iter().copied().rev().take(120).collect();
        let mut paused = self.paused;
        let mut reset = false;
        // The cursor in cm from the floor line, through the renderer's own
        // projection.
        let cursor = gui_common::cursor_to_grid(self.cursor_pos, w, h, grid_cells() as usize);
        let cursor_cm = (
            100.0 * cursor.x * self.config.dx_meters,
            100.0 * (cursor.y - floor) * self.config.dx_meters,
        );
        gui_common::run_egui_frame(&mut self.gfx, window, &view, |ctx| {
            ctx.layer_painter(egui::LayerId::background()).line_segment(
                [egui::pos2(x0, y0), egui::pos2(x1, y1)],
                egui::Stroke::new(2.0_f32, egui::Color32::from_gray(200)),
            );
            if let Some((centre, radius)) = brush {
                ctx.layer_painter(egui::LayerId::background())
                    .circle_stroke(
                        centre,
                        radius,
                        egui::Stroke::new(2.0_f32, egui::Color32::from_gray(140)),
                    );
            }
            if let Some(line) = drag_line {
                ctx.layer_painter(egui::LayerId::background()).line_segment(
                    line,
                    egui::Stroke::new(2.0_f32, egui::Color32::from_gray(140)),
                );
            }
            egui::Window::new("Precise path: a slab of clay, live")
                .default_pos([10.0, 10.0])
                .default_width(400.0)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.label(format!(
                        "slab {:.0} x 4 cm of Plasticine (Crandall 1970, fresh), a measured clay-based material, resting on the floor",
                        f64::from(width_cells()) * 100.0 * f64::from(THICKNESS_M) / f64::from(ACROSS)
                    ));
                    ui.label("drag it with the mouse; the slab is one body: it cannot break yet (no fracture on this path; the clay's toughness is not measured yet)");
                    ui.label("declared limits: 2 cm cells; no catch-up after a late frame; the compute time per frame is the measurement");
                    ui.separator();
                    match running {
                        Some(s) if s > f64::from(FRAME_S) => {
                            ui.colored_label(
                                egui::Color32::LIGHT_YELLOW,
                                format!("impact step in progress: {s:.1} s of compute so far (the simulation waits for it; shown live, nothing precomputed)"),
                            );
                        }
                        _ => {
                            ui.label("stepping in real time");
                        }
                    }
                    if asleep_now {
                        ui.colored_label(
                            egui::Color32::LIGHT_GREEN,
                            "ASLEEP: carried by its damped modes (no step), until the hand touches it",
                        );
                    } else {
                        ui.colored_label(egui::Color32::LIGHT_RED, "AWAKE: stepped");
                    }
                    if let Some(f) = frame {
                        ui.label(format!(
                            "asleep frames {} | entries that waited for the ringing to die out {} | woken {}",
                            f.modal_rest_frames, f.rest_waiting, f.rest_hand_backs
                        ));
                    }
                    match asleep_median {
                        Some(m) => ui.label(format!(
                            "asleep: median {m:.2} ms per frame over {} frames",
                            self.asleep_walls.len()
                        )),
                        None => ui.label("asleep: not yet"),
                    };
                    if !awake_walls.is_empty() {
                        ui.label(format!(
                            "last 120 frames: median {:.2} ms, worst {:.1} ms",
                            median(&awake_walls),
                            awake_walls.iter().copied().fold(0.0f64, f64::max)
                        ));
                    }
                    ui.label(format!("simulated time {:.3} s (frame {index})", index as f64 / 60.0));
                    ui.label(format!(
                        "last frame's compute {wall_ms:.1} ms (budget 16.7) | worst {worst:.0} ms | frames over budget {over}"
                    ));
                    match rest {
                        Some(m) => ui.label(format!("rest phase (frames after 100): median {m:.1} ms per frame")),
                        None => ui.label("rest phase median: after frame 100"),
                    };
                    if let Some(f) = frame {
                        ui.label(format!(
                            "kept steps {} | refused tries {} | flown by modes: {} | contacts {}",
                            f.steps, f.rejected, f.modal, f.contacts
                        ));
                        ui.label(format!("energy ledger balance {:+.2e} J/m", f.balance));
                        ui.label(format!("work of the hand so far {:.3e} J/m (booked as energy put in)", f.external_total));
                    }
                    ui.label(format!("centroid height above the floor {height_mm:.3} mm"));
                    ui.separator();
                    ui.label("tint: neutral, no colour encodes a quantity");
                    if ui.button(if paused { "Resume" } else { "Pause" }).clicked() {
                        paused = !paused;
                    }
                    if ui.button("Reset").clicked() {
                        reset = true;
                    }
                    ui.label(format!(
                        "cursor: x {:.1} cm from the domain's left, {:.1} cm above the floor",
                        cursor_cm.0, cursor_cm.1
                    ));
                    ui.label(format!(
                        "Mouse: left pushes away, right pulls in (a field of {:.0} cm radius, {:.0} m/s^2 at its centre); Shift + left drags the brush ({:.1} cm) along its path; Shift + right carries the whole block; Ctrl + left pulls one particle",
                        100.0 * FIELD_RADIUS_M, FIELD_ACCELERATION, 100.0 * BRUSH_RADIUS_M
                    ));
                    ui.label("Space pause  R reset  Q quit");
                });
        });
        if paused != self.paused {
            self.paused = paused;
            let _ = self.commands.send(Command::Pause(paused));
        }
        if reset {
            self.reset();
        }
        output.present();
    }
}

struct App {
    window: Option<Arc<Window>>,
    state: Option<State>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        let w = Arc::new(
            el.create_window(
                winit::window::WindowAttributes::default()
                    .with_title("emerge -- precise path, a slab of clay")
                    .with_inner_size(winit::dpi::LogicalSize::new(800u32, 800u32)),
            )
            .expect("a window"),
        );
        self.state = Some(pollster::block_on(State::new(w.clone())));
        self.window = Some(w);
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = self.state.as_mut() else {
            return;
        };
        if let Some(w) = &self.window
            && s.gfx.egui_state.on_window_event(w, &event).consumed
        {
            return;
        }
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::ModifiersChanged(modifiers) => {
                s.shift = modifiers.state().shift_key();
                s.ctrl = modifiers.state().control_key();
            }
            WindowEvent::CursorMoved { position, .. } => {
                s.cursor_pos = [position.x as f32, position.y as f32];
                s.send_hand();
            }
            WindowEvent::MouseInput {
                state: button_state,
                button: button @ (MouseButton::Left | MouseButton::Right),
                ..
            } => match button_state {
                ElementState::Pressed => s.press(button == MouseButton::Right),
                ElementState::Released => s.release(),
            },
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(key),
                        state: key_state,
                        ..
                    },
                ..
            } if key_state.is_pressed() => match key {
                KeyCode::Escape | KeyCode::KeyQ => el.exit(),
                KeyCode::KeyR => s.reset(),
                KeyCode::Space => {
                    s.paused = !s.paused;
                    let _ = s.commands.send(Command::Pause(s.paused));
                }
                _ => {}
            },
            WindowEvent::Resized(sz) => s.resize(sz.width, sz.height),
            WindowEvent::RedrawRequested => {
                if let Some(w) = &self.window {
                    let w = w.clone();
                    s.update_and_render(&w);
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut smoke_frames = None;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--smoke" => {
                smoke_frames = Some(
                    args.next()
                        .and_then(|v| v.parse().ok())
                        .filter(|&n: &usize| n > 0)
                        .unwrap_or_else(|| {
                            eprintln!("--smoke needs a positive frame count");
                            std::process::exit(2);
                        }),
                );
            }
            "--tolerance" => {
                let tol = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .filter(|&t: &f64| t > 0.0 && t < 1.0)
                    .unwrap_or_else(|| {
                        eprintln!("--tolerance needs a value between 0 and 1");
                        std::process::exit(2);
                    });
                TOLERANCE_SET.set(tol).expect("the tolerance is set once");
            }
            "--rest-dissipation" => {
                REST_DISSIPATION
                    .set(true)
                    .expect("the rest mode is set once");
            }
            "--profile" => {
                PROFILE.set(true).expect("the profile is set once");
            }
            "--smoke-brush" => {
                SMOKE_BRUSH.set(true).expect("the brush is set once");
            }
            "--no-rest" => {
                REST_DISSIPATION
                    .set(false)
                    .expect("the rest mode is set once");
            }
            "--modal-rest" => {
                MODAL_REST.set(true).expect("the rest mode is set once");
            }
            "--width" => {
                let cells = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .filter(|&n: &u32| n >= 2)
                    .unwrap_or_else(|| {
                        eprintln!("--width needs a slab width of at least 2 cells");
                        std::process::exit(2);
                    });
                WIDTH.set(cells).expect("the width is set once");
            }
            other => {
                eprintln!(
                    "unknown argument {other}; usage: tl_window_soil [--smoke N] [--width CELLS] [--tolerance T] [--modal-rest] [--rest-dissipation] [--no-rest] [--smoke-brush] [--profile]"
                );
                std::process::exit(2);
            }
        }
    }
    if let Some(frames) = smoke_frames {
        smoke(frames);
        return;
    }
    let el = EventLoop::new().expect("an event loop");
    el.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        window: None,
        state: None,
    };
    el.run_app(&mut app).expect("the event loop");
}
