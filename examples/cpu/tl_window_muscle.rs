//! A soft body with a muscle and an enclosed fluid, live in a window on the
//! precise path (`SimConfig::total_lagrangian`): an 8 x 4 cm block resting
//! on the floor, its muscle fibers along its length (`MaterialModel::muscle`,
//! the Hill-type law of Millard et al. 2013), and an incompressible fluid
//! enclosed by its outermost ring of particles
//! (`Simulation::add_total_lagrangian_enclosure`), as the coelomic fluid of
//! an earthworm's segment, which can neither escape nor be compressed
//! (Quillin 1999, after Newell 1950).
//!
//! The keys drive the muscle: A contracts the back half, D the front half,
//! S the whole body, while held. The fluid holds the area, so a contracting
//! part shortens and bulges across instead; its pressure appears by itself.
//! The left button holds the particle nearest the cursor, the right one the
//! whole block; on release, what was held keeps the hand's last velocity.
//!
//! Declared, this scene's: the solid is an illustrative soft solid (E 1 MPa,
//! nu 0.4, 1050 kg/m3), not a measured tissue; the muscle record is a test
//! record (maximal isometric stress 300 kPa, of the order of vertebrate
//! skeletal muscle, Millard's default time constants), not an earthworm's;
//! the fluid's polygon runs through the solid's own particles (a mechanics
//! demonstration, not an anatomy); the floor is the domain's slip wall.
//!
//!   cargo run --release --example tl_window_muscle --features render
//!   cargo run --release --example tl_window_muscle --features render -- --smoke 60

extern crate emerge_engine as emerge;

#[path = "../gui_common/mod.rs"]
mod gui_common;

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use emerge::materials::physical_props::Elastic;
use emerge::matter::materials::solid::hill_muscle::HillMuscle;
use emerge::render::{ColorMode, Renderer};
use emerge::spacetime::solver::total_lagrangian_solids::{
    TotalLagrangianConfig, TotalLagrangianFrame,
};
use emerge::{FromSI, NeoHookeanMaterial, Particle, SimConfig, Simulation, SpawnRegion};
use glam::{DVec2, IVec2, Vec2};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

/// Cells through the block's thickness.
const ACROSS: i32 = 4;
/// The block's thickness, m, and the drop, m.
const THICKNESS_M: f32 = 0.04;
const DROP_M: f32 = 0.002;
const FRAME_S: f32 = 1.0 / 60.0;
/// The step tolerance (measured: converged between 1e-2 and 1e-3).
const TOLERANCE: f64 = 1e-2;
/// The particles' spacing, cells.
const SPACING: f32 = 0.5;
/// The renderer's grey palette entry: the only neutral one.
const NEUTRAL_ID: u32 = 14;

/// The illustrative soft solid (module doc).
const SOFT: Elastic = Elastic {
    e_pa: 1.0e6,
    nu: 0.4,
    rho_kg_m3: 1050.0,
};

/// The muscle's activation while a key is held.
const ACTIVATION: f32 = 0.6;

/// The block's outermost ring of particles, counter-clockwise: those on
/// its lattice's first or last row or column, by angle about its centroid.
fn ring(sim: &Simulation) -> Vec<usize> {
    let x = &sim.particles().x;
    let (lo, hi) = x.iter().fold(
        (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(*p), hi.max(*p)),
    );
    let centre = 0.5 * (lo + hi);
    let edge = |a: f32, b: f32| (a - b).abs() < 1e-4;
    let mut ring: Vec<usize> = (0..x.len())
        .filter(|&p| {
            edge(x[p].x, lo.x) || edge(x[p].x, hi.x) || edge(x[p].y, lo.y) || edge(x[p].y, hi.y)
        })
        .collect();
    ring.sort_by(|&a, &b| {
        let angle = |p: usize| (x[p].y - centre.y).atan2(x[p].x - centre.x);
        angle(a).total_cmp(&angle(b))
    });
    ring
}

/// The scene: the block, its bottom `DROP_M` above the floor, its fibers
/// along x, its ring enclosing water's density, and the block's tag.
fn scene() -> (Simulation, u32) {
    let cell_m = THICKNESS_M / ACROSS as f32;
    let mut config = SimConfig::earth(10 * ACROSS as usize, cell_m, FRAME_S);
    let mut path = TotalLagrangianConfig::new(TOLERANCE);
    path.settings.forecast_activation = true;
    config.total_lagrangian = Some(path);
    let mut sim = Simulation::empty(config);
    let material = NeoHookeanMaterial {
        muscle: Some(HillMuscle::new(3.0e5, 0.010, 0.040, 0.0)),
        ..NeoHookeanMaterial::from_physical(&SOFT, &config)
    };
    let id = sim.register_material(Box::new(material)).0;
    let floor = config.boundary_thickness as f32;
    let lift = DROP_M / cell_m;
    let tag = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(2 * ACROSS, ACROSS))
            .at(Vec2::new(
                5.0 * ACROSS as f32,
                floor + lift + ACROSS as f32 / 2.0,
            ))
            .spacing(SPACING)
            .material(id)
            .mass_from(&SOFT, &config),
    );
    for dir in sim.particles_mut().activation_dir.iter_mut() {
        *dir = Vec2::X;
    }
    let points = ring(&sim);
    sim.add_total_lagrangian_enclosure(points, 1000.0);
    (sim, tag)
}

/// Which part of the body the keys contract.
#[derive(Clone, Copy, PartialEq)]
enum Zone {
    Relaxed,
    Back,
    Front,
    Whole,
}

/// The activations for `zone`: the part behind (or ahead of) the body's
/// centroid along x, or all of it.
fn contract(sim: &mut Simulation, zone: Zone) {
    let n = sim.particles().len();
    let middle = sim.particles().x.iter().map(|p| p.x).sum::<f32>() / n as f32;
    let particles = sim.particles_mut();
    for p in 0..n {
        let on = match zone {
            Zone::Relaxed => false,
            Zone::Back => particles.x[p].x < middle,
            Zone::Front => particles.x[p].x >= middle,
            Zone::Whole => true,
        };
        particles.activation[p] = if on { ACTIVATION } else { 0.0 };
    }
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

/// One finished frame, as the physics thread hands it to the window.
struct Snapshot {
    particles: Vec<Particle>,
    frame: Option<TotalLagrangianFrame>,
    index: u64,
    wall_ms: f64,
    /// The enclosed fluid's pressure, Pa, and its area's strain.
    pressure: f64,
    strain: f64,
}

/// What the window asks of the physics thread.
enum Command {
    Pause(bool),
    Reset,
    /// The hand: while held, what it holds and the grid point that is
    /// brought to each frame; `None` once released.
    Hold(Option<(Grip, Vec2)>),
    /// The part of the body the muscle contracts.
    Contract(Zone),
}

/// What the hand holds: one particle, or the whole block (its centroid,
/// offset by where the hand took it).
#[derive(Clone, Copy)]
enum Grip {
    Particle(usize),
    Block(Vec2),
}

/// The physics thread: one step per 1/60 s deadline (no catch-up), each
/// finished frame sent; `busy` holds the running step's start.
fn physics(out: Sender<Snapshot>, commands: Receiver<Command>, busy: Arc<Mutex<Option<Instant>>>) {
    let (mut sim, mut tag) = scene();
    let (mut index, mut paused, mut deadline) = (0u64, false, Instant::now());
    let mut hand: Option<(Grip, Vec2)> = None;
    let mut zone = Zone::Relaxed;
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
                Command::Hold(target) => hand = target,
                Command::Contract(z) => zone = z,
            }
        }
        let now = Instant::now();
        if paused || now < deadline {
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        if let Some((grip, target)) = hand {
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
        contract(&mut sim, zone);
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
            pressure: sim
                .total_lagrangian_enclosure_pressures()
                .first()
                .copied()
                .unwrap_or(0.0),
            strain: sim
                .total_lagrangian_enclosure_strains()
                .first()
                .copied()
                .unwrap_or(0.0),
        };
        if out.send(snapshot).is_err() {
            return;
        }
    }
}

/// `--smoke N`: N frames without a window.
fn smoke(frames: usize) {
    let (mut sim, _) = scene();
    let config = *sim.config();
    println!(
        "tl_window_muscle smoke | forecast activation, controller throughout, tolerance {TOLERANCE:e} | {} particles | {} threads",
        sim.particles().len(),
        rayon::current_num_threads()
    );
    for n in 0..frames {
        contract(&mut sim, if n >= 10 { Zone::Whole } else { Zone::Relaxed });
        let clock = Instant::now();
        sim.step();
        let wall = 1e3 * clock.elapsed().as_secs_f64();
        let f = sim.total_lagrangian_frame().expect("the path is on");
        let particles: Vec<Particle> = sim.particles().iter().collect();
        println!(
            "frame {n} | step {wall:.2} ms | kept steps {} rejected {} contacts {} | balance {:+.3e} J/m | height {:.9} m | pressure {:.1} Pa | area strain {:+.2e}",
            f.steps,
            f.rejected,
            f.contacts,
            f.balance,
            centroid_height_m(&particles, &config),
            sim.total_lagrangian_enclosure_pressures()
                .first()
                .copied()
                .unwrap_or(0.0),
            sim.total_lagrangian_enclosure_strains()
                .first()
                .copied()
                .unwrap_or(0.0)
        );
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
}

fn grid_cells() -> u32 {
    10 * ACROSS as u32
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
            0.5,
            false,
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
                pressure: 0.0,
                strain: 0.0,
            }),
            walls: Vec::new(),
            paused: false,
            cursor_pos: [0.0; 2],
            held: None,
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
                .set_camera(&self.gfx.queue, grid_cells(), w, h, 0.5, false);
        }
    }

    fn reset(&mut self) {
        let _ = self.commands.send(Command::Reset);
        self.walls.clear();
    }

    fn update_and_render(&mut self, window: &Window) {
        for snapshot in self.snapshots.try_iter() {
            self.walls.push(snapshot.wall_ms);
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
        let (pressure, strain) = (last.pressure, last.strain);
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
            if let Some(line) = drag_line {
                ctx.layer_painter(egui::LayerId::background()).line_segment(
                    line,
                    egui::Stroke::new(2.0_f32, egui::Color32::from_gray(140)),
                );
            }
            egui::Window::new("Precise path: muscle and enclosed fluid, live")
                .default_pos([10.0, 10.0])
                .default_width(400.0)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.label("soft block 8 x 4 cm (illustrative solid, E 1 MPa), muscle fibers along its length, an incompressible fluid enclosed by its outer ring");
                    ui.label("hold A: contract the back half | D: the front half | S: the whole body");
                    ui.label("the fluid holds its area: a contracting part shortens and bulges, the pressure appears by itself");
                    ui.label("declared: illustrative solid and test muscle record, not an earthworm's measured values; no catch-up after a late frame");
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
                    ui.label(format!("enclosed fluid: pressure {:.2} kPa, area held to {strain:+.1e}", pressure / 1e3));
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
                    ui.label("Mouse: left button pulls the particle under the cursor, right button carries the whole block; move fast and release to throw");
                    ui.label("A / D / S contract (hold)  Space pause  R reset  Q quit");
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
                    .with_title("emerge -- precise path, a muscle and an enclosed fluid")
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
                        physical_key:
                            PhysicalKey::Code(key @ (KeyCode::KeyA | KeyCode::KeyD | KeyCode::KeyS)),
                        state: key_state,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                let zone = match (key_state.is_pressed(), key) {
                    (false, _) => Zone::Relaxed,
                    (true, KeyCode::KeyA) => Zone::Back,
                    (true, KeyCode::KeyD) => Zone::Front,
                    (true, _) => Zone::Whole,
                };
                let _ = s.commands.send(Command::Contract(zone));
            }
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
            other => {
                eprintln!("unknown argument {other}; usage: tl_window_muscle [--smoke N]");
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
