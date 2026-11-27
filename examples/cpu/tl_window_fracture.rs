//! A bar breaking, live in a window on the precise path
//! (`SimConfig::total_lagrangian`), with the strength-based phase-field
//! fracture (`Simulation::enable_total_lagrangian_damage`): the stretched bar
//! of the fracture tests (`fracture_tests::stretched_bar`), shown in slow
//! motion, each particle coloured by its damage (0 intact, 1 broken).
//!
//! The bar: Harbutt's Plasticine (Crandall et al. 1970, fresh: relaxed E
//! 20.2 MPa, nu 0.434, 1906 kg/m3, the corotated law without its relaxation
//! branches), 16 by 2 cells of 1 cm, in free space, given a velocity growing
//! linearly from its centre (40 1/s), so it stretches and breaks.
//!
//! Declared, this scene's (the tests' own):
//! - test constants for the crack, not a material's (Plasticine has no
//!   measured strength nor toughness): tensile strength at 2 % of the law's
//!   `2 mu`, hydrostatic 3/2 of it (Kamarei's PDMS ratio), `Gc = 75 J/m^2`
//!   (Kamarei's Table 1), `eps = 2` cells, `delta` Kamarei's fitted eq. 25;
//! - a step reaching `d = 1` is kept (`damage_keep_broken`), as in the tests;
//! - broken matter keeps only its compressive volume stiffness (Chambolle,
//!   Conti and Francfort 2018, `Damage`); should a broken zone still be
//!   crushed through zero volume, the run stops, reported as the model gap
//!   (`TotalLagrangianFrame::model_gap`);
//! - slow motion: one window frame is `FRAME_S` of simulated time.
//!
//!   cargo run --example tl_window_fracture --features render
//!   cargo run --example tl_window_fracture --features render -- --smoke 30

extern crate emerge_engine as emerge;

#[path = "../gui_common/mod.rs"]
mod gui_common;

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use emerge::materials::relaxation::ViscoelasticRecord;
use emerge::materials::solid::phase_field::{
    Strength, corotated_uniaxial_energy, kamarei_fitted_delta,
};
use emerge::render::{ColorMode, Renderer};
use emerge::spacetime::solver::total_lagrangian_solids::{
    TotalLagrangianConfig, TotalLagrangianFrame,
};
use emerge::{CorotatedMaterial, FromSI, Particle, SimConfig, Simulation, SpawnRegion};
use glam::{DVec2, IVec2, Vec2};
use winit::application::ApplicationHandler;
use winit::event::{KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

/// The grid, cells per side, and the cell, m.
const GRID: usize = 64;
const CELL_M: f32 = 0.01;
/// Simulated time per window frame, s: 1/6000 s, a hundredfold slow motion
/// at 60 frames per second (the break lasts a few milliseconds).
const FRAME_S: f32 = 1.0 / 6000.0;
/// The step tolerance, the tests' (`fracture_tests`).
const TOLERANCE: f64 = 1e-2;
/// The stretch: the velocity gradient given at the start, 1/s.
const STRETCH_RATE: f64 = 40.0;
/// Each particle drawn as a disc 0.35 cells across (drawing only).
const DRAWN_SIZE: f32 = 0.35;

/// The scene, its first step taken (the grid is built by it), the damage
/// enabled and the stretch given; the crack's constants for the panel.
fn scene() -> (Simulation, String) {
    let record = ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let mut config = SimConfig::earth(GRID, CELL_M, FRAME_S);
    config.gravity = Vec2::ZERO;
    // The explicit solver's smallest step must not exceed the frame (the
    // slow-motion frame is shorter than its default); the precise path's own
    // controller chooses its steps.
    config.min_dt = config.min_dt.min(FRAME_S);
    let mut path = TotalLagrangianConfig::new(TOLERANCE);
    path.settings.damage_keep_broken = true;
    config.total_lagrangian = Some(path);
    let material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    let mut sim = Simulation::empty(config);
    let id = sim.register_material(Box::new(material)).0;
    let _bar = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::new(16, 2))
            .at(Vec2::new(GRID as f32 / 2.0, GRID as f32 / 2.0))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    sim.step();
    let (lambda, mu) = sim.total_lagrangian_lame(0).expect("on the precise path");
    let tensile = 2.0 * mu * 0.02;
    let strength = Strength {
        tensile,
        hydrostatic: 1.5 * tensile,
    };
    let (gc, eps) = (75.0, 2.0 * f64::from(CELL_M));
    let w_ts = corotated_uniaxial_energy(tensile, lambda, mu).expect("below the peak stress");
    let delta = kamarei_fitted_delta(strength, w_ts, gc, eps);
    sim.enable_total_lagrangian_damage((gc, strength), (eps, delta))
        .expect("the corotated bar takes damage");
    let p = sim.particles();
    let n = p.len();
    let centre = (0..n).map(|i| p.x[i].x).sum::<f32>() / n as f32;
    let kicks: Vec<(usize, DVec2)> = (0..n)
        .map(|i| {
            (
                i,
                DVec2::new(
                    STRETCH_RATE * f64::from(p.x[i].x - centre) * f64::from(CELL_M),
                    0.0,
                ),
            )
        })
        .collect();
    sim.kick_total_lagrangian_each(&kicks);
    let constants = format!(
        "test constants: tensile strength {:.2} MPa, hydrostatic {:.2} MPa, Gc {gc} J/m^2, eps {:.0} mm, delta {delta:.3}",
        tensile / 1e6,
        1.5 * tensile / 1e6,
        eps * 1e3
    );
    (sim, constants)
}

/// One finished frame, as the physics thread hands it to the window.
struct Snapshot {
    particles: Vec<Particle>,
    damage: Vec<f64>,
    frame: Option<TotalLagrangianFrame>,
    index: u64,
    wall_ms: f64,
}

enum Command {
    Pause(bool),
    Reset,
}

/// The physics thread: one step per window frame (slow motion: each frame
/// is `FRAME_S` of simulated time), each finished frame sent; it stops
/// stepping once the run reports the model gap.
fn physics(out: Sender<Snapshot>, commands: Receiver<Command>) {
    let (mut sim, _) = scene();
    let (mut index, mut paused) = (0u64, false);
    loop {
        for command in commands.try_iter() {
            match command {
                Command::Pause(p) => paused = p,
                Command::Reset => {
                    (sim, _) = scene();
                    index = 0;
                }
            }
        }
        let gap = sim.total_lagrangian_frame().is_some_and(|f| f.model_gap);
        if paused || gap {
            std::thread::sleep(std::time::Duration::from_millis(16));
            continue;
        }
        let clock = Instant::now();
        sim.step();
        let wall_ms = 1e3 * clock.elapsed().as_secs_f64();
        index += 1;
        let snapshot = Snapshot {
            particles: sim.particles().iter().collect(),
            damage: sim.total_lagrangian_damage().unwrap_or_default(),
            frame: sim.total_lagrangian_frame(),
            index,
            wall_ms,
        };
        if out.send(snapshot).is_err() {
            return;
        }
    }
}

/// `--smoke N`: N frames without a window, one line each.
fn smoke(frames: usize) {
    let (mut sim, constants) = scene();
    println!(
        "tl_window_fracture smoke | {} particles | {constants}",
        sim.particles().len()
    );
    for n in 0..frames {
        let clock = Instant::now();
        sim.step();
        let wall = 1e3 * clock.elapsed().as_secs_f64();
        let f = sim.total_lagrangian_frame().expect("the path is on");
        let damage = sim.total_lagrangian_damage().unwrap_or_default();
        let broken = damage.iter().filter(|&&d| d >= 0.99).count();
        let largest = damage.iter().copied().fold(0.0f64, f64::max);
        println!(
            "frame {n} | {wall:.0} ms | t {:.3} ms | balance {:+.2e} J/m | fracture work total {:.4e} J/m (this frame {:.3e}) | surface functional {:.4e} J/m | largest d {largest:.3}, particles past 0.99: {broken} | model gap {}",
            1e3 * f64::from(FRAME_S) * (n + 1) as f64,
            f.balance,
            f.heat,
            f.fracture_work,
            f.crack_total,
            f.model_gap
        );
        if f.model_gap {
            println!("stopped: the broken band collapsed through zero volume (declared model gap)");
            break;
        }
    }
}

struct State {
    gfx: gui_common::Gfx,
    renderer: Renderer,
    snapshots: Receiver<Snapshot>,
    commands: Sender<Command>,
    last: Option<Snapshot>,
    constants: String,
    paused: bool,
    /// The cursor, window pixels.
    cursor_pos: [f32; 2],
}

impl State {
    async fn new(window: Arc<Window>) -> Self {
        let gfx = gui_common::Gfx::new(&window).await;
        let size = window.inner_size();
        let (probe, constants) = scene();
        let mut renderer = Renderer::new(&gfx.device, probe.particles().len(), gfx.format);
        renderer.set_camera(
            &gfx.queue,
            GRID as u32,
            size.width,
            size.height,
            DRAWN_SIZE,
            true,
        );
        // The damage drawn through the renderer's per-particle scalar
        // (`ColorMode::ByStress`, a caller-given field), on a scale of 1.
        renderer.set_color_mode(ColorMode::ByStress);
        renderer.set_stress_scale(1.0);
        let (snapshot_tx, snapshots) = channel();
        let (commands, command_rx) = channel();
        std::thread::spawn(move || physics(snapshot_tx, command_rx));
        Self {
            gfx,
            renderer,
            snapshots,
            commands,
            last: Some(Snapshot {
                particles: probe.particles().iter().collect(),
                damage: probe.total_lagrangian_damage().unwrap_or_default(),
                frame: None,
                index: 0,
                wall_ms: 0.0,
            }),
            constants,
            paused: false,
            cursor_pos: [0.0; 2],
        }
    }

    fn resize(&mut self, w: u32, h: u32) {
        self.gfx.resize(w, h);
        if w > 0 && h > 0 {
            self.renderer
                .set_camera(&self.gfx.queue, GRID as u32, w, h, DRAWN_SIZE, true);
        }
    }

    fn update_and_render(&mut self, window: &Window) {
        for snapshot in self.snapshots.try_iter() {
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
        self.renderer
            .set_stress_field(last.damage.iter().map(|&d| d as f32).collect());
        self.renderer.render_slice(
            &self.gfx.device,
            &self.gfx.queue,
            &last.particles,
            &view,
            true,
        );
        let (index, wall_ms, frame) = (last.index, last.wall_ms, last.frame);
        let broken = last.damage.iter().filter(|&&d| d >= 0.99).count();
        let largest = last.damage.iter().copied().fold(0.0f64, f64::max);
        let mut paused = self.paused;
        let mut reset = false;
        let constants = self.constants.clone();
        // The cursor in cm from the domain's corner, through the renderer's
        // own projection (to read the bar's extent and the crack's place).
        let cursor = gui_common::cursor_to_grid(
            self.cursor_pos,
            self.gfx.surface_config.width,
            self.gfx.surface_config.height,
            GRID,
        );
        let cursor_cm = (100.0 * cursor.x * CELL_M, 100.0 * cursor.y * CELL_M);
        gui_common::run_egui_frame(&mut self.gfx, window, &view, |ctx| {
            egui::Window::new("Precise path: a bar breaking")
                .default_pos([10.0, 10.0])
                .default_width(440.0)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.label("Plasticine bar 16 x 2 cm (Crandall 1970, fresh, relaxed moduli), stretched from its centre");
                    ui.label("strength-based phase-field fracture (Kumar, Francfort, Lopez-Pamies; Kamarei 2024)");
                    ui.label(constants.as_str());
                    ui.label("colour: the damage, from intact (cold) to broken (hot)");
                    ui.separator();
                    ui.label(format!(
                        "simulated time {:.3} ms (frame {index}, slow motion x100)",
                        1e3 * f64::from(FRAME_S) * index as f64
                    ));
                    ui.label(format!("last frame's compute {wall_ms:.0} ms"));
                    ui.label(format!(
                        "largest damage {largest:.3} | particles past 0.99: {broken}"
                    ));
                    if let Some(f) = frame {
                        ui.label(format!("energy ledger balance {:+.2e} J/m", f.balance));
                        ui.label(format!(
                            "fracture work turned into heat {:.4e} J/m (total heat)",
                            f.heat
                        ));
                        ui.label(format!(
                            "crack surface functional {:.4e} J/m (reported, not booked)",
                            f.crack_total
                        ));
                        if f.model_gap {
                            ui.colored_label(
                                egui::Color32::LIGHT_YELLOW,
                                "STOPPED: a broken zone was crushed through zero volume (declared model gap)",
                            );
                        }
                    }
                    ui.separator();
                    if ui.button(if paused { "Resume" } else { "Pause" }).clicked() {
                        paused = !paused;
                    }
                    if ui.button("Reset").clicked() {
                        reset = true;
                    }
                    ui.label(format!(
                        "cursor: x {:.1} cm, y {:.1} cm from the domain's corner",
                        cursor_cm.0, cursor_cm.1
                    ));
                    ui.label("Space pause  R reset  Q quit");
                });
        });
        if paused != self.paused {
            self.paused = paused;
            let _ = self.commands.send(Command::Pause(paused));
        }
        if reset {
            let _ = self.commands.send(Command::Reset);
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
                    .with_title("emerge -- precise path, a bar breaking")
                    .with_inner_size(winit::dpi::LogicalSize::new(900u32, 700u32)),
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
                KeyCode::KeyR => {
                    let _ = s.commands.send(Command::Reset);
                }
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
                eprintln!("unknown argument {other}; usage: tl_window_fracture [--smoke N]");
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
