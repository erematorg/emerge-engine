//! The ringing gates: a free bar, a free square in pure shear and a confined
//! slab, each released in one mode, against the exact Zener mode, stepped and
//! flown by the modes.

use super::*;

#[test]
fn a_zener_bar_rings_down_at_the_exact_rate_and_its_energy_becomes_heat() {
    const FRAMES: usize = 100;
    let dt = f64::from(FRAME_S);
    let free = ring_bar(None, FRAMES);
    let (period, elastic_decrement) = period_and_decrement(&free.samples, dt);
    let omega = 2.0 * PI / period;
    assert_eq!(free.ledger.beyond, 0, "no branches, none reported");
    println!(
        "elastic bar: period {period:.5} s (omega {omega:.3} rad/s), decrement {elastic_decrement:.2e}; {}",
        free.ledger.summary()
    );
    // Plasticine only: with `lambda = 0` the law has no volume part, so a
    // record whose P-wave relaxation differs from its shear's is refused on
    // it (`materials::relaxation`'s tests); the synthetic record is measured
    // where the volume part exists (the uniaxial-strain and shear gates).
    let (name, record) = ("Plasticine", RelaxationSpectrum::plasticine_crandall_1970());
    let damped = ring_bar(Some(record), FRAMES);
    let (period_d, decrement) = period_and_decrement(&damped.samples, dt);
    // With `lambda = 0` only the shear part stores energy: the bar
    // relaxes with the shear weights whatever the P ones.
    let (period_ref, decrement_ref) = reference(&record, |m| m.kappa_shear, omega, FRAMES);
    println!(
        "{name}: damped period {period_d:.5} s against the exact {period_ref:.5} (ratio {:.4}), decrement {decrement:.5} against {decrement_ref:.5} (ratio {:.4}); {}",
        period_d / period_ref,
        decrement / decrement_ref,
        damped.ledger.summary()
    );
    damped.ledger.check(name);
    assert!(
        (period_d / period_ref - 1.0).abs() < 0.05,
        "{name}: period {period_d} against {period_ref}"
    );
    assert!(
        (decrement / decrement_ref - 1.0).abs() < 0.05,
        "{name}: decrement {decrement} against {decrement_ref}"
    );
}

/// The ringing bar flown by its damped modes: Plasticine's proportional
/// record, zero gravity, no wall. Criteria fixed before measuring (the
/// design's gates 1 and 2):
/// - every frame after the first flown (the first builds the contact cache
///   that tells the body is free), no propagator check failing;
/// - its period and decrement within 5 % of the exact Zener mode at the
///   bar's own elastic frequency, and within 2 % of the stepped damped bar;
/// - the ledger: the balance within the solves' bound plus each flown
///   frame's linearisation residual, heat made, none beyond the limit, and
///   no frame's heat negative.
#[test]
fn a_damped_bar_flies_by_its_modes_at_the_exact_rate() {
    const FRAMES: usize = 100;
    let dt = f64::from(FRAME_S);
    let record = RelaxationSpectrum::plasticine_crandall_1970();
    let free = ring_bar(None, FRAMES);
    let (period, _) = period_and_decrement(&free.samples, dt);
    let omega = 2.0 * PI / period;
    let stepped = ring_bar(Some(record), FRAMES);
    let flying = Rod {
        modal_flight: true,
        ..BAR
    };
    let flown = ring_bar_at(&flying, Some(record), FRAMES);
    let (period_s, decrement_s) = period_and_decrement(&stepped.samples, dt);
    let (period_f, decrement_f) = period_and_decrement(&flown.samples, dt);
    let (period_ref, decrement_ref) = reference(&record, |m| m.kappa_shear, omega, FRAMES);
    println!(
        "damped bar flown: {} of {FRAMES} frames flown, {} refused, {} hand-backs, {} checks failed; period {period_f:.5} s against the exact {period_ref:.5} ({:.4}) and the stepped {period_s:.5} ({:.4}); decrement {decrement_f:.5} against {decrement_ref:.5} ({:.4}) and {decrement_s:.5} ({:.4}); least heat in a frame {:.3e} J/m; {}",
        flown.ledger.flown,
        flown.ledger.refused,
        flown.ledger.hand_backs,
        flown.ledger.check_failed,
        period_f / period_ref,
        period_f / period_s,
        decrement_f / decrement_ref,
        decrement_f / decrement_s,
        flown.ledger.least_heat,
        flown.ledger.summary()
    );
    println!("stepped: {}", stepped.ledger.summary());
    assert_eq!(
        flown.ledger.flown as usize,
        FRAMES - 1,
        "every frame after the first flown"
    );
    assert_eq!(flown.ledger.check_failed, 0, "a propagator check failed");
    flown.ledger.check("damped bar flown");
    assert!(flown.ledger.least_heat >= 0.0, "a frame's heat negative");
    assert!((period_f / period_ref - 1.0).abs() < 0.05);
    assert!((decrement_f / decrement_ref - 1.0).abs() < 0.05);
    assert!((period_f / period_s - 1.0).abs() < 0.02);
    assert!((decrement_f / decrement_s - 1.0).abs() < 0.02);
}

/// The pure-shear scene: a free square of side `SQUARE_CELLS` in zero
/// gravity, `nu = 0.3`, released in its Lame mode, `v = V (cos kx sin ky,
/// -sin kx cos ky)`, `k = pi / L` from its corner. That field is exactly
/// isochoric (`div v = 0`) and leaves every edge free of traction
/// (`sigma_xx = 0` at `x = 0, L`, `sigma_yy = 0` at `y = 0, L`, `sigma_xy =
/// 0` everywhere), so it is a mode at `omega = sqrt(2) pi c_s / L` for any
/// `lambda`, loading the shear part alone.
const SQUARE_CELLS: i32 = 8;
/// The release speed, m/s: a peak shear strain `V / (sqrt(2) c_s)` of
/// about 5e-6 (`c_s` 6.2 m/s), below the record's limit.
const SQUARE_SPEED_M_S: f32 = 4.0e-5;

fn ring_square(relaxation: Option<RelaxationSpectrum>, frames: usize) -> Ring {
    let props = Elastic {
        e_pa: E_PA,
        nu: 0.3,
        rho_kg_m3: RHO,
    };
    let mut config = SimConfig::earth(24, DX_M, FRAME_S);
    config.gravity = Vec2::ZERO;
    config.min_dt = config.min_dt.min(1e-7);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2));
    let mut material = CorotatedMaterial::from_physical(&props, &config);
    material.relaxation = relaxation;
    let mut sim = Simulation::empty(config);
    let id = sim.register_material(Box::new(material)).0;
    let l = SQUARE_CELLS as f32;
    let corner = Vec2::splat(12.0 - 0.5 * l);
    let _square = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::splat(SQUARE_CELLS))
            .at(corner + Vec2::splat(0.5 * l))
            .spacing(0.5)
            .material(id)
            .mass_from(&props, &config),
    );
    let k = std::f32::consts::PI / l;
    let shape = move |x: Vec2| -> Vec2 {
        let q = x - corner;
        Vec2::new(
            (k * q.x).cos() * (k * q.y).sin(),
            -(k * q.x).sin() * (k * q.y).cos(),
        )
    };
    let positions = sim.particles().x.clone();
    for (v, x) in sim.particles_mut().v.iter_mut().zip(positions) {
        *v = shape(x) * (SQUARE_SPEED_M_S / DX_M);
    }
    let amplitude = move |sim: &Simulation| -> f64 {
        let p = sim.particles();
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for i in 0..p.len() {
            let s = shape(p.x[i]);
            num += f64::from(p.mass[i]) * f64::from(p.v[i].dot(s));
            den += f64::from(p.mass[i]) * f64::from(s.dot(s));
        }
        num / den
    };
    run(sim, amplitude, frames)
}

/// The uniaxial-strain scene: a slab spanning the domain's frictionless
/// side walls, on its floor, `nu = 0.3`, set down unstrained under gravity.
/// The walls hold its sides (its weight keeps them pressed, `sigma_xx =
/// nu / (1 - nu) sigma_yy`), so it rings in its fixed-free P-wave mode,
/// `omega = pi c_p / (2 H)`, `c_p^2 = (lambda + 2 mu) / rho`, about its
/// settled compression.
const SLAB_GRID: usize = 16;
/// Stiff enough that its weight strains it by 2.4e-6 (peak about twice
/// that while it rings), below the record's limit.
const SLAB_E_PA: f32 = 3.0e8;
/// A twentieth of the mode's period (0.63 ms at 1.6 kHz).
const SLAB_FRAME_S: f32 = 3.0e-5;

fn ring_slab(relaxation: Option<RelaxationSpectrum>, frames: usize) -> (Ring, f64) {
    let props = Elastic {
        e_pa: SLAB_E_PA,
        nu: 0.3,
        rho_kg_m3: RHO,
    };
    let mut config = SimConfig::earth(SLAB_GRID, DX_M, SLAB_FRAME_S);
    config.min_dt = config.min_dt.min(1e-9);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-2));
    let mut material = CorotatedMaterial::from_physical(&props, &config);
    material.relaxation = relaxation;
    let mut sim = Simulation::empty(config);
    let id = sim.register_material(Box::new(material)).0;
    let wall = config.boundary_thickness as f32;
    let width = SLAB_GRID as f32 - 2.0 * wall;
    let cells = width.round() as i32;
    let _slab = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::splat(cells))
            .at(Vec2::splat(wall + 0.5 * cells as f32))
            .spacing(0.5)
            .material(id)
            .mass_from(&props, &config),
    );
    let h = cells as f32;
    let shape = move |x: Vec2| -> f32 { (std::f32::consts::PI * (x.y - wall) / (2.0 * h)).sin() };
    let amplitude = move |sim: &Simulation| -> f64 {
        let p = sim.particles();
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for i in 0..p.len() {
            let s = f64::from(shape(p.x[i]));
            num += f64::from(p.mass[i]) * f64::from(p.v[i].y) * s;
            den += f64::from(p.mass[i]) * s * s;
        }
        num / den
    };
    (run(sim, amplitude, frames), f64::from(h * DX_M))
}

/// The exact mode released from rest at its static offset's opposite, the
/// step response under a constant load: `q = q_p + q_h` with `q_p` the
/// relaxed static offset (no memory at rest), so the velocity is the
/// homogeneous part's from `q_h = -q_p`, at rest, no memory.
fn reference_step(
    record: &RelaxationSpectrum,
    kappa: impl Fn(&Mechanism) -> f64,
    omega: f64,
    frames: usize,
    dt: f64,
) -> (f64, f64) {
    let material = zener::Zener {
        rho: 1.0,
        relaxed: 1.0,
        kappa: record.mechanisms().iter().map(&kappa).collect(),
        theta: record.mechanisms().iter().map(|m| m.theta).collect(),
    };
    let start = zener::ModeState {
        q: -1.0,
        rate: 0.0,
        memory: vec![0.0; record.mechanisms().len()],
    };
    let mode = zener::ModeSolution::new(&material, omega, &start);
    let (root, reproduced) = mode.checks();
    assert!(
        root < 1e-12 && reproduced < 1e-12,
        "reference: roots {root:e}, start {reproduced:e}"
    );
    let samples: Vec<f64> = (0..=frames)
        .map(|i| mode.at(dt * i as f64).0.rate)
        .collect();
    period_and_decrement(&samples, dt)
}

/// One gate's comparison: the damped run's period and decrement against
/// the exact mode's, with the ledger's criteria.
fn compare(name: &str, damped: &Ring, dt: f64, (period_ref, decrement_ref): (f64, f64)) {
    let (period, decrement) = period_and_decrement(&damped.samples, dt);
    println!(
        "{name}: damped period {period:.6e} s against the exact {period_ref:.6e} (ratio {:.4}), decrement {decrement:.5} against {decrement_ref:.5} (ratio {:.4}); {}",
        period / period_ref,
        decrement / decrement_ref,
        damped.ledger.summary()
    );
    damped.ledger.check(name);
    assert!(
        (period / period_ref - 1.0).abs() < 0.05,
        "{name}: period {period} against {period_ref}"
    );
    assert!(
        (decrement / decrement_ref - 1.0).abs() < 0.05,
        "{name}: decrement {decrement} against {decrement_ref}"
    );
}

#[test]
fn a_zener_square_rings_down_in_pure_shear_at_the_exact_shear_rate() {
    const FRAMES: usize = 100;
    let dt = f64::from(FRAME_S);
    let free = ring_square(None, FRAMES);
    let (period, elastic_decrement) = period_and_decrement(&free.samples, dt);
    let omega = 2.0 * PI / period;
    let c_s = (f64::from(E_PA) / (2.0 * 1.3) / f64::from(RHO)).sqrt();
    println!(
        "elastic square: period {period:.5} s (omega {omega:.3} rad/s, the Lame mode's sqrt(2) pi c_s / L {:.3}), decrement {elastic_decrement:.2e}; {}",
        2f64.sqrt() * PI * c_s / (f64::from(SQUARE_CELLS) * f64::from(DX_M)),
        free.ledger.summary()
    );
    for (name, record) in [
        (
            "square, Plasticine",
            RelaxationSpectrum::plasticine_crandall_1970(),
        ),
        (
            "square, synthetic (P weights twice the shear's)",
            synthetic(),
        ),
    ] {
        let damped = ring_square(Some(record), FRAMES);
        compare(
            name,
            &damped,
            dt,
            reference(&record, |m| m.kappa_shear, omega, FRAMES),
        );
    }
}

#[test]
fn a_confined_zener_slab_rings_down_in_uniaxial_strain_at_the_exact_p_wave_rate() {
    const FRAMES: usize = 90;
    let dt = f64::from(SLAB_FRAME_S);
    let (free, h) = ring_slab(None, FRAMES);
    let (period, elastic_decrement) = period_and_decrement(&free.samples, dt);
    let omega = 2.0 * PI / period;
    let nu = 0.3f64;
    let m = f64::from(SLAB_E_PA) * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
    println!(
        "elastic slab: period {period:.6e} s (omega {omega:.1} rad/s, the fixed-free P mode's pi c_p / 2H {:.1}), decrement {elastic_decrement:.2e}; {}",
        PI * (m / f64::from(RHO)).sqrt() / (2.0 * h),
        free.ledger.summary()
    );
    for (name, record) in [
        (
            "slab, Plasticine",
            RelaxationSpectrum::plasticine_crandall_1970(),
        ),
        ("slab, synthetic (P weights twice the shear's)", synthetic()),
    ] {
        let (damped, _) = ring_slab(Some(record), FRAMES);
        // The P-wave modulus relaxes with the record's P weights, its parts'
        // weights `(pi kappa^p - 2 mu kappa^s) / lambda` and `kappa^s` summed.
        compare(
            name,
            &damped,
            dt,
            reference_step(&record, |m| m.kappa_p, omega, FRAMES, dt),
        );
    }
}

/// Crandall et al.'s fresh Plasticine (NASA CR-66953, 1970, sec. 12): its
/// first shear resonance, 266 ft/s at 943 Hz, is held out of the record
/// (whose relaxed modulus is set from the 738 Hz point). A free square of
/// the whole record (relaxed moduli, density, spectrum) is driven in its
/// pure-shear Lame mode (`ring_square`) by a force at 943 Hz until the
/// start's transient has decayed; the steady response's complex amplitude
/// gives the shear modulus the engine shows at that frequency and so its
/// phase speed, Crandall's quantity (Blanc et al. eq. 24), with no model
/// between the run and the number.
///
/// - The drive is constant over each frame (`push_total_lagrangian_each`):
///   a staircase whose values are `A cos(w t)` at the frames' middles has
///   the fundamental `A sinc(w h / 2) cos(w t)` exactly; its harmonics, at
///   the frame rate plus or minus `w`, are 40 times the drive's frequency
///   and their response is below 1e-4 of the mode's (derived on the page).
/// - Steady state, `q = V / (i w)` for the modal velocity's complex
///   amplitude `V` (fitted at the frames' ends over the last periods): `q''
///   + K^2 (mu* / rho) q = F` gives `mu* / rho = (i w F / V + w^2) / K^2`,
///   `K = sqrt(2) pi / L`, and the phase speed `c = |z| / sqrt(m)`, with
///   `m = (|z| + Re z) / 2` and `z = mu* / rho`
///   (`RelaxationSpectrum::phase_speed_factor`'s form).
///
/// The error budget was written before the first run: the engine within 1 %
/// of its own record from 16 cells on; the record's fit allowed 2.7 % from
/// the measurement there; so the engine within 3.7 % of Crandall's 266
/// ft/s, inside their measurements' repeatability (2-6 %). Measured: the
/// record 1.31 % below the measurement; the engine 0.22, 0.10 and 0.07 %
/// below its record at 8, 16 and 32 cells, 1.38 % below Crandall at 32.
#[test]
#[ignore = "real-data probe: run with --ignored --nocapture"]
fn probe_a_plasticine_square_driven_at_943_hz_shows_crandalls_shear_speed() {
    let record =
        emerge::materials::relaxation::ViscoelasticRecord::plasticine_crandall_1970_fresh();
    let hz = record.check.frequency_hz;
    let measured = record.check.speed_m_s;
    let own = record.shear_speed(hz);
    println!(
        "Crandall 1970, fresh: measured {measured:.3} m/s at {hz} Hz; the record's own {own:.3} m/s there ({:+.2} %)",
        100.0 * (own / measured - 1.0)
    );
    for cells in [8, 16, 32] {
        let (c, strain, beyond, tightest) = driven_square(&record, hz, cells);
        println!(
            "{cells:>2} cells: engine {c:.3} m/s, against its record {:+.3} %, against Crandall {:+.3} %; largest strain {strain:.2e}, beyond the limit {beyond}, balance {tightest:.3e} of the solves' bound",
            100.0 * (c / own - 1.0),
            100.0 * (c / measured - 1.0)
        );
        assert_eq!(beyond, 0, "{cells} cells: beyond the record's strain limit");
        assert!(strain < 1e-5, "{cells} cells: strain {strain:e}");
        assert!(
            tightest <= 1.0,
            "{cells} cells: balance {tightest:e} of the bound"
        );
        if cells >= 16 {
            assert!(
                (c / own - 1.0).abs() < 0.01,
                "{cells} cells: {c} against the record's {own}"
            );
            assert!(
                (c / measured - 1.0).abs() < 0.037,
                "{cells} cells: {c} against Crandall's {measured}"
            );
        }
    }
}

/// The square of `cells` cells driven at `hz`: the engine's phase speed
/// there, its largest strain, the steps beyond the record's limit and the
/// ledger's tightest ratio to its bound.
fn driven_square(
    record: &emerge::materials::relaxation::ViscoelasticRecord,
    hz: f64,
    cells: i32,
) -> (f64, f64, u32, f64) {
    const FRAMES_PER_PERIOD: usize = 40;
    const PERIODS: usize = 20;
    const FITTED_PERIODS: usize = 8;
    // The drive's acceleration, m/s^2: a modal velocity of about 3e-4 m/s
    // at the resonance's gain (loss factor 0.225), a shear strain of about
    // 4e-6, below the record's 1e-5.
    const DRIVE_M_S2: f64 = 0.4;
    let omega = 2.0 * PI * hz;
    let side = record.shear_speed(hz) / (2f64.sqrt() * hz);
    let dx = side / f64::from(cells);
    let mut config = SimConfig::earth(
        3 * cells as usize,
        dx as f32,
        (1.0 / (hz * FRAMES_PER_PERIOD as f64)) as f32,
    );
    config.gravity = Vec2::ZERO;
    config.min_dt = config.min_dt.min(1e-10);
    config.total_lagrangian = Some(TotalLagrangianConfig::new(1e-3));
    let h = f64::from(config.dt);
    let mut material = CorotatedMaterial::from_physical(&record.relaxed, &config);
    material.relaxation = Some(record.spectrum);
    let mut sim = Simulation::empty(config);
    let id = sim.register_material(Box::new(material)).0;
    let l = cells as f32;
    let corner = Vec2::splat(l);
    let _square = sim.add_body(
        SpawnRegion::for_sim(&config)
            .box_of(IVec2::splat(cells))
            .at(corner + Vec2::splat(0.5 * l))
            .spacing(0.5)
            .material(id)
            .mass_from(&record.relaxed, &config),
    );
    let k = std::f32::consts::PI / l;
    let shape = move |x: Vec2| -> glam::DVec2 {
        let q = x - corner;
        glam::DVec2::new(
            f64::from((k * q.x).cos() * (k * q.y).sin()),
            -f64::from((k * q.x).sin() * (k * q.y).cos()),
        )
    };
    let modal_velocity = move |sim: &Simulation| -> f64 {
        let p = sim.particles();
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for i in 0..p.len() {
            let s = shape(p.x[i]);
            let v = glam::DVec2::new(f64::from(p.v[i].x), f64::from(p.v[i].y)) * dx;
            num += f64::from(p.mass[i]) * v.dot(s);
            den += f64::from(p.mass[i]) * s.dot(s);
        }
        num / den
    };
    let shapes: Vec<glam::DVec2> = sim.particles().x.iter().map(|&x| shape(x)).collect();
    // The path's state exists from its first frame: one frame at rest.
    sim.step();
    let mut ledger = Ledger::default();
    let (mut cc, mut cs, mut ss, mut vc, mut vs) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let frames = PERIODS * FRAMES_PER_PERIOD;
    for frame in 0..frames {
        let middle = (frame as f64 + 0.5) * h;
        let a = DRIVE_M_S2 * (omega * middle).cos();
        let forces: Vec<(usize, glam::DVec2)> = shapes
            .iter()
            .enumerate()
            .map(|(p, &s)| (p, s * a))
            .collect();
        sim.push_total_lagrangian_each(&forces);
        sim.step();
        ledger.frame(&sim);
        if frame >= frames - FITTED_PERIODS * FRAMES_PER_PERIOD {
            let t = (frame + 1) as f64 * h;
            let (c, s) = ((omega * t).cos(), (omega * t).sin());
            let v = modal_velocity(&sim);
            cc += c * c;
            cs += c * s;
            ss += s * s;
            vc += v * c;
            vs += v * s;
        }
    }
    // Least squares `v(t) = a cos(w t) + b sin(w t)`; `V = a - i b`.
    let det = cc * ss - cs * cs;
    let (a, b) = ((vc * ss - vs * cs) / det, (vs * cc - vc * cs) / det);
    let half = 0.5 * omega * h;
    let force = DRIVE_M_S2 * half.sin() / half;
    // `i w F / V` with `V = a - i b`: `i w F (a + i b) / |V|^2`.
    let size = a * a + b * b;
    let (re, im) = (-omega * force * b / size, omega * force * a / size);
    let wavenumber = 2f64.sqrt() * PI / side;
    let (zr, zi) = (
        (re + omega * omega) / wavenumber.powi(2),
        im / wavenumber.powi(2),
    );
    let modulus = zr.hypot(zi);
    let speed = modulus / ((modulus + zr) / 2.0).sqrt();
    (speed, ledger.strain, ledger.beyond, ledger.tightest)
}
