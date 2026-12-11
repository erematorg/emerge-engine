//! Kepler's laws and the Laplace-Runge-Lenz vector on the explicit solver,
//! over a sweep of eccentricities (`tests/orbital_mechanics.rs` only checks the
//! third law, and only for circular launches).
//!
//! Setup is the restricted two-body problem of `orbital_mechanics.rs`: the Sun
//! is a fixed `GravityWellField` source, the planet is one MPM particle with
//! its SI mass, launched at perihelion with the vis-viva speed of the engine's
//! own helper `fields::n_body::orbit::elliptical_velocity`.
//!
//! # What is checked, and why it follows from the force law
//!
//! No celestial-mechanics text is held in the project's paper library, so the
//! statements below are derived here, not cited. For the central force
//! `a = -mu r / r^3` (mu = G M, constant):
//!
//! - Angular momentum `h = r x v` is constant, because `dh/dt = r x a = 0`
//!   for any central force. Its modulus is twice the areal velocity
//!   (`dA/dt = h / 2`), so equal areas in equal times (Kepler 2) is the same
//!   statement as `h` constant.
//! - Specific energy `E = v^2/2 - mu/r` is constant, because the force is
//!   conservative (`dE/dt = v . a + mu r.v / r^3 = 0`).
//! - The Laplace-Runge-Lenz vector `A = v x h - mu r / r` is constant. With
//!   `dh/dt = 0`: `dA/dt = a x h - mu d(r_hat)/dt`, and
//!   `a x h = -(mu / r^3) r x (r x v) = -(mu / r^3) (r (r.v) - v r^2)
//!   = mu (v / r - r (r.v) / r^3) = mu d(r_hat)/dt`, so `dA/dt = 0`. This is
//!   special to the 1/r^2 law: any other power law makes `A` rotate, which is
//!   the apsidal precession.
//! - Taking `A . r = h^2 - mu r` gives
//!   `r = (h^2/mu) / (1 + (|A|/mu) cos(theta - omega))`,
//!   where `omega` is the direction of `A`: a conic with the Sun
//!   at a focus, eccentricity `e = |A| / mu` (Kepler 1), perihelion along
//!   `A`. Perihelion and aphelion lie on one line through the Sun, a
//!   half-turn apart, and `r_min + r_max = 2a` with `r_min = a (1 - e)`,
//!   `r_max = a (1 + e)`. A body in a force centred at the middle of the
//!   ellipse (a harmonic well) would put them a quarter-turn apart instead.
//! - Kepler 3: `T = 2 pi sqrt(a^3 / mu)`, from `T = pi a b / (h / 2)`.
//!
//! The engine's step is kick-then-drift (`x` moves with the stored `v`, then
//! `v` is kicked at the new `x`), so the stored `v` sits half a step after
//! `x`. Energy, the LRL vector and the apsides are therefore measured on the
//! time-centred velocity as well as on the stored one; `r x v` is the same for
//! both. What the engine does to each law is MEASURED, not assumed exact.
//!
//! Bounds are set from the measured values (stated next to each assertion as
//! "measured X, bound Y"), never guessed. The measurement command is the
//! ignored test `diag_orbit_laws_table`.

#![cfg(feature = "experimental")]

extern crate emerge_engine as emerge;

use emerge::fields::GravityWellField;
use emerge::fields::n_body::orbit::elliptical_velocity;
use emerge::{NeoHookeanMaterial, SimConfig, Simulation, SpawnRegion};
use glam::{IVec2, Vec2};

/// Sun's standard gravitational parameter (G*M_sun), m^3/s^2 -- NASA/JPL, as in
/// `orbital_mechanics.rs`.
const MU_SUN_SI: f64 = 1.32712e20;

/// 1 AU in meters (exact, by definition).
const AU_M: f64 = 1.496e11;

/// Same grid as `orbital_mechanics.rs` (1 cell = 250,000 km, 1 AU = 598 cells).
const DX_METERS: f64 = 2.5e8;
const GRID_RES: usize = 2048;

/// Plummer softening of the Sun well, grid cells (as in `orbital_mechanics.rs`).
/// At the smallest perihelion used here (33 cells) it changes the force by
/// `(eps/r)^2 = 2e-6`, below every bound below.
const SOFTENING: f32 = 0.05;

/// One orbit of the sweep: eccentricity, semi-major axis in AU, time step.
#[derive(Clone, Copy)]
struct Case {
    e: f64,
    a_au: f64,
    dt: f32,
    orbits: usize,
    /// `SimConfig::adaptive_timestep`: the CFL-driven split of one `step()`
    /// into smaller substeps. Always on in the live tests; the diagnostics
    /// switch it off to isolate its effect.
    adaptive: bool,
}

impl Case {
    const fn new(e: f64, a_au: f64, dt: f32) -> Self {
        Self {
            e,
            a_au,
            dt,
            orbits: 5,
            adaptive: true,
        }
    }

    fn a_cells(&self) -> f64 {
        self.a_au * AU_M / DX_METERS
    }
    fn perihelion_cells(&self) -> f64 {
        self.a_cells() * (1.0 - self.e)
    }
    fn aphelion_cells(&self) -> f64 {
        self.a_cells() * (1.0 + self.e)
    }
}

fn mu_grid() -> f32 {
    (MU_SUN_SI / (DX_METERS * DX_METERS * DX_METERS)) as f32
}

fn sun_pos() -> Vec2 {
    Vec2::splat(GRID_RES as f32 / 2.0)
}

/// Everything measured from one run. Relative errors are fractions (1e-3 =
/// 0.1 percent) unless the name says `rad`.
#[derive(Debug, Default)]
struct Report {
    steps: usize,
    perihelion_cells: f64,
    aphelion_cells: f64,
    /// Max over perihelion passages of `|r_min / (a(1-e)) - 1|` (for e = 0:
    /// max over all samples of `|r / a - 1|`).
    shape_rp: f64,
    /// Same for the aphelion, `r_max` against `a(1+e)` (0 for e = 0).
    shape_ra: f64,
    /// Max `|theta_aphelion - theta_perihelion - pi|`, rad: 0 when the Sun
    /// is at a focus (e > 0 only).
    focus_rad: f64,
    /// Max over all samples of `|h / h0 - 1|` (Kepler 2).
    areal: f64,
    /// Max over all samples of `|E - E0| / |E0|`, `E0 = -mu / (2a)`.
    energy: f64,
    /// Same with the velocity centred in time, `(v_{n-1} + v_n) / 2` (the
    /// engine's kick-then-drift map stores `v` half a step ahead of `x`).
    energy_centred: f64,
    /// `|T_sidereal / T_kepler - 1|`, T_sidereal = time for the polar angle
    /// to advance N turns, divided by N.
    period_sidereal: f64,
    /// Same for perihelion-to-perihelion (anomalistic) time (e > 0 only).
    period_radial: f64,
    /// Smallest mean substep over a `step()` as a fraction of `dt`: below 1
    /// the CFL bound split the step at least once.
    min_substep_ratio: f64,
    /// Max `| |A| / mu - e |`, absolute (LRL magnitude is the eccentricity).
    lrl_magnitude: f64,
    /// Peak-to-peak wander of the LRL direction over the run, rad (e > 0).
    lrl_wander_rad: f64,
    /// Advance of the perihelion direction per orbit, rad (positive =
    /// prograde precession), from the first to the last perihelion (e > 0).
    precession_rad_per_orbit: f64,
}

#[derive(Clone, Copy)]
struct Sample {
    t: f64,
    /// Mean substep over this `step()` as a fraction of `dt` (1 = not split).
    substep_ratio: f64,
    r: [f64; 2],
    v: [f64; 2],
}

fn cross(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// Cubic Hermite interpolation of a scalar from its values and derivatives at
/// the two ends of a step of length `dt`, at fraction `s` in `[0, 1]`.
fn hermite(y0: f64, y1: f64, d0: f64, d1: f64, dt: f64, s: f64) -> f64 {
    let (s2, s3) = (s * s, s * s * s);
    (2.0 * s3 - 3.0 * s2 + 1.0) * y0
        + (s3 - 2.0 * s2 + s) * dt * d0
        + (-2.0 * s3 + 3.0 * s2) * y1
        + (s3 - s2) * dt * d1
}

/// One apsis: where the radial speed `r.v / r` changes sign.
struct Apsis {
    time: f64,
    radius: f64,
    /// Unwrapped polar angle.
    theta: f64,
}

/// Perihelia (`perihelion = true`, radial speed goes from negative to
/// positive) or aphelia (the reverse). The crossing is located by linear
/// interpolation of `r.v` (the radius itself is flat at an apsis, so
/// its samples carry too little signal for a position of the extremum);
/// the radius and angle there come from cubic Hermite interpolation using
/// each sample's own `dr/dt = r.v / r` and `dtheta/dt = h / r^2`.
fn apsides(samples: &[Sample], theta: &[f64], perihelion: bool) -> Vec<Apsis> {
    let radius = |s: &Sample| dot(s.r, s.r).sqrt();
    let radial_speed = |s: &Sample| dot(s.r, s.v) / radius(s);
    let angular_speed = |s: &Sample| cross(s.r, s.v) / dot(s.r, s.r);
    let mut found = Vec::new();
    for i in 0..samples.len() - 1 {
        let (d0, d1) = (radial_speed(&samples[i]), radial_speed(&samples[i + 1]));
        let crosses = if perihelion {
            d0 < 0.0 && d1 >= 0.0
        } else {
            d0 > 0.0 && d1 <= 0.0
        };
        if !crosses {
            continue;
        }
        let s = d0 / (d0 - d1);
        let dt = samples[i + 1].t - samples[i].t;
        found.push(Apsis {
            time: samples[i].t + s * dt,
            radius: hermite(radius(&samples[i]), radius(&samples[i + 1]), d0, d1, dt, s),
            theta: hermite(
                theta[i],
                theta[i + 1],
                angular_speed(&samples[i]),
                angular_speed(&samples[i + 1]),
                dt,
                s,
            ),
        });
    }
    found
}

/// Launches the planet at perihelion on the ellipse of `case` and steps the
/// engine until the polar angle has advanced `case.orbits` full turns (at
/// most three times the Kepler time, so a broken orbit still ends); one
/// sample per step, the launch included.
fn run(case: Case) -> Vec<Sample> {
    let config = SimConfig {
        dx_meters: DX_METERS as f32,
        adaptive_timestep: case.adaptive,
        ..SimConfig::standard(GRID_RES, case.dt, Vec2::ZERO)
    };
    let sun = sun_pos();
    let mu = mu_grid();
    let well = GravityWellField::point(sun, mu, 1.0, SOFTENING);

    let rp = case.perihelion_cells() as f32;
    let spawn = SpawnRegion {
        spacing: 1.0,
        box_size: IVec2::new(1, 1),
        box_center: sun + Vec2::new(rp, 0.0),
        position_jitter: 0.0,
        mass_override: Some(5.97e24),
        ..SpawnRegion::for_sim(&config)
    };
    let mut solver = Simulation::new(config, spawn)
        .with_default_material(Box::new(NeoHookeanMaterial::new(1.0, 1.0)))
        .with_force_field(Box::new(well));
    let vp = elliptical_velocity(mu, 1.0, rp, case.e as f32, true);
    // `SpawnRegion` puts the particle at a cell centre, up to half a cell off
    // `box_center`: set the exact launch point instead (half a cell is 0.1
    // percent of the 1 AU radius, as large as the effects measured here).
    solver.particles_mut().x[0] = sun + Vec2::new(rp, 0.0);
    solver.particles_mut().v[0] = Vec2::new(0.0, vp);

    let dt = case.dt as f64;
    let max_steps = (3.0 * case.orbits as f64 * kepler_period(case) / dt).ceil() as usize;
    let target_angle = case.orbits as f64 * std::f64::consts::TAU;

    let snapshot = |solver: &Simulation, t: f64| {
        let p = solver.particles();
        Sample {
            t,
            substep_ratio: if t == 0.0 {
                1.0
            } else {
                (solver.mean_substep_dt() / case.dt) as f64
            },
            r: [(p.x[0].x - sun.x) as f64, (p.x[0].y - sun.y) as f64],
            v: [p.v[0].x as f64, p.v[0].y as f64],
        }
    };
    let mut samples = vec![snapshot(&solver, 0.0)];
    let mut swept = 0.0f64;
    for k in 1..=max_steps {
        solver.step();
        let (before, after) = (samples[k - 1].r, snapshot(&solver, k as f64 * dt));
        swept += cross(before, after.r).atan2(dot(before, after.r));
        samples.push(after);
        if swept >= target_angle {
            break;
        }
    }
    samples
}

/// Kepler period `2 pi sqrt(a^3 / mu)` of `case`, seconds, with the same f32
/// `mu` the field uses.
fn kepler_period(case: Case) -> f64 {
    let a = case.a_cells();
    std::f64::consts::TAU * (a * a * a / mu_grid() as f64).sqrt()
}

/// Unwrapped polar angle of every sample, `theta(0) = 0` (the launch is on +x).
fn unwrapped_angles(samples: &[Sample]) -> Vec<f64> {
    let mut theta = vec![0.0];
    for pair in samples.windows(2) {
        let step = cross(pair[0].r, pair[1].r).atan2(dot(pair[0].r, pair[1].r));
        theta.push(theta[theta.len() - 1] + step);
    }
    theta
}

/// Measures every law on the samples of one run.
///
/// The engine's map is kick-then-drift: `x` moves with the stored `v`, then
/// `v` is kicked with the force at the new `x`, so the stored `v` of step `n`
/// is the velocity half a step AFTER `x_n`. Geometry (apsides, LRL vector,
/// energy) is therefore evaluated with the time-centred `(v_{n-1} + v_n) / 2`,
/// from step 1 on; the as-read energy is reported next to it. The angular
/// momentum `x_n x v_n` is the same either way (the kick is parallel to `x_n`).
fn analyse(case: Case, samples: &[Sample]) -> Report {
    let mu = mu_grid() as f64;
    let (a, e) = (case.a_cells(), case.e);
    let t_kepler = kepler_period(case);
    let theta = unwrapped_angles(samples);
    let centred: Vec<Sample> = samples
        .windows(2)
        .map(|pair| Sample {
            t: pair[1].t,
            substep_ratio: pair[1].substep_ratio,
            r: pair[1].r,
            v: [
                0.5 * (pair[0].v[0] + pair[1].v[0]),
                0.5 * (pair[0].v[1] + pair[1].v[1]),
            ],
        })
        .collect();
    let theta_centred = &theta[1..];

    let mut report = Report {
        steps: samples.len() - 1,
        min_substep_ratio: samples.iter().map(|s| s.substep_ratio).fold(1.0, f64::min),
        perihelion_cells: case.perihelion_cells(),
        aphelion_cells: case.aphelion_cells(),
        ..Report::default()
    };

    // Conserved quantities.
    let h0 = (mu * a * (1.0 - e * e)).sqrt();
    let e0 = -mu / (2.0 * a);
    for s in samples {
        let r = dot(s.r, s.r).sqrt();
        report.areal = report.areal.max((cross(s.r, s.v) / h0 - 1.0).abs());
        let energy = 0.5 * dot(s.v, s.v) - mu / r;
        report.energy = report.energy.max(((energy - e0) / e0).abs());
    }
    let mut lrl_angles = Vec::with_capacity(centred.len());
    for s in &centred {
        let r = dot(s.r, s.r).sqrt();
        let energy = 0.5 * dot(s.v, s.v) - mu / r;
        report.energy_centred = report.energy_centred.max(((energy - e0) / e0).abs());
        // A = v x h - mu r_hat, with h along z: v x h = (v_y h, -v_x h).
        let h = cross(s.r, s.v);
        let lrl = [s.v[1] * h - mu * s.r[0] / r, -s.v[0] * h - mu * s.r[1] / r];
        let magnitude = dot(lrl, lrl).sqrt() / mu;
        report.lrl_magnitude = report.lrl_magnitude.max((magnitude - e).abs());
        lrl_angles.push(lrl[1].atan2(lrl[0]));
        if e == 0.0 {
            report.shape_rp = report.shape_rp.max((r / a - 1.0).abs());
        }
    }

    // Sidereal period: time for the polar angle to reach N full turns,
    // linear interpolation between the two bracketing samples.
    let turns = case.orbits as f64 * std::f64::consts::TAU;
    let Some(crossing) = theta.iter().position(|&x| x >= turns) else {
        report.period_sidereal = f64::NAN;
        return report;
    };
    let frac = (turns - theta[crossing - 1]) / (theta[crossing] - theta[crossing - 1]);
    let t_cross = samples[crossing - 1].t + frac * case.dt as f64;
    report.period_sidereal = (t_cross / case.orbits as f64 / t_kepler - 1.0).abs();
    if e == 0.0 {
        return report;
    }

    let peri = apsides(&centred, theta_centred, true);
    let apo = apsides(&centred, theta_centred, false);
    assert!(peri.len() >= 2, "fewer than two perihelion passages");
    for p in &peri {
        report.shape_rp = report
            .shape_rp
            .max((p.radius / (a * (1.0 - e)) - 1.0).abs());
    }
    for p in &apo {
        report.shape_ra = report
            .shape_ra
            .max((p.radius / (a * (1.0 + e)) - 1.0).abs());
    }
    // Each aphelion against the perihelion just before it, once one has been
    // detected (the launch is not used: its velocity is read half a step late).
    for p in &apo {
        if let Some(q) = peri.iter().rev().find(|q| q.time < p.time) {
            report.focus_rad = report
                .focus_rad
                .max((p.theta - q.theta - std::f64::consts::PI).abs());
        }
    }
    let turns_between = (peri.len() - 1) as f64;
    let t_radial = (peri[peri.len() - 1].time - peri[0].time) / turns_between;
    report.period_radial = (t_radial / t_kepler - 1.0).abs();
    report.precession_rad_per_orbit =
        (peri[peri.len() - 1].theta - peri[0].theta) / turns_between - std::f64::consts::TAU;
    // LRL direction wander: peak to peak, unwrapped against the first sample.
    let (mut lo, mut hi) = (0.0f64, 0.0f64);
    for &angle in &lrl_angles {
        let d = (angle - lrl_angles[0] + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI;
        lo = lo.min(d);
        hi = hi.max(d);
    }
    report.lrl_wander_rad = hi - lo;
    report
}

/// The sweep: eccentricity 0, moderate, large; the aphelion stays under about
/// 920 cells of the 1024-cell half-grid. The two large-e cases use a smaller
/// `a` so the aphelion fits, which also moves perihelion to 162 and 33 cells.
/// The time step is the module's one hour where the CFL bound does not split
/// the step (`v dt < 0.9` cell at perihelion), shorter where it would
/// (`CFL_SPLIT` holds the one-hour versions of those two).
const CASES: [Case; 5] = [
    Case::new(0.0, 1.0, 3600.0),
    Case::new(0.2, 1.0, 3600.0),
    Case::new(0.5, 1.0, 3600.0),
    Case::new(0.7, 0.9, 1800.0),
    Case::new(0.9, 0.55, 900.0),
];
const CFL_SPLIT: [Case; 2] = [Case::new(0.7, 0.9, 3600.0), Case::new(0.9, 0.55, 3600.0)];

fn print_report(case: Case, r: &Report) {
    eprintln!(
        "e={:.1} a={:.2}AU rp={:>6.1} ra={:>6.1} cells dt={}s{} steps={} min_substep={:.2} | \
         shape rp={:.2e} ra={:.2e} focus={:.2e}rad | h={:.2e} E={:.2e} E_centred={:.2e} | \
         T_sid={:.2e} T_rad={:.2e} | |A|/mu-e={:.2e} lrl_wander={:.2e}rad \
         precession={:+.2e}rad/orbit",
        case.e,
        case.a_au,
        r.perihelion_cells,
        r.aphelion_cells,
        case.dt,
        if case.adaptive { "" } else { " (adaptive off)" },
        r.steps,
        r.min_substep_ratio,
        r.shape_rp,
        r.shape_ra,
        r.focus_rad,
        r.areal,
        r.energy,
        r.energy_centred,
        r.period_sidereal,
        r.period_radial,
        r.lrl_magnitude,
        r.lrl_wander_rad,
        r.precession_rad_per_orbit,
    );
}

/// Bounds on one `Report`. Each is measured value times a margin of at least
/// two, rounded up on a 1-2-5 scale (the measured values are in the comment of
/// the test that owns the bounds). Quantities that do not exist for a circular
/// orbit are left at `f64::INFINITY`.
struct Bounds {
    /// `r_min` and `r_max` against `a(1-e)` and `a(1+e)`.
    shape: f64,
    /// Perihelion and aphelion a half-turn apart, rad.
    focus_rad: f64,
    /// Kepler 2: `r x v` constant.
    areal: f64,
    /// Energy as read from `particles().v`.
    energy: f64,
    /// Energy with the time-centred velocity.
    energy_centred: f64,
    /// Kepler 3: sidereal and perihelion-to-perihelion periods.
    period: f64,
    /// `|A| / mu` against `e`, absolute.
    lrl_magnitude: f64,
    /// Peak-to-peak wander of the LRL direction, rad.
    lrl_wander_rad: f64,
    /// Apsidal precession per orbit, rad, absolute.
    precession_rad: f64,
}

/// Runs the case and asserts every law against `bounds`; all violations are
/// listed together so a failure shows the whole table.
fn assert_laws(case: Case, bounds: &Bounds) -> Report {
    assert!(
        case.aphelion_cells() < GRID_RES as f64 / 2.0 - 100.0,
        "aphelion {} cells leaves under 100 cells to the grid edge",
        case.aphelion_cells()
    );
    let report = analyse(case, &run(case));
    print_report(case, &report);
    let checks = [
        ("shape rp", report.shape_rp, bounds.shape),
        ("shape ra", report.shape_ra, bounds.shape),
        ("Sun at focus", report.focus_rad, bounds.focus_rad),
        ("Kepler 2 (r x v)", report.areal, bounds.areal),
        ("energy as read", report.energy, bounds.energy),
        (
            "energy centred",
            report.energy_centred,
            bounds.energy_centred,
        ),
        ("Kepler 3 sidereal", report.period_sidereal, bounds.period),
        ("Kepler 3 radial", report.period_radial, bounds.period),
        ("LRL |A|/mu = e", report.lrl_magnitude, bounds.lrl_magnitude),
        (
            "LRL direction wander",
            report.lrl_wander_rad,
            bounds.lrl_wander_rad,
        ),
        (
            "precession per orbit",
            report.precession_rad_per_orbit.abs(),
            bounds.precession_rad,
        ),
    ];
    let violated: Vec<String> = checks
        .iter()
        // A NaN is a violation too.
        .filter(|(_, measured, bound)| measured.is_nan() || measured > bound)
        .map(|(name, measured, bound)| {
            format!("{name}: measured {measured:.3e} > bound {bound:.1e}")
        })
        .collect();
    assert!(violated.is_empty(), "{}", violated.join("\n"));
    report
}

/// Circular orbit (e = 0). Measured over 5 orbits (43,846 steps of 1 h):
/// shape 6.6e-4, h 2.0e-4, E 4.1e-4, T 3.1e-4, |A|/mu - e 3.6e-4.
/// Bounds: shape 1.5e-3, h 5e-4, E 1e-3, T 1e-3, |A|/mu 1e-3 (two or more
/// times the measured value).
///
/// Two effects set these numbers, both attributed by sweeps in the ignored
/// diagnostics. (1) The engine's map stores `v` half a step after `x`, so the
/// launch speed given at t = 0 is applied half a step late: for a circular
/// orbit that is an effective eccentricity `omega dt / 2 = 3.6e-4`, the
/// measured `|A|/mu`. (2) `r x v` and `E` grow by a fixed relative amount per
/// step (about 3e-9 to 5e-9 per step, independent of dt and of e: 2.0e-4 here
/// after 43,846 steps), so errors grow with the step count, not with the time.
#[test]
fn kepler_laws_hold_on_a_circular_orbit() {
    let report = assert_laws(
        CASES[0],
        &Bounds {
            shape: 1.5e-3,
            focus_rad: f64::INFINITY,
            areal: 5.0e-4,
            energy: 1.0e-3,
            energy_centred: 1.0e-3,
            period: 1.0e-3,
            lrl_magnitude: 1.0e-3,
            lrl_wander_rad: f64::INFINITY,
            precession_rad: f64::INFINITY,
        },
    );
    assert_eq!(report.min_substep_ratio, 1.0, "the CFL bound split a step");
}

/// e = 0.2, perihelion 479 cells, aphelion 718 cells, 5 orbits of 1 h steps.
/// Measured: shape rp 2.9e-4 ra 4.3e-4, focus 1.7e-4 rad, h 1.8e-4,
/// E 5.6e-4 (centred 4.0e-4), T_sid 3.3e-4 T_rad 3.9e-4, |A|/mu - e 9.0e-5,
/// LRL wander 5.7e-4 rad, precession +7.8e-5 rad/orbit.
/// Bounds: shape 1e-3, focus 5e-4, h 5e-4, E 2e-3 (centred 1e-3), T 1e-3,
/// |A|/mu 2e-4, wander 2e-3, precession 2e-4.
#[test]
fn kepler_laws_hold_at_eccentricity_0_2() {
    let report = assert_laws(
        CASES[1],
        &Bounds {
            shape: 1.0e-3,
            focus_rad: 5.0e-4,
            areal: 5.0e-4,
            energy: 2.0e-3,
            energy_centred: 1.0e-3,
            period: 1.0e-3,
            lrl_magnitude: 2.0e-4,
            lrl_wander_rad: 2.0e-3,
            precession_rad: 2.0e-4,
        },
    );
    assert_eq!(report.min_substep_ratio, 1.0, "the CFL bound split a step");
}

/// e = 0.5, perihelion 299 cells, aphelion 898 cells, 5 orbits of 1 h steps.
/// Measured: shape rp 2.8e-4 ra 3.8e-4, focus 6.5e-5 rad, h 1.6e-4,
/// E 1.4e-3 (centred 3.9e-4), T_sid 3.1e-4 T_rad 3.6e-4, |A|/mu - e 5.5e-5,
/// LRL wander 1.8e-4 rad, precession +2.9e-5 rad/orbit.
/// Bounds: shape 1e-3, focus 2e-4, h 5e-4, E 5e-3 (centred 1e-3), T 1e-3,
/// |A|/mu 2e-4, wander 5e-4, precession 1e-4.
///
/// The as-read energy is 3.5 times the centred one: `v` is stored half a step
/// ahead of `x`, so `v^2/2 - mu/r` on the stored pair wobbles at order `dt`
/// around perihelion; the time-centred energy does not.
#[test]
fn kepler_laws_hold_at_eccentricity_0_5() {
    let report = assert_laws(
        CASES[2],
        &Bounds {
            shape: 1.0e-3,
            focus_rad: 2.0e-4,
            areal: 5.0e-4,
            energy: 5.0e-3,
            energy_centred: 1.0e-3,
            period: 1.0e-3,
            lrl_magnitude: 2.0e-4,
            lrl_wander_rad: 5.0e-4,
            precession_rad: 1.0e-4,
        },
    );
    assert_eq!(report.min_substep_ratio, 1.0, "the CFL bound split a step");
}

const BOUNDS_E07: Bounds = Bounds {
    shape: 2.0e-3,
    focus_rad: 2.0e-4,
    areal: 5.0e-4,
    energy: 1.0e-2,
    energy_centred: 2.0e-3,
    period: 2.0e-3,
    lrl_magnitude: 2.0e-4,
    lrl_wander_rad: 5.0e-4,
    precession_rad: 1.0e-4,
};

const BOUNDS_E09: Bounds = Bounds {
    shape: 5.0e-3,
    focus_rad: 1.0e-4,
    areal: 1.0e-3,
    energy: 1.0e-1,
    energy_centred: 5.0e-3,
    period: 5.0e-3,
    lrl_magnitude: 5.0e-4,
    lrl_wander_rad: 1.0e-3,
    precession_rad: 1.0e-4,
};

/// e = 0.7 (a = 0.9 AU, perihelion 162 cells, aphelion 916 cells), 5 orbits of
/// 30 min steps (the perihelion speed times dt stays under the 0.9 cell CFL
/// bound, so no step is split). Measured: shape rp 4.4e-4 ra 6.3e-4, focus
/// 5.4e-5 rad, h 2.4e-4, E 3.2e-3 (centred 6.1e-4), T_sid 5.2e-4
/// T_rad 6.1e-4, |A|/mu - e 6.4e-5, LRL wander 1.8e-4 rad, precession
/// +3.4e-5 rad/orbit. Bounds: see `BOUNDS_E07` (shape 2e-3, focus 2e-4,
/// h 5e-4, E 1e-2 (centred 2e-3), T 2e-3, |A|/mu 2e-4, wander 5e-4,
/// precession 1e-4).
#[test]
fn kepler_laws_hold_at_eccentricity_0_7() {
    let report = assert_laws(CASES[3], &BOUNDS_E07);
    assert_eq!(report.min_substep_ratio, 1.0, "the CFL bound split a step");
}

/// e = 0.9 (a = 0.55 AU, perihelion 33 cells, aphelion 625 cells), 5 orbits of
/// 15 min steps (again no split step). Measured: shape rp 4.8e-4 ra 1.5e-3,
/// focus 1.5e-5 rad, h 2.5e-4, E 5.0e-2 (centred 1.5e-3), T_sid 1.8e-3
/// T_rad 1.9e-3, |A|/mu - e 1.1e-4, LRL wander 2.4e-4 rad, precession
/// -4.5e-5 rad/orbit. Bounds: see `BOUNDS_E09`.
///
/// The as-read energy is 33 times the centred one here (the particle turns
/// 0.02 rad per step at perihelion); only the centred energy is a statement
/// about the trajectory.
#[test]
fn kepler_laws_hold_at_eccentricity_0_9() {
    let report = assert_laws(CASES[4], &BOUNDS_E09);
    assert_eq!(report.min_substep_ratio, 1.0, "the CFL bound split a step");
}

/// FINDING, ignored: the same e = 0.7 orbit with the module's one hour step.
/// At perihelion the particle moves 1.08 cells per step, above the 0.9 cell
/// CFL bound, so `Simulation::step` splits the step (smallest substep
/// 0.5 dt). Measured over 5 orbits (compare the live 30 min case, and the
/// same run with `adaptive_timestep = false`, in brackets): shape ra 1.5e-2
/// [3.4e-4], E centred 1.3e-2 [3.4e-4], T_sid 1.0e-2 [2.9e-4], |A|/mu - e
/// 4.7e-3 [4.6e-5]. Splitting the step by the local speed makes the step
/// size depend on the orbital phase, which breaks the symplectic structure a
/// constant step has; the energy and the period then drift by about 1 percent.
/// Fails today against `BOUNDS_E07`.
#[test]
#[ignore = "finding: CFL substepping breaks Kepler's laws at e = 0.7 (see the doc comment)"]
fn kepler_laws_hold_at_eccentricity_0_7_with_one_hour_steps() {
    assert_laws(CFL_SPLIT[0], &BOUNDS_E07);
}

/// FINDING, ignored: the e = 0.9 orbit with one hour steps (substeps down to
/// 0.33 dt at perihelion). Measured over 5 orbits: shape ra 0.44, E centred
/// 0.39, T_sid 0.34, |A|/mu - e 4.1e-2; with `adaptive_timestep = false` the
/// same step gives E centred 1.6e-2 and T 2.3e-2 (the one hour step itself
/// is coarse there, 0.08 rad per step at perihelion), so the substepping
/// costs a factor 25 in energy on top. Fails today against `BOUNDS_E09`.
#[test]
#[ignore = "finding: CFL substepping breaks Kepler's laws at e = 0.9 (see the doc comment)"]
fn kepler_laws_hold_at_eccentricity_0_9_with_one_hour_steps() {
    assert_laws(CFL_SPLIT[1], &BOUNDS_E09);
}

/// The whole sweep, plus the one hour versions of the two large cases with and
/// without CFL substepping, as a table.
#[test]
#[ignore = "measurement table, not a regression -- run with --ignored --nocapture"]
fn diag_orbit_laws_table() {
    for case in CASES.into_iter().chain(CFL_SPLIT) {
        print_report(case, &analyse(case, &run(case)));
    }
    for base in CFL_SPLIT {
        let case = Case {
            adaptive: false,
            ..base
        };
        print_report(case, &analyse(case, &run(case)));
    }
}

/// Signed errors every eighth of an orbit: tells a drift from an oscillation.
#[test]
#[ignore = "measurement table, not a regression -- run with --ignored --nocapture"]
fn diag_orbit_time_series() {
    for case in [CASES[0], CASES[2]] {
        let samples = run(case);
        let mu = mu_grid() as f64;
        let a = case.a_cells();
        let h0 = (mu * a * (1.0 - case.e * case.e)).sqrt();
        let e0 = -mu / (2.0 * a);
        let every = (kepler_period(case) / case.dt as f64 / 8.0) as usize;
        eprintln!("e={}", case.e);
        for s in samples.iter().step_by(every) {
            let r = dot(s.r, s.r).sqrt();
            let energy = 0.5 * dot(s.v, s.v) - mu / r;
            eprintln!(
                "  t={:.3} orbits  h/h0-1={:+.2e}  (E-E0)/|E0|={:+.2e}  r/a={:.5}",
                s.t / kepler_period(case),
                cross(s.r, s.v) / h0 - 1.0,
                (energy - e0) / e0.abs(),
                r / a
            );
        }
    }
}

/// Time-step sweep of the e = 0.5 case and of the two large cases: tells an
/// error that shrinks with dt (launch convention, the order of the map) from
/// one that grows with the step count (the per-step gain of `r x v`).
#[test]
#[ignore = "measurement table, not a regression -- run with --ignored --nocapture"]
fn diag_orbit_laws_vs_dt() {
    for base in [CASES[2], CASES[3], CASES[4]] {
        for divisor in [1.0f32, 2.0, 4.0, 8.0] {
            let case = Case {
                dt: base.dt / divisor,
                ..base
            };
            print_report(case, &analyse(case, &run(case)));
        }
    }
}
