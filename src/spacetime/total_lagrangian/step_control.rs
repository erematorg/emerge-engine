//! Choosing the length of each time step from the error it makes: a step
//! is tried whole and in halves (and in thirds while a contact is active),
//! the difference between the tries estimates its error, and the step is
//! kept if that error is small enough, redone shorter if not. The next
//! step is as long as the error allows.
//!
//! Source: Klapproth, Schiela and Deuflhard, Numer. Math. 119 (2011)
//! 49-81 (ZIB-Report 10-09), sec. 4: the error in the energy norm `||(u,
//! u')||_E^2 = 1/2 ||u'||_M^2 + 1/2 a(u, u)` (eqs. 11-12); without contact
//! the Richardson estimate of the halved step against the extrapolation
//! (eqs. 31-33) and the next step `tau* = (rho TOL / err)^(1/3) tau` (eq.
//! 42); with contact the error model `e tau^2 + X tau^(1/2)` (eqs. 34-35),
//! the third try at `tau / 3`, the combined extrapolation (eqs. 36-38),
//! the estimate (39), `X`'s estimate (p. 26) and the next step as the root
//! of eq. 44.
//!
//! Adaptations:
//! - Each kept step is this engine's step (the total Lagrangian conserving
//!   step with route C contact), not their contact-stabilized Newmark: the
//!   estimate only compares tries, the extrapolations are never kept, so
//!   every kept step keeps the energy exactly. Their `tau^(1/2)` contact
//!   model is proven for their scheme; on this one it was measured (the
//!   velocity's error through a bar's impact falls as `tau^0.4` to
//!   `tau^0.5`, `probe_bar_impact`).
//! - The energy norm is taken on the particles: kinetic from their end
//!   velocities (`controlled_step`'s note), `a(u, u)` as `sum V0 (2 mu |sym dF|^2 + lambda (tr
//!   dF)^2)` from their deformation gradients.
//! - The tolerance is relative: `err <= tol sqrt(E0)`, so the error's
//!   energy per step is at most `tol^2 E0`, with `E0` the scene's
//!   `tolerance_energy` at its start (derived there).
//! - `X(t + tau*) = X(t + tau)` throughout (their assumption inside a
//!   contact interval); their ramp across a switch (fig. 5) and the reuse
//!   of a rejected step's `X` are not built.

use super::*;

/// The energy a scene's step tolerance is relative to (`E0` in `err <= tol
/// sqrt(E0)`): its kinetic and stored energy at the start, plus, for each
/// body, the work gravity does over the body's own extent along it, `m_b
/// |g| L_b`; `bodies` gives each body's mass and the points of its
/// reference configuration (its outline among them).
///
/// Derived: a relative tolerance needs a reference energy, and a scene's
/// accuracy must not depend on where it sits. Kinetic and stored energy
/// are invariant under a translation; gravity's potential `-m g.x` is not:
/// it is defined up to a constant, the origin's choice, so no absolute
/// value of it can enter. What gravity contributes physically is its work
/// between two positions; the one difference fixed by a body alone (a
/// fall's height depends on what lies below it) is its own extent along
/// `g`, the work of a settle or a topple of the body over its own size. A
/// body at rest and unstrained, where the first two terms vanish, still
/// gets a scale. No constant is chosen.
///
/// The sources inside the bodies enter the same way, added by the caller to
/// `kinetic_and_stored`: what they can do over the body's own extent, never their
/// present value, so a body at rest and unstrained without gravity whose
/// muscles will pull still gets a scale. For a muscle fiber, its maximal
/// isometric stress times its reference volume, the work of the fiber's
/// largest force over the body's own length along it (the gravity term's
/// `m |g| L` with the fiber's force for the weight).
///
/// Measured before (`probe_translated_scene_step_sequence`): with the
/// start's total energy, the potential from the grid's corner, the same
/// 4-cell drop moved by 1 m took 30 steps instead of 800 and ended 8 mm
/// apart.
pub fn tolerance_energy<'a>(
    kinetic_and_stored: f64,
    gravity: DVec2,
    bodies: impl IntoIterator<Item = (f64, &'a [DVec2])>,
) -> f64 {
    let g = gravity.length();
    if g == 0.0 {
        return kinetic_and_stored;
    }
    let along = gravity / g;
    let works = bodies.into_iter().map(|(mass, points)| {
        let (low, high) = points
            .iter()
            .map(|x| along.dot(*x))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), d| {
                (l.min(d), h.max(d))
            });
        if high >= low {
            mass * g * (high - low)
        } else {
            0.0
        }
    });
    // `EMERGE_PROBE_TOL_ENERGY_PER_BODY`: the smallest body's work instead of their sum, so
    // a scene of identical bodies started at rest gets one body's scale.
    #[cfg(all(test, feature = "experimental"))]
    if std::env::var_os("EMERGE_PROBE_TOL_ENERGY_PER_BODY").is_some() {
        let least = works.fold(f64::INFINITY, f64::min);
        println!("knob active: tolerance energy of the smallest body, {least:e}");
        return kinetic_and_stored + least;
    }
    kinetic_and_stored + works.sum::<f64>()
}

/// Whether `EMERGE_PROBE_ERROR_SPLIT` is set (read once): the controller's
/// error split probe (`controlled_step`). A probe knob, in test builds
/// only.
#[cfg(all(test, feature = "experimental"))]
fn error_split() -> bool {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("EMERGE_PROBE_ERROR_SPLIT").is_some())
}

/// The controller's settings: `tolerance` relative to the square root of
/// the scene's `tolerance_energy`, `safety` their `rho`, `growth` the largest ratio of one step to
/// the last, `largest` the longest step (s).
/// Source: Klapproth, Schiela and Deuflhard 2011, Table 2 (`rho` 0.9,
/// growth 10).
#[derive(Clone, Copy, Debug)]
pub struct StepControl {
    pub tolerance: f64,
    pub safety: f64,
    pub growth: f64,
    pub largest: f64,
    /// The three tries' substep counts: their `(1, 2, 3)`, or an even
    /// sequence `(2, 4, 6)`. The midpoint rule's error expansions differ
    /// for even and odd step counts, so extrapolation uses even sequences.
    /// Source: Exl, Mauser, Schrefl and Suess, arXiv 1703.02479, sec. 3
    /// (after Gragg 1965). Adaptation: KSD's eqs. 32-38 recomputed for
    /// these ratios.
    pub substeps: [usize; 3],
    /// Which estimate the tries feed (`Estimator`).
    pub estimator: Estimator,
}

impl StepControl {
    /// Klapproth, Schiela and Deuflhard's values (their Table 2) and their
    /// three tries, at this tolerance and longest step.
    pub fn klapproth(tolerance: f64, largest: f64, estimator: Estimator) -> Self {
        Self {
            tolerance,
            safety: 0.9,
            growth: 10.0,
            largest,
            substeps: KLAPPROTH_SUBSTEPS,
            estimator,
        }
    }
}

/// The kinetic energy of the tries' difference in the held rows'
/// velocity space (`controlled_step`'s split): `1/2 (G dv)^T S^-1 (G dv)`,
/// `S = G M_c^-1 G^T`, `G` the normal rows of the conditions held at the
/// step's start or at either try's end (one row per held condition, the
/// step's own shares on the grid unknowns), `dv` the halves' end velocity
/// less the whole try's, read at the contact points (they carry the field's
/// velocity), `M_c` the consistent mass of the particles. Zero with no held
/// condition; infinite when `S` is not positive definite (two held rows
/// dependent), for the caller to take the whole kinetic difference.
fn held_rows_energy(
    (start, whole, halves): (&State, &State, &State),
    (mass, epsilon): (&[f64], f64),
) -> f64 {
    #[cfg(all(test, feature = "experimental"))]
    hooks::set_rows_split([0.0; 5]);
    let Some(cache) = halves.cache.as_ref() else {
        return 0.0;
    };
    let grid = &cache.grid;
    // Each held condition with the planes its own state's step indexed.
    let mut held: Vec<(&Contact, &[Plane])> = Vec::new();
    for state in [start, whole, halves] {
        if let Some(c) = state.cache.as_ref() {
            for contact in &c.contacts {
                if contact.multiplier > 0.0 && !held.iter().any(|h| h.0.key == contact.key) {
                    held.push((contact, &c.planes));
                }
            }
        }
    }
    if held.is_empty() {
        return 0.0;
    }
    let zeros = vec![0.0; grid.len];
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(held.len());
    let mut moved: Vec<f64> = Vec::with_capacity(held.len());
    for &(c, planes) in &held {
        let (_, shares) = contact_geometry(grid, &start.x, planes, &zeros, c);
        let mut row = vec![0.0; grid.len];
        let mut rate = 0.0;
        for share in &shares {
            for &(r, w) in &share.spread {
                if w == 0.0 {
                    continue;
                }
                rate += share.weight * w * share.normal.dot(halves.v[r] - whole.v[r]);
                for a in 0..2 {
                    let coefficient = share.weight * w * share.normal[a];
                    if coefficient != 0.0 {
                        grid.visit(r, a, |k, n, _| row[k] += coefficient * n);
                    }
                }
            }
        }
        rows.push(row);
        moved.push(rate);
    }
    // The halves' solve factored this grid's mass band already
    // (`Factors::mass`, `grid.mass_band(mass, epsilon)`): the same band
    // when `epsilon` is exactly zero, rebuilt otherwise. The cache's grid
    // and masses are fixed for its life, and a change of bodies builds a
    // new cache (`Simulation::build_total_lagrangian_state`, `cache: None`).
    let rebuilt;
    let band = match cache.factors.mass.as_ref() {
        Some(kept) if epsilon.to_bits() == 0 => kept,
        _ => {
            rebuilt = grid.mass_band(mass, 0.0);
            &rebuilt
        }
    };
    let solved: Vec<Vec<f64>> = rows.iter().map(|row| band.solve(row)).collect();
    // `EMERGE_PROBE_MASS_CHECK`: the kept band's solves against a band
    // built fresh, bit for bit.
    #[cfg(all(test, feature = "experimental"))]
    if std::env::var_os("EMERGE_PROBE_MASS_CHECK").is_some() {
        let fresh = grid.mass_band(mass, 0.0);
        for (row, kept) in rows.iter().zip(&solved) {
            let again = fresh.solve(row);
            assert!(
                again
                    .iter()
                    .zip(kept)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "the kept mass band differs from a fresh one"
            );
        }
    }
    let m = rows.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    // The split (`hooks::set_rows_split`), a measurement: each subset's own
    // energy `1/2 r^T S_sub^-1 r` on its rows, the held-through ones (held at
    // the start and at both tries' ends) and the rest, and the held-through
    // rows' start rates' energy times four.
    #[cfg(all(test, feature = "experimental"))]
    {
        let held_in = |state: &State, c: &Contact| {
            state.cache.as_ref().is_some_and(|cache| {
                cache
                    .contacts
                    .iter()
                    .any(|k| k.key == c.key && k.multiplier > 0.0)
            })
        };
        let through: Vec<bool> = held
            .iter()
            .map(|&(c, _)| [start, whole, halves].iter().all(|state| held_in(state, c)))
            .collect();
        // The others' classes: held at the start and not at some end
        // (released); not held at the start, with the start gap at or below
        // zero (the rows' list and the start-gap status disagree) or above
        // it (a true admission).
        let at_start: Vec<bool> = held.iter().map(|&(c, _)| held_in(start, c)).collect();
        let start_gap: Vec<f64> = held
            .iter()
            .map(|&(c, planes)| contact_geometry(grid, &start.x, planes, &zeros, c).0)
            .collect();
        let start_rates: Vec<f64> = held
            .iter()
            .map(|&(c, planes)| {
                let (_, shares) = contact_geometry(grid, &start.x, planes, &zeros, c);
                shares
                    .iter()
                    .map(|s| {
                        s.spread
                            .iter()
                            .map(|&(r, w)| s.weight * w * s.normal.dot(start.v[r]))
                            .sum::<f64>()
                    })
                    .sum()
            })
            .collect();
        let energy = |pick: &dyn Fn(usize) -> bool, rates: &[f64]| -> f64 {
            let picked: Vec<usize> = (0..m).filter(|&i| pick(i)).collect();
            let k = picked.len();
            if k == 0 {
                return 0.0;
            }
            let mut a = vec![0.0; k * k];
            for (x, &i) in picked.iter().enumerate() {
                for (y, &j) in picked.iter().enumerate() {
                    a[x * k + y] = 0.5 * (dot(&rows[i], &solved[j]) + dot(&rows[j], &solved[i]));
                }
            }
            let b: Vec<f64> = picked.iter().map(|&i| rates[i]).collect();
            match crate::tensor_algebra::dense::cholesky(&a, k) {
                Some(l) => {
                    let x = crate::tensor_algebra::dense::cholesky_solve(&l, &b, k);
                    0.5 * b.iter().zip(&x).map(|(p, q)| p * q).sum::<f64>()
                }
                None => f64::INFINITY,
            }
        };
        hooks::set_rows_split([
            energy(&|i| through[i], &moved),
            energy(&|i| !through[i] && at_start[i], &moved),
            energy(&|i| !at_start[i] && start_gap[i] <= 0.0, &moved),
            energy(&|i| !at_start[i] && start_gap[i] > 0.0, &moved),
            4.0 * energy(&|i| through[i], &start_rates),
        ]);
    }
    // The projection's checks (`hooks::set_rows_check`): the particles'
    // kinetic sum of the difference against `1/2 dv_g^T M_c dv_g`, `dv_g`
    // its `M_c` projection on the grid, and the rows' rates read at the
    // contact points against `G dv_g`.
    #[cfg(all(test, feature = "experimental"))]
    let checks = hooks::rows_check_on().then(|| {
        let mut rhs = vec![0.0; grid.len];
        let mut particles = 0.0;
        for (p, (&m, (end, whole_end))) in
            mass.iter().zip(halves.v.iter().zip(&whole.v)).enumerate()
        {
            let dv = *end - *whole_end;
            particles += 0.5 * m * dv.length_squared();
            for a in 0..2 {
                grid.visit(p, a, |k, w, _| rhs[k] += m * w * dv[a]);
            }
        }
        let dv_g = band.solve(&rhs);
        let on_grid = 0.5 * dot(&dv_g, &rhs);
        // The difference's size against the round-off of the start's
        // velocities (`q = |dv|_M / (eps |v_start|_M)`), printed for the
        // tries whose kinetic gap is above round-off.
        let start_kinetic: f64 = mass
            .iter()
            .zip(&start.v)
            .map(|(&m, v)| 0.5 * m * v.length_squared())
            .sum();
        let gap = (particles - on_grid).abs() / particles.max(f64::MIN_POSITIVE);
        if gap > 1e-10 {
            let q = (particles / start_kinetic.max(f64::MIN_POSITIVE)).sqrt() / f64::EPSILON;
            println!(
                "rows check large gap: kinetic gap {gap:.3e}, q {q:.3e}, gap q^2 {:.3e}",
                gap * q * q
            );
        }
        let largest = moved
            .iter()
            .fold(0.0f64, |l, r| l.max(r.abs()))
            .max(f64::MIN_POSITIVE);
        let rate_gap = rows
            .iter()
            .zip(&moved)
            .map(|(row, r)| (r - dot(row, &dv_g)).abs())
            .fold(0.0, f64::max)
            / largest;
        (
            particles,
            (particles - on_grid).abs() / particles.max(f64::MIN_POSITIVE),
            rate_gap,
        )
    });
    let mut s = vec![0.0; m * m];
    for a in 0..m {
        for b in 0..m {
            s[a * m + b] = 0.5 * (dot(&rows[a], &solved[b]) + dot(&rows[b], &solved[a]));
        }
    }
    // Cholesky of `S`, then `z = L^-1 G dv`, `E_rows = 1/2 |z|^2`.
    let mut l = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| l[i * m + k] * l[j * m + k]).sum();
            if i == j {
                let d = s[i * m + i] - sum;
                if d <= 0.0 || !d.is_finite() {
                    #[cfg(all(test, feature = "experimental"))]
                    if let Some((_, kinetic_gap, rate_gap)) = checks {
                        hooks::record_rows_check(f64::NAN, kinetic_gap, rate_gap, true);
                    }
                    return f64::INFINITY;
                }
                l[i * m + i] = d.sqrt();
            } else {
                l[i * m + j] = (s[i * m + j] - sum) / l[j * m + j];
            }
        }
    }
    let mut z = vec![0.0; m];
    for i in 0..m {
        let sum: f64 = (0..i).map(|k| l[i * m + k] * z[k]).sum();
        z[i] = (moved[i] - sum) / l[i * m + i];
    }
    let energy = 0.5 * z.iter().map(|v| v * v).sum::<f64>();
    #[cfg(all(test, feature = "experimental"))]
    if let Some((kinetic, kinetic_gap, rate_gap)) = checks {
        hooks::record_rows_check(
            energy / kinetic.max(f64::MIN_POSITIVE),
            kinetic_gap,
            rate_gap,
            false,
        );
    }
    energy
}

/// The positive root `u` of `a u + b u^k = 1`, `a, b >= 0` not both zero,
/// `k > 1` (`controlled_step`'s proposal). The left side is increasing and
/// convex in `u`, and each term alone reaches 1 no earlier than the sum, so
/// the least of the two one-term roots lies at or right of the root; Newton's
/// method from there decreases monotonically to it (Fourier's condition:
/// `f(u0) f''(u0) >= 0` on an increasing convex `f`; Ostrowski, Solution of
/// Equations and Systems of Equations, 1966, ch. 7), and stops when an
/// iterate no longer decreases, the root to round-off.
fn summed_order_step(a: f64, b: f64, k: f64) -> f64 {
    let one_term = |c: f64, power: f64| {
        if c > 0.0 {
            c.powf(-1.0 / power)
        } else {
            f64::INFINITY
        }
    };
    let mut u = one_term(a, 1.0).min(one_term(b, k));
    if !u.is_finite() {
        return f64::INFINITY;
    }
    loop {
        let value = a * u + b * u.powf(k) - 1.0;
        let slope = a + b * k * u.powf(k - 1.0);
        let next = u - value / slope;
        if next.partial_cmp(&u) != Some(std::cmp::Ordering::Less) {
            return u;
        }
        u = next;
    }
}

/// The try lengths of Klapproth, Schiela and Deuflhard's estimate: the whole
/// step, its halves and its thirds (`StepControl::substeps`).
pub(crate) const KLAPPROTH_SUBSTEPS: [usize; 3] = [1, 2, 3];

/// The error estimate a controlled step uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Estimator {
    /// Klapproth, Schiela and Deuflhard's, with the `tau^(1/2)` contact
    /// term (this file's head).
    Klapproth,
    /// Acary's for the Moreau-Jean scheme: a step and its halves; on a step
    /// where a point reaches a wall (free at its start, beyond at its end
    /// in either try) the positions' difference alone at order 0, else the
    /// standard estimate at order 2.
    /// Source: Acary, INRIA RR-7151 (2010), sec. 5.2-5.3, eqs. 63-70 (his
    /// test values: step ratio within 0.5 and 5, alpha 1). He calls it
    /// heuristic, "only justified in several examples", and notes that
    /// "an adaptive time-step strategy is not very efficient on low-order
    /// time-stepping schemes". Adaptations: the energy norm against `rho
    /// tol sqrt(E0)` in place of his weighted norm (eq. 65), its elastic
    /// part as the positions' error; reaching detected against the planes
    /// only.
    Acary,
}

/// A try that failed at the estimator's floor (`controlled_step`): its
/// solve did not converge or its contact passes did not settle, and no
/// shorter step is left. The step stops there, reported, instead of keeping
/// a state that does not solve the step's equations.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stall {
    /// The step's length (s), at the floor.
    pub dt: f64,
    /// The failed try's pieces, and the first failed piece (from 0).
    pub pieces: usize,
    pub piece: usize,
    /// That piece's contact passes, Newton iterations and contacts.
    pub passes: u32,
    pub newton: u32,
    pub contacts: usize,
}

/// The first piece that failed among `tries`, each a try's reports.
fn stall(dt: f64, tries: &[&[StepReport]]) -> Stall {
    tries
        .iter()
        .flat_map(|reports| {
            reports
                .iter()
                .enumerate()
                .map(|(piece, r)| (reports.len(), piece, r))
        })
        .find(|(_, _, r)| !r.converged && !r.stagnated)
        .map_or(
            Stall {
                dt,
                ..Stall::default()
            },
            |(pieces, piece, r)| Stall {
                dt,
                pieces,
                piece,
                passes: r.passes,
                newton: r.newton,
                contacts: r.contacts,
            },
        )
}

/// What one controlled step did: the time it covered, the substeps kept
/// (their reports, `dt / substeps` each), how many tries were rejected,
/// how many steps were solved in all, its error over the tolerance's
/// scale, whether a contact was active, and the next step's length.
pub struct ControlledStep {
    pub dt: f64,
    pub kept: Vec<StepReport>,
    pub rejected: u32,
    pub solves: u32,
    pub error: f64,
    pub contact: bool,
    pub next: f64,
    /// The step was taken at the estimator's validity floor without
    /// meeting the tolerance (`controlled_step`): a failure of the
    /// estimator, not an accuracy reached.
    pub at_floor: bool,
    /// The error's kinetic and elastic parts, over the start's norm.
    pub error_parts: (f64, f64),
    /// Of the rejected tries, those rejected because Newton did not
    /// converge (the others were over the tolerance).
    pub unconverged: u32,
    /// Kept tries whose Newton stagnated (`StepReport::stagnated`): a
    /// reported failure, not halved, as a shorter step does not lower the
    /// residual's noise.
    pub stagnated: u32,
    /// Whether the kept step was one where a point reached a wall
    /// (Acary's order-0 estimate).
    pub reaching: bool,
    /// Whether the kept step broke its energy identity, kept only because it
    /// is at the estimator's floor (`ledger_guard`).
    #[cfg(all(test, feature = "experimental"))]
    pub ledger_breaches: u32,
    /// Every try's time by part, the rejected ones' included, and the
    /// controller's own (`Timing::controller`).
    pub timing: Timing,
    /// The step stopped on a gap of the model, not taken (`dt` 0, nothing
    /// kept): a fully broken zone crushed through zero volume
    /// (`StepReport::broken_inverted`). Crack faces carrying contact is the
    /// physical answer, not built; until then the body stops, reported,
    /// instead of halving its step to the floor (no shorter step cures it).
    pub model_gap: bool,
    /// A try failed at the floor (`Stall`): nothing kept, `dt` 0.
    pub stall: Option<Stall>,
}

impl ControlledStep {
    /// A step that keeps nothing: stopped on a stall, else on a model gap.
    fn stopped(
        timing: Timing,
        (rejected, unconverged, solves): (u32, u32, u32),
        next: f64,
        stall: Option<Stall>,
    ) -> Self {
        ControlledStep {
            timing,
            dt: 0.0,
            kept: Vec::new(),
            rejected,
            solves,
            error: 0.0,
            contact: false,
            next,
            at_floor: stall.is_some(),
            error_parts: (0.0, 0.0),
            unconverged,
            stagnated: 0,
            reaching: false,
            model_gap: stall.is_none(),
            stall,
            #[cfg(all(test, feature = "experimental"))]
            ledger_breaches: 0,
        }
    }
}

/// A state's kinetic, stored and potential energy, as the frame's ledger
/// counts them.
#[cfg(all(test, feature = "experimental"))]
fn energy_parts(
    s: &State,
    (mass, v0, gravity): (&[f64], &[f64], DVec2),
) -> super::ledger_guard::EnergyParts {
    (0..s.x.len()).fold((0.0, 0.0, 0.0), |e, p| {
        (
            e.0 + 0.5 * mass[p] * s.v[p].length_squared(),
            e.1 + v0[p] * s.solids[p].energy(s.f[p]),
            e.2 + mass[p] * gravity.dot(s.x[p]),
        )
    })
}

/// The particles' state a try changes.
#[derive(Clone)]
struct State {
    x: Vec<DVec2>,
    v: Vec<DVec2>,
    f: Vec<DMat2>,
    /// The solids, their plastic states advanced by each kept step.
    solids: Vec<Elastic>,
    cache: Option<LagrangianCache>,
}

/// A try's outcome: its end state, its pieces' reports, whether it met a
/// contact.
type Try = (State, Vec<StepReport>, bool);

/// A halves try's first piece as it ran (`kept_half`): its end state, its
/// report without its timing, its contact flag, its factor selections.
type KeptHalf = (State, StepReport, bool, Vec<super::solve::Selection>);

/// Each damaged particle's drive at a piece's end state `f1`
/// (`damage::particle_drive`): `(a, c)`, the degradable energy there
/// (`Elastic::degradable_energy`, the branches excluded, `Damage`: the stored
/// energy the damage's error misallocates), and how many particles sit at the drive's
/// sign tie (undamaged mean Biot stress exactly 0 with stored energy).
fn damage_drives(
    solids: &[Elastic],
    f1: &[DMat2],
    v0: &[f64],
    laws: &[crate::matter::materials::solid::phase_field::DruckerPragerDrive],
) -> (super::damage::Drives, Vec<f64>, u32) {
    use crate::matter::materials::solid::phase_field::{
        biot_invariants, plane_strain_biot_principal,
    };
    let n = solids.len();
    let mut drives = super::damage::Drives {
        a: vec![0.0; n],
        c: vec![0.0; n],
        c_size: vec![0.0; n],
    };
    let (mut w_end, mut ties) = (vec![0.0; n], 0);
    for p in 0..n {
        if solids[p].damage.is_none() || v0[p] <= 0.0 {
            continue;
        }
        let (lambda, mu) = solids[p].lame();
        let w = solids[p].law_energy(f1[p]);
        w_end[p] = solids[p].degradable_energy(f1[p]);
        let t = plane_strain_biot_principal(f1[p].transpose() * f1[p], lambda, mu);
        if biot_invariants(t).0 == 0.0 && w > 0.0 {
            ties += 1;
        }
        (drives.a[p], drives.c[p]) = super::damage::particle_drive(w, t, &laws[p]);
        drives.c_size[p] = super::damage::drive_size(t, &laws[p]);
    }
    (drives, w_end, ties)
}

/// `a s + b t`, the states' linear combination (positions, velocities and
/// deformation gradients alike; the cache is not combined).
fn combine(a: f64, s: &State, b: f64, t: &State) -> State {
    State {
        x: s.x.iter().zip(&t.x).map(|(p, q)| a * *p + b * *q).collect(),
        v: s.v.iter().zip(&t.v).map(|(p, q)| a * *p + b * *q).collect(),
        f: s.f.iter().zip(&t.f).map(|(p, q)| a * *p + b * *q).collect(),
        solids: s.solids.clone(),
        cache: None,
    }
}

/// A rejected pair's band factors kept in the step's cache (`Factors::
/// absorb`), so the next try, which starts from it, reuses them instead of
/// building its own again.
/// The shadow check of a reused half (`kept_half`): whether a kept try and
/// the same try run again agree bit for bit on what the step carries
/// forward (positions, velocities, deformation gradients, the solids'
/// states, the cache's heat, contacts, per-particle contact energy and
/// planes, the multipliers' responses, the reports without their timings,
/// the contact flag), and separately whether their Jacobian factors hold
/// the same systems.
#[cfg(all(test, feature = "experimental"))]
fn same_try(kept: &Try, ran: &Try) -> (bool, bool) {
    let bits2 = |a: &[DVec2], b: &[DVec2]| {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(p, q)| p.x.to_bits() == q.x.to_bits() && p.y.to_bits() == q.y.to_bits())
    };
    let bitsm = |a: &[DMat2], b: &[DMat2]| {
        a.len() == b.len()
            && a.iter().zip(b).all(|(p, q)| {
                p.to_cols_array()
                    .iter()
                    .zip(q.to_cols_array())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            })
    };
    let report = |r: &StepReport| {
        let mut r = *r;
        r.timing = Timing::default();
        r.phases = [0.0; 5];
        r.trace_id = 0;
        format!("{r:?}")
    };
    let (a, b) = (&kept.0, &ran.0);
    let caches = match (&a.cache, &b.cache) {
        (Some(p), Some(q)) => {
            p.heat.len() == q.heat.len()
                && p.heat
                    .iter()
                    .zip(&q.heat)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
                && format!("{:?}", p.contacts) == format!("{:?}", q.contacts)
                && format!("{:?}", p.kept) == format!("{:?}", q.kept)
                && format!("{:?}", p.planes) == format!("{:?}", q.planes)
                && format!("{:?}", p.factors.responses) == format!("{:?}", q.factors.responses)
        }
        (None, None) => true,
        _ => false,
    };
    let state = bits2(&a.x, &b.x)
        && bits2(&a.v, &b.v)
        && bitsm(&a.f, &b.f)
        && format!("{:?}", a.solids) == format!("{:?}", b.solids)
        && caches
        && kept.1.len() == ran.1.len()
        && kept
            .1
            .iter()
            .zip(&ran.1)
            .all(|(p, q)| report(p) == report(q))
        && kept.2 == ran.2;
    let factors = match (&a.cache, &b.cache) {
        (Some(p), Some(q)) => {
            p.factors.clock == q.factors.clock
                && p.factors.jacobian.len() == q.factors.jacobian.len()
                && p.factors.jacobian.iter().zip(&q.factors.jacobian).all(
                    |((c, s, band, used), (d, t, other, use_d))| {
                        c.to_bits() == d.to_bits()
                            && s == t
                            && used == use_d
                            && super::solve::same_band(band, other)
                    },
                )
        }
        (None, None) => true,
        _ => false,
    };
    (state, factors)
}

fn keep_factors(start: &mut State, tries: [&State; 2]) {
    if let Some(cache) = start.cache.as_mut() {
        for tried in tries {
            if let Some(other) = tried.cache.as_ref() {
                cache.factors.absorb(&other.factors);
            }
        }
    }
}

/// The floor-collapse candidates' knobs, test
/// builds only: the pieces the pair compares the whole step with
/// (`EMERGE_PROBE_PAIR_PIECES`, 2 by default) and whether differing contact
/// counts between the whole step and its pieces class a pair as switching
/// (`EMERGE_PROBE_SWITCH_BY_CONTACTS`). Elsewhere 2 and no.
#[cfg(all(test, feature = "experimental"))]
fn floor_knobs() -> (usize, bool) {
    let pieces = std::env::var("EMERGE_PROBE_PAIR_PIECES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    (
        pieces,
        std::env::var_os("EMERGE_PROBE_SWITCH_BY_CONTACTS").is_some(),
    )
}

#[cfg(not(all(test, feature = "experimental")))]
fn floor_knobs() -> (usize, bool) {
    (2, false)
}

/// A diagnostic, test builds only, never a default: whether the controller
/// decides without the held rows' part of the pair's estimate
/// (`EMERGE_PROBE_ROWS_OFF`), the rest part kept as it is. The tries it then
/// asks for bound what a contact boundary without inertia (the rows' part
/// gone at its root) could save: the ceiling of that lever, measured before
/// it is proposed. The rows' error is left unchecked meanwhile, so its runs
/// judge cost only, not accuracy.
#[cfg(all(test, feature = "experimental"))]
fn rows_off() -> bool {
    std::env::var_os("EMERGE_PROBE_ROWS_OFF").is_some()
}

#[cfg(not(all(test, feature = "experimental")))]
fn rows_off() -> bool {
    false
}

/// Whether the controller reads eq. 69's per-condition impacting status
/// (`StepReport::impacting`). On by default.
/// Measured: with the impact status read from a held-list (a
/// condition the last step did not hold), resting and sliding contacts after
/// an empty list read as impacting, and the impact status with the impact
/// velocity lengthened a ductile slide (0.17103 m against v0^2 / (2 mu g) =
/// 0.16989 m), doubled the steps of a block at rest and changed a rod's
/// contact time on a tied floor; read from each condition's start gap as
/// Acary's eq. 68 defines it (`report.impacting`), all three pass (slide
/// 0.16982 m). Test builds: `EMERGE_PROBE_CONTACT_RULES_OFF` turns this rule,
/// the persistent hold and the impact velocity off together, for comparison.
#[cfg(all(test, feature = "experimental"))]
fn impact_status() -> bool {
    std::env::var_os("EMERGE_PROBE_CONTACT_RULES_OFF").is_none()
}

#[cfg(not(all(test, feature = "experimental")))]
fn impact_status() -> bool {
    true
}

/// Whether an impacting pair whose tries agree on the impact is judged on
/// velocities too (Acary RR-7151 Prop. 3 case 1). On by default.
/// Measured: with the impact status read from a held-list (a
/// condition the last step did not hold), resting and sliding contacts after
/// an empty list read as impacting, and the impact status with the impact
/// velocity lengthened a ductile slide (0.17103 m against v0^2 / (2 mu g) =
/// 0.16989 m), doubled the steps of a block at rest and changed a rod's
/// contact time on a tied floor; read from each condition's start gap as
/// Acary's eq. 68 defines it (`report.impacting`), all three pass (slide
/// 0.16982 m). Test builds: `EMERGE_PROBE_CONTACT_RULES_OFF` turns this rule,
/// the persistent hold and the impact velocity off together, for comparison.
#[cfg(all(test, feature = "experimental"))]
fn impact_velocity() -> bool {
    std::env::var_os("EMERGE_PROBE_CONTACT_RULES_OFF").is_none()
}

#[cfg(not(all(test, feature = "experimental")))]
fn impact_velocity() -> bool {
    true
}

/// The estimator a path uses, or in test builds the one
/// `EMERGE_PROBE_ESTIMATOR` names (`klapproth`, `acary`): a measurement's
/// knob.
pub(crate) fn estimator_knob(default: Estimator) -> Estimator {
    #[cfg(all(test, feature = "experimental"))]
    match std::env::var("EMERGE_PROBE_ESTIMATOR").as_deref() {
        Ok("klapproth") => return Estimator::Klapproth,
        Ok("acary") => return Estimator::Acary,
        _ => {}
    }
    default
}

/// Whether a controlled step's tries run one after the other on the
/// calling thread, in their written order, rather than at once on the
/// thread pool: with one thread, and in test builds while a probe is armed
/// that records per thread or in call order (`hooks::order_sensitive`,
/// Norton's return record, the push check's print).
#[cfg(all(test, feature = "experimental"))]
fn tries_in_sequence() -> bool {
    rayon::current_num_threads() <= 1
        || tries_in_sequence_knob()
        || hooks::order_sensitive()
        || super::axisymmetric::loaded()
        || crate::matter::materials::solid::j2_hencky::watching_returns()
        || super::solve::push_check()
}

/// The real-time harness's "no C":
/// `EMERGE_PROBE_TRIES_IN_SEQUENCE` set runs a step's tries one after the
/// other at any thread count. Test builds only.
#[cfg(all(test, feature = "experimental"))]
fn tries_in_sequence_knob() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("EMERGE_PROBE_TRIES_IN_SEQUENCE").is_some();
        if on {
            println!("knob active: tries in sequence (no lever C)");
        }
        on
    })
}

#[cfg(not(all(test, feature = "experimental")))]
fn tries_in_sequence() -> bool {
    rayon::current_num_threads() <= 1
}

/// `first`, then `between`, then `second` when `sequential`; otherwise
/// `first` and `second` at once on the thread pool (`rayon::join`), then
/// `between`. Each try owns its state, so either order gives the same
/// values; `between` reads what the probes recorded after the first.
fn tries<A: Send, B: Send, P>(
    sequential: bool,
    first: impl FnOnce() -> A + Send,
    between: impl FnOnce() -> P,
    second: impl FnOnce() -> B + Send,
) -> (A, P, B) {
    if sequential {
        let a = first();
        let p = between();
        (a, p, second())
    } else {
        let (a, b) = rayon::join(first, second);
        (a, between(), b)
    }
}

/// One controlled step of the total Lagrangian contact step from the
/// particles' state, starting with the step `tau` (s) and setting it to
/// the next step's length; `scale` is the start's energy norm, `sqrt(E0)`.
pub fn controlled_step(
    layout: &GridLayout,
    particles: Particles<'_>,
    (reference, solids): (&[DVec2], &mut [Elastic]),
    (gravity, tau): (DVec2, &mut f64),
    (set, penalty, settings): (ContactSet<'_>, &[f64], &ConservingSettings),
    cache: &mut Option<LagrangianCache>,
    (control, scale): (&StepControl, f64),
) -> ControlledStep {
    let Particles { x, v, f, mass, v0 } = particles;
    // A correctness guard: the damage field's nodes are built on the grid of
    // the matter it was enabled on, and a matter change rebuilds the grid
    // (`refresh_matter`) but does not carry the field across (not built:
    // the particles' `d_p` carried, the nodes refit, irreversibility held at
    // the particles). The step stops with a reported model gap instead of
    // reading the old nodes against the new grid.
    if let Some(c) = cache.as_ref()
        && c.damage.is_some()
        && !c.holds_matter(mass, v0)
    {
        return ControlledStep::stopped(Timing::default(), (0, 0, 0), *tau, None);
    }
    // That estimator's points read the plane's stress, with no hoop.
    #[cfg(all(test, feature = "experimental"))]
    assert!(
        layout.revolution.is_none() || control.estimator == Estimator::Acary,
        "the axisymmetric path's controlled step takes Acary's estimator only"
    );
    // The tries' time by part, and their wall time in all (each group of
    // tries run at once, timed around it: their phases leave out the
    // multipliers' responses and the contact passes, which then read as
    // the controller's), the rest the controller's own.
    let controlling = std::time::Instant::now();
    let (mut timing, trying) = (Timing::default(), std::cell::Cell::new(0.0f64));
    let account = |reports: &[StepReport], timing: &mut Timing| {
        for r in reports {
            timing.add(&r.timing);
        }
    };
    let mut start = State {
        x: x.to_vec(),
        v: v.to_vec(),
        f: f.to_vec(),
        solids: solids.to_vec(),
        cache: cache.take(),
    };
    // The kinetic part on the tries' END velocities, the energy norm as
    // KSD write it (eqs. 11-12, `1/2 ||u'||_M^2`). The tries end on
    // different parities of the held points' velocity alternation (route C
    // holds the mean, `u'(n+1) = -u'(n)` at an active point), and that
    // difference is counted as error: it is the held contact's own error
    // (measured: a norm that leaves it out also hides the impact's error).
    let rate = |d: &State, p: usize| d.v[p];
    let kinetic = |d: &State, p: usize| 0.5 * mass[p] * rate(d, p).length_squared();
    // The norm's stored part. On the axisymmetric path the hoop's strain,
    // `dr / R`, is one more diagonal entry of the strain.
    #[cfg(all(test, feature = "experimental"))]
    let hoop = super::axisymmetric::hoop_of(layout, reference);
    let stored = |d: &State, p: usize| -> f64 {
        let g = d.f[p];
        let shear =
            g.x_axis.x.powi(2) + g.y_axis.y.powi(2) + 0.5 * (g.y_axis.x + g.x_axis.y).powi(2);
        let trace = g.x_axis.x + g.y_axis.y;
        #[cfg(all(test, feature = "experimental"))]
        let (shear, trace) = match hoop.as_ref().map(|h| h.radii[p]).filter(|&r| r > 0.0) {
            Some(radius) => {
                let e = d.x[p].x / radius;
                (shear + e * e, trace + e)
            }
            None => (shear, trace),
        };
        let lambda = solids[p].bulk - solids[p].mu;
        0.5 * v0[p] * (2.0 * solids[p].mu * shear + lambda * trace * trace)
    };
    // With per-body scales (`hooks::body_scales`, test builds only, several
    // bodies): the norm the target is compared with becomes `sqrt(E0) max_b
    // err_b / sqrt(E0_b)`, so `norm <= tol sqrt(E0)` holds iff every body's
    // `err_b <= tol sqrt(E0_b)`; a lone
    // body takes the unchanged sum.
    #[cfg(all(test, feature = "experimental"))]
    let per_body = hooks::body_scales().filter(|b| b.1.len() > 1);
    let norm = |d: &State| -> f64 {
        #[cfg(all(test, feature = "experimental"))]
        if let Some(scales) = &per_body {
            let (body_of, e0) = (&scales.0, &scales.1);
            let mut energy = vec![0.0; e0.len()];
            for p in 0..d.x.len() {
                energy[body_of[p]] += kinetic(d, p) + stored(d, p);
            }
            let worst = energy
                .iter()
                .zip(e0.iter())
                .map(|(&e, &s)| (e.max(0.0) / s.max(f64::MIN_POSITIVE)).sqrt())
                .fold(0.0, f64::max);
            return scale * worst;
        }
        let mut energy = 0.0;
        for p in 0..d.x.len() {
            energy += kinetic(d, p);
            energy += stored(d, p);
        }
        energy.max(0.0).sqrt()
    };
    // The norm's two parts.
    let split = |d: &State| -> (f64, f64) {
        let (mut moving, mut elastic) = (0.0, 0.0);
        for p in 0..d.x.len() {
            moving += kinetic(d, p);
            elastic += stored(d, p);
        }
        (moving.max(0.0).sqrt(), elastic.max(0.0).sqrt())
    };
    let mut solves = 0u32;
    // The first of a halves try's two pieces as it ran (its state, its
    // report without its timing, its contact flag): a whole try at that
    // length from the same start computes exactly it (`kept_half`).
    let half_slot: std::sync::Mutex<Option<KeptHalf>> = std::sync::Mutex::new(None);
    // One try: its own copy of the start (state and cache), so tries run
    // at once compute what they compute one after the other. Its solves
    // and wall time are counted by the caller.
    let run = |start: &State, pieces: usize, dt: f64| -> Try {
        let mut s = start.clone();
        let mut reports = Vec::with_capacity(pieces);
        let mut contact = false;
        for piece in 0..pieces {
            let stateful = s.solids.iter().any(Elastic::carries_state);
            let before = if stateful { s.f.clone() } else { Vec::new() };
            #[cfg(all(test, feature = "experimental"))]
            let radially = if stateful && hoop.is_some() {
                s.x.clone()
            } else {
                Vec::new()
            };
            // The driven walls where they are at this piece's start.
            let moved: Vec<Plane> = set
                .planes
                .iter()
                .map(|plane| plane.after(piece as f64 * dt / pieces as f64))
                .collect();
            let set = ContactSet {
                planes: &moved,
                ..set
            };
            // The first of two pieces logs its factor selections
            // (`kept_half`).
            if pieces == 2
                && piece == 0
                && let Some(cache) = s.cache.as_mut()
            {
                cache.factors.log = Some(Vec::new());
            }
            #[cfg(all(test, feature = "experimental"))]
            hooks::set_piece((pieces, piece));
            // The phase-field damage, by alternate minimisation (Bourdin,
            // Francfort and Marigo, J. Elasticity 91 (2008), sec. 8.2.1,
            // Algorithm 1; Larsen, Dolbow and Lopez-Pamies 2024, sec. 2.3): the
            // displacement solved at fixed damage, then the damage at the
            // displacement's end (`damage::step_damage`, from `d0`), and again
            // from the piece's start with that damage. Adapted, declared: a
            // dynamic step instead of their quasi-static one, and stopped not on
            // `|v(p) - v(p-1)| <= delta` but when the damage the displacement
            // used misallocates no more stored energy than Newton's stop admits:
            // `e_d = sum_p V_p W_p(C1) |omega(d_new,p) - omega(d_used,p)| <=
            // admitted_work`. That bound is a priori (Newton's admitted
            // residual times the step's displacements), not the measured
            // residual work, which can sit at round-off. The kept pair is
            // `(C1, d_used)`, whose ledger is exact for any `d_used` in the box
            // (`Damage::fracture_work`). The alternations' cap, the damage
            // solve's failure, or (with `damage_keep_broken` off) an active
            // upper bound refuses the try.
            let damaged = s.cache.as_ref().and_then(|c| c.damage.clone());
            let piece_start = damaged
                .as_ref()
                .map(|_| (s.x.clone(), s.v.clone(), s.f.clone(), s.cache.clone()));
            if let Some(field) = &damaged {
                let grid = &s.cache.as_ref().expect("a damaged body has its cache").grid;
                for (p, solid) in s.solids.iter_mut().enumerate() {
                    if v0[p] > 0.0 {
                        let (d, _) = field.nodes.read(grid, &field.d0, p);
                        solid.damage = Some(Damage { d0: d, d1: d });
                    }
                }
            }
            let mut used = None::<Vec<f64>>;
            let (mut alternations, mut cycles, mut last_error) = (0u32, 0u32, f64::INFINITY);
            let (mut damage_models, mut damage_iterations, mut damage_blocked) = (0usize, 0, 0);
            let (mut damage_kkt, mut damage_unresolved) = (0.0f64, 0usize);
            let mut report = loop {
                let mut report = step_total_lagrangian_contact(
                    layout,
                    Particles {
                        x: &mut s.x,
                        v: &mut s.v,
                        f: &mut s.f,
                        mass,
                        v0,
                    },
                    reference,
                    &s.solids,
                    (dt / pieces as f64, ContactMode::Velocity, gravity),
                    (set, penalty, settings),
                    &mut s.cache,
                );
                let (Some(field), Some(start)) = (&damaged, &piece_start) else {
                    break report;
                };
                alternations += 1;
                if !report.converged {
                    // A shorter step cures an inversion only while the
                    // piece's start has volume (`det F0 > 0`):
                    // the gap is declared when every damaged particle the
                    // failed iterate inverted already starts at zero volume
                    // to round-off, `det F0 <= 2 eps |F0|^2` (the two
                    // products of a 2 x 2 determinant), the shrinking steps
                    // having carried it there.
                    let start_f = &start.2;
                    let inverted: Vec<usize> = (0..s.solids.len())
                        .filter(|&p| {
                            s.solids[p].damage.is_some_and(|d| d.d0 > 0.0)
                                && s.f[p].determinant() <= 0.0
                        })
                        .collect();
                    report.broken_inverted = !inverted.is_empty()
                        && inverted.iter().all(|&p| {
                            let f0 = start_f[p];
                            let size = f0.x_axis.length_squared() + f0.y_axis.length_squared();
                            f0.determinant() <= 2.0 * f64::EPSILON * size
                        });
                    break report;
                }
                let (drives, w_end, ties) = damage_drives(&s.solids, &s.f, v0, &field.drives);
                report.damage_sign_ties = ties;
                let grid = &s.cache.as_ref().expect("stepped").grid;
                let solved = match super::damage::step_damage(
                    (grid, &field.nodes),
                    (v0, &drives),
                    &field.d0,
                    field.crack,
                    (
                        settings.damage_step_tolerance,
                        settings.max_damage_iterations,
                    ),
                ) {
                    Ok(solved) if settings.damage_keep_broken || !solved.bound_active => {
                        damage_models += solved.iterations;
                        damage_kkt = damage_kkt.max(solved.kkt);
                        damage_unresolved += solved.unresolved;
                        damage_iterations += solved.subproblem_iterations;
                        damage_blocked += solved.zero_steps;
                        solved
                    }
                    other => {
                        report.damage_refusals += 1;
                        if matches!(
                            other,
                            Err(super::damage::Refused::Subproblem(
                                super::active_set::Failed::Singular
                            ))
                        ) {
                            report.damage_guard_refusals += 1;
                        }
                        // Refused, not merely unconverged: a solve that
                        // stagnated on its noise does not keep the try.
                        (report.converged, report.stagnated) = (false, false);
                        break report;
                    }
                };
                // The pair's damage error against the damage solved at its end.
                let used_field = used.as_deref().unwrap_or(&field.d0);
                let error: f64 = (0..s.solids.len())
                    .filter(|&p| s.solids[p].damage.is_some() && v0[p] > 0.0)
                    .map(|p| {
                        use crate::matter::materials::solid::phase_field::degradation;
                        let (new, _) = field.nodes.read(grid, &solved.end, p);
                        let (old, _) = field.nodes.read(grid, used_field, p);
                        v0[p] * w_end[p] * (degradation(new).0 - degradation(old).0).abs()
                    })
                    .sum();
                (report.damage_error, report.damage_error_bound) = (error, report.admitted_work);
                if error <= report.admitted_work {
                    break report;
                }
                if error >= last_error {
                    cycles += 1;
                }
                last_error = error;
                if alternations >= settings.max_damage_alternations {
                    report.damage_refusals += 1;
                    (report.converged, report.stagnated) = (false, false);
                    break report;
                }
                for (p, solid) in s.solids.iter_mut().enumerate() {
                    if let Some(damage) = solid.damage.as_mut() {
                        damage.d1 = field.nodes.read(grid, &solved.end, p).0;
                    }
                }
                used = Some(solved.end);
                let (x, v, f, cache) = start;
                (s.x, s.v, s.f, s.cache) = (x.clone(), v.clone(), f.clone(), cache.clone());
            };
            report.damage_alternations = alternations;
            report.damage_cycles = cycles;
            report.damage_models = damage_models;
            report.damage_kkt = damage_kkt;
            report.damage_unresolved = damage_unresolved;
            report.damage_iterations = damage_iterations;
            report.damage_blocked = damage_blocked;
            // The kept damage: the fracture work into each particle's heat,
            // each particle's end its start, the field's end its start; the
            // surface functional's change reported beside it, not booked.
            if let (Some(field), Some(start)) = (&damaged, &piece_start)
                && (report.converged || report.stagnated)
            {
                let end = used.unwrap_or_else(|| field.d0.clone());
                let grid = &s.cache.as_ref().expect("stepped").grid;
                report.crack_energy =
                    super::damage::surface_functional((grid, &field.nodes), v0, &end, field.crack)
                        - super::damage::surface_functional(
                            (grid, &field.nodes),
                            v0,
                            &field.d0,
                            field.crack,
                        );
                let mut made = vec![0.0; s.solids.len()];
                for (p, solid) in s.solids.iter_mut().enumerate() {
                    let Some(damage) = solid.damage else {
                        continue;
                    };
                    if v0[p] > 0.0 {
                        let (w0, w1) = (
                            solid.degradable_energy(start.2[p]),
                            solid.degradable_energy(s.f[p]),
                        );
                        made[p] = v0[p] * damage.fracture_work(w0, w1);
                        report.fracture_work += made[p];
                        if damage.d1 == 1.0 && s.f[p].determinant() < start.2[p].determinant() {
                            report.broken_compressed += 1;
                        }
                    }
                    solid.damage = Some(Damage {
                        d0: damage.d1,
                        d1: damage.d1,
                    });
                }
                if let Some(cache) = s.cache.as_mut() {
                    cache.heat.resize(made.len().max(cache.heat.len()), 0.0);
                    for (h, m) in cache.heat.iter_mut().zip(&made) {
                        *h += m;
                    }
                    if let Some(kept) = cache.damage.as_mut() {
                        kept.d0 = end;
                    }
                }
            }
            // The kept step advances the plastic states (the return map at
            // the step's end) and the relaxation branches (their update), their
            // dissipation into the particles' heat.
            if stateful {
                let heat = s.cache.as_mut().map(|c| &mut c.heat);
                let mut made = vec![0.0; s.solids.len()];
                let (mut plastic, mut relaxation) = (0.0, 0.0);
                for p in 0..s.solids.len() {
                    if !s.solids[p].carries_state() || v0[p] <= 0.0 {
                        continue;
                    }
                    let (c0, c1) = (
                        before[p].transpose() * before[p],
                        s.f[p].transpose() * s.f[p],
                    );
                    #[cfg(all(test, feature = "experimental"))]
                    let committed = match &hoop {
                        Some(hoop) if hoop.radii[p] > 0.0 => {
                            let stretch = |q: DVec2| ((q.x - hoop.axis_x) / hoop.radii[p]).powi(2);
                            s.solids[p].committed_with_stretch(
                                (c0, stretch(radially[p])),
                                (c1, stretch(s.x[p])),
                                dt / pieces as f64,
                            )
                        }
                        _ => s.solids[p].committed(c0, c1, dt / pieces as f64),
                    };
                    #[cfg(not(all(test, feature = "experimental")))]
                    let committed = s.solids[p].committed(c0, c1, dt / pieces as f64);
                    let (next, dissipated, relaxed) =
                        (committed.solid, committed.plastic, committed.relaxed);
                    report.norton_iterations = report.norton_iterations.max(committed.iterations);
                    // Counted only where the flow made more heat than the
                    // step resolves (its residual work, the bound on its
                    // energy error): a body at round-off stress flows at
                    // 1e-50 1/s under a law with no yield, and that is no
                    // flow to report.
                    if v0[p] * committed.plastic > report.residual_work {
                        use crate::matter::materials::solid::j2_hencky::Beyond;
                        match committed.outside {
                            Some(Beyond::Slower) => report.norton_slower += 1,
                            Some(Beyond::Faster) => report.norton_faster += 1,
                            Some(Beyond::Tension) => report.norton_tension += 1,
                            None => {}
                        }
                    }
                    if s.solids[p].is_relaxing() {
                        report.relaxation_strain = report.relaxation_strain.max(relaxed.strain);
                        report.relaxation_beyond += u32::from(relaxed.beyond);
                    }
                    s.solids[p] = next;
                    plastic += v0[p] * dissipated;
                    relaxation += v0[p] * relaxed.heat;
                    made[p] = v0[p] * (dissipated + relaxed.heat);
                }
                (report.plastic, report.relaxation) = (plastic, relaxation);
                if let Some(heat) = heat {
                    heat.resize(made.len().max(heat.len()), 0.0);
                    for (h, m) in heat.iter_mut().zip(&made) {
                        *h += m;
                    }
                }
            }
            contact |= report.push > 0.0 || report.contacts > 0;
            reports.push(report);
            if pieces == 2
                && piece == 0
                && let Some(log) = s.cache.as_mut().and_then(|c| c.factors.log.take())
            {
                let mut first = report;
                first.timing = Timing::default();
                first.phases = [0.0; 5];
                *half_slot.lock().expect("half slot") = Some((s.clone(), first, contact, log));
            }
        }
        (s, reports, contact)
    };
    let clocked =
        |since: std::time::Instant| trying.set(trying.get() + since.elapsed().as_secs_f64());
    // A try run alone on this thread, timed (the estimate's measurements
    // and a third try not started beside the pair).
    let timed = |start: &State, pieces: usize, dt: f64| {
        let since = std::time::Instant::now();
        let out = run(start, pieces, dt);
        clocked(since);
        out
    };
    let target = control.tolerance * scale;
    // The estimator's validity floor: below this step the round-off of the
    // tries' displacements over the step, `4 eps |x| / tau` in the norm's
    // kinetic part, reaches the error the tolerance asks to resolve, so
    // the estimate no longer measures anything (a numerical-validity
    // floor, declared; never a physical one), nor below the time's own
    // resolution `4 eps t`.
    let positions = (0..start.x.len())
        .map(|p| mass[p] * start.x[p].length_squared())
        .sum::<f64>()
        .sqrt();
    // A scene with no energy scale at all (nothing moves, nothing strained,
    // nothing acting) has no error the estimate could resolve at any step:
    // the floor is then the largest step, which such a scene takes.
    let floor = (4.0 * f64::EPSILON * positions / (control.safety * target).max(f64::MIN_POSITIVE))
        .max(4.0 * f64::EPSILON * control.largest)
        .min(control.largest);
    let [k1, k2, k3] = control.substeps.map(|k| k as f64);
    // Eq. 32 for the counts `a < b`: the combination that cancels the
    // `tau^2` term, and the `tau^(1/2)` term it keeps.
    let pair = |a: f64, b: f64| -> (f64, f64, f64) {
        let (ca, cb) = (a * a / (a * a - b * b), -b * b / (a * a - b * b));
        (ca, cb, ca * a.powf(-0.5) + cb * b.powf(-0.5))
    };
    let mut rejected = 0;
    // The damage's refused tries (`StepReport::damage_refusals`, its guard's
    // among them), carried onto the kept step's first report so the frame
    // counts them.
    let (mut damage_refused, mut damage_guarded) = (0u32, 0u32);
    let tally = |reports: &[StepReport], counts: &mut (u32, u32)| {
        for r in reports {
            counts.0 += r.damage_refusals;
            counts.1 += r.damage_guard_refusals;
        }
    };
    let mut unconverged = 0;
    // A point beyond a plane, per particle (the walls' contact status,
    // Acary's `s_k`).
    let beyond = |x: &[DVec2], elapsed: f64| -> Vec<bool> {
        x.iter()
            .map(|q| {
                set.planes
                    .iter()
                    .any(|plane| plane.inward * (q[plane.axis] - plane.after(elapsed).at) < 0.0)
            })
            .collect()
    };
    let start_beyond = beyond(&start.x, 0.0);
    // The pair: the whole step against `pieces` pieces; the order-2
    // estimate's Richardson divisor `pieces^2 - 1` (3 for the halves).
    let (pieces, by_contacts) = floor_knobs();
    let divisor = (pieces * pieces - 1) as f64;
    // The last try refused by its error, `(relative error, step)`, while the
    // next is a retry (`observed_order`, test builds).
    #[cfg(all(test, feature = "experimental"))]
    let mut last_refused: Option<(f64, f64)> = None;
    // A refused pair's first half, keyed by its step's bits: the next
    // whole try, from the same start, is that piece when its step is
    // exactly that one (a refusal halving the step, `0.5 dt`, exact in
    // floating point). Its inputs are the same (the start, the step, the
    // planes at the start, the cache's contacts and multipliers) except
    // the start's Jacobian factors, which absorbed the refused pair's
    // (`keep_factors`); a factor is the preconditioner, and a solve may
    // take a kept one near its own (`Factors::select`), so they can change
    // its iterations. The piece's selections are therefore replayed on the
    // start's factors (`Factors::replay`): taken only when each is the one
    // the piece made, with the same band, and then with the factors the
    // whole try would have left. Otherwise the whole try runs. Measured on
    // the Plasticine window drop's first-touch frame: 280 whole tries of
    // 1263 solves.
    let mut kept_half: Option<(u64, KeptHalf)> = None;
    loop {
        let dt = *tau;
        // The try pair's wall time, for the trace below.
        #[cfg(all(test, feature = "experimental"))]
        let pair_clock = std::time::Instant::now();
        if control.estimator == Estimator::Acary {
            #[cfg(all(test, feature = "experimental"))]
            let returns_before = crate::matter::materials::solid::j2_hencky::returns_seen();
            // A sampled pair's measured error estimate (`estimate`): the
            // whole step's, recorded by its solve (`hooks::want_lobatto`).
            #[cfg(all(test, feature = "experimental"))]
            let sampled = hooks::effectivity_sample();
            #[cfg(all(test, feature = "experimental"))]
            hooks::want_lobatto(sampled.is_some());
            // The whole step and its pieces, at once unless in sequence;
            // the probes' reads after the whole step's solve between them.
            let sequential = tries_in_sequence();
            let since = std::time::Instant::now();
            let reused = kept_half
                .take()
                .filter(|(bits, _)| *bits == dt.to_bits())
                .and_then(|(_, (mut state, report, contact, log))| {
                    let mut factors = start.cache.as_ref()?.factors.clone();
                    let exact = state
                        .cache
                        .as_ref()
                        .is_some_and(|kept| factors.replay(&log, &kept.factors));
                    #[cfg(all(test, feature = "experimental"))]
                    hooks::add_reuse_guard(exact);
                    if !exact {
                        return None;
                    }
                    let kept = state.cache.as_mut()?;
                    kept.factors.jacobian = factors.jacobian;
                    kept.factors.clock = factors.clock;
                    Some((state, vec![report], contact))
                });
            // A probe reading the whole try's own solve (a sampled
            // estimate, the returns watched) runs it.
            // `EMERGE_PROBE_NO_REUSE` runs it always, for the identity check.
            #[cfg(all(test, feature = "experimental"))]
            let reused = reused.filter(|_| {
                sampled.is_none()
                    && !crate::matter::materials::solid::j2_hencky::watching_returns()
                    && !hooks::no_reuse()
            });
            #[cfg(not(all(test, feature = "experimental")))]
            let whole_try = || match reused {
                Some(kept) => kept,
                None => run(&start, 1, dt),
            };
            #[cfg(not(all(test, feature = "experimental")))]
            let halves_try = || run(&start, pieces, dt);
            // Each try's wall time (`hooks::take_try_walls`), test builds.
            #[cfg(all(test, feature = "experimental"))]
            let whole_try = || {
                let clock = std::time::Instant::now();
                let out = match reused {
                    Some(kept) => {
                        // `EMERGE_PROBE_SHADOW_REUSE`: the whole try run as
                        // well, and what the step carries forward compared.
                        if hooks::shadow_reuse() {
                            let ran = run(&start, 1, dt);
                            hooks::record_reuse_check(same_try(&kept, &ran));
                        }
                        hooks::add_reused_try();
                        kept
                    }
                    None => run(&start, 1, dt),
                };
                hooks::add_try_wall(0, clock.elapsed().as_secs_f64());
                out
            };
            #[cfg(all(test, feature = "experimental"))]
            let halves_try = || {
                let clock = std::time::Instant::now();
                let out = run(&start, pieces, dt);
                hooks::add_try_wall(1, clock.elapsed().as_secs_f64());
                out
            };
            #[cfg(all(test, feature = "experimental"))]
            let ((whole, whole_reports, _), (lobatto, returns_whole), (halves, halves_reports, _)) =
                tries(
                    sequential,
                    whole_try,
                    || {
                        (
                            hooks::take_lobatto(),
                            crate::matter::materials::solid::j2_hencky::returns_seen(),
                        )
                    },
                    halves_try,
                );
            #[cfg(not(all(test, feature = "experimental")))]
            let ((whole, whole_reports, _), (), (halves, halves_reports, _)) =
                tries(sequential, whole_try, || {}, halves_try);
            clocked(since);
            let fresh_half = half_slot
                .lock()
                .expect("half slot")
                .take()
                .filter(|_| pieces == 2)
                .map(|kept| ((0.5 * dt).to_bits(), kept));
            solves += 1 + pieces as u32;
            // The pair's returns, whole then halves (`hooks::add_return_split`).
            #[cfg(all(test, feature = "experimental"))]
            let returns = (
                returns_whole - returns_before,
                crate::matter::materials::solid::j2_hencky::returns_seen() - returns_whole,
            );
            account(&whole_reports, &mut timing);
            account(&halves_reports, &mut timing);
            let difference = combine(1.0, &halves, -1.0, &whole);
            let parts = split(&difference);
            // `EMERGE_PROBE_ERROR_SPLIT`, a measurement:
            // the estimate's energy split between the particles' rigid motion
            // as one body (the only motion below the frame rate for a block
            // whose first elastic mode is far above it) and the rest, its
            // deformation's error included; one line per pair of tries.
            #[cfg(all(test, feature = "experimental"))]
            if error_split() {
                let massive = (0..start.x.len()).filter(|&p| mass[p] > 0.0);
                let total: f64 = massive.clone().map(|p| mass[p]).sum();
                let centre = massive.clone().map(|p| mass[p] * start.x[p]).sum::<DVec2>() / total;
                let w = |p: usize| difference.x[p] / dt;
                let drift = massive.clone().map(|p| mass[p] * w(p)).sum::<DVec2>() / total;
                let arm = |p: usize| start.x[p] - centre;
                let inertia: f64 = massive
                    .clone()
                    .map(|p| mass[p] * arm(p).length_squared())
                    .sum();
                let spin = massive
                    .clone()
                    .map(|p| mass[p] * arm(p).perp_dot(w(p) - drift))
                    .sum::<f64>()
                    / inertia.max(f64::MIN_POSITIVE);
                let rigid: f64 = massive
                    .map(|p| 0.5 * mass[p] * (drift + spin * arm(p).perp()).length_squared())
                    .sum();
                let all = parts.0 * parts.0 + parts.1 * parts.1;
                println!(
                    "error split: dt {dt:.3e}, error {:.3e} of the target, energy {all:.3e} (kinetic {:.3e}, strain {:.3e}), rigid share {:.4e}",
                    norm(&difference) / divisor / target.max(f64::MIN_POSITIVE),
                    parts.0 * parts.0,
                    parts.1 * parts.1,
                    rigid / all.max(f64::MIN_POSITIVE)
                );
            }
            // Eqs. 68-70: free at the start, beyond at the end, in either;
            // or, per condition, not held at a piece's start and held at its
            // end in any try (`StepReport::impacting`): held conditions keep
            // their points on the plane, so an impact they take never shows
            // as a point beyond it. Why: Acary sec. 5.2, the velocity error
            // of a step with an impact one try sees and the other does not
            // is O(1) for any dt (Prop. 3 case 2); measured, a block thrown
            // at 3 m/s, its estimate 11.3 targets, all kinetic, at the
            // floor 1.6e-14 s, contacts 4 against 3 and 2 in the halves.
            let reaching = [beyond(&whole.x, dt), beyond(&halves.x, dt)]
                .iter()
                .any(|end| end.iter().zip(&start_beyond).any(|(&e, &s)| e && !s))
                || (impact_status()
                    && whole_reports
                        .iter()
                        .chain(&halves_reports)
                        .any(|r| r.impacting))
                || (by_contacts
                    && halves_reports
                        .iter()
                        .any(|r| r.contacts != whole_reports[0].contacts));
            // The difference's kinetic energy split by subspace: its part in
            // the held rows' velocity space, `E_rows = 1/2 (G dv)^T S^-1 (G dv)`,
            // `S = G M_c^-1 G^T`, and the rest. Why: a held condition anchors
            // each piece at the piece's start (the velocity condition), an
            // offset of up to one piece's travel at the held rows that does not
            // accumulate, Acary RR-7151 Prop. 1 (`e_q = O(h)`, "cannot be
            // improved"); that part of the difference is the halves' error
            // itself (order 0, divisor 1: his eq. 67, Richardson's `2^0 - 1`
            // vanishing), the rest keeps Richardson's divisor (eq. 63). A held
            // row that does not move (a body at rest) has no offset, so its
            // part is zero and the pair keeps the order-2 estimate. On this
            // path the particles' velocities lie in the basis exactly (the grid
            // stays on the reference), so the particles' kinetic sum is `1/2
            // dv^T M_c dv` with `M_c` the consistent mass, and `E_rows` is an
            // `M_c`-orthogonal projection in that same norm: `0 <= E_rows <=
            // E_kin`, no bound imposed. Measured before, divisor 3 on every
            // pair, a Plasticine block landing spinning on a corner against a
            // 64-piece reference: estimate over true error 0.37 (median) on
            // held pairs, 0.32 on switching ones; 14 of 20 accepted held pairs
            // and 14 of 15 switching ones above the target (worst 4.2 and 22.6
            // times). Adaptation, declared: the rows are those held at the
            // step's start or at either try's end (a row held only inside the
            // halves' first piece is not seen); the elastic part keeps divisor
            // 3 everywhere.
            let (kinetic_part, elastic_part) = (parts.0 * parts.0, parts.1 * parts.1);
            let rows_energy =
                match held_rows_energy((&start, &whole, &halves), (mass, settings.epsilon)) {
                    // Two held rows dependent: the whole kinetic difference as
                    // the rows' part (`held_rows_energy`).
                    e if e.is_infinite() => kinetic_part,
                    e => e,
                };
            let rest_part = (kinetic_part - rows_energy).max(0.0) + elastic_part;
            let rows_energy = if rows_off() { 0.0 } else { rows_energy };
            let pair_error = (rows_energy + rest_part / (divisor * divisor)).sqrt();
            // The measurement (`hooks::EffectivityRow`), from the same start
            // and discarded: it decides nothing. Its solves are not counted
            // in the step's (`timed`).
            #[cfg(all(test, feature = "experimental"))]
            if let (Some(halving), Some((dx, df, dv, speeds))) = (sampled, lobatto) {
                let state_of = |dx: Vec<DVec2>, df: Vec<DMat2>, dv: Vec<DVec2>| State {
                    x: dx,
                    v: dv,
                    f: df,
                    solids: start.solids.clone(),
                    cache: None,
                };
                let estimate = state_of(dx, df, dv);
                let (reference, _, _) = timed(&start, 64, dt);
                let whole_off = combine(1.0, &whole, -1.0, &reference);
                let halving_rows = if halving {
                    (0..4)
                        .map(|k| {
                            let h = dt / f64::from(1u32 << k);
                            hooks::want_lobatto(true);
                            let (step, _, _) = timed(&start, 1, h);
                            let guess = hooks::take_lobatto()
                                .map_or(f64::NAN, |(dx, df, dv, _)| norm(&state_of(dx, df, dv)));
                            let (fine, _, _) = timed(&start, 64, h);
                            (h, guess, norm(&combine(1.0, &step, -1.0, &fine)))
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let row = hooks::EffectivityRow {
                    dt,
                    switching: reaching,
                    held: whole_reports.iter().any(|r| r.contacts > 0),
                    speeds,
                    frame: hooks::effectivity_frame(),
                    target,
                    compared: if reaching { parts.1 } else { pair_error },
                    plastic: whole_reports.iter().map(|r| r.plastic).sum(),
                    estimate: norm(&estimate),
                    whole_error: norm(&whole_off),
                    doubling: norm(&difference) / divisor,
                    halves_error: norm(&combine(1.0, &halves, -1.0, &reference)),
                    halving: halving_rows,
                };
                println!("  effectivity: {row:?}");
                hooks::record_effectivity(row);
            }
            // Eq. 67 at order 0 (positions only), else eq. 63 at order 2.
            // On positions only on every try when asked (`position_error`).
            // The reaching pair's contract (`EMERGE_PROBE_REACH_CONTRACT`,
            // test builds, under evaluation): eq. 67's positions-only
            // estimate is Acary's for an impact inside the step, so it is
            // taken only when some point free at the start reaches a plane
            // over the step at its start velocity (`gap + (v - w) n dt < 0`,
            // the velocity condition's own test, no acceleration term), and
            // only when the kept end keeps each free point's contract:
            // - free and not reaching at its start velocity: no deeper than
            //   its allowance beyond the plane (no contact holds it, so it
            //   must not cross);
            // - free and reaching: no deeper than the overshoot its start
            //   velocity alone gives, `-(gap + (v - w) n dt)`, plus its
            //   allowance.
            // A pair breaking it is refused (its error taken as infinite,
            // the step halved); at the estimator's floor it is kept and
            // counted. A reaching pair with no impact at the start velocity
            // takes the order-2 estimate. Why: both tries can cross a plane
            // in the same free flight (no contact candidate, the two ends
            // equal), the positions-only estimate then near zero: measured,
            // a soft block thrown at 3 m/s, its 1/60 s step kept with 43
            // points across the floor and an estimate of 9e-13 of the
            // target, then a floor lock at 1.6e-14 s.
            // Allowance: the free point's form of `contact_allowance`, its
            // relative motion's part (`contact_tolerance |v_n - w| dt`) and
            // the gap's round-off (`8 eps (|x| + |at|)`); a free point is
            // in no solve, so the solve's resolution term does not apply.
            // Adaptation, declared: held or beyond points are left to the
            // contacts that hold them; their sinking past their start is
            // counted, not decided.
            #[cfg(all(test, feature = "experimental"))]
            let contract = (reaching && hooks::reach_contract_on()).then(|| {
                let (mut impact, mut broken, mut sank) = (false, false, 0u64);
                for p in 0..start.x.len() {
                    for plane in set.planes.iter() {
                        let gap = plane.inward * (start.x[p][plane.axis] - plane.at);
                        let rate = plane.inward * (start.v[p][plane.axis] - plane.speed);
                        let end = plane.after(dt).at;
                        let depth = -(plane.inward * (halves.x[p][plane.axis] - end));
                        let allowance = (settings.contact_tolerance * rate.abs() * dt)
                            .max(8.0 * f64::EPSILON * (halves.x[p][plane.axis].abs() + end.abs()));
                        if gap < 0.0 {
                            if depth > -gap + allowance {
                                sank += 1;
                            }
                            continue;
                        }
                        let reached = gap + rate * dt;
                        if reached < 0.0 {
                            impact = true;
                            broken |= depth > -reached + allowance;
                        } else {
                            broken |= depth > allowance;
                        }
                    }
                }
                hooks::add_reach_contract(4, sank);
                (impact, broken)
            });
            #[cfg(all(test, feature = "experimental"))]
            let (reaching_waived, contract_broken) = match contract {
                Some((impact, broken)) => (impact && !broken, broken),
                None => (reaching, false),
            };
            #[cfg(not(all(test, feature = "experimental")))]
            let reaching_waived = reaching;
            #[cfg(all(test, feature = "experimental"))]
            let reaching_or_asked = reaching_waived || super::position_error::on();
            #[cfg(not(all(test, feature = "experimental")))]
            let reaching_or_asked = reaching_waived;
            // On an impacting pair whose tries end holding the same
            // conditions (`StepReport::held_digest`), the impact is forecast
            // alike in both, `I* = I_k`, and the velocity error is O(h)
            // (Acary RR-7151 Prop. 3 case 1): the whole difference is then
            // the estimate, eq. 67's raw difference on velocities as on
            // positions. Only tries that disagree on the impact have an O(1)
            // velocity error (case 2) and keep the positions only. Why:
            // measured, a soft block whose corner touched a wall on nearly
            // every pair, each kept on positions only with its kinetic part
            // up to 8.8 targets, one particle crushed to det F < 0 over a
            // few hundred pairs (`impact_velocity`).
            let agreeing = impact_velocity()
                && whole_reports.last().map(|r| r.held_digest)
                    == halves_reports.last().map(|r| r.held_digest);
            let (error, order) = if reaching_or_asked && agreeing {
                ((parts.0 * parts.0 + parts.1 * parts.1).sqrt(), 0.0)
            } else if reaching_or_asked {
                (parts.1, 0.0)
            } else {
                (pair_error, 2.0)
            };
            // A step longer than a contact between two bodies steps over it:
            // both tries then replace the contact's duration by the step and
            // miss its dissipation alike, an error of order one no difference
            // of the tries can see (the doubling estimate compares two points
            // of the same plateau). So on a step where a body pair starts
            // touching, the step is held to the contact's own time scale,
            // `omega_c h <= 1`, `omega_c = pi / tau`, `tau = 2 L / c_u`: the
            // time a wave takes to cross the shorter body along the pair's
            // line and back (d'Alembert; Doyen, Ern and Piperno 2011 eqs.
            // 26-27 for the equal bars), `c_u` the fastest unrelaxed P-wave
            // speed of the scene's solids. Within that range the step's own
            // error estimate resolves the contact.
            // Adaptation, declared: `omega_c h <= 1` is the range in which
            // the midpoint step's dissipation error expands at second order
            // (its factor lies between cos^2 and sinc^2 of `omega h / 2`),
            // not an accuracy target; `tau` is exact for slender elastic
            // bars and an order-one estimate for stubby bodies; the pair's
            // line joins the two outlines' centroids. Removal criterion: a
            // sharper `tau` (the shorter body's lowest longitudinal mode
            // along the actual contact normal) and a cap on the contact's
            // part of the step only, measured to remove the extra steps the
            // cap costs at fine tolerance (+4 to +11 % on the bars below).
            // Measured: two damped Plasticine blocks (law value 0.252 of the
            // striker's speed kept) gave 0.004 at tolerances 1e-1 and 1e-2
            // without it, the whole impact inside one 1/60 s step, and
            // 0.264, 0.251, 0.252 at 1e-1, 1e-2, 1e-3 with it; two bars at a
            // 5 mm cell (law value 0.177, converged in the cell) gave 0.211
            // at 1e-1 without it and 0.178, 0.176, 0.177 with it.
            let pairs_held = |s: &State| -> Vec<(usize, usize)> {
                s.cache.as_ref().map_or(Vec::new(), |c| {
                    let owner: Vec<usize> = c
                        .traces
                        .iter()
                        .enumerate()
                        .flat_map(|(o, trace)| std::iter::repeat_n(o, trace.functions.len()))
                        .collect();
                    let mut pairs: Vec<(usize, usize)> = c
                        .contacts
                        .iter()
                        .filter(|contact| contact.multiplier > 0.0 && contact.key.0 == 4)
                        .filter_map(|contact| owner.get(contact.key.1).map(|&o| (o, contact.key.2)))
                        .collect();
                    pairs.sort_unstable();
                    pairs.dedup();
                    pairs
                })
            };
            let before = pairs_held(&start);
            let mut arriving: Vec<(usize, usize)> = pairs_held(&whole)
                .into_iter()
                .chain(pairs_held(&halves))
                .filter(|pair| !before.contains(pair))
                .collect();
            arriving.sort_unstable();
            arriving.dedup();
            let contact_scale = if arriving.is_empty() {
                None
            } else {
                let c_u = (0..start.solids.len())
                    .filter(|&p| mass[p] > 0.0 && v0[p] > 0.0)
                    .map(|p| (start.solids[p].unrelaxed_p_modulus() * v0[p] / mass[p]).sqrt())
                    .fold(0.0f64, f64::max);
                let extent = |o: usize, n: DVec2| -> f64 {
                    let along = set.outlines[o].iter().map(|&q| start.x[q].dot(n));
                    let (lo, hi) = along.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), a| {
                        (lo.min(a), hi.max(a))
                    });
                    hi - lo
                };
                let centroid = |o: usize| -> DVec2 {
                    let points = &set.outlines[o];
                    points.iter().map(|&q| start.x[q]).sum::<DVec2>() / points.len().max(1) as f64
                };
                arriving
                    .iter()
                    .filter(|&&(a, b)| a < set.outlines.len() && b < set.outlines.len())
                    .map(|&(a, b)| {
                        let n = (centroid(b) - centroid(a)).normalize_or_zero();
                        let shorter = extent(a, n).min(extent(b, n));
                        2.0 * shorter / c_u.max(f64::MIN_POSITIVE)
                    })
                    .reduce(f64::min)
            };
            let longest = contact_scale.map(|tau| tau / std::f64::consts::PI);
            let error = match longest {
                Some(limit) if dt > limit && dt > floor => f64::INFINITY,
                _ => error,
            };
            // A broken reaching contract refuses the pair (above).
            #[cfg(all(test, feature = "experimental"))]
            let error = if contract_broken {
                f64::INFINITY
            } else {
                error
            };
            let relative = error / (control.safety * target).max(f64::MIN_POSITIVE);
            // The proposal: the step at which the pair's estimate, each part
            // scaled at its own order (Acary RR-7151 sec. 5.3, eqs. 68-70,
            // his variable-order approach), meets `rho target`. With `theta`
            // the next step over this one, the held rows' part at order 0
            // grows like `theta^2` in energy and the rest at the estimate's
            // order like `theta^(2 (order + 1))`, summed as `pair_error`
            // sums them: `E_rows u + (rest / divisor^2) u^(order + 1) =
            // (rho target)^2`, `u = theta^2`. The model passes through the
            // measured estimate at `u = 1`, so a refused try (estimate over
            // `target`, above `rho target`) always gets `theta < 1`. Taking
            // each part's own step against the whole goal and keeping the
            // least does not: two parts each under the goal can sum over the
            // target, and the refused try was then proposed again unchanged
            // (measured: a thrown block landing, 34 000 identical refusals at
            // 1.011 times the target, ratio 1.000). Measured on the corner
            // landing, the estimate's slope against the step within runs of
            // refusals is 1.00 for a release and 0.88 for a held contact: the
            // held rows' error falls like the step. The acceptance test is
            // unchanged.
            let goal = (control.safety * target).max(f64::MIN_POSITIVE);
            // Eqs. 64 and 66.
            let unclamped = if reaching_or_asked || rows_energy <= 0.0 || error.is_infinite() {
                (1.0 / relative.max(f64::MIN_POSITIVE)).powf(1.0 / (order + 1.0))
            } else {
                summed_order_step(
                    rows_energy / (goal * goal),
                    rest_part / (divisor * divisor * goal * goal),
                    order + 1.0,
                )
                .sqrt()
            };
            let ratio = unclamped.clamp(0.5, 5.0);
            // Refused by the contact's scale, the retry takes that scale.
            let next = match longest {
                Some(limit) if dt > limit => limit.max(floor),
                _ => (ratio * dt).clamp(floor, control.largest),
            };
            let at_floor = error > target && dt <= floor;
            #[cfg(all(test, feature = "experimental"))]
            if let Some((impact, broken)) = contract {
                hooks::add_reach_contract(
                    match (broken, at_floor, impact) {
                        (true, false, _) => 0,
                        (true, true, _) => 1,
                        (false, _, true) => 2,
                        (false, _, false) => 3,
                    },
                    1,
                );
            }
            // The held refusals' anatomy (`hooks::anatomy_try`): this try's
            // step, estimate and model parts against the goal; its outcome is
            // attached where the try is classed (`hooks::add_try_class`).
            #[cfg(all(test, feature = "experimental"))]
            {
                let split = hooks::take_rows_split();
                hooks::anatomy_try([
                    dt,
                    error / goal,
                    rows_energy / (goal * goal),
                    rest_part / (divisor * divisor * goal * goal),
                    order,
                    unclamped,
                    f64::from(u8::from(whole_reports.iter().any(|r| r.contacts > 0))),
                    f64::from(u8::from(reaching)),
                    split[0] / (goal * goal),
                    split[1] / (goal * goal),
                    split[2] / (goal * goal),
                    split[3] / (goal * goal),
                    split[4] / (goal * goal),
                ]);
            }
            // `EMERGE_PROBE_REACH_POINTS`, a measurement: on a reaching pair,
            // each point whose beyond status differs between the start and
            // either end, against each plane it ends beyond: its start gap,
            // its start normal velocity relative to the plane, the gap its
            // start velocity reaches over the step (`gap + (v - w) n dt`,
            // no acceleration term), and its depth beyond at each end.
            #[cfg(all(test, feature = "experimental"))]
            if reaching && std::env::var_os("EMERGE_PROBE_REACH_POINTS").is_some() {
                let (end_whole, end_halves) = (beyond(&whole.x, dt), beyond(&halves.x, dt));
                println!(
                    "  reach points: dt {dt:.6e}, error {:.3e} of the target, start beyond {}, whole end {}, halves end {}",
                    error / target.max(f64::MIN_POSITIVE),
                    start_beyond.iter().filter(|&&b| b).count(),
                    end_whole.iter().filter(|&&b| b).count(),
                    end_halves.iter().filter(|&&b| b).count()
                );
                for p in 0..start.x.len() {
                    if start_beyond[p] == end_whole[p] && start_beyond[p] == end_halves[p] {
                        continue;
                    }
                    for plane in set.planes.iter() {
                        let gap = plane.inward * (start.x[p][plane.axis] - plane.at);
                        let rate = plane.inward * (start.v[p][plane.axis] - plane.speed);
                        let depth =
                            |s: &State| -(plane.inward * (s.x[p][plane.axis] - plane.after(dt).at));
                        if depth(&whole) <= 0.0 && depth(&halves) <= 0.0 && gap >= 0.0 {
                            continue;
                        }
                        println!(
                            "    point {p} (mass {:.3e}): start gap {gap:.6e} m, v_n {rate:.6e} m/s, reached gap {:.6e} m, depth whole {:.6e} m, depth halves {:.6e} m, status start/whole/halves {}/{}/{}",
                            mass[p],
                            gap + rate * dt,
                            depth(&whole),
                            depth(&halves),
                            u8::from(start_beyond[p]),
                            u8::from(end_whole[p]),
                            u8::from(end_halves[p])
                        );
                    }
                }
            }
            #[cfg(all(test, feature = "experimental"))]
            hooks::check_deadline();
            #[cfg(all(test, feature = "experimental"))]
            if std::env::var_os("EMERGE_PROBE_CONTROL_TRACE").is_some() || hooks::control_trace() {
                // `EMERGE_PROBE_CONTROL_SWITCH`, a measurement: the points
                // beyond a plane at the start and at each try's end, and each
                // try's contacts per piece.
                let switch = if std::env::var_os("EMERGE_PROBE_CONTROL_SWITCH").is_some() {
                    let count = |b: &[bool]| b.iter().filter(|&&e| e).count();
                    let (end_whole, end_halves) = (beyond(&whole.x, dt), beyond(&halves.x, dt));
                    let differ = end_whole
                        .iter()
                        .zip(&end_halves)
                        .filter(|(a, b)| a != b)
                        .count();
                    let contacts =
                        |r: &[StepReport]| r.iter().map(|r| r.contacts).collect::<Vec<_>>();
                    // The quarter of the massive particles nearest a plane:
                    // their mass-weighted mean inward normal velocity at the
                    // start, at the whole try's end and at the pieces' end
                    // (Studer, Leine, Glocker sec. 8.1: one step `-c_B`, two
                    // `+c_B` at an enduring constraint), and the share of
                    // the kinetic difference they and the normal components
                    // carry.
                    let nearest = |q: DVec2| {
                        set.planes
                            .iter()
                            .map(|plane| (plane.inward * (q[plane.axis] - plane.at), plane))
                            .min_by(|a, b| a.0.total_cmp(&b.0))
                    };
                    let mut order: Vec<usize> =
                        (0..start.x.len()).filter(|&p| mass[p] > 0.0).collect();
                    order.sort_by(|&a, &b| {
                        nearest(start.x[a])
                            .map_or(f64::INFINITY, |n| n.0)
                            .total_cmp(&nearest(start.x[b]).map_or(f64::INFINITY, |n| n.0))
                    });
                    let near: Vec<usize> = order[..order.len().div_ceil(4)].to_vec();
                    let normal = |v: &[DVec2], p: usize| {
                        nearest(start.x[p])
                            .map_or(0.0, |(_, plane)| plane.inward * v[p][plane.axis])
                    };
                    let mean = |v: &[DVec2]| {
                        let m: f64 = near.iter().map(|&p| mass[p]).sum();
                        near.iter().map(|&p| mass[p] * normal(v, p)).sum::<f64>()
                            / m.max(f64::MIN_POSITIVE)
                    };
                    let kinetic = |ps: &mut dyn Iterator<Item = usize>, only_normal: bool| -> f64 {
                        ps.map(|p| {
                            let w = difference.x[p] / dt;
                            let w2 = if only_normal {
                                nearest(start.x[p]).map_or(0.0, |(_, plane)| w[plane.axis].powi(2))
                            } else {
                                w.length_squared()
                            };
                            0.5 * mass[p] * w2
                        })
                        .sum()
                    };
                    let all = kinetic(&mut (0..start.x.len()), false).max(f64::MIN_POSITIVE);
                    // The step-mean difference against an impulse at the
                    // step's start: `(v0 + 3 ve) / 4 - (v0 + ve) / 2 = (ve -
                    // v0) / 4` (pieces minus whole, ve the pieces' end).
                    let (mut measured, mut predicted, mut measured2, mut predicted2, mut weight) =
                        (0.0, 0.0, 0.0, 0.0, 0.0);
                    for &p in &near {
                        let m = mass[p];
                        let (a, b) = (
                            normal(&difference.x, p) / dt,
                            0.25 * (normal(&halves.v, p) - normal(&start.v, p)),
                        );
                        measured += m * a;
                        predicted += m * b;
                        measured2 += m * a * a;
                        predicted2 += m * b * b;
                        weight += m;
                    }
                    let w = weight.max(f64::MIN_POSITIVE);
                    // The parity check: an enduring contact (held in every piece of both
                    // tries), the near-wall mean normal END velocities of
                    // the whole try and the pieces of opposite signs, and
                    // the share of the end-velocity kinetic difference the
                    // near-wall normal components carry.
                    let enduring = whole_reports
                        .iter()
                        .chain(&halves_reports)
                        .all(|r| r.contacts > 0);
                    let alternating = mean(&whole.v) * mean(&halves.v) < 0.0;
                    let end_kinetic = |ps: &mut dyn Iterator<Item = usize>,
                                       only_normal: bool|
                     -> f64 {
                        ps.map(|p| {
                            let dv = difference.v[p];
                            let v2 = if only_normal {
                                nearest(start.x[p]).map_or(0.0, |(_, plane)| dv[plane.axis].powi(2))
                            } else {
                                dv.length_squared()
                            };
                            0.5 * mass[p] * v2
                        })
                        .sum()
                    };
                    let parity = format!(
                        "; parity: enduring {enduring}, alternating {alternating}, end-velocity kinetic share near-wall normal {:.3}, accepted {}",
                        end_kinetic(&mut near.iter().copied(), true)
                            / end_kinetic(&mut (0..start.x.len()), false).max(f64::MIN_POSITIVE),
                        error <= target || at_floor
                    );
                    let step_mean = format!(
                        "; near-wall step-mean difference measured {:+.4e}, predicted dv/4 {:+.4e} m/s, ratio {:.4}, rms ratio {:.4}",
                        measured / w,
                        predicted / w,
                        measured / predicted,
                        (measured2 / predicted2.max(f64::MIN_POSITIVE)).sqrt()
                    );
                    format!(
                        "; beyond: start {}, whole end {}, halves end {}, differing {differ}; contacts whole {:?} halves {:?}; near-wall quarter normal velocity start {:+.4e}, whole {:+.4e}, pieces {:+.4e} m/s; kinetic difference share near the wall {:.3}, in normal components {:.3}",
                        count(&start_beyond),
                        count(&end_whole),
                        count(&end_halves),
                        contacts(&whole_reports),
                        contacts(&halves_reports),
                        mean(&start.v),
                        mean(&whole.v),
                        mean(&halves.v),
                        kinetic(&mut near.iter().copied(), false) / all,
                        kinetic(&mut (0..start.x.len()), true) / all
                    ) + &step_mean
                        + &parity
                } else {
                    String::new()
                };
                println!(
                    "  try dt {dt:.3e}: error {:.3e} of the target (kinetic {:.2e}, elastic {:.2e}), reaching {reaching}, ratio {ratio:.3e}{}{switch}; pair wall {:.3} ms; solves (passes, newton, converged, stagnated, contacts) whole {:?} halves {:?}; Newton exits with no admissible trial {}; min det F start (points with volume) {:.6e} at {} (mass {:.3e}); refusing point (index, det at iterate, det at trial, v0) {:?}; end admissions by plane {:?}, (largest start gap, largest end depth) {:?} m",
                    error / target,
                    parts.0 / target,
                    parts.1 / target,
                    if at_floor {
                        ", at the estimator's floor"
                    } else {
                        ""
                    },
                    1e3 * pair_clock.elapsed().as_secs_f64(),
                    whole_reports
                        .iter()
                        .map(|r| (r.passes, r.newton, r.converged, r.stagnated, r.contacts))
                        .collect::<Vec<_>>(),
                    halves_reports
                        .iter()
                        .map(|r| (r.passes, r.newton, r.converged, r.stagnated, r.contacts))
                        .collect::<Vec<_>>(),
                    hooks::take_inadmissible_exits(),
                    (0..start.f.len())
                        .filter(|&p| v0[p] > 0.0)
                        .map(|p| start.f[p].determinant())
                        .fold(f64::INFINITY, f64::min),
                    (0..start.f.len())
                        .filter(|&p| v0[p] > 0.0)
                        .min_by(|&a, &b| start.f[a]
                            .determinant()
                            .total_cmp(&start.f[b].determinant()))
                        .unwrap_or(0),
                    (0..start.f.len())
                        .filter(|&p| v0[p] > 0.0)
                        .min_by(|&a, &b| start.f[a]
                            .determinant()
                            .total_cmp(&start.f[b].determinant()))
                        .map_or(0.0, |p| mass[p]),
                    hooks::take_inadmissible_point(),
                    hooks::take_end_admissions_by_plane(),
                    hooks::take_end_admission_gaps()
                );
            }
            // A try Newton left unconverged is no solution of the step's
            // equations, and the step keeps the energy exactly only as a
            // solution: it is never kept, the step is halved.
            #[cfg(all(test, feature = "experimental"))]
            let breach = super::ledger_guard::on().then(|| {
                super::ledger_guard::timed(|| {
                    super::ledger_guard::Balance::of(
                        energy_parts(&start, (mass, v0, gravity)),
                        energy_parts(&halves, (mass, v0, gravity)),
                        &halves_reports,
                        start.x.len(),
                    )
                })
            });
            #[cfg(all(test, feature = "experimental"))]
            let breach = breach.filter(super::ledger_guard::Balance::breached);
            #[cfg(all(test, feature = "experimental"))]
            if let Some(balance) = breach {
                super::ledger_guard::report(balance, dt, dt <= floor);
            }
            #[cfg(all(test, feature = "experimental"))]
            let refused = breach.is_some() && dt > floor;
            #[cfg(not(all(test, feature = "experimental")))]
            let refused = false;
            // The whole try is the error estimate's other end: unconverged, it
            // is no solution of the step's equations either, and the
            // difference to it measures the solve's failure, not the step's
            // error. No estimate then, so no acceptance: the step is halved
            // as for unconverged halves. Kept, a whole try at the contact
            // passes' cap (a multiplier 2-cycle on two conditions, traced)
            // was compared against halves that had settled.
            let unestimated = whole_reports.iter().any(|r| !r.converged && !r.stagnated);
            let failed = refused
                || unestimated
                || halves_reports.iter().any(|r| !r.converged && !r.stagnated);
            if failed && dt > floor {
                #[cfg(all(test, feature = "experimental"))]
                hooks::add_return_split(returns.0, returns.1, false);
                #[cfg(all(test, feature = "experimental"))]
                hooks::add_try(reaching, 2);
                #[cfg(all(test, feature = "experimental"))]
                hooks::add_try_class(
                    reaching,
                    whole_reports.iter().any(|r| r.contacts > 0),
                    2,
                    false,
                );
                #[cfg(all(test, feature = "experimental"))]
                {
                    last_refused = None;
                }
                let mut counts = (damage_refused, damage_guarded);
                tally(&whole_reports, &mut counts);
                tally(&halves_reports, &mut counts);
                (damage_refused, damage_guarded) = counts;
                if whole_reports
                    .iter()
                    .chain(&halves_reports)
                    .any(|r| r.broken_inverted)
                {
                    timing.controller = controlling.elapsed().as_secs_f64() - trying.get();
                    // The last accepted state stays: its cache (heat not yet
                    // taken, grid, damage field) goes back to the caller.
                    *cache = start.cache;
                    return ControlledStep::stopped(
                        timing,
                        (rejected, unconverged, solves),
                        dt,
                        None,
                    );
                }
                keep_factors(&mut start, [&whole, &halves]);
                rejected += 1;
                unconverged += 1;
                *tau = (0.5 * dt).max(floor);
                kept_half = fresh_half;
                continue;
            }
            if failed {
                timing.controller = controlling.elapsed().as_secs_f64() - trying.get();
                *cache = start.cache;
                return ControlledStep::stopped(
                    timing,
                    (rejected + 1, unconverged + 1, solves),
                    dt,
                    Some(stall(dt, &[&whole_reports, &halves_reports])),
                );
            }
            if error <= target || at_floor {
                #[cfg(all(test, feature = "experimental"))]
                hooks::add_return_split(returns.0, returns.1, true);
                #[cfg(all(test, feature = "experimental"))]
                hooks::add_try(reaching, 0);
                #[cfg(all(test, feature = "experimental"))]
                hooks::add_try_class(
                    reaching,
                    whole_reports.iter().any(|r| r.contacts > 0),
                    0,
                    at_floor,
                );
                #[cfg(all(test, feature = "experimental"))]
                hooks::add_kept_unconverged(
                    halves_reports
                        .iter()
                        .filter(|r| !r.converged && !r.stagnated)
                        .count(),
                );
                // The kept pairs' contract reading (`hooks::kept_reaching`):
                // the deepest point beyond a wall at the kept end, and whether
                // some point was free at the start and reaching a wall over
                // the step at its start velocity (an impact inside the step).
                #[cfg(all(test, feature = "experimental"))]
                if reaching {
                    let depth = |x: &[DVec2]| {
                        x.iter()
                            .flat_map(|q| {
                                set.planes
                                    .iter()
                                    .map(move |p| -(p.inward * (q[p.axis] - p.after(dt).at)))
                            })
                            .fold(0.0f64, f64::max)
                    };
                    let approaching = start.x.iter().zip(&start.v).any(|(q, w)| {
                        set.planes.iter().any(|p| {
                            let gap = p.inward * (q[p.axis] - p.at);
                            let reach = p.inward * (w[p.axis] - p.speed) * dt;
                            gap > 0.0 && gap + reach < 0.0
                        })
                    });
                    hooks::kept_reaching([
                        dt,
                        depth(&halves.x),
                        parts.0 / target,
                        parts.1 / target,
                        f64::from(u8::from(approaching)),
                        f64::from(u8::from(start_beyond.iter().any(|&b| b))),
                    ]);
                }
                x.copy_from_slice(&halves.x);
                solids.copy_from_slice(&halves.solids);
                v.copy_from_slice(&halves.v);
                f.copy_from_slice(&halves.f);
                *cache = halves.cache;
                if let (Some(kept), Some(other)) = (cache.as_mut(), whole.cache.as_ref()) {
                    kept.factors.absorb(&other.factors);
                }
                *tau = next;
                let contact = halves_reports
                    .iter()
                    .any(|r| r.push > 0.0 || r.contacts > 0);
                let stalled = halves_reports.iter().filter(|r| r.stagnated).count() as u32;
                timing.controller = controlling.elapsed().as_secs_f64() - trying.get();
                #[cfg(all(test, feature = "experimental"))]
                hooks::keep_contact_rows(&halves_reports);
                #[cfg(all(test, feature = "experimental"))]
                hooks::count_responses(
                    timing.responses,
                    halves_reports.iter().map(|r| r.timing.responses).sum(),
                );
                let mut halves_reports = halves_reports;
                if let Some(first) = halves_reports.first_mut() {
                    first.damage_refusals += damage_refused;
                    first.damage_guard_refusals += damage_guarded;
                }
                return ControlledStep {
                    timing,
                    dt,
                    kept: halves_reports,
                    rejected,
                    solves,
                    error: error / scale,
                    contact: contact || reaching,
                    next,
                    at_floor,
                    error_parts: (parts.0 / scale, parts.1 / scale),
                    unconverged,
                    stagnated: stalled,
                    reaching,
                    model_gap: false,
                    stall: None,
                    #[cfg(all(test, feature = "experimental"))]
                    ledger_breaches: u32::from(breach.is_some()),
                };
            }
            #[cfg(all(test, feature = "experimental"))]
            hooks::add_return_split(returns.0, returns.1, false);
            #[cfg(all(test, feature = "experimental"))]
            hooks::add_try(reaching, 1);
            #[cfg(all(test, feature = "experimental"))]
            hooks::add_try_class(
                reaching,
                whole_reports.iter().any(|r| r.contacts > 0),
                1,
                false,
            );
            // A second refusal in a row: the next try from the order the two
            // observed (`observed_order`), when asked.
            #[cfg(all(test, feature = "experimental"))]
            let next = match last_refused.replace((relative, dt)) {
                Some(previous) if super::observed_order::on() => {
                    super::observed_order::ratio(previous, (relative, dt), order + 1.0)
                        .map_or(next, |ratio| (ratio * dt).clamp(floor, control.largest))
                }
                _ => next,
            };
            keep_factors(&mut start, [&whole, &halves]);
            rejected += 1;
            *tau = next.min(dt).max(floor);
            kept_half = fresh_half;
            continue;
        }
        // The pair at once unless in sequence. The third try is needed only
        // when the pair meets a contact; with a thread for it, it starts
        // beside them and is dropped, uncounted, when they do not.
        let sequential = tries_in_sequence();
        let early = !sequential && rayon::current_num_threads() >= 3;
        let since = std::time::Instant::now();
        let first_try = || run(&start, control.substeps[0], dt);
        let (
            (first, first_reports, contact_first),
            (),
            ((second, second_reports, contact_second), early_third),
        ) = tries(
            sequential,
            first_try,
            || {},
            || {
                if early {
                    let (second, third) = rayon::join(
                        || run(&start, control.substeps[1], dt),
                        || run(&start, control.substeps[2], dt),
                    );
                    (second, Some(third))
                } else {
                    (run(&start, control.substeps[1], dt), None)
                }
            },
        );
        clocked(since);
        solves += (control.substeps[0] + control.substeps[1]) as u32;
        account(&first_reports, &mut timing);
        account(&second_reports, &mut timing);
        // The factors the tries built, for the kept one's cache.
        let spare: Vec<Factors> = [&first, &second]
            .iter()
            .filter_map(|s| s.cache.as_ref().map(|c| c.factors.clone()))
            .collect();
        let (c1, c2, beta) = pair(k1, k2);
        let second_two = combine(c1, &first, c2, &second);
        let contact = contact_first || contact_second;
        // Both tries enter every estimate below (eqs. 33, 36-39): either
        // unconverged, there is no estimate (as in the step-doubling branch).
        let unestimated = first_reports
            .iter()
            .chain(&second_reports)
            .any(|r| !r.converged && !r.stagnated);
        let failed_pair = unestimated.then(|| stall(dt, &[&first_reports, &second_reports]));
        let (kept, reports, error, ratio, contact, parts) = if !contact {
            // Eqs. 33 and 42.
            let difference = combine(1.0, &second, -1.0, &second_two);
            let error = norm(&difference);
            let ratio = (control.safety * target / error.max(f64::MIN_POSITIVE)).cbrt();
            let parts = split(&difference);
            (second, second_reports, error, ratio, false, parts)
        } else {
            let (third, third_reports, _) =
                early_third.unwrap_or_else(|| timed(&start, control.substeps[2], dt));
            solves += control.substeps[2] as u32;
            account(&third_reports, &mut timing);
            // Eqs. 36-38: the next pair's extrapolation and the
            // combination that cancels the `tau^(1/2)` term.
            let (d2, d3, alpha) = pair(k2, k3);
            let third_two = combine(d2, &second, d3, &third);
            let best = combine(
                alpha / (alpha - beta),
                &second_two,
                -beta / (alpha - beta),
                &third_two,
            );
            // Eq. 39.
            let difference = combine(1.0, &third, -1.0, &best);
            let error = norm(&difference);
            // X from the same model: the two extrapolations differ by
            // `(beta - alpha) X tau^(1/2)`. Adaptation: this direct form of
            // their p. 26 estimate.
            let x_size = norm(&combine(1.0, &second_two, -1.0, &third_two))
                / ((beta - alpha).abs() * dt.sqrt()).max(f64::MIN_POSITIVE);
            // Eq. 44 for `r = tau* / tau`, by bisection on `ln r`: its left
            // side grows with `r` from 0.
            let low = x_size * (dt / k3).sqrt();
            let side = |r: f64| error * r.powi(3) + low * (r.sqrt() - r.powi(3)).abs();
            let goal = control.safety * target;
            let ratio = if side(control.growth) <= goal {
                control.growth
            } else {
                let (mut a, mut b) = ((floor / dt).min(1.0).ln(), control.growth.ln());
                for _ in 0..80 {
                    let m = 0.5 * (a + b);
                    if side(m.exp()) > goal { b = m } else { a = m }
                }
                a.exp()
            };
            let parts = split(&difference);
            (third, third_reports, error, ratio, true, parts)
        };
        let next = (ratio.min(control.growth) * dt).clamp(floor, control.largest);
        let at_floor = error > target && dt <= floor;
        // `EMERGE_PROBE_CONTROL_SWITCH`, a measurement: the parity check in this branch: an
        // enduring contact (held in every piece of every try), the near-wall
        // quarter's mean normal END velocities of the whole try and the
        // kept pieces of opposite signs, and the share of the kept pieces'
        // end-velocity difference from the whole try that the near-wall
        // normal components carry.
        #[cfg(all(test, feature = "experimental"))]
        if std::env::var_os("EMERGE_PROBE_CONTROL_SWITCH").is_some() {
            let nearest = |q: DVec2| {
                set.planes
                    .iter()
                    .map(|plane| (plane.inward * (q[plane.axis] - plane.at), plane))
                    .min_by(|a, b| a.0.total_cmp(&b.0))
            };
            let mut order: Vec<usize> = (0..start.x.len()).filter(|&p| mass[p] > 0.0).collect();
            order.sort_by(|&a, &b| {
                nearest(start.x[a])
                    .map_or(f64::INFINITY, |n| n.0)
                    .total_cmp(&nearest(start.x[b]).map_or(f64::INFINITY, |n| n.0))
            });
            let near: Vec<usize> = order[..order.len().div_ceil(4)].to_vec();
            let normal = |v: &[DVec2], p: usize| {
                nearest(start.x[p]).map_or(0.0, |(_, plane)| plane.inward * v[p][plane.axis])
            };
            let mean = |v: &[DVec2]| {
                let m: f64 = near.iter().map(|&p| mass[p]).sum();
                near.iter().map(|&p| mass[p] * normal(v, p)).sum::<f64>() / m.max(f64::MIN_POSITIVE)
            };
            let share = {
                let (mut part, mut all) = (0.0, 0.0);
                for (p, &m) in mass.iter().enumerate().take(start.x.len()) {
                    let dv = kept.v[p] - first.v[p];
                    all += 0.5 * m * dv.length_squared();
                    if near.contains(&p) {
                        part += 0.5
                            * m
                            * nearest(start.x[p]).map_or(0.0, |(_, plane)| dv[plane.axis].powi(2));
                    }
                }
                part / all.max(f64::MIN_POSITIVE)
            };
            println!(
                "  ksd parity: contact {contact}, enduring {}, alternating {}, end-velocity kinetic share near-wall normal {share:.3}, accepted {}",
                reports.iter().chain(&first_reports).all(|r| r.contacts > 0),
                mean(&first.v) * mean(&kept.v) < 0.0,
                error <= target || at_floor
            );
        }
        // `EMERGE_PROBE_EFFECTIVITY`, a measurement: the kept try's true
        // error against a 64-piece reference of the same step, in the same
        // norm, beside the estimate; decides nothing.
        #[cfg(all(test, feature = "experimental"))]
        if std::env::var_os("EMERGE_PROBE_EFFECTIVITY").is_some() {
            // Counted in the step's solves, as before the tries ran
            // concurrently.
            let (reference, _, _) = timed(&start, 64, dt);
            solves += 64;
            let truth = norm(&combine(1.0, &kept, -1.0, &reference));
            println!(
                "  ksd effectivity: dt {dt:.6e}, contact {contact}, estimate {error:.6e}, true {truth:.6e}, target {target:.6e}, accepted {}",
                error <= target || at_floor
            );
        }
        #[cfg(all(test, feature = "experimental"))]
        if std::env::var_os("EMERGE_PROBE_CONTROL_TRACE").is_some() || hooks::control_trace() {
            let onset = reports
                .iter()
                .position(|r| r.contacts > 0)
                .map_or("-".to_string(), |k| (k + 1).to_string());
            println!(
                "  try dt {dt:.3e}: error {:.3e} of the target (kinetic {:.2e}, elastic {:.2e}), contact {contact} (first held at substep {onset} of {}), ratio {ratio:.3e}{}",
                error / target,
                parts.0 / target,
                parts.1 / target,
                reports.len(),
                if at_floor {
                    ", at the estimator's floor"
                } else {
                    ""
                }
            );
        }
        // A try Newton left unconverged is no solution (as above).
        #[cfg(all(test, feature = "experimental"))]
        let breach = super::ledger_guard::on().then(|| {
            super::ledger_guard::timed(|| {
                super::ledger_guard::Balance::of(
                    energy_parts(&start, (mass, v0, gravity)),
                    energy_parts(&kept, (mass, v0, gravity)),
                    &reports,
                    start.x.len(),
                )
            })
        });
        #[cfg(all(test, feature = "experimental"))]
        let breach = breach.filter(super::ledger_guard::Balance::breached);
        #[cfg(all(test, feature = "experimental"))]
        if let Some(balance) = breach {
            super::ledger_guard::report(balance, dt, dt <= floor);
        }
        #[cfg(all(test, feature = "experimental"))]
        let refused = breach.is_some();
        #[cfg(not(all(test, feature = "experimental")))]
        let refused = false;
        if (refused || unestimated || reports.iter().any(|r| !r.converged && !r.stagnated))
            && dt > floor
        {
            let mut counts = (damage_refused, damage_guarded);
            tally(&reports, &mut counts);
            (damage_refused, damage_guarded) = counts;
            if reports.iter().any(|r| r.broken_inverted) {
                timing.controller = controlling.elapsed().as_secs_f64() - trying.get();
                // The last accepted state stays (as above).
                *cache = start.cache;
                return ControlledStep::stopped(timing, (rejected, unconverged, solves), dt, None);
            }
            rejected += 1;
            unconverged += 1;
            *tau = (0.5 * dt).max(floor);
            continue;
        }
        let failed = failed_pair.or_else(|| {
            reports
                .iter()
                .any(|r| !r.converged && !r.stagnated)
                .then(|| stall(dt, &[&reports]))
        });
        if let Some(failed) = failed {
            timing.controller = controlling.elapsed().as_secs_f64() - trying.get();
            *cache = start.cache;
            return ControlledStep::stopped(
                timing,
                (rejected + 1, unconverged + 1, solves),
                dt,
                Some(failed),
            );
        }
        if error <= target || at_floor {
            #[cfg(all(test, feature = "experimental"))]
            hooks::add_kept_unconverged(
                reports
                    .iter()
                    .filter(|r| !r.converged && !r.stagnated)
                    .count(),
            );
            x.copy_from_slice(&kept.x);
            solids.copy_from_slice(&kept.solids);
            v.copy_from_slice(&kept.v);
            f.copy_from_slice(&kept.f);
            *cache = kept.cache;
            if let Some(kept) = cache.as_mut() {
                for other in &spare {
                    kept.factors.absorb(other);
                }
            }
            *tau = next;
            let stalled = reports.iter().filter(|r| r.stagnated).count() as u32;
            timing.controller = controlling.elapsed().as_secs_f64() - trying.get();
            #[cfg(all(test, feature = "experimental"))]
            hooks::keep_contact_rows(&reports);
            #[cfg(all(test, feature = "experimental"))]
            hooks::count_responses(
                timing.responses,
                reports.iter().map(|r| r.timing.responses).sum(),
            );
            let mut reports = reports;
            if let Some(first) = reports.first_mut() {
                first.damage_refusals += damage_refused;
                first.damage_guard_refusals += damage_guarded;
            }
            return ControlledStep {
                timing,
                dt,
                kept: reports,
                rejected,
                solves,
                error: error / scale,
                contact,
                next,
                at_floor,
                error_parts: (parts.0 / scale, parts.1 / scale),
                unconverged,
                stagnated: stalled,
                reaching: false,
                model_gap: false,
                stall: None,
                #[cfg(all(test, feature = "experimental"))]
                ledger_breaches: u32::from(breach.is_some()),
            };
        }
        rejected += 1;
        *tau = next.min(0.5 * dt).max(floor);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `tolerance_energy` does not depend on where the body sits, at any
    /// offset, whole cells or not (a whole scene, walls included, moves by
    /// whole cells only: its walls sit at a whole number of cells, so the
    /// scene-level check, `probe_translated_scene_step_sequence` and the
    /// path's translation test, cannot take a fractional one). Bound
    /// derived: each translated coordinate is off by at most `eps/2 |q|`, a
    /// projection on the unit `g` adds at most `2 eps (|q_x| + |q_y|)`, so
    /// each extreme is off by at most `3 eps (|q_x| + |q_y|)`, the extent by
    /// twice that, the energy by `m |g|` times it.
    #[test]
    fn the_tolerance_energy_does_not_depend_on_where_the_body_sits() {
        let outline: Vec<DVec2> = (0..=16)
            .map(|i| DVec2::new(16.0 + 0.5 * i as f64, 6.0))
            .chain((0..=8).map(|j| DVec2::new(24.0, 6.0 + 0.5 * j as f64)))
            .chain((0..=16).map(|i| DVec2::new(24.0 - 0.5 * i as f64, 10.0)))
            .chain((0..=8).map(|j| DVec2::new(16.0, 10.0 - 0.5 * j as f64)))
            .collect();
        let mass = 54.4;
        for gravity in [DVec2::new(0.0, -9.81), DVec2::new(1.7, -9.66)] {
            let at = |offset: DVec2| -> (f64, f64) {
                let moved: Vec<DVec2> = outline.iter().map(|p| *p + offset).collect();
                let reach = moved
                    .iter()
                    .map(|q| q.x.abs() + q.y.abs())
                    .fold(0.0, f64::max);
                (tolerance_energy(1.5, gravity, [(mass, &moved[..])]), reach)
            };
            let (here, _) = at(DVec2::ZERO);
            assert!(here > 1.5, "gravity's work missing");
            for offset in [
                DVec2::new(0.37, 0.61),
                DVec2::new(100.0, 100.0),
                DVec2::new(123.456, -78.9),
                DVec2::new(1000.1, 2000.3),
            ] {
                let (there, reach) = at(offset);
                let bound = mass * gravity.length() * 12.0 * f64::EPSILON * reach;
                assert!(
                    (there - here).abs() <= bound,
                    "offset {offset}: {there} vs {here} (bound {bound:e})"
                );
            }
        }
    }

    /// The proposal's root meets its equation to round-off, and a refused
    /// try whose two parts each fit the goal alone but not summed (the
    /// thrown block's landing: rows 0.263, rest 1.0006 of the goal's
    /// square, order 2) gets a shorter step, not the same one.
    #[test]
    fn the_summed_proposal_shortens_a_refused_try() {
        for (a, b, k) in [
            (0.2626, 1.0006, 3.0),
            (1e-9, 5.0, 3.0),
            (7.0, 1e-12, 3.0),
            (0.5, 0.5, 2.0),
        ] {
            let u = summed_order_step(a, b, k);
            let residual = a * u + b * u.powf(k) - 1.0;
            assert!(
                residual.abs() <= 8.0 * f64::EPSILON,
                "({a}, {b}, {k}): residual {residual:e}"
            );
        }
        let theta = summed_order_step(0.2626, 1.0006, 3.0).sqrt();
        assert!(theta < 1.0, "theta {theta}");
    }
}
