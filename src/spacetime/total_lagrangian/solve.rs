//! One step's nonlinear solve: the residual (inertia, internal force, contact
//! push, weight) and Newton's method with a Jacobian-free GMRES.

use super::*;
use std::time::Instant;

/// The solve's shared counters and clocks, as `std::cell::Cell` but safe to
/// share with the contact responses solved in parallel (a mutex around a
/// copy, uncontended outside them): `get` and `set` as `Cell`'s.
struct Cell<T: Copy>(std::sync::Mutex<T>);

impl<T: Copy> Cell<T> {
    fn new(value: T) -> Self {
        Self(std::sync::Mutex::new(value))
    }

    fn get(&self) -> T {
        *self.0.lock().expect("a solve cell's lock")
    }

    fn set(&self, value: T) {
        *self.0.lock().expect("a solve cell's lock") = value;
    }
}

/// The solve's shared caches, as `SharedCell` but shareable (a
/// reader-writer lock): `borrow` reads, `borrow_mut` writes.
struct SharedCell<T>(std::sync::RwLock<T>);

impl<T> SharedCell<T> {
    fn new(value: T) -> Self {
        Self(std::sync::RwLock::new(value))
    }

    fn borrow(&self) -> std::sync::RwLockReadGuard<'_, T> {
        self.0.read().expect("a solve cache's lock")
    }

    fn borrow_mut(&self) -> std::sync::RwLockWriteGuard<'_, T> {
        self.0.write().expect("a solve cache's lock")
    }

    fn into_inner(self) -> T {
        self.0.into_inner().expect("a solve cache's lock")
    }
}

/// Adds the time since `start` to `clock` (`Timing`).
fn timed(clock: &Cell<f64>, start: Instant) {
    clock.set(clock.get() + start.elapsed().as_secs_f64());
}

/// Whether `EMERGE_PROBE_PUSH_CHECK` is set (read once): the exact plane
/// push derivative compared with central differences on every product. A
/// probe knob, in test builds only.
#[cfg(all(test, feature = "experimental"))]
pub(super) fn push_check() -> bool {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("EMERGE_PROBE_PUSH_CHECK").is_some())
}

/// Whether `EMERGE_PROBE_EXACT_CHECK` is set (read once): every Jacobian
/// product is compared with the exact Jacobian assembled on the same
/// iterate (`exact_jacobian`), the largest gap relative to the product's
/// size recorded (`hooks::record_exact_gap`). A probe knob, in test builds
/// only.
#[cfg(all(test, feature = "experimental"))]
pub(super) fn exact_check() -> bool {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("EMERGE_PROBE_EXACT_CHECK").is_some())
}

/// Whether GMRES's preconditioner, Newton's and the responses', is the
/// exact Jacobian (`exact_jacobian`), factored with partial pivoting
/// (`BandLu`), where it assembles and fits the band; the approximate band
/// otherwise. On: measured on the impact probe and the fingerprint scenes,
/// 16 % less time, the same tries and rebounds, the energies within 2e-9,
/// and the drop as close to its tight reference (1e-4) as without it or
/// closer (tolerance class: the linear solves end at round-off instead of
/// GMRES's tolerance). Test builds: `EMERGE_PROBE_EXACT_FACTOR_OFF` turns it
/// off, for comparison.
#[cfg(all(test, feature = "experimental"))]
pub(super) fn exact_factor() -> bool {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("EMERGE_PROBE_EXACT_FACTOR_OFF").is_none())
}

#[cfg(not(all(test, feature = "experimental")))]
pub(super) fn exact_factor() -> bool {
    true
}

/// A plane contact point's part of its contact's push along a direction
/// `d` (`plane_push_product`): its weight, normal, spread over particles,
/// and its spread's relative motion along `d`.
type PlaneShare = (f64, DVec2, [(usize, f64); 3], DVec2);

/// The grid velocity of the points' velocities `v`: the consistent-mass
/// projection `M_eps v_n = sum_p N(x_p) m_p v_p` (Love and Sulsky's eq. 28,
/// with the effective mass of their eq. 26), on the unknowns with some mass
/// (`Grid::massive`), by conjugate gradients preconditioned with the band
/// factor `factor` of `M_eps`. Returns `v_n` and the right-hand side.
pub(crate) fn grid_velocity(
    grid: &Grid,
    (mass, v): (&[f64], &[DVec2]),
    eps: f64,
    factor: &Band,
) -> (Vec<f64>, Vec<f64>) {
    let massive = grid.massive();
    let mut rhs = vec![0.0; grid.len];
    for (p, (&m, vp)) in mass.iter().zip(v.iter()).enumerate() {
        for a in 0..2 {
            let s = m * vp[a];
            grid.visit(p, a, |k, w, _| rhs[k] += w * s);
        }
    }
    for (value, &on) in rhs.iter_mut().zip(&massive) {
        if !on {
            *value = 0.0;
        }
    }
    let v_n = preconditioned_cg(
        &|y: &[f64]| grid.mass_times(y, mass, eps),
        &rhs,
        &|r: &[f64]| factor.solve(r),
        &massive,
    );
    (v_n, rhs)
}

/// One step's solve on a grid with its current active set: the grid's
/// change `u`, its velocity before `v_n` and the report.
pub(crate) struct Solution {
    pub(crate) u: Vec<f64>,
    pub(crate) v_n: Vec<f64>,
    pub(crate) report: StepReport,
    /// With `Inputs::responses`, the converged step's displacement per
    /// unit of each active multiplier (`Response`); empty otherwise.
    pub(crate) responses: Vec<Response>,
    /// The energy each particle's dashpot dissipated over the step, `V_0
    /// dt D(E_dot)` (`Elastic::viscous_dissipation_over`), at the step's
    /// solution; empty when no solid is viscous.
    pub(crate) dissipated: Vec<f64>,
    /// The friction's augmentation parameter the solve used
    /// (`tangential_penalty`); `None` where each contact's own penalty
    /// served.
    pub(crate) tangential_penalty: Option<f64>,
}

/// How the converged step's displacement answers one active multiplier:
/// `du = J^-1 b`, `b` the push one unit of contact `contact`'s normal (or,
/// sticking, tangential) multiplier adds, `J` Newton's Jacobian with the
/// contact sets frozen at the solution. The derivative of the end gaps in
/// that multiplier, for a semismooth Newton step on the multipliers
/// (`step_total_lagrangian_contact`).
pub(crate) struct Response {
    pub(crate) contact: usize,
    pub(crate) tangential: bool,
    pub(crate) du: Vec<f64>,
}

/// What a solve reads besides the grid.
pub(crate) struct Inputs<'a> {
    pub(crate) x: &'a [DVec2],
    pub(crate) v: &'a [DVec2],
    pub(crate) f: &'a [DMat2],
    pub(crate) mass: &'a [f64],
    pub(crate) v0: &'a [f64],
    pub(crate) solids: &'a [Elastic],
    pub(crate) gravity: DVec2,
    pub(crate) dt: f64,
    pub(crate) settings: &'a ConservingSettings,
    /// The walls' planes and each particle's penalty for holding it behind
    /// them (`step`).
    pub(crate) planes: &'a [Plane],
    pub(crate) penalty: &'a [f64],
    /// The grid's basis is the reference configuration's and `F` grows by
    /// the displacement's material gradient (`step_total_lagrangian`), not
    /// the step's start, where `F` is multiplied by `I + grad_n u`.
    pub(crate) lagrangian: bool,
    /// Each particle's body force per unit mass, cells/s^2, at the step's
    /// midpoint, in place of the uniform `gravity` (the probes'
    /// manufactured solutions); `None`, the gravity.
    pub(crate) body: Option<&'a [DVec2]>,
    /// The contacts' Coulomb friction coefficients (`contact_force`).
    pub(crate) friction: Friction<'a>,
    /// The fluids enclosed in the bodies (`Enclosure`), each holding its
    /// area through its pressure, always active.
    pub(crate) enclosures: &'a [Enclosure],
    /// Whether the converged solve also returns its `Response`s.
    pub(crate) responses: bool,
    /// The friction's augmentation parameter held below Alart's bound
    /// (`tangential_penalty`) instead of each contact's own penalty: set
    /// for the re-solve of a frictional solve that did not converge.
    pub(crate) bounded_friction: bool,
    /// The static mode of the same solve (an initial-condition tool, not a
    /// law: `settle_total_lagrangian_at_rest`): the inertia's coefficient 0
    /// and `v = 0`, the stress the law's own at the end state through `F_1`
    /// (`Elastic::static_stress`) with its matching tangent, so the residual
    /// is `f_int(u) - f_ext + f_contact(u)`, the balance at rest. Every probe
    /// path that changes the force outside the law's stress refuses it.
    pub(crate) statics: bool,
    /// In the static mode, the axis of a free rigid translation the load has
    /// no component on (a body on frictionless walls): its neutral motion is
    /// fixed by a gauge, the body's mass-weighted mean displacement along it
    /// held at zero (`solve`). `None` everywhere else.
    pub(crate) gauge: Option<usize>,
}

/// The band factors a step's solves share across the walls' passes
/// (`step`) while the grid stays the same, and the last responses: all are
/// dropped when a face is let go or held again, and the Jacobian's factor
/// is rebuilt when the held particles change, as their penalties are in
/// it.
#[derive(Clone, Default)]
pub(crate) struct Factors {
    /// Shared, not copied, by the tries that clone the factors (it is only
    /// read once built).
    pub(crate) mass: Option<std::sync::Arc<Band>>,
    /// What `mass` was factored from: `epsilon`'s bits and the particles'
    /// masses. A band is reused only while both are the same (`solve`), as
    /// `MassMatrix` guards itself: a run that changes `epsilon` between
    /// frames, or any change of mass (fracture, digging), rebuilds it
    /// instead of reusing a stale one.
    pub(crate) mass_of: (u64, Vec<f64>),
    /// The Jacobian's band factors by the system each factors, its
    /// inertia coefficient `2 / dt^2` and its held springs, with the
    /// `clock` reading of its last use, the most recent first: one per try
    /// length the step controller makes in a step (`JACOBIAN_FACTORS`), so
    /// a run of equal steps factors each once instead of at every try
    /// (`solve`).
    pub(crate) jacobian: Vec<(f64, Vec<Spring>, LazyBand, u64)>,
    /// Counts the factors' uses (`solve`), so that `absorb` keeps the
    /// most recently used whatever cache they come from.
    pub(crate) clock: u64,
    /// The last responses computed, by contact key and direction: each
    /// next response's GMRES starts from its own (`gmres_from`).
    pub(crate) responses: Vec<(ContactKey, bool, Vec<f64>)>,
    /// The parts of a solve that depend on the step's start alone
    /// (`StartParts`), kept over one step's contact passes: `None` outside
    /// them (nothing kept), `Some(None)` at their start (`step.rs` sets it,
    /// the first pass's solve fills it), then reused by the later passes.
    pub(crate) start: Option<Option<StartParts>>,
    /// While `Some`, every selection (`select`) is logged: the coefficient
    /// asked, the coefficient chosen, the springs, whether it was built.
    /// The step controller logs a halves try's first piece, to take it for
    /// a whole try at its length (`Factors::replay`).
    pub(crate) log: Option<Vec<Selection>>,
    /// The exact Jacobian's factors (`exact_factor`), each with the system
    /// it was built for (the selected band's coefficient and springs),
    /// latest first: kept as the approximate bands are, one per system the
    /// step meets (a frame's whole try and its halves select two), at most
    /// `JACOBIAN_FACTORS`. One kept factor alone made every frame rebuild
    /// it, each system evicting the other's (measured: 801 builds over 800
    /// frames of a driven square, 315 s of its 393).
    /// Shared, not copied: a factor never changes once built, and the step
    /// controller copies the cache for each try (measured: the copies of
    /// two kept factors cost a driven square 11 s of its 113).
    pub(crate) exact: Vec<(f64, Vec<Spring>, std::sync::Arc<ExactFactor>)>,
    /// The exact factor's mass terms, assembled into its band before any
    /// other term (`exact_factor_of`), by the bits of the inertia
    /// coefficient and of `eps` and the band's structure (its width and
    /// order, which bodies in contact change): the terms depend on these,
    /// the grid and its active set alone, the same for every build of a
    /// try's passes. Kept as the factors are, latest first, at most
    /// `JACOBIAN_FACTORS`.
    pub(crate) mass_bases: Vec<MassBase>,
}

/// A kept mass base (`Factors::mass_bases`): the coefficient's and `eps`'s
/// bits, the band's width and order, and the band holding the mass terms
/// alone (`None` where an entry fell outside the band or the terms have no
/// assembled form).
pub(crate) type MassBase = (
    (u64, u64, usize, Vec<usize>),
    std::sync::Arc<Option<super::band::BandLu>>,
);

/// An approximate band kept by its system, built on its first read: a
/// solve reads its values only for the linear start or where the exact
/// factor does not assemble (measured: on the impact's heaviest frame, 108
/// of 278 builds were never read). Shared by the cache's copies, so a band
/// a try builds is the one every copy of that entry reads. Its inputs (the
/// grid, masses, volumes and moduli, the coefficient and springs it is kept
/// by) do not change while it is kept, so a band built later has the bits
/// one built at once would.
pub(crate) type LazyBand = std::sync::Arc<std::sync::OnceLock<Band>>;

/// Whether two kept bands are the same numbers: the same cell, or both
/// built to the same bits. One built and one not compare unequal (a reuse
/// refused, the try then run: never a wrong reuse).
pub(crate) fn same_band(a: &LazyBand, b: &LazyBand) -> bool {
    std::sync::Arc::ptr_eq(a, b)
        || matches!((a.get(), b.get()), (Some(x), Some(y)) if x.same_bits(y))
}

/// The exact Jacobian's factor (`exact_factor`): the pivoted LU of its
/// banded part `A`, and its low-rank part `U V^T` (each enclosed fluid's
/// pressure term, the gauge), solved by the Sherman-Morrison-Woodbury
/// formula (Nocedal and Wright 2006, App. A, eqs. A.27-A.28): `(A + U
/// V^T)^-1 d = A^-1 d - Z (I + V^T Z)^-1 V^T A^-1 d`, `Z = A^-1 U` kept, so a
/// solve is one band solve and `p` dot products. Those terms couple every
/// point of a ring (or every unknown, the gauge): in the band they would
/// make it as wide as the body.
pub(crate) struct ExactFactor {
    lu: super::band::BandLu,
    /// `A^-1 u_i` and `v_i` per low-rank term, and `(I + V^T Z)^-1`, row by
    /// row.
    z: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
    inverse: Vec<f64>,
}

impl ExactFactor {
    /// From the factored band and the low-rank terms `(u_i, v_i)`; none
    /// where `I + V^T A^-1 U` is singular (the sum then has no inverse).
    fn new(lu: super::band::BandLu, terms: Vec<(Vec<f64>, Vec<f64>)>) -> Option<Self> {
        let p = terms.len();
        let (us, v): (Vec<Vec<f64>>, Vec<Vec<f64>>) = terms.into_iter().unzip();
        let z: Vec<Vec<f64>> = us.iter().map(|u| lu.solve(u)).collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        // `I + V^T Z`, inverted by Gauss-Jordan with partial pivoting.
        let mut m = vec![0.0; p * p];
        let mut inverse = vec![0.0; p * p];
        for i in 0..p {
            for j in 0..p {
                m[i * p + j] = f64::from(u8::from(i == j)) + dot(&v[i], &z[j]);
            }
            inverse[i * p + i] = 1.0;
        }
        for c in 0..p {
            let pivot =
                (c..p).max_by(|&a, &b| m[a * p + c].abs().total_cmp(&m[b * p + c].abs()))?;
            if m[pivot * p + c] == 0.0 {
                return None;
            }
            for j in 0..p {
                m.swap(c * p + j, pivot * p + j);
                inverse.swap(c * p + j, pivot * p + j);
            }
            let scale = m[c * p + c].recip();
            for j in 0..p {
                m[c * p + j] *= scale;
                inverse[c * p + j] *= scale;
            }
            for r in (0..p).filter(|&r| r != c) {
                let f = m[r * p + c];
                for j in 0..p {
                    m[r * p + j] -= f * m[c * p + j];
                    inverse[r * p + j] -= f * inverse[c * p + j];
                }
            }
        }
        Some(Self { lu, z, v, inverse })
    }

    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let mut y = self.lu.solve(rhs);
        let p = self.z.len();
        if p > 0 {
            let t: Vec<f64> = self
                .v
                .iter()
                .map(|v| v.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>())
                .collect();
            for (i, z) in self.z.iter().enumerate() {
                let s: f64 = (0..p).map(|j| self.inverse[i * p + j] * t[j]).sum();
                for (e, zk) in y.iter_mut().zip(z) {
                    *e -= s * zk;
                }
            }
        }
        y
    }
}

/// One logged selection (`Factors::log`).
pub(crate) type Selection = (f64, f64, Vec<Spring>, bool);

/// What a solve computes from the step's start alone: the grid velocity
/// and its right-hand side, the projection's residual, the external force,
/// the residual scale's inertial and internal terms, and the round-off
/// floor. The contact passes of one step solve with the same start (`x`,
/// `v`, `f`, the masses, the solids, `dt`) and change only the contacts,
/// their multipliers and the friction's bound, which none of these read,
/// so a later pass reuses them as computed: the same numbers, bit for bit.
#[derive(Clone)]
pub(crate) struct StartParts {
    v_n: Vec<f64>,
    rhs: Vec<f64>,
    projection: f64,
    external: Vec<f64>,
    inertial: f64,
    internal: f64,
    floor: f64,
    force_round_off: f64,
    /// The internal forces the first pass evaluated before its Newton (at
    /// the start `dt v_n` and at zero, `KeptForce`): the same inputs in
    /// every pass of the piece, so the later passes read them instead of
    /// evaluating them again, bit for bit.
    forces: Vec<KeptForce>,
    /// The last pass's solution (`Factors::keep_pass_solution`): a later
    /// pass's start.
    previous: Option<Vec<f64>>,
    /// The internal force the last pass evaluated last, at its solution
    /// when its Newton ended on an evaluation: a later pass starting there
    /// reads it instead of evaluating it again, bit for bit.
    previous_force: Option<KeptForce>,
    /// The particles' linearisation the last pass made last, at its
    /// solution when the multipliers' responses linearised there: a later
    /// pass starting there reads it instead of linearising again, bit for
    /// bit (`linearised_at`).
    previous_linear: Option<(Vec<f64>, Vec<Linearised>)>,
}

/// An internal force kept with its iterate: the iterate, the force, and
/// each point's first Piola stress, `F_n+1` and the law's stress when the
/// evaluation recorded them (`solve`'s `last_stresses`), restored on a hit
/// so a linearisation at that iterate reads them as after an evaluation.
type KeptForce = (Vec<f64>, Vec<f64>, Option<Vec<(DMat2, DMat2, DMat2)>>);

impl Factors {
    /// The Jacobian factor a solve with inertia coefficient `coefficient`
    /// and held `springs` preconditions with, moved to the front and
    /// stamped with the clock: this system's own if kept, else the nearest
    /// kept one of the same springs within `rho = 4` in the coefficient
    /// (the bound derived at `solve`'s call), else `build`'s, kept first and
    /// the oldest dropped past `JACOBIAN_FACTORS`. Returns whether it was
    /// built. The one definition of the selection.
    pub(crate) fn select(
        &mut self,
        coefficient: f64,
        springs: Vec<Spring>,
        build: impl FnOnce(&[Spring]) -> LazyBand,
    ) -> bool {
        let exact = self
            .jacobian
            .iter()
            .position(|(c, held, _, _)| *c == coefficient && *held == springs);
        let near = || {
            self.jacobian
                .iter()
                .enumerate()
                .filter(|(_, (_, held, _, _))| *held == springs)
                .map(|(i, (c, _, _, _))| (i, (c / coefficient).max(coefficient / c)))
                .filter(|&(_, ratio)| ratio <= 4.0 * (1.0 + 4.0 * f64::EPSILON))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i)
        };
        let built = match exact.or_else(near) {
            Some(0) => false,
            Some(found) => {
                let entry = self.jacobian.remove(found);
                self.jacobian.insert(0, entry);
                false
            }
            None => {
                #[cfg(all(test, feature = "experimental"))]
                if hooks::control_trace() {
                    let same_springs = self.jacobian.iter().any(|(_, b, _, _)| *b == springs);
                    let same_coefficient =
                        self.jacobian.iter().any(|(c, _, _, _)| *c == coefficient);
                    let nearest = self
                        .jacobian
                        .iter()
                        .map(|(c, _, _, _)| (c / coefficient).max(coefficient / c))
                        .fold(f64::INFINITY, f64::min);
                    println!(
                        "  factor: coefficient {coefficient:.6e} (seen {same_coefficient}), springs {} (seen {same_springs}), kept {}, nearest kept ratio {nearest:.3e}",
                        springs.len(),
                        self.jacobian.len()
                    );
                }
                let band = build(&springs);
                self.jacobian.insert(0, (coefficient, springs, band, 0));
                self.jacobian.truncate(JACOBIAN_FACTORS);
                true
            }
        };
        self.clock += 1;
        self.jacobian[0].3 = self.clock;
        if let Some(log) = self.log.as_mut() {
            let front = &self.jacobian[0];
            log.push((coefficient, front.0, front.1.clone(), built));
        }
        built
    }

    /// Replays a piece's logged selections (`log`), made from other
    /// factors, on these: each one through `select`, a band built there
    /// taken from `source` (the piece's factors after it, the band it used).
    /// True when every selection is the logged one, the same factor chosen
    /// with the same band bit for bit: the piece computed with exactly
    /// these numbers, and these factors are those it would have left had it
    /// started from them. A factor the piece built that these already hold
    /// passes when its band is the same (it was built from the same start
    /// by an earlier try). False at the first difference, and where these
    /// would have to build a factor the piece found kept (its band, built
    /// from another state, is not the one a build here would make).
    pub(crate) fn replay(&mut self, log: &[Selection], source: &Factors) -> bool {
        for (coefficient, chosen, springs, built) in log {
            let Some(band) = source
                .jacobian
                .iter()
                .find(|(c, held, _, _)| c.to_bits() == chosen.to_bits() && held == springs)
                .map(|entry| entry.2.clone())
            else {
                return false;
            };
            let rebuilt = self.select(*coefficient, springs.clone(), |_| band.clone());
            let front = &self.jacobian[0];
            if (rebuilt && !built)
                || front.0.to_bits() != chosen.to_bits()
                || front.1 != *springs
                || !same_band(&front.2, &band)
            {
                return false;
            }
        }
        true
    }

    /// Keeps a pass's solution with the piece's start parts, for a later
    /// pass's start (`StartParts::previous`).
    pub(crate) fn keep_pass_solution(&mut self, u: &[f64]) {
        if let Some(Some(parts)) = self.start.as_mut() {
            parts.previous = Some(u.to_vec());
        }
    }

    /// Takes in `other`'s Jacobian factors, keeping the `JACOBIAN_FACTORS`
    /// most recently used of both: the step controller keeps one try's
    /// cache, and the other tries' factors (their own lengths') would
    /// otherwise be lost and rebuilt at the next try. Every try of a step
    /// starts from the step's cache, so both caches' clocks start from the
    /// same reading and a factor used in any of the step's tries is more
    /// recent than one none of them used; those are the ones evicted
    /// (measured before: a full cache of factors no try used, with the
    /// impact's springs, kept a block's whole steps building a factor at
    /// every try, `probe_factor_builds_traced`).
    pub(crate) fn absorb(&mut self, other: &Factors) {
        for (c, springs, band, used) in &other.jacobian {
            match self
                .jacobian
                .iter_mut()
                .find(|(mine, held, _, _)| mine == c && held == springs)
            {
                Some(entry) => entry.3 = entry.3.max(*used),
                None => self
                    .jacobian
                    .push((*c, springs.clone(), band.clone(), *used)),
            }
        }
        self.clock = self.clock.max(other.clock);
        // Stable: on a tie this cache's own entries stay first.
        self.jacobian
            .sort_by_key(|entry| std::cmp::Reverse(entry.3));
        self.jacobian.truncate(JACOBIAN_FACTORS);
        // The exact factors likewise, this cache's own first: a factor
        // another try built for a system this one does not hold is kept,
        // as its band is (without it, a frame's whole try and its halves
        // each rebuilt theirs, every frame).
        for (c, springs, lu) in &other.exact {
            if !self
                .exact
                .iter()
                .any(|(mine, held, _)| mine == c && held == springs)
            {
                self.exact.push((*c, springs.clone(), lu.clone()));
            }
        }
        self.exact.truncate(JACOBIAN_FACTORS);
        for base in &other.mass_bases {
            if !self.mass_bases.iter().any(|mine| mine.0 == base.0) {
                self.mass_bases.push(base.clone());
            }
        }
        self.mass_bases.truncate(JACOBIAN_FACTORS);
    }
}

/// How many Jacobian factors `Factors` keeps: the step controller's try
/// lengths per step (the whole step, its halves and its thirds,
/// `StepControl::substeps`), times the two held sets each try's passes
/// solve with (none held at the first pass, then the contacts held). With
/// three, a block at rest evicted and rebuilt two factors a frame
/// (measured, `hard_frame::probe_rest_factorizations`).
const JACOBIAN_FACTORS: usize = 2 * KLAPPROTH_SUBSTEPS.len();

/// The step of a central difference of the forces along a direction of
/// largest entry `size`, from displacements of largest entry `base`, on a
/// grid of cell `cell`: `eps^(1/3) (cell + base) / size`, relative to the
/// displacements' scale (one cell when they are zero).
/// The relative step `eps^(1/3)` balances the central difference's two
/// errors (Walter, Numerical Methods and Optimization (2014), Sec. 6.6.1,
/// eqs. 6.101-6.102: method error O(dx^2), "a compromise between the
/// rounding and method errors", no value given). Derived here, declared:
/// with `f` evaluated to a relative rounding error `eps`, the difference
/// `(f(x + h) - f(x - h)) / 2h` carries a rounding error of about
/// `eps |f| / h` and a method error `h^2 |f3| / 6` (`f3` the third
/// derivative); their sum is least at `h^3 = 3 eps |f| / |f3|`, i.e. `h =
/// eps^(1/3)` times a scale `(3 |f| / |f3|)^(1/3)` of the argument.
/// Adaptation, declared: that scale is taken as the displacements' own
/// scale `(cell + base)` (the factor `3^(1/3)` and the ratio `f / f3` are
/// not known per direction). Where the function is linear (a gap against a
/// plane) the method error is zero and any step is exact up to rounding.
pub(crate) fn central_difference_step(cell: f64, base: f64, size: f64) -> f64 {
    f64::EPSILON.cbrt() * (cell + base) / size
}

/// A held contact's penalty in the preconditioner
/// (`Grid::approximate_jacobian`).
#[derive(Clone, Debug)]
pub(crate) enum Spring {
    /// A particle held along one lattice: particle, lattice, stiffness.
    Ground(usize, usize, f64),
    /// A body-body condition's penalty on the relative displacement along
    /// `c`: `stiffness (sum_r c_r . u_r)^2`, its members `(particle, c_r)`
    /// (the point and the segment's two ends): the true tangent's coupling
    /// between the two bodies. Kept whole or not at all
    /// (`Grid::approximate_jacobian`): where the band cannot hold every
    /// entry, its ground springs (the third field) stand in, as before.
    Couple(Vec<(usize, DVec2)>, f64, Vec<(usize, usize, f64)>),
    /// The particles a body-body condition's exact gap depends on
    /// (`exact_particles`): no value, only the band's ordering, which keeps
    /// their unknowns together on both axes so the exact Jacobian's entries
    /// between them lie inside the band (measured: a block landing on flat
    /// soil, its contacts' directions axis-aligned, put 130 of a frame's
    /// exact factors outside the band and back on the approximate one).
    Link(Vec<usize>),
}

/// Two springs are the same factor's springs when they hold the same
/// particles at the same stiffness: a coupling's direction moves with the
/// bodies from step to step, and a factor built for a nearby direction is
/// still a preconditioner (it changes GMRES's iterations, never the
/// converged answer), so the factor is reused as before.
impl PartialEq for Spring {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Ground(p, a, k), Self::Ground(q, b, l)) => p == q && a == b && k == l,
            (Self::Couple(m, k, _), Self::Couple(n, l, _)) => {
                k == l && m.len() == n.len() && m.iter().zip(n).all(|(x, y)| x.0 == y.0)
            }
            (Self::Link(m), Self::Link(n)) => m == n,
            _ => false,
        }
    }
}

/// One particle's linearisation at a Newton iterate: its end deformation
/// `F_{n+1}`, its step stress, and that stress's derivative in `C_{n+1}`
/// along `E_11`, `E_22` and `E_12 + E_21` (`Elastic::step_stress_tangent`).
#[derive(Clone, Copy, Default)]
struct Linearised {
    f1: DMat2,
    s: DMat2,
    ds: [DMat2; 3],
    /// The hoop's part on the axisymmetric path.
    #[cfg(all(test, feature = "experimental"))]
    hoop: Option<super::axisymmetric::HoopLine>,
}

/// The step's nonlinear solve on `grid` (`step`).
pub(crate) fn solve(
    grid: &Grid,
    inputs: &Inputs<'_>,
    contacts: &[Contact],
    factors: &mut Factors,
) -> Solution {
    #[cfg(all(test, feature = "experimental"))]
    let solve_clock = Instant::now();
    let Inputs {
        x,
        v,
        f,
        mass,
        v0,
        solids,
        gravity,
        dt,
        settings,
        planes,
        penalty,
        lagrangian,
        body,
        friction,
        enclosures,
        responses: wants_responses,
        bounded_friction,
        statics,
        gauge: gauge_axis,
    } = *inputs;
    #[cfg(all(test, feature = "experimental"))]
    hooks::start_solve_inputs(x, v, f, dt, (lagrangian, statics));
    assert!(
        statics || gauge_axis.is_none(),
        "the gauge belongs to the static mode"
    );
    let clock = std::time::Instant::now();
    #[cfg(all(test, feature = "experimental"))]
    hooks::begin_solve();
    // The static mode runs on the law's own stress alone: a probe that
    // changes the force or the load outside it would be ignored silently,
    // so each is refused instead.
    #[cfg(all(test, feature = "experimental"))]
    assert!(
        !statics
            || (grid.hoop.is_none()
                && hooks::cells().is_none()
                && hooks::viscosity() == 0.0
                && !hooks::trapezoid_p()
                && !hooks::cofactor()
                && !hooks::split()
                && !hooks::trapezoid()
                && hooks::homotopy() == 0
                && !hooks::lobatto_wanted()
                && !super::residual_split::on()
                && body.is_none()),
        "the static mode refuses the probe paths (hoop, mixed pressures, the viscosity hook, the stress variants, the homotopy, the estimate, manufactured loads)"
    );
    let n = x.len();
    let eps = settings.epsilon;
    // The midpoint's inertia, `2 M (u / dt - v_n) / dt`; none at rest.
    let inertia = if statics { 0.0 } else { 2.0 };
    // The grid velocity: the consistent-mass projection (eq. 28); at rest,
    // zero.
    // The largest entry, NaN when any is (`f64::max` would drop it and a
    // broken step would read as converged).
    let largest = |y: &[f64]| {
        y.iter().fold(0.0f64, |m, e| {
            if e.is_nan() || m.is_nan() {
                f64::NAN
            } else {
                m.max(e.abs())
            }
        })
    };
    // The step's start parts, if a previous pass of this step computed
    // them (`Factors::start`), taken out for this pass and put back
    // unchanged at its end (moved, not copied).
    let collect_start = matches!(factors.start, Some(None));
    let mut reused: Option<StartParts> = factors.start.as_mut().and_then(Option::take);
    let same = |kept: &(u64, Vec<f64>)| {
        kept.0 == eps.to_bits()
            && kept.1.len() == mass.len()
            && kept
                .1
                .iter()
                .zip(mass)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    };
    if factors.mass.is_none() || !same(&factors.mass_of) {
        factors.mass = Some(std::sync::Arc::new(grid.mass_band(mass, eps)));
        factors.mass_of = (eps.to_bits(), mass.to_vec());
    }
    let factor = factors.mass.as_ref().expect("factored above");
    let (v_n, rhs) = match &mut reused {
        Some(kept) => (kept.v_n.clone(), std::mem::take(&mut kept.rhs)),
        None if statics => (vec![0.0; grid.len], vec![0.0; grid.len]),
        None => grid_velocity(grid, (mass, v), eps, factor),
    };
    // The friction's augmentation parameter: each contact's own penalty,
    // or, on the re-solve of a solve that did not converge, the bound
    // (`tangential_penalty`, `Inputs::bounded_friction`).
    // The bound is inertial (`tangential_penalty`): it has no meaning at
    // rest, so the static mode never asks for it.
    assert!(
        !(statics && bounded_friction),
        "the static mode takes each contact's own friction penalty (the bound is inertial)"
    );
    let tangential = if bounded_friction && friction.any() && !contacts.is_empty() {
        tangential_penalty(grid, x, planes, contacts, factor, dt, inertia)
    } else {
        None
    };
    let k_t_of = |c: &Contact| tangential.unwrap_or_else(|| contact_penalty(c, penalty));
    // `M v_n`, read by the projection's residual and the residual scale's
    // inertial term.
    let (projection, inertial) = match &reused {
        Some(kept) => (kept.projection, kept.inertial),
        None => {
            let projected = grid.mass_times(&v_n, mass, eps);
            let projection = (projected
                .iter()
                .zip(&rhs)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / rhs
                    .iter()
                    .map(|b| b * b)
                    .sum::<f64>()
                    .max(f64::MIN_POSITIVE))
            .sqrt();
            (projection, largest(&projected))
        }
    };
    let external: Vec<f64> = match &mut reused {
        Some(kept) => std::mem::take(&mut kept.external),
        None => {
            let external = match body {
                Some(body) => parallel_scatter(grid.len, n, |p, acc| {
                    for (a, component) in body[p].to_array().into_iter().enumerate() {
                        let s = mass[p] * component;
                        grid.visit(p, a, |k, w, _| acc[k] += w * s);
                    }
                }),
                None => (0..grid.len)
                    .map(|k| grid.lumped[k] * gravity[grid.axis_of[k]])
                    .collect(),
            };
            // The axisymmetric cases' dead loads.
            #[cfg(all(test, feature = "experimental"))]
            let external = super::axisymmetric::with_point_loads(grid, external);
            external
        }
    };
    // The static mode's gauge (`Inputs::gauge`): along a free translation
    // the load has no component on, every displaced copy of an equilibrium
    // is one, and the static Jacobian is singular there; the motion is fixed
    // by `c(u) = w . u = 0`, `w_k = lumped_k / M` on that axis (the body's
    // mass-weighted mean displacement: the lumped mass is the particles' mass
    // carried by the basis, which sums to one there), added as `kappa c(u)
    // w` to the residual. The internal forces sum to zero along a
    // translation (the basis's partition of unity) and the load and the
    // frictionless walls' push have no component on it, so at the solution
    // the gauge carries no force and the state does not depend on `kappa`:
    // an iteration parameter, here the sum of the particles' own stiffness
    // scales `(K + mu) V0 / dx^2`, the springs the preconditioner gets for it.
    let gauge: Option<(usize, Vec<f64>, f64)> = gauge_axis.map(|a| {
        let on = |k: usize| grid.axis_of[k] == a && grid.active[k];
        let total: f64 = (0..grid.len)
            .filter(|&k| on(k))
            .map(|k| grid.lumped[k])
            .sum();
        let w: Vec<f64> = (0..grid.len)
            .map(|k| {
                if on(k) {
                    grid.lumped[k] / total.max(f64::MIN_POSITIVE)
                } else {
                    0.0
                }
            })
            .collect();
        let kappa: f64 = (0..n)
            .filter(|&p| mass[p] > 0.0)
            .map(|p| (solids[p].bulk + solids[p].mu) * v0[p] / (grid.cell * grid.cell))
            .sum();
        (a, w, kappa)
    });
    let gauge_force = |y: &[f64], out: &mut [f64]| {
        if let Some((_, w, kappa)) = &gauge {
            let c: f64 = w.iter().zip(y).map(|(a, b)| a * b).sum();
            for (o, wk) in out.iter_mut().zip(w) {
                *o += kappa * c * wk;
            }
        }
    };
    let f_now: &[DMat2] = f;
    // Each particle's `C_n = F_n^T F_n` and its branches' start parts
    // (`Elastic::step_start`), fixed while the step is solved: formed once
    // here, read by every evaluation and linearisation, the same values.
    let starts: Vec<(DMat2, Option<super::relaxation::BranchStart>)> = (0..n)
        .into_par_iter()
        .map(|p| {
            let c0 = f_now[p].transpose() * f_now[p];
            let branches = if statics || v0[p] <= 0.0 {
                None
            } else {
                solids[p].step_start(c0, dt)
            };
            (c0, branches)
        })
        .collect();
    let deformation_at = |u: &[f64], p: usize| -> DMat2 {
        let (gu, gv) = (grid.gradient(u, p, 0), grid.gradient(u, p, 1));
        let grad = DMat2::from_cols(DVec2::new(gu.x, gv.x), DVec2::new(gu.y, gv.y));
        if lagrangian {
            f_now[p] + grad
        } else {
            (DMat2::IDENTITY + grad) * f_now[p]
        }
    };
    // The axisymmetric path's hoop, when set.
    #[cfg(all(test, feature = "experimental"))]
    let hoop = grid.hoop.as_deref();
    #[cfg(all(test, feature = "experimental"))]
    assert!(
        hoop.is_none() || lagrangian,
        "the axisymmetric path is the total Lagrangian midpoint only"
    );
    // The internal force (eq. 30a) with the algorithmic stress. On the
    // reference basis `F_n^T grad_n N` is `grad_X N` itself.
    // The internal force's evaluations (`Timing::internal_evaluations`).
    let evaluations = Cell::new(0u64);
    // The last internal force's iterate, bit for bit, with each point's
    // `F_n+1` and the law's stress there (before any probe's variant):
    // Newton linearises at the trial it has just accepted, whose force it
    // evaluated, so `linearised_at` reads these instead of computing the
    // same values again.
    // The iterate and, per point, the first Piola stress, `F_n+1` and the law's stress.
    type Kept = Option<(Vec<f64>, Vec<(DMat2, DMat2, DMat2)>)>;
    let last_stresses: SharedCell<Kept> = SharedCell::new(None);
    // The last admissibility test's iterate, bit for bit, with each point's
    // `F_n+1` there: a line search tests a trial, then evaluates its force,
    // which reads these instead of forming the same `F_n+1` again.
    let tested: SharedCell<Option<(Vec<f64>, Vec<DMat2>)>> = SharedCell::new(None);
    let evaluate_internal = |u: &[f64]| -> Vec<f64> {
        evaluations.set(evaluations.get() + 1);
        #[cfg(all(test, feature = "experimental"))]
        if super::residual_split::on() && lagrangian {
            let at = super::residual_split::Sample {
                grid,
                f_now,
                v0,
                solids,
                dt,
            };
            super::residual_split::sample(evaluations.get(), &at, |p| deformation_at(u, p));
        }
        // With a `Theta` constant per cell: each cell's pressure, the secant
        // of `U` between its mean `J` at the step's ends.
        #[cfg(all(test, feature = "experimental"))]
        let pressures = hooks::cells().filter(|_| lagrangian).map(|cells| {
            let (of, count) = (&cells.0, cells.1);
            let mut sums = vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64); count];
            for p in 0..n {
                let cell = &mut sums[of[p]];
                cell.0 += v0[p];
                cell.1 += v0[p] * f_now[p].determinant();
                cell.2 += v0[p] * deformation_at(u, p).determinant();
                cell.3 += v0[p] * solids[p].bulk;
            }
            let pressure: Vec<f64> = sums
                .iter()
                .map(|&(volume, j0, j1, bulk)| {
                    if volume > 0.0 {
                        bulk / volume * (0.5 * (j0 + j1) / volume - 1.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            (cells, pressure)
        });
        #[cfg(all(test, feature = "experimental"))]
        if let Some(hoop) = hoop {
            return parallel_scatter(grid.len, n, |p, acc| {
                super::axisymmetric::hoop_force(
                    grid,
                    hoop,
                    (p, u, x[p]),
                    (v0[p], &solids[p]),
                    (f_now[p], deformation_at(u, p), dt),
                    acc,
                );
            });
        }
        // Each point's first Piola stress in a parallel map, its order kept,
        // then scattered in the same chunks and order as before: the same
        // expressions on the same inputs, the same sums, so the force is
        // bitwise the serial one (one chunk
        // holds 64 points, so a small body's law ran on one thread).
        let tested = tested.borrow();
        let tested_f = tested
            .as_ref()
            .filter(|(at, _)| {
                at.len() == u.len() && at.iter().zip(u).all(|(a, b)| a.to_bits() == b.to_bits())
            })
            .map(|(_, fs)| fs.as_slice());
        let first_at = |p: usize| -> (DMat2, DMat2, DMat2) {
            let f1 = tested_f.map_or_else(|| deformation_at(u, p), |fs| fs[p]);
            let f0 = f_now[p];
            let (c0, c1) = (starts[p].0, f1.transpose() * f1);
            // The law's step stress and the Kelvin-Voigt dashpot's in
            // parallel, on the same `F_n+1/2` (`Elastic::step_stress`); at
            // rest, the law's own stress at the end state, through `F_1`.
            let (s, carrier) = if statics {
                if v0[p] <= 0.0 {
                    return (DMat2::ZERO, DMat2::ZERO, DMat2::ZERO);
                }
                (solids[p].static_stress(c1), f1)
            } else {
                // The stress acts through `F_n+1/2`.
                (
                    solids[p].step_stress_from(c0, c1, dt, starts[p].1.as_ref()),
                    f0 * 0.5 + f1 * 0.5,
                )
            };
            let law_stress = s;
            #[cfg(all(test, feature = "experimental"))]
            let s = match &pressures {
                Some((cells, pressure)) => solids[p].mixed_stress(
                    f0.transpose() * f0,
                    f1.transpose() * f1,
                    pressure[cells.0[p]],
                    hooks::trapezoid(),
                ),
                None => s,
            };
            let first = if lagrangian {
                v0[p] * carrier * s
            } else {
                v0[p] * carrier * s * f0.transpose()
            };
            // The viscous stress at the step's END velocity, `2 u / dt - v_n`
            // on the grid (TL), times `F_n+1/2`: the force acts on the
            // sign-flipping velocity the midpoint average cannot see.
            #[cfg(all(test, feature = "experimental"))]
            let first = if lagrangian && hooks::viscosity() > 0.0 {
                let end: [DVec2; 2] = [0, 1].map(|a| {
                    let (_, gu) = grid.read(u, p, a);
                    let (_, gv) = grid.read(&v_n, p, a);
                    2.0 * gu / dt - gv
                });
                let f_dot = DMat2::from_cols(
                    DVec2::new(end[0].x, end[1].x),
                    DVec2::new(end[0].y, end[1].y),
                );
                first
                    + v0[p]
                        * (0.5 * (f0 + f1))
                        * solids[p].viscous_stress(f1, f_dot, hooks::viscosity())
            } else {
                first
            };
            #[cfg(all(test, feature = "experimental"))]
            let first = if lagrangian && hooks::trapezoid_p() {
                v0[p] * solids[p].trapezoid_first_pk(f0, f1)
            } else if lagrangian && hooks::cofactor() {
                v0[p] * solids[p].cofactor_volumetric(f0, f1, hooks::trapezoid())
            } else {
                first
            };
            (first, f1, law_stress)
        };
        let firsts: Vec<(DMat2, DMat2, DMat2)> = (0..n).into_par_iter().map(first_at).collect();
        let force = parallel_scatter(grid.len, n, |p, acc| {
            for a in 0..2 {
                let row = firsts[p].0.row(a);
                grid.visit(p, a, |k, _, g| acc[k] += row.dot(g));
            }
        });
        *last_stresses.borrow_mut() = Some((u.to_vec(), firsts));
        force
    };
    // The piece's start forces (`StartParts::forces`): read when the
    // iterate matches bit for bit, filled by the first pass until its start
    // parts are kept. A probe that samples every evaluation turns it off,
    // and `EMERGE_PROBE_NO_START_FORCES` (test builds) for the identity check.
    let (forces_start, kept_force_count) = match &mut reused {
        Some(kept) => {
            let mut forces = std::mem::take(&mut kept.forces);
            let count = forces.len();
            forces.extend(kept.previous_force.take());
            (forces, count)
        }
        None => (Vec::new(), 0),
    };
    let kept_forces: SharedCell<Vec<KeptForce>> = SharedCell::new(forces_start);
    // The last evaluated internal force with its iterate, kept with the
    // start parts for the next pass (`StartParts::previous_force`).
    let last_force: SharedCell<Option<(Vec<f64>, Vec<f64>)>> = SharedCell::new(None);
    let collecting = Cell::new(reused.is_none());
    #[cfg(all(test, feature = "experimental"))]
    let keeping =
        !super::residual_split::on() && std::env::var_os("EMERGE_PROBE_NO_START_FORCES").is_none();
    #[cfg(not(all(test, feature = "experimental")))]
    let keeping = true;
    let same = |a: &[f64], b: &[f64]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    let internal = |u: &[f64]| -> Vec<f64> {
        if keeping
            && let Some((_, force, points)) =
                kept_forces.borrow().iter().find(|kept| same(&kept.0, u))
        {
            if let Some(points) = points {
                *last_stresses.borrow_mut() = Some((u.to_vec(), points.clone()));
            }
            return force.clone();
        }
        #[cfg(all(test, feature = "experimental"))]
        hooks::record_internal_input(u);
        let force = evaluate_internal(u);
        if keeping {
            *last_force.borrow_mut() = Some((u.to_vec(), force.clone()));
        }
        if keeping && collecting.get() {
            let points = last_stresses
                .borrow()
                .as_ref()
                .filter(|(at, _)| same(at, u))
                .map(|(_, points)| points.clone());
            kept_forces
                .borrow_mut()
                .push((u.to_vec(), force.clone(), points));
        }
        force
    };
    // The walls' push on the particles held on their planes (`step`),
    // `max(0, lambda - k g)` along the inward normal, `g` the particle's
    // distance to the plane at the step's end.
    // The contacts' push `max(0, lambda - k g) n` spread over their particles; with
    // `frozen`, the given contacts' `lambda - k g` without the clamp and
    // none on the others (the semismooth Newton's frozen active set).
    // `bump`: one contact's normal (or tangential) multiplier raised by the
    // given amount, for the push's derivative in it (`Response`).
    let push_with = |u: &[f64],
                     frozen: Option<&[ContactBranch]>,
                     bump: Option<(usize, bool, f64)>|
     -> Vec<f64> {
        let mut out = vec![0.0; grid.len];
        for (i, c) in contacts.iter().enumerate() {
            // A frozen set's free contact pushes nothing (`contact_force`):
            // its geometry is not needed.
            if frozen.is_some_and(|set| !set[i].pressed) {
                continue;
            }
            let (mut multiplier, mut tangential) = (c.multiplier, c.tangential);
            match bump {
                Some((j, false, amount)) if j == i => multiplier += amount,
                Some((j, true, amount)) if j == i => tangential += amount,
                _ => {}
            }
            let (g, shares) = contact_geometry(grid, x, planes, u, c);
            let mu = friction.of(c, planes, shares[0].normal.perp());
            let g_t = if mu.frictional() {
                contact_tangential_gap(grid, u, &shares)
            } else {
                0.0
            };
            let k = contact_penalty(c, penalty);
            let (size, along) = contact_force(
                (multiplier, tangential),
                (g, g_t),
                ((k, k_t_of(c)), mu),
                frozen.map(|set| set[i]),
            );
            if size == 0.0 && along == 0.0 {
                continue;
            }
            for share in &shares {
                let force = share.weight * (size * share.normal + along * share.normal.perp());
                // The spread's three parts, then the friction couple's two
                // when it acts: a fixed array in the same order (no
                // allocation per share).
                let mut parts = [(0usize, DVec2::ZERO); 5];
                parts[0] = (share.spread[0].0, share.spread[0].1 * force);
                parts[1] = (share.spread[1].0, share.spread[1].1 * force);
                parts[2] = (share.spread[2].0, share.spread[2].1 * force);
                let mut used = 3;
                if along != 0.0
                    && let Some((first, second, couple)) =
                        friction_couple(grid, x, u, &share.point, share.normal, &share.spread)
                {
                    let turn = share.weight * couple * along * share.normal;
                    parts[3] = (second, turn);
                    parts[4] = (first, -turn);
                    used = 5;
                }
                for &(r, part) in &parts[..used] {
                    for a in 0..2 {
                        if part[a] != 0.0 {
                            grid.visit(r, a, |k, w, _| out[k] += w * part[a]);
                        }
                    }
                }
            }
        }
        out
    };
    // Each enclosed fluid's push on its polygon, `p grad A(x_m)` at the
    // step's midpoint (`enclosure`), always active, added into `out`. Apart
    // from the contacts' `push_with`: a frozen set's differences and the
    // responses' right-hand sides are the contacts' alone (the enclosures'
    // derivative is `enclosure_push_product`'s, taken once).
    let add_enclosure_push = |u: &[f64], out: &mut [f64]| {
        for e in enclosures {
            let at = |q: usize, share: f64| {
                x[q] + share * DVec2::new(grid.read(u, q, 0).0, grid.read(u, q, 1).0)
            };
            let pressure = enclosure_pressure(e, |q| at(q, 1.0));
            if pressure == 0.0 {
                continue;
            }
            for (i, &q) in e.points.iter().enumerate() {
                let force = pressure * area_gradient(&e.points, |r| at(r, 0.5), i);
                for a in 0..2 {
                    if force[a] != 0.0 {
                        grid.visit(q, a, |k, w, _| out[k] += w * force[a]);
                    }
                }
            }
        }
    };
    // The whole push, the contacts' then the enclosures'.
    let push = |u: &[f64]| {
        let mut out = push_with(u, None, None);
        add_enclosure_push(u, &mut out);
        out
    };
    // The enclosed fluids' push derivative along `d`, exactly: with `p =
    // lambda - k (A(x_1) - A_0)`, `dp = -k grad A(x_1) . d` and, the area's
    // gradient linear in the positions, `d grad A(x_m) = grad A(d / 2)`, so
    // `d (p grad A(x_m)) = dp grad A(x_m) + p grad A(d / 2)`.
    let enclosure_push_product = |u: &[f64], d: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; grid.len];
        let moved = |y: &[f64], q: usize| DVec2::new(grid.read(y, q, 0).0, grid.read(y, q, 1).0);
        for e in enclosures {
            let end = |q: usize| x[q] + moved(u, q);
            let mid = |q: usize| x[q] + 0.5 * moved(u, q);
            let pressure = enclosure_pressure(e, end);
            let d_area: f64 = (0..e.points.len())
                .map(|i| area_gradient(&e.points, end, i).dot(moved(d, e.points[i])))
                .sum();
            let d_pressure = -e.penalty * d_area;
            for (i, &q) in e.points.iter().enumerate() {
                let force = d_pressure * area_gradient(&e.points, mid, i)
                    + pressure * area_gradient(&e.points, |r| 0.5 * moved(d, r), i);
                for a in 0..2 {
                    if force[a] != 0.0 {
                        grid.visit(q, a, |k, w, _| out[k] += w * force[a]);
                    }
                }
            }
        }
        out
    };
    // The internal force less the walls' push: what the solve linearises.
    let forces = |u: &[f64]| -> Vec<f64> {
        let mut out = internal(u);
        if !contacts.is_empty() || !enclosures.is_empty() {
            out.iter_mut().zip(push(u)).for_each(|(o, p)| *o -= p);
        }
        out
    };
    // The residual on every unknown, held ones included: there, the force
    // the wall exerts.
    let raw = |u: &[f64]| -> Vec<f64> {
        let accel: Vec<f64> = (0..grid.len)
            .map(|k| inertia * (u[k] / dt - v_n[k]) / dt)
            .collect();
        let mut out = grid.mass_times_unmasked(&accel, mass, eps);
        out.iter_mut().zip(forces(u)).for_each(|(o, i)| *o += i);
        out.iter_mut().zip(&external).for_each(|(o, e)| *o -= e);
        gauge_force(u, &mut out);
        out
    };
    // The parts' clocks (`Timing`), shared by the closures below.
    let (residual_clock, jacobian_clock, precondition_clock) =
        (Cell::new(0.0), Cell::new(0.0), Cell::new(0.0));
    let residual = |u: &[f64]| -> Vec<f64> {
        #[cfg(all(test, feature = "experimental"))]
        hooks::add_part(6, 1.0);
        let start = Instant::now();
        let mut out = raw(u);
        for (value, &on) in out.iter_mut().zip(&grid.active) {
            if !on {
                *value = 0.0;
            }
        }
        timed(&residual_clock, start);
        out
    };
    // The preconditioner: `2 M_eps / dt^2 + K`, `K` the linear elastic
    // stiffness at the reference shape, factored exactly in band form once
    // per step (`Band`). This engine's choice; the source's solves used
    // PETSc's matrix-free GMRES (their section 4).
    // A pair's penalty couples its two particles; the preconditioner keeps
    // only each particle's own block of it. A body-body condition's penalty
    // is kept as the coupling the true tangent has, on the relative
    // displacement along the segment's normal (and, with friction, its
    // tangent): `k n (u_p - (1 - xi) u_first - xi u_second)`, the segment's
    // normal and the point's projection `xi` at the step's start positions
    // (a direction for the preconditioner only, declared). Before, each of
    // the three particles was held to ground on both axes, the strongest
    // coupling in the system (the penalty between the bodies) left out:
    // Saad, Iterative Methods for Sparse Linear Systems (2003), ch. 10, the
    // preconditioned matrix is near the identity only when the factors'
    // errors are small; Stueben, A review of algebraic multigrid (2001),
    // the two-level theorem's comment: the strong couplings are the ones
    // that matter for convergence.
    let springs: Vec<Spring> = contacts
        .iter()
        .flat_map(|c| -> Vec<Spring> {
            let (k, k_t) = (contact_penalty(c, penalty), k_t_of(c));
            let frictional = friction.frictional(c, planes);
            // A condition between two bodies (a segment or a partner): its
            // exact gap's particles kept together in the band's ordering.
            let between = c
                .points
                .iter()
                .any(|(p, _)| p.segment.is_some() || p.partner.is_some());
            let link = between.then(|| Spring::Link(super::contact::exact_particles(c)));
            c.points
                .iter()
                .flat_map(|&(point, weight)| -> Vec<Spring> {
                    let (k, k_t) = (k * weight * weight, k_t * weight * weight);
                    match point.segment {
                        Some((first, second)) => {
                            let side = x[second] - x[first];
                            let length = side.length().max(f64::MIN_POSITIVE);
                            let along = side / length;
                            let xi = ((x[point.particle] - x[first]).dot(side) / (length * length))
                                .clamp(0.0, 1.0);
                            // Without the band's room for the coupling, the
                            // three particles held to ground on both axes, the
                            // springs of before; the friction's coupling has
                            // none (none before).
                            let ground: Vec<(usize, usize, f64)> = [point.particle, first, second]
                                .into_iter()
                                .flat_map(|r| [(r, 0, k), (r, 1, k)])
                                .collect();
                            let couple =
                                |d: DVec2, stiffness: f64, fallback: Vec<(usize, usize, f64)>| {
                                    Spring::Couple(
                                        vec![
                                            (point.particle, d),
                                            (first, -(1.0 - xi) * d),
                                            (second, -xi * d),
                                        ],
                                        stiffness,
                                        fallback,
                                    )
                                };
                            let mut held = vec![couple(along.perp(), k, ground)];
                            if frictional {
                                held.push(couple(along, k_t, Vec::new()));
                            }
                            held
                        }
                        // With friction both components are held: the
                        // plane's axis by the normal penalty, the other by
                        // the tangential one.
                        None if frictional => {
                            let axis = planes[point.plane].axis;
                            std::iter::once(point.particle)
                                .chain(point.partner)
                                .flat_map(|r| {
                                    [Spring::Ground(r, axis, k), Spring::Ground(r, 1 - axis, k_t)]
                                })
                                .collect()
                        }
                        None => {
                            let axis = planes[point.plane].axis;
                            std::iter::once(Spring::Ground(point.particle, axis, k))
                                .chain(point.partner.map(|q| Spring::Ground(q, axis, k)))
                                .collect()
                        }
                    }
                })
                .chain(link)
                .collect()
        })
        .collect();
    // The gauge's banded stand-in in the preconditioner: each particle's own
    // stiffness scale as a spring along the gauged axis.
    let springs: Vec<Spring> = match &gauge {
        Some((a, _, _)) => springs
            .into_iter()
            .chain((0..n).filter(|&p| mass[p] > 0.0).map(|p| {
                Spring::Ground(
                    p,
                    *a,
                    (solids[p].bulk + solids[p].mu) * v0[p] / (grid.cell * grid.cell),
                )
            }))
            .collect(),
        None => springs,
    };
    let projected_at = clock.elapsed().as_secs_f64();
    // This system's own factor, kept if a recent step built it: a
    // preconditioner changes the iterations to the solution, never the
    // solution (Chen and Chacon eqs. 15-16).
    //
    // Or a kept factor of a coefficient `c'` within `rho = 4` of this one's
    // `c`, the nearest. Derived on the page (elementary, this engine's own):
    // the band is `P(c) = c M_b + K_0` with `M_b` definite and `K_0`
    // semidefinite, so `x^T P(c) x / x^T P(c') x = (c m + k) / (c' m + k)` lies
    // between `min(1, c/c')` and `max(1, c/c')`, and `kappa(P(c')^-1 P(c)) <=
    // max(c/c', c'/c)`; with the step's tangent `A`, `kappa(P(c')^-1 A) <=
    // max(c/c', c'/c) kappa(P(c)^-1 A)`. `rho = 4` is the controller's own
    // structure (a step and its halves, `step_control`): one factor per
    // accepted step size. What it costs in GMRES iterations is measured, not
    // bounded here.
    let coefficient = inertia / (dt * dt);
    // The probes' replay (`hooks::watch_gmres_replay`): this system's own
    // exact factor, kept below only if the one in use is reused.
    #[cfg(all(test, feature = "experimental"))]
    let exact_candidate = hooks::gmres_replay()
        .then(|| grid.approximate_jacobian((mass, v0, solids), eps, coefficient, &springs));
    factors.select(coefficient, springs, |_| LazyBand::default());
    // The exact factor kept for this system, if any (`Factors::exact`).
    let exact_key = (factors.jacobian[0].0, factors.jacobian[0].1.clone());
    let kept_exact = factors
        .exact
        .iter()
        .position(|(c, springs, _)| *c == exact_key.0 && *springs == exact_key.1)
        .map(|found| factors.exact.remove(found).2);
    #[cfg(all(test, feature = "experimental"))]
    if kept_exact.is_none() {
        hooks::record_exact_miss(format!("{:x} {:?}", exact_key.0.to_bits(), exact_key.1));
    }
    // The selected band, built at its first read with the coefficient and
    // springs it is kept by.
    let (band_coefficient, band_springs, band_cell) = (
        factors.jacobian[0].0,
        factors.jacobian[0].1.clone(),
        factors.jacobian[0].2.clone(),
    );
    let band_built = Cell::new(0u64);
    let band = || -> &Band {
        band_cell.get_or_init(|| {
            #[cfg(all(test, feature = "experimental"))]
            hooks::record_factor(band_coefficient);
            band_built.set(band_built.get() + 1);
            grid.approximate_jacobian((mass, v0, solids), eps, band_coefficient, &band_springs)
        })
    };
    // Its ordering and width alone, for the exact factor (`band_structure`).
    let structure = std::cell::OnceCell::new();
    let structure = || -> &Band {
        structure.get_or_init(|| match band_cell.get() {
            Some(built) => built.clone(),
            None => grid.band_structure(mass.len(), &band_springs),
        })
    };
    // Whether this solve reads the band's values (`hooks::record_band_read`).
    #[cfg(all(test, feature = "experimental"))]
    let band_read = Cell::new(false);
    #[cfg(all(test, feature = "experimental"))]
    let exact_band = exact_candidate.filter(|_| factors.jacobian[0].0 != coefficient);
    let banded_at = clock.elapsed().as_secs_f64();
    // No particle inverted: the iterates the line search may take. Li et
    // al. 2020 (section 4.4, after Smith and Schaefer 2015) bound the step
    // by the largest size before an inversion; here the step is halved
    // until none inverts, a simpler search of this engine's.
    // Only matter counts: a point of no volume (a contact outline's) carries
    // no material, and its `F`, read where the displacement is extrapolated
    // past the body, may invert without anything inverting (measured: a
    // sliding block's side and top outline points, inverted at `det F =
    // -0.25`, froze every line search of the step).
    // On the axisymmetric path a point must also stay off the axis: `J = det
    // F F_33`, with `F_33 = r / R`.
    #[cfg(all(test, feature = "experimental"))]
    let through_axis = |u: &[f64], p: usize| {
        hoop.is_some_and(|h| super::axisymmetric::through_axis(grid, h, (p, u, x[p])))
    };
    #[cfg(not(all(test, feature = "experimental")))]
    let through_axis = |_: &[f64], _: usize| false;
    let admissible = |u: &[f64]| {
        let fs: Vec<DMat2> = (0..n)
            .into_par_iter()
            .map(|p| deformation_at(u, p))
            .collect();
        let ok = (0..n).all(|p| v0[p] <= 0.0 || (fs[p].determinant() > 0.0 && !through_axis(u, p)));
        *tested.borrow_mut() = Some((u.to_vec(), fs));
        ok
    };
    let mut u: Vec<f64> = (0..grid.len)
        .map(|k| if grid.active[k] { dt * v_n[k] } else { 0.0 })
        .collect();
    let mut report = StepReport {
        projection,
        ..Default::default()
    };
    let mut r = residual(&u);
    #[cfg(all(test, feature = "experimental"))]
    hooks::add_evaluation(0);
    #[cfg(all(test, feature = "experimental"))]
    hooks::start_pressed();
    // The residual's scale: the forces of the step's own physics, its
    // inertia, its weight and the stress it starts with. Not the residual
    // of a start: a free flight far from the solution made that scale so
    // large that a step still far from balance read as converged (measured:
    // `u . R` at -5.8e5 against 1.3e4 of kinetic energy change, the energy
    // falling 86 percent in that one step).
    let internal_start = match &reused {
        Some(kept) => kept.internal,
        None => {
            #[cfg(all(test, feature = "experimental"))]
            hooks::add_evaluation(1);
            largest(&internal(&vec![0.0; grid.len]))
        }
    };
    let scale = (inertia / dt * inertial)
        .max(largest(&external))
        .max(internal_start)
        .max(f64::MIN_POSITIVE);
    // How small round-off lets the residual get. The stress is computed
    // from `F` and `J`, numbers near one, so it carries an absolute error
    // of about `eps` times the stiffness, however small the strain: the
    // internal force's floor is `eps` times the stiffness's size at each
    // unknown, `sum_p V_p (K + mu) |F_p| |grad N|`. Newton cannot go below
    // it (measured: a stiff block sliding to rest stalled at 4.2e-7
    // against 6.3e-7 for this sum times `eps`, while the tolerance's own
    // scale fell with the block's speed).
    // Source: LAPACK Users' Guide, 3rd ed., "Further Details: Error Bounds
    // for Linear Equation Solving": the componentwise backward error
    // `|r| / (|A| |x| + |b|)` is a few `eps` for a stable solve.
    // Adaptation: `|A| |x|` taken as the stiffness times the
    // configuration's size, since the stress's round-off is relative to
    // `F`, not to the stress; the factor 16 is this engine's margin over
    // the measured floor (declared).
    let (floor, force_round_off) = match &reused {
        Some(kept) => (kept.floor, kept.force_round_off),
        None => {
            let rows = parallel_scatter(grid.len, n, |p, acc| {
                let f = f_now[p];
                let size = (f.x_axis.length_squared() + f.y_axis.length_squared()).sqrt();
                let stiffness = v0[p] * (solids[p].bulk + solids[p].mu) * size;
                for a in 0..2 {
                    grid.visit(p, a, |k, _, g| acc[k] += stiffness * g.length());
                }
            });
            (
                16.0 * f64::EPSILON * largest(&rows),
                16.0 * f64::EPSILON * rows.iter().sum::<f64>(),
            )
        }
    };
    if let Some(kept) = reused.as_mut() {
        kept.rhs = rhs;
    } else if collect_start {
        factors.start = Some(Some(StartParts {
            v_n: v_n.clone(),
            rhs,
            projection,
            external: external.clone(),
            inertial,
            internal: internal_start,
            floor,
            force_round_off,
            forces: kept_forces.borrow().clone(),
            previous: None,
            previous_force: None,
            previous_linear: None,
        }));
    }
    collecting.set(false);
    // Two starts, the better one kept, after Gast et al. 2015 (section 3.1,
    // "we compute both initial guesses and choose the one which produces
    // the smaller value of E"). Adapted: their second start is the
    // explicit predictor `x_n + dt v_n + dt^2 M^-1 f(x_n)` and they compare
    // their objective; here the second is one step of the linear elastic
    // problem from rest, `u = -(2 M / dt^2 + K)^-1 R(0)`, and the residuals
    // are compared, the step having no objective. The free flight leaves
    // the solution far behind once the step is several periods of the
    // body's vibration long.
    // Masked like the solvers: a held face's entries stay zero, or a
    // Jacobian product would move it.
    let precondition = |y: &[f64]| -> Vec<f64> {
        let start = Instant::now();
        #[cfg(all(test, feature = "experimental"))]
        band_read.set(true);
        let mut z = band().solve(y);
        for (value, &on) in z.iter_mut().zip(&grid.active) {
            if !on {
                *value = 0.0;
            }
        }
        timed(&precondition_clock, start);
        z
    };
    let branches = |u: &[f64]| -> Vec<ContactBranch> {
        contacts
            .iter()
            .map(|c| {
                let (g, shares) = contact_geometry(grid, x, planes, u, c);
                let mu = friction.of(c, planes, shares[0].normal.perp());
                let g_t = if mu.frictional() {
                    contact_tangential_gap(grid, u, &shares)
                } else {
                    0.0
                };
                let k = contact_penalty(c, penalty);
                // At the tie, `lambda - k g = 0` (every condition at a
                // static increment's start: no multiplier yet, no gap), both
                // sides are elements of `max`'s generalized derivative (Ito
                // and Kunisch, as below). The step takes it inactive, its
                // inertia keeping the Jacobian definite; at rest the
                // stiffness alone is singular on the rigid motions the
                // touching conditions hold, so the static mode takes it
                // pressed and sticking (measured: the inactive tie left the
                // first static solve's GMRES at its cap, the Jacobian 1.6e15
                // off the residual's differences).
                if statics && c.multiplier - k * g == 0.0 {
                    return ContactBranch {
                        pressed: true,
                        slip: 0.0,
                    };
                }
                contact_branch((c.multiplier, c.tangential), (g, g_t), ((k, k_t_of(c)), mu))
            })
            .collect()
    };
    // The internal force's derivative exactly, through each particle's
    // linearisation (`Linearised`), unless a probe changes the force outside
    // the step stress; then central differences of the whole force.
    #[cfg(all(test, feature = "experimental"))]
    let exact = !(lagrangian
        && (hooks::cells().is_some()
            || hooks::viscosity() > 0.0
            || hooks::trapezoid_p()
            || hooks::cofactor()));
    #[cfg(not(all(test, feature = "experimental")))]
    let exact = true;
    let (linearise_clock, push_clock) = (Cell::new(0.0), Cell::new(0.0));
    let kept_linear = reused.as_mut().and_then(|kept| kept.previous_linear.take());
    let last_linear: SharedCell<Option<(Vec<f64>, Vec<Linearised>)>> = SharedCell::new(None);
    // Each particle's linearisation at `u`, once per Newton iterate; `None`
    // when the product is taken by differences.
    let linearised_at = |u: &[f64]| -> Option<Vec<Linearised>> {
        if !exact {
            return None;
        }
        // The last pass's last linearisation, at this very iterate (bit for
        // bit): the same values, read (`StartParts::previous_linear`).
        if keeping
            && let Some((at, lin)) = kept_linear.as_ref()
            && same(at, u)
        {
            return Some(lin.clone());
        }
        #[cfg(all(test, feature = "experimental"))]
        hooks::add_part(5, 1.0);
        #[cfg(all(test, feature = "experimental"))]
        hooks::record_linearise_input(u);
        let start = Instant::now();
        let unit = [
            DMat2::from_cols(DVec2::X, DVec2::ZERO),
            DMat2::from_cols(DVec2::ZERO, DVec2::Y),
            DMat2::from_cols(DVec2::Y, DVec2::X),
        ];
        // The internal force's `F_n+1` and stress, when it was evaluated at
        // this very iterate (bit for bit): the same values as computing them.
        let kept = last_stresses.borrow();
        let kept = kept.as_ref().and_then(|(at, points)| {
            (at.len() == u.len() && at.iter().zip(u).all(|(a, b)| a.to_bits() == b.to_bits()))
                .then_some(points)
        });
        let out: Vec<Linearised> = (0..n)
            .into_par_iter()
            .map(|p| {
                if v0[p] <= 0.0 {
                    return Linearised::default();
                }
                let f1 = kept.map_or_else(|| deformation_at(u, p), |k| k[p].1);
                let law_stress = kept.map(|k| k[p].2);
                let (c0, c1) = (starts[p].0, f1.transpose() * f1);
                #[cfg(all(test, feature = "experimental"))]
                if let Some(hoop) = hoop {
                    let r = hoop.radii[p];
                    if r <= 0.0 {
                        return Linearised::default();
                    }
                    let (f33_0, f33_1) = (
                        (x[p].x - hoop.axis_x) / r,
                        (x[p].x - hoop.axis_x + grid.read(u, p, 0).0) / r,
                    );
                    let line = solids[p].hoop_linearised((c0, f33_0), (c1, f33_1), dt, unit);
                    return Linearised {
                        f1,
                        s: line.s,
                        ds: line.ds,
                        hoop: Some(line.rest),
                    };
                }
                if statics {
                    return Linearised {
                        f1,
                        s: law_stress.unwrap_or_else(|| solids[p].static_stress(c1)),
                        ds: unit.map(|e| solids[p].static_stress_tangent(c1, e)),
                        #[cfg(all(test, feature = "experimental"))]
                        hoop: None,
                    };
                }
                Linearised {
                    f1,
                    s: law_stress.unwrap_or_else(|| {
                        solids[p].step_stress_from(c0, c1, dt, starts[p].1.as_ref())
                    }),
                    ds: solids[p].step_stress_tangents_from(c0, c1, dt, unit, starts[p].1.as_ref()),
                    #[cfg(all(test, feature = "experimental"))]
                    hoop: None,
                }
            })
            .collect();
        timed(&linearise_clock, start);
        if keeping {
            *last_linear.borrow_mut() = Some((u.to_vec(), out.clone()));
        }
        Some(out)
    };
    // The internal force's derivative along `d` from the linearisations:
    // `dF = grad d` (the force's `F` is linear in `u`), `dC = dF^T F + F^T
    // dF`, the stress's change from its three directions, and the first
    // Piola stress's `V0 (1/2 dF S + F_n+1/2 dS)`, scattered as the force is.
    let internal_product = |lin: &[Linearised], d: &[f64]| -> Vec<f64> {
        parallel_scatter(grid.len, n, |p, acc| {
            if v0[p] <= 0.0 {
                return;
            }
            let t = &lin[p];
            let (gu, gv) = (grid.gradient(d, p, 0), grid.gradient(d, p, 1));
            let grad = DMat2::from_cols(DVec2::new(gu.x, gv.x), DVec2::new(gu.y, gv.y));
            let f0 = f_now[p];
            let df = if lagrangian { grad } else { grad * f0 };
            let dc = df.transpose() * t.f1 + t.f1.transpose() * df;
            #[cfg(all(test, feature = "experimental"))]
            if let (Some(line), Some(hoop)) = (&t.hoop, hoop) {
                super::axisymmetric::hoop_product(
                    grid,
                    (t.f1, t.s, &t.ds, line),
                    (p, d, hoop.radii[p]),
                    (v0[p], f0, df, dc),
                    acc,
                );
                return;
            }
            let ds = t.ds[0] * dc.x_axis.x + t.ds[1] * dc.y_axis.y + t.ds[2] * dc.y_axis.x;
            // `d(F_n+1/2 S) = 1/2 dF S + F_n+1/2 dS`; at rest `d(F_1 S) = dF S +
            // F_1 dS`.
            let first = if statics {
                df * t.s + t.f1 * ds
            } else {
                0.5 * df * t.s + 0.5 * (f0 + t.f1) * ds
            };
            let first = if lagrangian {
                v0[p] * first
            } else {
                v0[p] * first * f0.transpose()
            };
            for a in 0..2 {
                let row = first.row(a);
                grid.visit(p, a, |k, _, g| acc[k] += row.dot(g));
            }
        })
    };
    // A contact holding a segment: its normal, parameter and couple move
    // with `u`, so its push's derivative is taken by differences.
    let holds_segment = |c: &Contact| c.points.iter().any(|(p, _)| p.segment.is_some());
    // The plane contacts' push derivative along `d`, the active set frozen,
    // exactly: a plane share's normal and spread do not move with `u`
    // (`plane_share`), so with `dg = sum_s w_s n_s . sum_j c_j dm_j` and
    // `dg_t` the same along `n_s` turned a quarter, `contact_force`'s
    // frozen branch gives `d size = -k dg` and `d along = -k dg_t`
    // (sticking) or `slip mu d size` (slipping), spread as the push is.
    let plane_push_product = |held: &[ContactBranch], d: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; grid.len];
        let moved = |r: usize| DVec2::new(grid.read(d, r, 0).0, grid.read(d, r, 1).0);
        for (c, branch) in contacts.iter().zip(held) {
            if !branch.pressed || holds_segment(c) {
                continue;
            }
            let k = contact_penalty(c, penalty);
            let shares: Vec<PlaneShare> = c
                .points
                .iter()
                .map(|&(point, weight)| {
                    let (normal, spread) = plane_share(planes, &point);
                    let relative: DVec2 = spread
                        .iter()
                        .filter(|(_, share)| *share != 0.0)
                        .map(|&(r, share)| share * moved(r))
                        .sum();
                    (weight, normal, spread, relative)
                })
                .collect();
            let (mut dg, mut dg_t) = (0.0, 0.0);
            for (weight, normal, _, relative) in &shares {
                dg += weight * normal.dot(*relative);
                dg_t += weight * normal.perp().dot(*relative);
            }
            let d_size = -k * dg;
            let mu = friction.of(c, planes, shares[0].1.perp());
            let d_along = if !mu.frictional() {
                0.0
            } else if branch.slip == 0.0 {
                -k_t_of(c) * dg_t
            } else {
                mu.on_slip(branch.slip) * d_size
            };
            for (weight, normal, spread, _) in &shares {
                let force = *weight * (d_size * *normal + d_along * normal.perp());
                for &(r, share) in spread {
                    let part = share * force;
                    for a in 0..2 {
                        if part[a] != 0.0 {
                            grid.visit(r, a, |k, w, _| out[k] += w * part[a]);
                        }
                    }
                }
            }
        }
        out
    };
    // The Jacobian `jacobian_at` applies, assembled: each term's entry `J[k]
    // [m]` (the product's entry `k` along the unknown `m`) handed to `sink`
    // as it is made, only those a term reaches, so its cost follows the
    // terms' supports, not the unknowns' square; every entry receives its
    // terms in the same order whatever the sink. From the same terms by
    // their exact forms:
    // - the mass, `inertia / dt^2 M_eps`: the consistent mass `sum_p m_p
    //   N_k N_m` on each lattice times `1 - eps`, plus `eps` times the
    //   lumped one (`Grid::mass_times`);
    // - the internal force from the linearisations, `internal_product`'s
    //   map applied to each reached unknown's unit field: it is linear in
    //   the field's gradient, so the entries are exact;
    // - the plane contacts' push derivative (`plane_push_product`): with
    //   `a_n` the normal gap's weights over the unknowns and `a_t` the
    //   tangential's, `k a_n a_n^T`, plus `k_t a_t a_t^T` sticking or `mu k
    //   a_t a_n^T` slipping;
    // - the gauge's `kappa w w^T`;
    // - the rows of the inactive unknowns zero, as the product's: none of
    //   their entries is handed on.
    // The enclosed fluids' pressure terms and the gauge are rank one: they
    // are handed on as low-rank terms (`ExactFactor`), not into the band.
    // False where a term has no assembled form here: a contact holding a
    // segment (its derivative by differences), massless unknowns, the hoop;
    // `jacobian_at` alone then.
    #[cfg(all(test, feature = "experimental"))]
    let hooped = hoop.is_some();
    #[cfg(not(all(test, feature = "experimental")))]
    let hooped = false;
    let exact_jacobian = |u: &[f64],
                          held: &[ContactBranch],
                          lin: &[Linearised],
                          (with_mass, with_rest): (bool, bool),
                          sink: &mut dyn FnMut(usize, usize, f64),
                          low_rank: &mut Vec<(Vec<f64>, Vec<f64>)>|
     -> bool {
        if hooped || grid.massless().is_some() {
            return false;
        }
        let len = grid.len;
        let mut add = |k: usize, m: usize, value: f64| {
            if grid.active[k] {
                sink(k, m, value);
            }
        };
        let scale = inertia / (dt * dt);
        if with_mass {
            for (p, &mp) in mass.iter().enumerate().take(n) {
                for a in 0..2 {
                    let mut list = Vec::with_capacity(16);
                    grid.visit(p, a, |k, w, _| list.push((k, w)));
                    for &(k, wk) in &list {
                        for &(m, wm) in &list {
                            add(k, m, scale * (1.0 - eps) * mp * wk * wm);
                        }
                    }
                }
            }
            for (k, &lumped) in grid.lumped.iter().enumerate().take(len) {
                add(k, k, scale * eps * lumped);
            }
        }
        if !with_rest {
            return true;
        }
        // Each particle's reach, in buffers reused from one particle to the
        // next (the same entries in the same order, no allocation each).
        let mut reach: [Vec<(usize, DVec2)>; 2] = [Vec::new(), Vec::new()];
        for p in 0..n {
            if v0[p] <= 0.0 {
                continue;
            }
            let t = &lin[p];
            let f0 = f_now[p];
            for (a, list) in reach.iter_mut().enumerate() {
                list.clear();
                grid.visit(p, a, |k, _, g| list.push((k, g)));
            }
            for b in 0..2 {
                for &(m, gm) in &reach[b] {
                    // The unit field on `m`: its gradient is row `b`.
                    let grad = if b == 0 {
                        DMat2::from_cols(DVec2::new(gm.x, 0.0), DVec2::new(gm.y, 0.0))
                    } else {
                        DMat2::from_cols(DVec2::new(0.0, gm.x), DVec2::new(0.0, gm.y))
                    };
                    let df = if lagrangian { grad } else { grad * f0 };
                    let dc = df.transpose() * t.f1 + t.f1.transpose() * df;
                    let ds = t.ds[0] * dc.x_axis.x + t.ds[1] * dc.y_axis.y + t.ds[2] * dc.y_axis.x;
                    let first = if statics {
                        df * t.s + t.f1 * ds
                    } else {
                        0.5 * df * t.s + 0.5 * (f0 + t.f1) * ds
                    };
                    let first = if lagrangian {
                        v0[p] * first
                    } else {
                        v0[p] * first * f0.transpose()
                    };
                    for (a, list) in reach.iter().enumerate() {
                        let row = first.row(a);
                        for &(k, gk) in list {
                            add(k, m, row.dot(gk));
                        }
                    }
                }
            }
        }
        for (i, (c, branch)) in contacts.iter().zip(held).enumerate() {
            if !branch.pressed {
                continue;
            }
            // A contact holding a segment: its push's derivative is the
            // product's own, central differences of that push alone
            // (`jacobian_at`), taken here along each unknown its particles
            // reach (its point, the segment's ends, the nodal neighbours)
            // and read on the same unknowns: a local block, as many columns
            // as those unknowns.
            if holds_segment(c) {
                let mut particles: Vec<usize> = Vec::new();
                for &(point, _) in &c.points {
                    particles.push(point.particle);
                    if let Some((first, second)) = point.segment {
                        particles.extend([first, second]);
                    }
                    if let Some((previous, next)) = point.nodal {
                        particles.extend([previous, next]);
                    }
                }
                particles.sort_unstable();
                particles.dedup();
                let mut reached: Vec<usize> = Vec::new();
                for &q in &particles {
                    for a in 0..2 {
                        grid.visit(q, a, |k, _, _| reached.push(k));
                    }
                }
                reached.sort_unstable();
                reached.dedup();
                let alone: Vec<ContactBranch> = held
                    .iter()
                    .enumerate()
                    .map(|(j, b)| ContactBranch {
                        pressed: j == i,
                        ..*b
                    })
                    .collect();
                let base = u.iter().fold(0.0f64, |m, e| m.max(e.abs()));
                let h = central_difference_step(grid.cell, base, 1.0);
                let mut shifted = u.to_vec();
                for &m in &reached {
                    shifted[m] = u[m] + h;
                    let plus = push_with(&shifted, Some(&alone), None);
                    shifted[m] = u[m] - h;
                    let minus = push_with(&shifted, Some(&alone), None);
                    shifted[m] = u[m];
                    for &k in &reached {
                        let value = (plus[k] - minus[k]) / (2.0 * h);
                        if value != 0.0 {
                            add(k, m, -value);
                        }
                    }
                }
                continue;
            }
            let k = contact_penalty(c, penalty);
            let (mut a_n, mut a_t) = (vec![0.0; len], vec![0.0; len]);
            let mut first_normal = None;
            for &(point, weight) in &c.points {
                let (normal, spread) = plane_share(planes, &point);
                first_normal.get_or_insert(normal);
                for &(r, share) in &spread {
                    if share == 0.0 {
                        continue;
                    }
                    for a in 0..2 {
                        let (along_n, along_t) = (
                            weight * share * normal[a],
                            weight * share * normal.perp()[a],
                        );
                        grid.visit(r, a, |q, w, _| {
                            a_n[q] += along_n * w;
                            a_t[q] += along_t * w;
                        });
                    }
                }
            }
            let Some(normal) = first_normal else {
                continue;
            };
            let mu = friction.of(c, planes, normal.perp());
            let (tangential, read) = if !mu.frictional() {
                (0.0, &a_t)
            } else if branch.slip == 0.0 {
                (k_t_of(c), &a_t)
            } else {
                (mu.on_slip(branch.slip) * k, &a_n)
            };
            // Over the weights' supports: elsewhere both products vanish.
            let rows: Vec<usize> = (0..len)
                .filter(|&q| a_n[q] != 0.0 || a_t[q] != 0.0)
                .collect();
            let columns: Vec<usize> = (0..len)
                .filter(|&m| a_n[m] != 0.0 || read[m] != 0.0)
                .collect();
            for &q in &rows {
                for &m in &columns {
                    add(q, m, k * a_n[q] * a_n[m] + tangential * a_t[q] * read[m]);
                }
            }
        }
        // Each enclosed fluid's push derivative, less (`jacobian_at`; the
        // product `enclosure_push_product`): `dp grad A(x_m) + p grad A(d /
        // 2)`, `dp = -k grad A(x_1) . d`. The first is rank one, `+k U V^T`
        // with `U` the midpoint gradients spread on the grid and `V` the end
        // gradients read from it (handed on as a low-rank term); the second
        // couples each point to its two neighbours on the polygon,
        // `grad_i A = (y_{i+1} - y_{i-1}, x_{i-1} - x_{i+1}) / 2`
        // (`area_gradient`), read here at `d / 2`: banded.
        let moved = |y: &[f64], q: usize| DVec2::new(grid.read(y, q, 0).0, grid.read(y, q, 1).0);
        for e in enclosures {
            let end = |q: usize| x[q] + moved(u, q);
            let mid = |q: usize| x[q] + 0.5 * moved(u, q);
            let pressure = enclosure_pressure(e, end);
            let count = e.points.len();
            let (mut spread, mut read) = (vec![0.0; len], vec![0.0; len]);
            for (i, &q) in e.points.iter().enumerate() {
                let (g_mid, g_end) = (
                    area_gradient(&e.points, mid, i),
                    area_gradient(&e.points, end, i),
                );
                for a in 0..2 {
                    grid.visit(q, a, |k, w, _| {
                        if grid.active[k] {
                            spread[k] += w * g_mid[a];
                        }
                        read[k] += w * g_end[a];
                    });
                }
                // `d force_i[a] / d moved_j[b]` for the two neighbours `j`,
                // negated (the push is subtracted): `p / 4` with the signs of
                // `area_gradient`.
                let (next, previous) =
                    (e.points[(i + 1) % count], e.points[(i + count - 1) % count]);
                for (j, sign) in [(next, 1.0), (previous, -1.0)] {
                    for (a, b, c) in [(0, 1, 1.0), (1, 0, -1.0)] {
                        let coefficient = -0.25 * pressure * sign * c;
                        let mut rows: Vec<(usize, f64)> = Vec::new();
                        grid.visit(q, a, |k, w, _| rows.push((k, w)));
                        grid.visit(j, b, |m, wm, _| {
                            for &(k, wk) in &rows {
                                add(k, m, coefficient * wk * wm);
                            }
                        });
                    }
                }
            }
            for value in spread.iter_mut() {
                *value *= e.penalty;
            }
            low_rank.push((spread, read));
        }
        if let Some((_, w, kappa)) = &gauge {
            low_rank.push((w.iter().map(|e| kappa * e).collect(), w.clone()));
        }
        true
    };
    let jacobian_at = |u: &[f64],
                       (held, lin): (&[ContactBranch], Option<&[Linearised]>),
                       d: &[f64]|
     -> Vec<f64> {
        let start = Instant::now();
        let size = d.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        if size == 0.0 {
            return vec![0.0; grid.len];
        }
        let base = u.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        let h = central_difference_step(grid.cell, base, size);
        // The shifted iterates `u +- h d`, built only where a difference
        // reads them (the internal force without linearisations, the
        // segments' push): the exact path with planes only never does.
        let shifted = std::cell::OnceCell::new();
        let shifted = || {
            shifted.get_or_init(|| {
                let plus: Vec<f64> = u.iter().zip(d).map(|(a, b)| a + h * b).collect();
                let minus: Vec<f64> = u.iter().zip(d).map(|(a, b)| a - h * b).collect();
                (plus, minus)
            })
        };
        // The mass exactly; the internal force exactly from the
        // linearisations, or by central differences (forward ones, one
        // evaluation fewer, left Newton short of convergence on 4 of 60
        // frame-long steps and the energy rising 0.3 percent: measured,
        // reverted).
        let scaled: Vec<f64> = d.iter().map(|e| inertia * e / (dt * dt)).collect();
        #[cfg(all(test, feature = "experimental"))]
        let part = Instant::now();
        #[cfg(all(test, feature = "experimental"))]
        {
            hooks::add_part(0, 1.0);
            hooks::add_part(1, part.duration_since(start).as_secs_f64());
        }
        let mut out = grid.mass_times(&scaled, mass, eps);
        #[cfg(all(test, feature = "experimental"))]
        let part = {
            hooks::add_part(2, part.elapsed().as_secs_f64());
            Instant::now()
        };
        match lin {
            Some(lin) => {
                let product = internal_product(lin, d);
                // The exact product against central differences of
                // the force on the same iterate.
                #[cfg(all(test, feature = "experimental"))]
                if hooks::tangent_check() {
                    let size = product.iter().fold(0.0f64, |m, e| m.max(e.abs()));
                    let gap = product
                        .iter()
                        .zip(internal(&shifted().0).iter().zip(internal(&shifted().1)))
                        .fold(0.0f64, |m, (e, (p, q))| {
                            m.max((e - (p - q) / (2.0 * h)).abs())
                        });
                    println!(
                        "tangent check: product {size:.3e}, relative gap {:.3e}",
                        gap / size.max(f64::MIN_POSITIVE)
                    );
                }
                for (o, value) in out.iter_mut().zip(product) {
                    *o += value;
                }
                #[cfg(all(test, feature = "experimental"))]
                hooks::add_part(3, part.elapsed().as_secs_f64());
            }
            None => {
                for (o, (p, m)) in out
                    .iter_mut()
                    .zip(internal(&shifted().0).iter().zip(internal(&shifted().1)))
                {
                    *o += (p - m) / (2.0 * h);
                }
            }
        }
        // Less the push's derivative with the active set frozen: a
        // smooth function then (linear against a plane; the segment's
        // normal and closest point move with `u`), by the same central
        // differences.
        if held.iter().any(|a| a.pressed) {
            let pushing = Instant::now();
            // The contacts holding a segment by central differences of
            // their push alone (the others marked free in a copy of the
            // set); the plane contacts exactly.
            let only = |segments: bool| -> Vec<ContactBranch> {
                held.iter()
                    .zip(contacts)
                    .map(|(b, c)| ContactBranch {
                        pressed: b.pressed && holds_segment(c) == segments,
                        ..*b
                    })
                    .collect()
            };
            let segment_set = only(true);
            if segment_set.iter().any(|b| b.pressed) {
                let (pp, pm) = (
                    push_with(&shifted().0, Some(&segment_set), None),
                    push_with(&shifted().1, Some(&segment_set), None),
                );
                for (o, (p, m)) in out.iter_mut().zip(pp.iter().zip(&pm)) {
                    *o -= (p - m) / (2.0 * h);
                }
            }
            let exact = plane_push_product(held, d);
            #[cfg(all(test, feature = "experimental"))]
            if push_check() {
                let plane_set = only(false);
                let (pp, pm) = (
                    push_with(&shifted().0, Some(&plane_set), None),
                    push_with(&shifted().1, Some(&plane_set), None),
                );
                let size = exact.iter().fold(0.0f64, |m, e| m.max(e.abs()));
                let gap = exact
                    .iter()
                    .zip(pp.iter().zip(&pm))
                    .fold(0.0f64, |m, (e, (p, q))| {
                        m.max((e - (p - q) / (2.0 * h)).abs())
                    });
                println!("push check: exact {size:.3e}, against differences {gap:.3e}");
            }
            for (o, value) in out.iter_mut().zip(exact) {
                *o -= value;
            }
            timed(&push_clock, pushing);
        }
        if !enclosures.is_empty() {
            for (o, value) in out.iter_mut().zip(enclosure_push_product(u, d)) {
                *o -= value;
            }
        }
        gauge_force(d, &mut out);
        #[cfg(all(test, feature = "experimental"))]
        let part = Instant::now();
        for (value, &on) in out.iter_mut().zip(&grid.active) {
            if !on {
                *value = 0.0;
            }
        }
        #[cfg(all(test, feature = "experimental"))]
        hooks::add_part(4, part.elapsed().as_secs_f64());
        // The exact Jacobian's product against this one, when asked.
        #[cfg(all(test, feature = "experimental"))]
        if let (true, Some(lin)) = (exact_check(), lin) {
            let len = grid.len;
            let mut j = vec![0.0; len * len];
            let mut low_rank = Vec::new();
            let assembled = exact_jacobian(
                u,
                held,
                lin,
                (true, true),
                &mut |k, m, value| j[k * len + m] += value,
                &mut low_rank,
            );
            for (a, b) in &low_rank {
                for k in 0..len {
                    for m in 0..len {
                        j[k * len + m] += a[k] * b[m];
                    }
                }
            }
            if assembled {
                let size = out.iter().fold(0.0f64, |m, e| m.max(e.abs()));
                let gap = (0..len)
                    .map(|k| (0..len).map(|m| j[k * len + m] * d[m]).sum::<f64>())
                    .zip(&out)
                    .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                hooks::record_exact_gap(gap / size.max(f64::MIN_POSITIVE));
            } else {
                hooks::record_exact_gap(f64::NAN);
            }
        }
        timed(&jacobian_clock, start);
        out
    };
    // The exact Jacobian of an iterate in the approximate band's ordering
    // and width, factored (`exact_factor`): none without the knob, without
    // linearisations, where a term has no assembled form, where an entry
    // falls outside the band, at a zero pivot, or where `I + V^T A^-1 U` is
    // singular (`ExactFactor::new`); each such fallback counted. The
    // inactive unknowns' rows are the identity, as the masked preconditioner
    // leaves them.
    let exact_build_clock = Cell::new(0.0);
    let exact_built = Cell::new(0u64);
    let newton_factor: SharedCell<Option<std::sync::Arc<ExactFactor>>> =
        SharedCell::new(kept_exact);
    // The exact factor's mass terms (`exact_factor_of`): this system's kept
    // ones (`Factors::mass_bases`, the same coefficient, `eps` and band
    // structure), else assembled at the first build.
    let kept_bases: Vec<MassBase> = factors.mass_bases.clone();
    let mass_base: std::sync::OnceLock<MassBase> = std::sync::OnceLock::new();
    let exact_factor_of = |u: &[f64],
                           held: &[ContactBranch],
                           lin: Option<&[Linearised]>|
     -> Option<std::sync::Arc<ExactFactor>> {
        if !exact_factor() {
            return None;
        }
        let start = Instant::now();
        let built = (|| {
            let lin = lin?;
            let len = grid.len;
            let band = structure();
            // The mass terms, the first each entry receives and the same at
            // every iterate of the solve (its `dt`, grid and active set):
            // assembled once, each build starting from a copy, so every
            // entry receives the same values in the same order.
            let key = (
                coefficient.to_bits(),
                eps.to_bits(),
                band.width,
                band.order.clone(),
            );
            let (_, base) = mass_base.get_or_init(|| {
                if let Some(kept) = kept_bases.iter().find(|b| b.0 == key) {
                    return kept.clone();
                }
                let mut lu = super::band::BandLu::new(len, band.width, band.order.clone());
                let mut outside = false;
                let assembled = exact_jacobian(
                    u,
                    held,
                    lin,
                    (true, false),
                    &mut |k, m, value| {
                        if value == 0.0 {
                            return;
                        }
                        if band.order[k].abs_diff(band.order[m]) > band.width {
                            outside = true;
                            return;
                        }
                        lu.add(k, m, value);
                    },
                    &mut Vec::new(),
                );
                (
                    key.clone(),
                    std::sync::Arc::new((assembled && !outside).then_some(lu)),
                )
            });
            let mut lu = Option::clone(base)?;
            let mut outside = false;
            let mut low_rank = Vec::new();
            let assembled = exact_jacobian(
                u,
                held,
                lin,
                (false, true),
                &mut |k, m, value| {
                    if value == 0.0 {
                        return;
                    }
                    if band.order[k].abs_diff(band.order[m]) > band.width {
                        outside = true;
                        return;
                    }
                    lu.add(k, m, value);
                },
                &mut low_rank,
            );
            if !assembled || outside {
                return None;
            }
            for (k, &active) in grid.active.iter().enumerate().take(len) {
                if !active {
                    lu.add(k, k, 1.0);
                }
            }
            if !lu.factor() {
                return None;
            }
            ExactFactor::new(lu, low_rank).map(std::sync::Arc::new)
        })();
        timed(&exact_build_clock, start);
        #[cfg(all(test, feature = "experimental"))]
        hooks::record_exact_factor(built.is_some());
        if built.is_some() {
            exact_built.set(exact_built.get() + 1);
        }
        built
    };
    // Newton's best residual so far and the iterations since it improved:
    // five without a new best (a converging step takes two to four) is a
    // stagnation, a residual whose own evaluation noise sits above the
    // tolerance, but only where the best residual reached is within that
    // noise: the internal force's round-off (`floor`) or a contact push's,
    // its penalty times its gap's round-off (`8 eps` times the gap's terms,
    // the bound `contact_allowance` already uses). Above it, Newton goes on
    // to `max_newton`. Reported, not hidden (`StepReport::stagnated`),
    // never a hang: the step's equations then hold only to that noise. The
    // one source measured so far, the discrete gradient's energy difference
    // at small increments, is removed at its root
    // (`corotated_energy_increment`); this stays as the guard. This
    // engine's own, declared. A solver exit criterion, no physics: without
    // the noise test it fired at 1e8 times the tolerance on a contact solve
    // that ran on converged in 9 to 11 iterations, and the contact passes
    // then cycled between two multiplier states to their cap (measured, a
    // sphere on a block). Framing, not proof (convex problems only): an
    // augmented Lagrangian's inner solve must be accurate against the
    // multiplier step it feeds (Eckstein and Silva, Math. Program. 141
    // (2013), eq. 12; Rockafellar's criteria).
    let noise = |u: &[f64]| -> f64 {
        let contacts_noise = contacts.iter().fold(floor, |most, c| {
            let (_, shares) = contact_geometry(grid, x, planes, u, c);
            most.max(
                contact_penalty(c, penalty)
                    * 8.0
                    * f64::EPSILON
                    * contact_round_off_scale(grid, x, planes, u, &shares),
            )
        });
        // An enclosure's push carries its area's round-off times its
        // penalty along each point's gradient.
        enclosures.iter().fold(contacts_noise, |most, e| {
            let end = |q: usize| x[q] + DVec2::new(grid.read(u, q, 0).0, grid.read(u, q, 1).0);
            let widest = (0..e.points.len())
                .map(|i| area_gradient(&e.points, end, i).length())
                .fold(0.0f64, f64::max);
            most.max(e.penalty * area_round_off(e, end) * widest)
        })
    };
    let zero = vec![0.0; grid.len];
    // A later pass of the same piece: the last pass's solution, compared
    // with the start `dt v_n` in place of the linear start (the multipliers
    // moved a little between passes, the solution with them). The residuals
    // decide, as between the two first starts. Measured on the Plasticine
    // window drop: Newton's line-search trials 2442 to 2262 on its
    // first-touch frame, the energy at frame 90 moved by 5e-7 J/m (below the
    // state's sensitivity to Newton's own end tolerance, 2.7e-6 J/m).
    let previous = reused.as_ref().and_then(|kept| kept.previous.clone());
    #[cfg(all(test, feature = "experimental"))]
    let mut starts = (admissible(&u), false);
    if let Some(previous) = previous {
        if admissible(&previous) {
            let r_previous = residual(&previous);
            if !admissible(&u) || largest(&r_previous) < largest(&r) {
                (u, r) = (previous, r_previous);
            }
        }
    } else {
        #[cfg(all(test, feature = "experimental"))]
        hooks::add_evaluation(2);
        // From the exact Jacobian at the step's start when it assembles (the
        // kept factor of this system if any, else built here and kept for
        // Newton's iterates: one factor per solve as before), else from the
        // approximate band.
        let r_zero = residual(&zero);
        if newton_factor.borrow().is_none() {
            *newton_factor.borrow_mut() =
                exact_factor_of(&zero, &branches(&zero), linearised_at(&zero).as_deref());
        }
        let solved = match newton_factor.borrow().as_ref() {
            Some(lu) => lu.solve(&r_zero),
            None => {
                #[cfg(all(test, feature = "experimental"))]
                band_read.set(true);
                band().solve(&r_zero)
            }
        };
        let linear: Vec<f64> = solved
            .iter()
            .zip(&grid.active)
            .map(|(e, &on)| if on { -e } else { 0.0 })
            .collect();
        #[cfg(all(test, feature = "experimental"))]
        {
            starts = (admissible(&u), admissible(&linear));
        }
        if admissible(&linear) {
            #[cfg(all(test, feature = "experimental"))]
            hooks::add_evaluation(2);
            let r_linear = residual(&linear);
            if !admissible(&u) || largest(&r_linear) < largest(&r) {
                (u, r) = (linear, r_linear);
            }
        }
    }
    // No admissible start among those: the start state itself (`u = 0`,
    // each point's deformation its start's), admissible whenever the step
    // starts admissible. The line search below only shortens a step from
    // its iterate toward that iterate, so from an inadmissible start no
    // trial is ever admissible, whatever the step's length (measured: a
    // soft block's impact, one point at det F ~ 0+ at the start, the
    // predictor and the linear start past it, every Newton iteration's
    // backtracking at its floor, the step halved to 1e-14 s). Test builds:
    // `EMERGE_PROBE_ADMISSIBLE_START`, under evaluation.
    #[cfg(all(test, feature = "experimental"))]
    if std::env::var_os("EMERGE_PROBE_ADMISSIBLE_START").is_some()
        && !admissible(&u)
        && admissible(&zero)
    {
        hooks::add_evaluation(2);
        r = residual(&zero);
        u = zero.clone();
    }
    report.start_residual = largest(&r) / scale;
    report.residual_allowed = (settings.newton_tolerance * scale).max(floor);
    report.grid_speed = largest(&v_n);
    #[cfg(all(test, feature = "experimental"))]
    let least_det = |w: &[f64]| {
        (0..n)
            .map(|p| deformation_at(w, p).determinant())
            .fold(f64::INFINITY, f64::min)
    };
    #[cfg(all(test, feature = "experimental"))]
    let mut homotopy_solution: Option<Vec<f64>> = None;
    #[cfg(all(test, feature = "experimental"))]
    {
        if hooks::on() {
            // Where the start's least det F sits, and how many particles
            // it inverts.
            let dets: Vec<f64> = (0..n)
                .map(|p| deformation_at(&u, p).determinant())
                .collect();
            let at = (0..n).fold(0, |a, p| if dets[p] < dets[a] { p } else { a });
            let inverted = dets.iter().filter(|&&d| d <= 0.0).count();
            hooks::line(format!(
                "start: free flight admissible {}, linear start admissible {}, start residual {:.2e} of scale {scale:.2e}, least det F {:.3e} at particle {at} x ({:.3}, {:.3}), {inverted} particles inverted, largest grid speed {:.2e}",
                starts.0,
                starts.1,
                report.start_residual,
                least_det(&u),
                x[at].x,
                x[at].y,
                report.grid_speed
            ));
        }
        if hooks::homotopy() > 0 {
            let r0 = residual(&zero);
            let precondition = |y: &[f64]| -> Vec<f64> {
                let mut z = band().solve(y);
                for (value, &on) in z.iter_mut().zip(&grid.active) {
                    if !on {
                        *value = 0.0;
                    }
                }
                z
            };
            // The same Jacobian product as the solve's, at `w`.
            let jacobian_at = |w: &[f64], d: &[f64]| -> Vec<f64> {
                let size = d.iter().fold(0.0f64, |m, e| m.max(e.abs()));
                if size == 0.0 {
                    return vec![0.0; grid.len];
                }
                let base = w.iter().fold(0.0f64, |m, e| m.max(e.abs()));
                let h = central_difference_step(grid.cell, base, size);
                let plus: Vec<f64> = w.iter().zip(d).map(|(a, b)| a + h * b).collect();
                let minus: Vec<f64> = w.iter().zip(d).map(|(a, b)| a - h * b).collect();
                let scaled: Vec<f64> = d.iter().map(|e| inertia * e / (dt * dt)).collect();
                let mut out = grid.mass_times(&scaled, mass, eps);
                for (o, (p, m)) in out.iter_mut().zip(forces(&plus).iter().zip(forces(&minus))) {
                    *o += (p - m) / (2.0 * h);
                }
                for (value, &on) in out.iter_mut().zip(&grid.active) {
                    if !on {
                        *value = 0.0;
                    }
                }
                out
            };
            let mut w = zero.clone();
            let mut lambda = 0.0f64;
            let mut increment = 1.0 / f64::from(hooks::homotopy());
            let (mut solves, mut newton_total, mut gmres_total) = (0u32, 0u32, 0u32);
            let mut least = f64::INFINITY;
            let mut outcome = String::from("reached");
            while lambda < 1.0 {
                let target = (lambda + increment).min(1.0);
                let shifted = |y: &[f64]| -> Vec<f64> {
                    residual(y)
                        .iter()
                        .zip(&r0)
                        .map(|(a, b)| a - (1.0 - target) * b)
                        .collect()
                };
                let mut y = w.clone();
                let mut ry = shifted(&y);
                let mut converged = false;
                let mut iterations = 0u32;
                loop {
                    let worst = largest(&ry);
                    if worst / scale <= settings.newton_tolerance {
                        converged = true;
                        break;
                    }
                    if iterations >= settings.max_newton || worst.is_nan() {
                        break;
                    }
                    iterations += 1;
                    let minus: Vec<f64> = ry.iter().map(|e| -e).collect();
                    let (delta, its) = gmres_from(
                        &|d: &[f64]| jacobian_at(&y, d),
                        &minus,
                        None,
                        (&precondition, &grid.active),
                        settings.gmres_tolerance,
                        settings,
                    );
                    gmres_total += its;
                    let mut t = 1.0;
                    loop {
                        let trial: Vec<f64> =
                            y.iter().zip(&delta).map(|(a, b)| a + t * b).collect();
                        if !admissible(&trial) {
                            t *= 0.5;
                            if t < 1e-12 {
                                break;
                            }
                            continue;
                        }
                        let rt = shifted(&trial);
                        if largest(&rt) < worst || t < 1e-3 {
                            y = trial;
                            ry = rt;
                            break;
                        }
                        t *= 0.5;
                    }
                }
                solves += 1;
                newton_total += iterations;
                if converged && hooks::fold() {
                    // Power iteration on J for the largest magnitude, on
                    // J^-1 (GMRES solves) for the least.
                    let size = |z: &[f64]| z.iter().map(|e| e * e).sum::<f64>().sqrt();
                    let start: Vec<f64> = (0..grid.len)
                        .map(|k| {
                            if grid.active[k] {
                                ((k * 7919) % 101) as f64 - 50.0
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let (mut z, mut largest_eig) = (start.clone(), 0.0);
                    for _ in 0..20 {
                        let norm = size(&z).max(f64::MIN_POSITIVE);
                        z.iter_mut().for_each(|e| *e /= norm);
                        z = jacobian_at(&y, &z);
                        largest_eig = size(&z);
                    }
                    let (mut z, mut least_eig) = (start, f64::INFINITY);
                    for _ in 0..12 {
                        let norm = size(&z).max(f64::MIN_POSITIVE);
                        z.iter_mut().for_each(|e| *e /= norm);
                        let (solved, _) = gmres_from(
                            &|d: &[f64]| jacobian_at(&y, d),
                            &z,
                            None,
                            (&precondition, &grid.active),
                            settings.gmres_tolerance,
                            settings,
                        );
                        z = solved;
                        least_eig = 1.0 / size(&z).max(f64::MIN_POSITIVE);
                    }
                    hooks::line(format!(
                        "fold watch at lambda {target:.4}: least |eigenvalue| {least_eig:.3e}, largest {largest_eig:.3e}, ratio {:.3e}, least det F {:.3e}",
                        least_eig / largest_eig,
                        least_det(&y)
                    ));
                }
                if converged {
                    lambda = target;
                    least = least.min(least_det(&y));
                    w = y;
                    increment = (2.0 * increment).min(1.0);
                } else {
                    increment *= 0.5;
                    if increment < 1e-4 {
                        outcome = format!(
                            "stalled at lambda {lambda:.4} (the next increment's Newton left residual {:.2e}, least det F there {:.3e})",
                            largest(&ry) / scale,
                            least_det(&y)
                        );
                        break;
                    }
                }
            }
            hooks::line(format!(
                "homotopy from u = 0: {outcome}, lambda {lambda:.4} in {solves} solves, Newton {newton_total}, GMRES {gmres_total}, least det F on the path {least:.3e}"
            ));
            if lambda >= 1.0 {
                homotopy_solution = Some(w);
            }
        }
    }
    let (mut best, mut since_best) = (f64::INFINITY, 0u32);
    loop {
        let worst = largest(&r);
        report.residual = worst / scale;
        if report.residual <= settings.newton_tolerance || worst <= floor {
            report.converged = true;
            break;
        }
        if worst < best {
            best = worst;
            since_best = 0;
        } else {
            since_best += 1;
            if since_best >= 5 && best <= noise(&u) {
                report.stagnated = true;
                break;
            }
        }
        if report.newton >= settings.max_newton {
            break;
        }
        report.newton += 1;
        // The walls' push `max(0, lambda - k g) n` is not differentiable
        // where its argument vanishes: a finite difference straddling that
        // kink has a slope set by its own step, not one linear operator
        // (measured: GMRES unable to lower the linear residual, Newton
        // stalled at 3-7e-8 on steps where two bodies touched with no
        // force). Semismooth Newton instead (Ito and Kunisch, M2AN 37
        // (2003), Prop. 1.1 and Remark 2.1, the primal-dual active set):
        // the push's generalized derivative with the active set frozen at
        // this iterate, a contact active iff `lambda - k g > 0` (the tie
        // taken inactive), applied exactly; the internal force alone by
        // finite differences.
        let held = branches(&u);
        #[cfg(all(test, feature = "experimental"))]
        if !held.is_empty() {
            hooks::record_pressed(held.iter().map(|b| b.pressed).collect());
        }
        let lin = linearised_at(&u);
        let jacobian = |d: &[f64]| jacobian_at(&u, (&held, lin.as_deref()), d);
        #[cfg(all(test, feature = "experimental"))]
        hooks::record_condition(&jacobian, grid, mass);
        #[cfg(all(test, feature = "experimental"))]
        if hooks::preconditioned_wanted() {
            let built = &factors.jacobian[0].1;
            let own = grid.approximate_jacobian((mass, v0, solids), eps, coefficient, built);
            let quarter =
                grid.approximate_jacobian((mass, v0, solids), eps, 0.25 * coefficient, built);
            hooks::record_preconditioned(&jacobian, grid, (&own, &quarter));
        }
        let minus_r: Vec<f64> = r.iter().map(|e| -e).collect();
        // The exact factor, when asked (`exact_factor_of`): the one kept for
        // this system (`Factors::exact`), else this iterate's, kept for the
        // later iterates and solves.
        if newton_factor.borrow().is_none() {
            *newton_factor.borrow_mut() = exact_factor_of(&u, &held, lin.as_deref());
        }
        // Read in place: a copy per iterate moved the whole factor, `n (3 w
        // + 1)` numbers, each time.
        let exact = newton_factor.borrow();
        let precondition = |y: &[f64]| -> Vec<f64> {
            match exact.as_ref() {
                Some(lu) => {
                    let start = Instant::now();
                    let mut z = lu.solve(y);
                    for (value, &on) in z.iter_mut().zip(&grid.active) {
                        if !on {
                            *value = 0.0;
                        }
                    }
                    timed(&precondition_clock, start);
                    z
                }
                None => precondition(y),
            }
        };
        // A fixed linear tolerance: Eisenstat and Walker's forcing term
        // (choice 2, capped at 0.1) left Newton short of convergence on 14
        // and 16 of 60 frame-long steps (measured, reverted).
        let start = Instant::now();
        let (delta, iterations, stopped_on) = gmres_reporting(
            &jacobian,
            &minus_r,
            None,
            (&precondition, &grid.active),
            settings.gmres_tolerance,
            settings,
        );
        report.timing.gmres += start.elapsed().as_secs_f64();
        report.gmres += iterations;
        // The replay: the true residual `|b - J delta| / |b|` at GMRES's exit,
        // and, with a reused factor, the same system solved with the exact one.
        #[cfg(all(test, feature = "experimental"))]
        if hooks::gmres_replay() {
            let size = |y: &[f64]| y.iter().map(|e| e * e).sum::<f64>().sqrt();
            let true_residual = |d: &[f64]| {
                let jd = jacobian(d);
                let gap: Vec<f64> = jd
                    .iter()
                    .zip(&minus_r)
                    .zip(&grid.active)
                    .map(|((a, b), &on)| if on { b - a } else { 0.0 })
                    .collect();
                size(&gap) / size(&minus_r).max(f64::MIN_POSITIVE)
            };
            let used = (iterations, true_residual(&delta));
            match &exact_band {
                Some(exact) => {
                    let precondition_exact = |y: &[f64]| -> Vec<f64> {
                        let mut z = exact.solve(y);
                        for (value, &on) in z.iter_mut().zip(&grid.active) {
                            if !on {
                                *value = 0.0;
                            }
                        }
                        z
                    };
                    let (d2, i2) = gmres_from(
                        &jacobian,
                        &minus_r,
                        None,
                        (&precondition_exact, &grid.active),
                        settings.gmres_tolerance,
                        settings,
                    );
                    hooks::record_reused(used, (i2, true_residual(&d2)));
                }
                None => hooks::record_own(used),
            }
        }
        // What GMRES reached: `|J delta + R| / |R|`.
        #[cfg(all(test, feature = "experimental"))]
        let reached = if hooks::on() {
            let size = |y: &[f64]| y.iter().map(|e| e * e).sum::<f64>().sqrt();
            let jd = jacobian(&delta);
            let gap: Vec<f64> = jd.iter().zip(&r).map(|(a, b)| a + b).collect();
            size(&gap) / size(&r).max(f64::MIN_POSITIVE)
        } else {
            0.0
        };
        // Backtracking line search with the sufficient-decrease (Armijo)
        // condition on the sum-of-squares merit function
        // `f = |R|^2 / 2` (Nocedal and Wright, Numerical Optimization, 2nd
        // ed., Algorithm 3.1 with condition 3.4, applied to the merit
        // function of eq. 11.35 as in section 11.5): accept the first
        // `t = 1, rho, rho^2, ...` with
        // `f(u + t delta) <= f(u) + c1 t grad f . delta`.
        // The slope `grad f . delta = R . J delta` is formed with one
        // Jacobian product, not taken as the exact Newton step's `-|R|^2`
        // (eq. 11.38), because GMRES stops at a tolerance: for such an
        // inexact step the slope is only bounded by `(eta^2 - 1) |R|^2 / 2`
        // (section 11.5, after eq. 11.41), and a direction with a
        // non-negative slope is refused. `c1 = 1e-4` is the book's typical
        // value (section 3.1, after eq. 3.4) and `rho = 1/2` the contraction
        // factor this search already used (Algorithm 3.1 asks only
        // `rho` in (0, 1)); both are the book's iteration parameters, not
        // physics. The merit is the squared 2-norm, not the max-norm of the
        // convergence test, because the descent property of the Newton step
        // (eq. 11.38) holds for the 2-norm merit; convergence is still
        // judged on the max-norm above. When no `t` down to `1e-12`
        // satisfies the condition (or the trials stay inadmissible), no step
        // is taken and the solve ends not converged, so the step controller
        // refuses the try and cuts the step: a step that does not decrease
        // the merit is never accepted. The floor `1e-12` is a round-off
        // bound on the search's length, this engine's own: the condition is
        // satisfied for small enough `t` in exact arithmetic (section 3.1,
        // Algorithm 3.1).
        const ARMIJO_C1: f64 = 1e-4;
        const CONTRACTION: f64 = 0.5;
        const SHORTEST_STEP: f64 = 1e-12;
        let merit = |y: &[f64]| 0.5 * y.iter().map(|e| e * e).sum::<f64>();
        let merit_now = merit(&r);
        // The slope `R . J delta`, formed only when a decision needs it.
        // GMRES solved `J delta = b - r_g` with `b = -R` on the active
        // entries, so `R . J delta = -|R|^2 - R . r_g`, and by Cauchy-Schwarz
        // it lies within `|R| |r_g|` of `-|R|^2`, widened by the round-off of
        // forming it (`m eps |R| (|R| + |r_g|)`, `m` the active entries):
        // the bracket `[low, high]` (N&W sec. 11.5, the bound this search's
        // comment cites). Rounding is monotone, so a trial that passes the
        // condition with `low` in place of the slope passes it with the
        // slope, and one that fails it with `high` fails it with the slope:
        // those decisions are the same bits as with the slope formed. Only a
        // trial between the two forms it (and a GMRES run that did not meet
        // its tolerance always does). Declared:
        // when GMRES stops at a cycle's end, `|r_g|` is its Givens
        // recurrence's `|g|`, equal to the explicit residual only to its own
        // round-off, so the bracket is not a strict proof there; the probes'
        // check (`EMERGE_PROBE_SLOPE_CHECK`) forms the slope at every trial
        // and counts differing decisions: none over the impact probe's 4637
        // line searches.
        let slope_formed = std::cell::OnceCell::new();
        let slope = || {
            *slope_formed.get_or_init(|| {
                #[cfg(all(test, feature = "experimental"))]
                hooks::add_slope_product();
                let jd = jacobian(&delta);
                r.iter()
                    .zip(&jd)
                    .zip(&grid.active)
                    .map(|((a, b), &on)| if on { a * b } else { 0.0 })
                    .sum::<f64>()
            })
        };
        let bracket = stopped_on.map(|reached| {
            let (square, count) = r
                .iter()
                .zip(&grid.active)
                .filter(|&(_, &on)| on)
                .fold((0.0f64, 0usize), |(s, c), (a, _)| (s + a * a, c + 1));
            let size = square.sqrt();
            let half = size * reached + count as f64 * f64::EPSILON * size * (size + reached);
            (-square - half, -square + half)
        });
        #[cfg(all(test, feature = "experimental"))]
        hooks::add_slope_decision();
        let descent = match bracket {
            Some((_, high)) if high < 0.0 => true,
            Some((low, _)) if low >= 0.0 => false,
            _ => slope() < 0.0,
        };
        let mut t = 1.0;
        let mut accepted = false;
        // Whether every trial was inadmissible (the probes' count).
        #[cfg(all(test, feature = "experimental"))]
        let mut only_inadmissible = true;
        if descent {
            while t >= SHORTEST_STEP {
                let trial: Vec<f64> = u.iter().zip(&delta).map(|(a, b)| a + t * b).collect();
                if admissible(&trial) {
                    #[cfg(all(test, feature = "experimental"))]
                    {
                        only_inadmissible = false;
                    }
                    #[cfg(all(test, feature = "experimental"))]
                    hooks::add_evaluation(if t == 1.0 { 3 } else { 4 });
                    let rt = residual(&trial);
                    // A NaN merit fails the comparison and backtracks.
                    let value = merit(&rt);
                    let passes = match bracket {
                        Some((low, _)) if value <= merit_now + ARMIJO_C1 * t * low => true,
                        Some((_, high)) if value > merit_now + ARMIJO_C1 * t * high => false,
                        _ => value <= merit_now + ARMIJO_C1 * t * slope(),
                    };
                    // The decision's margin: how far the merit sits beyond the
                    // bracket edge it was decided against, over the edge's
                    // half-width (`c1 t (high - low) / 2`).
                    #[cfg(all(test, feature = "experimental"))]
                    if let Some((low, high)) = bracket
                        && value.is_finite()
                    {
                        let half = 0.5 * ARMIJO_C1 * t * (high - low);
                        let (below, above) = (
                            merit_now + ARMIJO_C1 * t * low,
                            merit_now + ARMIJO_C1 * t * high,
                        );
                        if value <= below {
                            hooks::add_slope_margin((below - value) / half);
                        } else if value > above {
                            hooks::add_slope_margin((value - above) / half);
                        }
                    }
                    #[cfg(all(test, feature = "experimental"))]
                    if hooks::slope_check() {
                        let formed = value <= merit_now + ARMIJO_C1 * t * slope();
                        hooks::add_slope_mismatch(usize::from(formed != passes));
                    }
                    if passes {
                        u = trial;
                        r = rt;
                        accepted = true;
                        break;
                    }
                }
                t *= CONTRACTION;
            }
        }
        if !accepted {
            #[cfg(all(test, feature = "experimental"))]
            if only_inadmissible && descent {
                hooks::add_inadmissible_exit();
                // The tested points that refuse the smallest trial: their
                // index, det F at the current iterate and at the trial, and
                // their reference volume.
                let tiny: Vec<f64> = u
                    .iter()
                    .zip(&delta)
                    .map(|(a, b)| a + SHORTEST_STEP * b)
                    .collect();
                if let Some(p) = (0..n).find(|&p| {
                    v0[p] > 0.0
                        && (deformation_at(&tiny, p).determinant() <= 0.0 || through_axis(&tiny, p))
                }) {
                    hooks::set_inadmissible_point((
                        p,
                        deformation_at(&u, p).determinant(),
                        deformation_at(&tiny, p).determinant(),
                        v0[p],
                    ));
                }
            }
            // Within the evaluation noise a decrease cannot be resolved:
            // that is the stagnation already declared above.
            if worst <= noise(&u) {
                report.stagnated = true;
            }
            break;
        }
        #[cfg(all(test, feature = "experimental"))]
        if hooks::on() {
            hooks::line(format!(
                "newton {}: residual {:.2e} -> {:.2e}, GMRES {iterations} reaching {reached:.1e}, step length {t:.1e}, least det F {:.3e}",
                report.newton,
                worst / scale,
                largest(&r) / scale,
                least_det(&u)
            ));
        }
    }
    report.residual_work = r.iter().zip(&u).map(|(a, b)| (a * b).abs()).sum();
    report.admitted_work = report.residual_allowed * u.iter().map(|b| b.abs()).sum::<f64>();
    report.residual_force =
        (0..grid.len)
            .filter(|&k| grid.active[k])
            .fold(DVec2::ZERO, |sum, k| {
                let mut e = DVec2::ZERO;
                e[grid.axis_of[k]] = r[k];
                sum + e
            });
    report.force_round_off = force_round_off;
    // The mirrors' push (`StepReport::mirror_force`): the points' momentum rate
    // is `sum_k L_k a_k` (the lumped mass is the points' mass carried through
    // the same weights), so whatever the rows' sum adds to it beyond the loads
    // on the points is the folding's. The internal force's evaluation here is
    // a reading, not the solve's: its count is kept out.
    #[cfg(all(test, feature = "experimental"))]
    if hoop.is_some() {
        let counted = evaluations.get();
        let rows = raw(&u);
        evaluations.set(counted);
        let pushed = if contacts.is_empty() {
            vec![0.0; grid.len]
        } else {
            push(&u)
        };
        let mut loads = (0..n).fold(DVec2::ZERO, |sum, p| {
            sum + mass[p] * body.map_or(gravity, |body| body[p])
        });
        loads += super::axisymmetric::point_loads_total();
        let (mut reaction, mut net) = (-loads, DVec2::ZERO);
        for k in 0..grid.len {
            let a = grid.axis_of[k];
            let accel = inertia * (u[k] / dt - v_n[k]) / dt;
            reaction[a] += grid.lumped[k] * accel - rows[k];
            net[a] += pushed[k];
        }
        report.mirror_force = reaction;
        report.contact_net_force = net;
    }
    #[cfg(all(test, feature = "experimental"))]
    if hooks::on() {
        let distance = homotopy_solution.as_ref().map_or(String::new(), |w| {
            let gap = u
                .iter()
                .zip(w)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            let size = w.iter().fold(0.0f64, |m, e| m.max(e.abs()));
            format!(
                ", largest gap to the homotopy's solution {:.2e} of its largest {size:.2e}",
                gap
            )
        });
        hooks::line(format!(
            "end: converged {}, residual {:.2e}, Newton {}, GMRES {}{distance}",
            report.converged, report.residual, report.newton, report.gmres
        ));
    }
    #[cfg(all(test, feature = "experimental"))]
    if lagrangian && hooks::viscosity() > 0.0 {
        let viscous = parallel_scatter(grid.len, n, |p, acc| {
            let f1 = deformation_at(&u, p);
            let f0 = f_now[p];
            let end: [DVec2; 2] = [0, 1].map(|a| {
                let (_, gu) = grid.read(&u, p, a);
                let (_, gv) = grid.read(&v_n, p, a);
                2.0 * gu / dt - gv
            });
            let f_dot = DMat2::from_cols(
                DVec2::new(end[0].x, end[1].x),
                DVec2::new(end[0].y, end[1].y),
            );
            let first =
                v0[p] * (0.5 * (f0 + f1)) * solids[p].viscous_stress(f1, f_dot, hooks::viscosity());
            for a in 0..2 {
                let row = first.row(a);
                grid.visit(p, a, |k, _, g| acc[k] += row.dot(g));
            }
        });
        hooks::set_viscous_work(viscous.iter().zip(&u).map(|(f, d)| f * d).sum());
    }
    report.phases = [
        0.0,
        projected_at,
        banded_at - projected_at,
        clock.elapsed().as_secs_f64() - banded_at,
        0.0,
    ];
    // The responses to the active multipliers, with the sets frozen at the
    // solution: each column one more linear solve with Newton's own
    // Jacobian and preconditioner, started from the same contact's last
    // response (`Factors::responses`): to the same tolerance, fewer
    // iterations when a pass moved the displacement little.
    let mut responses = Vec::new();
    let responding = Instant::now();
    let jacobian_before_responses = jacobian_clock.get();
    if wants_responses && report.converged && !contacts.is_empty() {
        let held = branches(&u);
        #[cfg(all(test, feature = "experimental"))]
        if !held.is_empty() {
            hooks::record_pressed(held.iter().map(|b| b.pressed).collect());
        }
        let lin = linearised_at(&u);
        let jacobian = |d: &[f64]| jacobian_at(&u, (&held, lin.as_deref()), d);
        // The kept exact factor, when asked, else the converged iterate's.
        if newton_factor.borrow().is_none() {
            *newton_factor.borrow_mut() = exact_factor_of(&u, &held, lin.as_deref());
        }
        // Read in place: a copy per iterate moved the whole factor, `n (3 w
        // + 1)` numbers, each time.
        let exact = newton_factor.borrow();
        let precondition = |y: &[f64]| -> Vec<f64> {
            match exact.as_ref() {
                Some(lu) => {
                    let start = Instant::now();
                    let mut z = lu.solve(y);
                    for (value, &on) in z.iter_mut().zip(&grid.active) {
                        if !on {
                            *value = 0.0;
                        }
                    }
                    timed(&precondition_clock, start);
                    z
                }
                None => precondition(y),
            }
        };
        let base = push_with(&u, Some(&held), None);
        // Each response's right-hand side and start, in the contacts' order.
        let mut tasks = Vec::new();
        for (i, branch) in held.iter().enumerate() {
            if !branch.pressed {
                continue;
            }
            let sticking = friction.frictional(&contacts[i], planes) && branch.slip == 0.0;
            for tangential in [false, true] {
                if tangential && !sticking {
                    continue;
                }
                let mut b = push_with(&u, Some(&held), Some((i, tangential, 1.0)));
                for ((value, &before), &on) in b.iter_mut().zip(&base).zip(&grid.active) {
                    *value = if on { *value - before } else { 0.0 };
                }
                let key = contacts[i].key;
                let last = factors
                    .responses
                    .iter()
                    .find(|(k, t, _)| *k == key && *t == tangential)
                    .map(|(_, _, du)| du.as_slice());
                #[cfg(all(test, feature = "experimental"))]
                let last = last.filter(|_| !hooks::cold_responses());
                tasks.push((i, tangential, key, b, last));
            }
        }
        // The responses are independent linear solves: solved in parallel,
        // each the same computation as alone, and gathered in the same
        // order, so they are bitwise the serial ones.
        let solved: Vec<(Vec<f64>, u32, f64)> = tasks
            .par_iter()
            .map(|(_, _, _, b, last)| {
                let start = Instant::now();
                let (du, iterations) = gmres_from(
                    &jacobian,
                    b,
                    *last,
                    (&precondition, &grid.active),
                    settings.gmres_tolerance,
                    settings,
                );
                (du, iterations, start.elapsed().as_secs_f64())
            })
            .collect();
        #[cfg(all(test, feature = "experimental"))]
        hooks::add_responses_solved(tasks.len());
        let mut computed = Vec::new();
        for ((i, tangential, key, _, _), (du, iterations, seconds)) in tasks.iter().zip(solved) {
            report.timing.gmres += seconds;
            report.gmres += iterations;
            computed.push((*key, *tangential, du.clone()));
            responses.push(Response {
                contact: *i,
                tangential: *tangential,
                du,
            });
        }
        factors.responses = computed;
    }
    #[cfg(all(test, feature = "experimental"))]
    hooks::record_band_read(band_built.get() > 0, band_read.get());
    {
        if let Some(lu) = newton_factor.into_inner() {
            factors.exact.insert(0, (exact_key.0, exact_key.1, lu));
            factors.exact.truncate(JACOBIAN_FACTORS);
        }
        if let Some(base) = mass_base.into_inner()
            && !factors.mass_bases.iter().any(|b| b.0 == base.0)
        {
            factors.mass_bases.insert(0, base);
            factors.mass_bases.truncate(JACOBIAN_FACTORS);
        }
    }
    report.timing.responses = responding.elapsed().as_secs_f64();
    report.timing.residual = residual_clock.get();
    report.timing.jacobian = jacobian_clock.get();
    report.timing.internal_evaluations = evaluations.get();
    report.timing.linearisation = linearise_clock.get();
    report.timing.push_derivative = push_clock.get();
    report.timing.responses_jacobian = jacobian_clock.get() - jacobian_before_responses;
    report.timing.preconditioner_solve = precondition_clock.get();
    report.timing.preconditioner_build = banded_at - projected_at;
    {
        report.timing.preconditioner_build += exact_build_clock.get();
        report.timing.factorizations = band_built.get() + exact_built.get();
    }
    // At rest no dashpot works (`statics`).
    let dissipated = if !statics && solids.iter().any(Elastic::is_viscous) {
        (0..n)
            .map(|p| {
                if !solids[p].is_viscous() || v0[p] <= 0.0 {
                    return 0.0;
                }
                let (f0, f1) = (f_now[p], deformation_at(&u, p));
                v0[p]
                    * solids[p].viscous_dissipation_over(
                        f0.transpose() * f0,
                        f1.transpose() * f1,
                        dt,
                    )
            })
            .collect()
    } else {
        Vec::new()
    };
    // The active fibers' work over the step, each particle's `V_0 1/2
    // S_act(C_m) : dC` (`Elastic::active_work_over`): energy the muscles put
    // in, which the ledger books beside the heat. None at rest.
    if !statics && solids.iter().any(Elastic::is_active) {
        report.active = (0..n)
            .filter(|&p| solids[p].is_active() && v0[p] > 0.0)
            .map(|p| {
                let (f0, f1) = (f_now[p], deformation_at(&u, p));
                v0[p] * solids[p].active_work_over(f0.transpose() * f0, f1.transpose() * f1)
            })
            .sum();
    }
    // The measured error estimate of this converged step (`estimate`),
    // when a probe samples it; it changes nothing here.
    #[cfg(all(test, feature = "experimental"))]
    if hooks::lobatto_wanted() {
        let mut applied = external.clone();
        if !contacts.is_empty() {
            applied.iter_mut().zip(push(&u)).for_each(|(a, p)| *a += p);
        }
        let mass_factor = factors.mass.as_ref().expect("factored above");
        hooks::record_lobatto(estimate::lobatto_error(&estimate::Converged {
            grid,
            mass,
            v0,
            solids,
            f_start: f_now,
            lagrangian,
            dt,
            eps,
            mass_factor,
            applied,
            u: &u,
            v_n: &v_n,
        }));
    }
    #[cfg(all(test, feature = "experimental"))]
    {
        hooks::add_part(7, 1.0);
        hooks::add_part(8, solve_clock.elapsed().as_secs_f64());
        hooks::add_part(9, f64::from(report.newton));
    }
    // The taken start parts back in place, as they came.
    if let Some(mut kept) = reused {
        let mut forces = std::mem::take(&mut *kept_forces.borrow_mut());
        if forces.len() > kept_force_count {
            kept.previous_force = forces.pop();
        }
        kept.forces = forces;
        kept.external = external;
        kept.previous_linear = kept_linear;
        factors.start = Some(Some(kept));
    }
    if let (Some(Some(parts)), Some((at, force))) =
        (factors.start.as_mut(), last_force.borrow_mut().take())
        && same(&at, &u)
    {
        let points = last_stresses
            .borrow()
            .as_ref()
            .filter(|(kept_at, _)| same(kept_at, &u))
            .map(|(_, points)| points.clone());
        parts.previous_force = Some((at, force, points));
    }
    if let (Some(Some(parts)), Some((at, lin))) =
        (factors.start.as_mut(), last_linear.borrow_mut().take())
        && same(&at, &u)
    {
        parts.previous_linear = Some((at, lin));
    }
    Solution {
        u,
        v_n,
        report,
        responses,
        dissipated,
        tangential_penalty: tangential,
    }
}
