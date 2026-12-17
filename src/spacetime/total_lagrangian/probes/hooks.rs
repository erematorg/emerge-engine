use std::cell::{Cell, RefCell};

/// The discrete gradient's base stress (`Elastic::algorithmic_stress`):
/// the midpoint strain's (off) or the average of the two ends' (on). A
/// process-wide switch, as the stress is evaluated on the worker threads.
static TRAPEZOID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_trapezoid(on: bool) {
    TRAPEZOID.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The multipliers' responses started from zero instead of from their last
/// ones (`Factors::responses`), to compare the warm start: a process-wide
/// switch, set between frames.
static COLD_RESPONSES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_cold_responses(on: bool) {
    COLD_RESPONSES.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn cold_responses() -> bool {
    COLD_RESPONSES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Every try of the step controller printed (`controlled_step`), as
/// `EMERGE_PROBE_CONTROL_TRACE` does, switched on for one frame by a probe.
static CONTROL_TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_control_trace(on: bool) {
    CONTROL_TRACE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn control_trace() -> bool {
    CONTROL_TRACE.load(std::sync::atomic::Ordering::Relaxed)
}

/// A probe's wall-clock deadline for the calling thread's steps, checked
/// after every try of the step controller (`controlled_step`): a frame
/// stalled at the estimator's floor never returns, so a budget read
/// between frames never fires (measured, a scene 9 h in one frame).
/// Past it the try panics with `DEADLINE_PANIC`, for the probe to catch.
pub(crate) const DEADLINE_PANIC: &str = "probe deadline passed inside a frame";

thread_local! {
    static DEADLINE: std::cell::Cell<Option<std::time::Instant>> =
        const { std::cell::Cell::new(None) };
}

pub(crate) fn set_deadline(at: Option<std::time::Instant>) {
    DEADLINE.with(|d| d.set(at));
}

pub(super) fn check_deadline() {
    if DEADLINE
        .with(|d| d.get())
        .is_some_and(|at| std::time::Instant::now() > at)
    {
        panic!("{DEADLINE_PANIC}");
    }
}

/// The contacts' gap tolerance without its resolution floor
/// (`contact::gap_resolution`), as it was before it, to compare: a
/// process-wide switch, set between frames, or on for the whole run when
/// the environment variable `EMERGE_PROBE_NO_RESOLUTION_FLOOR` is set.
static NO_RESOLUTION_FLOOR: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_no_resolution_floor(on: bool) {
    NO_RESOLUTION_FLOOR.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn no_resolution_floor() -> bool {
    static FROM_ENVIRONMENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    NO_RESOLUTION_FLOOR.load(std::sync::atomic::Ordering::Relaxed)
        || *FROM_ENVIRONMENT
            .get_or_init(|| std::env::var_os("EMERGE_PROBE_NO_RESOLUTION_FLOOR").is_some())
}

/// The MAC grid's staggered lattices instead of the collocated ones
/// (`lattices`), to compare: on when the environment variable
/// `EMERGE_PROBE_STAGGERED` is set.
pub(super) fn staggered() -> bool {
    std::env::var_os("EMERGE_PROBE_STAGGERED").is_some()
}

pub(super) fn trapezoid() -> bool {
    TRAPEZOID.load(std::sync::atomic::Ordering::Relaxed)
}

/// The same base in `P` instead of `S` (`Elastic::trapezoid_first_pk`):
/// a diagnostic of the `F_mid S` product, not momentum-exact.
static TRAPEZOID_P: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_trapezoid_p(on: bool) {
    TRAPEZOID_P.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn trapezoid_p() -> bool {
    TRAPEZOID_P.load(std::sync::atomic::Ordering::Relaxed)
}

/// The stress as Gonzalez's split of the energy into its deviatoric
/// and volumetric parts (`Elastic::split_stress`).
static SPLIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_split(on: bool) {
    SPLIT.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn split() -> bool {
    SPLIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The split's volumetric part as `p cof(F_n+1/2)` in `P` instead of
/// `F_n+1/2 2 p dG(C_n, C_n+1)` (`Elastic::cofactor_volumetric`).
static COFACTOR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_cofactor(on: bool) {
    COFACTOR.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn cofactor() -> bool {
    COFACTOR.load(std::sync::atomic::Ordering::Relaxed)
}

/// The split's volumetric base on its own: 0 as the deviatoric one, 1
/// the midpoint strain's, 2 the two ends' average.
static VOLUMETRIC_BASE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub(crate) fn set_volumetric_base(base: u8) {
    VOLUMETRIC_BASE.store(base, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn volumetric_base() -> u8 {
    VOLUMETRIC_BASE.load(std::sync::atomic::Ordering::Relaxed)
}

/// The Kelvin-Voigt factor `beta` (s) of `Elastic::viscous_stress`, as
/// the bits of an `f64`; zero: no viscous stress.
static VISCOSITY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn set_viscosity(beta: f64) {
    VISCOSITY.store(beta.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn viscosity() -> f64 {
    f64::from_bits(VISCOSITY.load(std::sync::atomic::Ordering::Relaxed))
}

/// The viscous work of the last converged solve, `u . f_v` per unit
/// density: the heat the step books (its sign is not guaranteed per
/// step by this discretization, so it is reported, not assumed).
static VISCOUS_WORK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn set_viscous_work(work: f64) {
    VISCOUS_WORK.store(work.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn viscous_work() -> f64 {
    f64::from_bits(VISCOUS_WORK.load(std::sync::atomic::Ordering::Relaxed))
}

/// Each particle's cell for a `Theta` constant per cell
/// (`Elastic::mixed_stress`), with the number of cells.
pub(crate) type Cells = std::sync::Arc<(Vec<usize>, usize)>;

/// The cells in use; `None`: off.
static CELLS: std::sync::RwLock<Option<Cells>> = std::sync::RwLock::new(None);

pub(crate) fn set_cells(cells: Option<(Vec<usize>, usize)>) {
    *CELLS.write().expect("cells lock") = cells.map(std::sync::Arc::new);
}

pub(super) fn cells() -> Option<Cells> {
    CELLS.read().expect("cells lock").clone()
}

/// Faces whose unknowns carry no inertia, as (lattice, i, j): their
/// rows and columns of the mass are zero (`Grid::massless`).
pub(crate) type Massless = std::sync::Arc<Vec<(usize, usize, usize)>>;

/// The massless faces in use; `None`: off.
static MASSLESS: std::sync::RwLock<Option<Massless>> = std::sync::RwLock::new(None);

pub(crate) fn set_massless(faces: Option<Vec<(usize, usize, usize)>>) {
    *MASSLESS.write().expect("massless lock") = faces.map(std::sync::Arc::new);
}

pub(super) fn massless() -> Option<Massless> {
    MASSLESS.read().expect("massless lock").clone()
}

thread_local! {
    static TRACE: RefCell<Option<Vec<Vec<String>>>> = const { RefCell::new(None) };
    static HOMOTOPY: Cell<u32> = const { Cell::new(0) };
    static FOLD: Cell<bool> = const { Cell::new(false) };
    static TORQUE: Cell<Option<(f64, f64)>> = const { Cell::new(None) };
}

/// Records, at each `step_total_lagrangian_contact`, the particles'
/// angular momentum change the step gives (`sum m x_mid x dv`) and the
/// share of it the contacts' push alone gives (`dt M^-1 push` in place
/// of `dv`); `take_torque` reads the last.
pub(crate) fn watch_torque(on: bool) {
    TORQUE.with(|t| t.set(on.then_some((0.0, 0.0))));
}

pub(crate) fn take_torque() -> Option<(f64, f64)> {
    TORQUE.with(Cell::get)
}

pub(super) fn torque_on() -> bool {
    TORQUE.with(|t| t.get().is_some())
}

pub(super) fn set_torque(value: (f64, f64)) {
    TORQUE.with(|t| t.set(Some(value)));
}

/// Starts recording; `increments > 0` also runs the homotopy, starting
/// with that many load increments, at every solve.
pub(crate) fn start(increments: u32) {
    TRACE.with(|t| *t.borrow_mut() = Some(Vec::new()));
    HOMOTOPY.with(|h| h.set(increments));
}

/// Stops recording: the lines of every solve, one list per solve.
pub(crate) fn finish() -> Vec<Vec<String>> {
    HOMOTOPY.with(|h| h.set(0));
    TRACE.with(|t| t.borrow_mut().take().unwrap_or_default())
}

pub(super) fn on() -> bool {
    TRACE.with(|t| t.borrow().is_some())
}

pub(super) fn homotopy() -> u32 {
    HOMOTOPY.with(Cell::get)
}

/// Also estimate, at every point the homotopy reaches, the Jacobian's
/// eigenvalues of least and largest magnitude (a fold of the step's
/// equations makes the least one vanish).
pub(crate) fn watch_fold(on: bool) {
    FOLD.with(|f| f.set(on));
}

pub(super) fn fold() -> bool {
    FOLD.with(Cell::get)
}

pub(super) fn begin_solve() {
    TRACE.with(|t| {
        if let Some(all) = t.borrow_mut().as_mut() {
            all.push(Vec::new());
        }
    });
}

pub(super) fn line(text: String) {
    TRACE.with(|t| {
        if let Some(current) = t.borrow_mut().as_mut().and_then(|all| all.last_mut()) {
            current.push(text);
        }
    });
}

/// The condition probe: per Newton iteration of the next `samples` ones,
/// the active unknowns' count and the infinity-norm condition numbers of
/// the Jacobian and of the consistent mass, `|A|_inf |A^-1|_inf`, each
/// assembled dense column by column from the solve's own products.
/// Process-wide (the tries may run on worker threads).
static CONDITION: std::sync::Mutex<(usize, Vec<ConditionRow>)> =
    std::sync::Mutex::new((0, Vec::new()));

/// One Newton iteration's row: the active unknowns, the Jacobian's and the
/// mass's `kappa_inf`.
pub(crate) type ConditionRow = (usize, f64, f64);

pub(crate) fn watch_condition(samples: usize) {
    *CONDITION.lock().expect("condition lock") = (samples, Vec::new());
}

pub(crate) fn take_condition() -> Vec<ConditionRow> {
    std::mem::take(&mut CONDITION.lock().expect("condition lock").1)
}

/// `|A|_inf |A^-1|_inf` of the dense `n` by `n` row-major `a`, the inverse
/// by Gaussian elimination with partial pivoting; infinite when a pivot
/// vanishes.
fn condition_inf(mut a: Vec<f64>, n: usize) -> f64 {
    let norm = |m: &[f64]| {
        (0..n)
            .map(|i| m[i * n..(i + 1) * n].iter().map(|e| e.abs()).sum::<f64>())
            .fold(0.0f64, f64::max)
    };
    let size = norm(&a);
    let mut inverse: Vec<f64> = (0..n * n)
        .map(|k| if k / n == k % n { 1.0 } else { 0.0 })
        .collect();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))
            .expect("a row");
        if a[pivot * n + col] == 0.0 {
            return f64::INFINITY;
        }
        for k in 0..n {
            a.swap(col * n + k, pivot * n + k);
            inverse.swap(col * n + k, pivot * n + k);
        }
        let d = a[col * n + col];
        for k in 0..n {
            a[col * n + k] /= d;
            inverse[col * n + k] /= d;
        }
        for row in 0..n {
            let factor = a[row * n + col];
            if row == col || factor == 0.0 {
                continue;
            }
            for k in 0..n {
                a[row * n + k] -= factor * a[col * n + k];
                inverse[row * n + k] -= factor * inverse[col * n + k];
            }
        }
    }
    size * norm(&inverse)
}

/// Records one Newton iteration's condition numbers while the probe asks
/// for samples (`watch_condition`).
pub(super) fn record_condition(
    jacobian: &dyn Fn(&[f64]) -> Vec<f64>,
    grid: &super::Grid,
    mass: &[f64],
) {
    {
        let state = CONDITION.lock().expect("condition lock");
        if state.0 == 0 {
            return;
        }
    }
    let unknowns: Vec<usize> = (0..grid.len).filter(|&k| grid.active[k]).collect();
    let n = unknowns.len();
    let (mut j, mut m) = (vec![0.0; n * n], vec![0.0; n * n]);
    for (c, &column) in unknowns.iter().enumerate() {
        let mut unit = vec![0.0; grid.len];
        unit[column] = 1.0;
        let (jc, mc) = (jacobian(&unit), grid.mass_times(&unit, mass, 0.0));
        for (r, &row) in unknowns.iter().enumerate() {
            j[r * n + c] = jc[row];
            m[r * n + c] = mc[row];
        }
    }
    let row = (n, condition_inf(j, n), condition_inf(m, n));
    let mut state = CONDITION.lock().expect("condition lock");
    if state.0 > 0 {
        state.0 -= 1;
        state.1.push(row);
    }
}

/// Where Norton's returns are spent in the step controller (`controlled_step`,
/// Acary's estimator): in the whole step of a kept pair of tries, in its kept
/// halves, and in rejected pairs. Counted from `j2_hencky::returns_seen`
/// while the probes watch the returns.
static RETURN_SPLIT: std::sync::Mutex<[u64; 3]> = std::sync::Mutex::new([0; 3]);

pub(crate) fn add_return_split(whole: u64, halves: u64, kept: bool) {
    let mut split = RETURN_SPLIT.lock().expect("return split lock");
    if kept {
        split[0] += whole;
        split[1] += halves;
    } else {
        split[2] += whole + halves;
    }
}

pub(crate) fn take_return_split() -> [u64; 3] {
    std::mem::take(&mut *RETURN_SPLIT.lock().expect("return split lock"))
}

/// The probes' record of the band factorizations (`solve`): the
/// coefficient `inertia / dt^2` of each factor built, in order.
static FACTORS_BUILT: std::sync::Mutex<Option<Vec<f64>>> = std::sync::Mutex::new(None);

pub(crate) fn watch_factors(on: bool) {
    *FACTORS_BUILT.lock().expect("factors lock") = on.then(Vec::new);
}

pub(super) fn record_factor(coefficient: f64) {
    if let Some(list) = FACTORS_BUILT.lock().expect("factors lock").as_mut() {
        list.push(coefficient);
    }
}

pub(crate) fn take_factors() -> Vec<f64> {
    std::mem::take(
        FACTORS_BUILT
            .lock()
            .expect("factors lock")
            .as_mut()
            .unwrap_or(&mut Vec::new()),
    )
}

/// The probes' replay of Newton's linear solves (`solve`): for a solve whose
/// band factor was reused from another coefficient, the same system solved
/// again with its own exact factor; per solve `(iterations, true residual /
/// |b|)` with the reused factor and with the exact one. And for the solves
/// that used their own factor, `(iterations, true residual / |b|)`.
type Replay = Option<(Vec<(u32, f64, u32, f64)>, Vec<(u32, f64)>)>;

static GMRES_REPLAY: std::sync::Mutex<Replay> = std::sync::Mutex::new(None);

pub(crate) fn watch_gmres_replay(on: bool) {
    *GMRES_REPLAY.lock().expect("replay lock") = on.then(|| (Vec::new(), Vec::new()));
}

pub(super) fn gmres_replay() -> bool {
    GMRES_REPLAY.lock().expect("replay lock").is_some()
}

pub(super) fn record_reused(reused: (u32, f64), exact: (u32, f64)) {
    if let Some((list, _)) = GMRES_REPLAY.lock().expect("replay lock").as_mut() {
        list.push((reused.0, reused.1, exact.0, exact.1));
    }
}

pub(super) fn record_own(own: (u32, f64)) {
    if let Some((_, list)) = GMRES_REPLAY.lock().expect("replay lock").as_mut() {
        list.push(own);
    }
}

pub(crate) fn take_gmres_replay() -> Replay {
    GMRES_REPLAY.lock().expect("replay lock").take()
}

/// The preconditioned condition probe: per Newton iteration of the next
/// `samples` ones, `kappa_inf(P(c)^-1 A)` and `kappa_inf(P(c/4)^-1 A)`, `A` the
/// step's Jacobian and `P(c)` the band preconditioner built for the
/// system's own coefficient `c` or for a quarter of it (the whole step's,
/// reused on the halves), assembled dense column by column.
static PRECONDITIONED: std::sync::Mutex<(usize, Vec<(f64, f64)>)> =
    std::sync::Mutex::new((0, Vec::new()));

pub(crate) fn watch_preconditioned(samples: usize) {
    *PRECONDITIONED.lock().expect("preconditioned lock") = (samples, Vec::new());
}

pub(super) fn preconditioned_wanted() -> bool {
    PRECONDITIONED.lock().expect("preconditioned lock").0 > 0
}

pub(crate) fn take_preconditioned() -> Vec<(f64, f64)> {
    std::mem::take(&mut PRECONDITIONED.lock().expect("preconditioned lock").1)
}

pub(super) fn record_preconditioned(
    jacobian: &dyn Fn(&[f64]) -> Vec<f64>,
    grid: &super::Grid,
    (own, quarter): (&super::Band, &super::Band),
) {
    let unknowns: Vec<usize> = (0..grid.len).filter(|&k| grid.active[k]).collect();
    let n = unknowns.len();
    let (mut a_own, mut a_quarter) = (vec![0.0; n * n], vec![0.0; n * n]);
    for (c, &column) in unknowns.iter().enumerate() {
        let mut unit = vec![0.0; grid.len];
        unit[column] = 1.0;
        let a = jacobian(&unit);
        let (z_own, z_quarter) = (own.solve(&a), quarter.solve(&a));
        for (r, &row) in unknowns.iter().enumerate() {
            a_own[r * n + c] = z_own[row];
            a_quarter[r * n + c] = z_quarter[row];
        }
    }
    let row = (condition_inf(a_own, n), condition_inf(a_quarter, n));
    let mut state = PRECONDITIONED.lock().expect("preconditioned lock");
    if state.0 > 0 {
        state.0 -= 1;
        state.1.push(row);
    }
}

/// The probes' split of the step controller's tries (`controlled_step`,
/// Acary's doubling) by class and outcome: smooth (eq. 63) or switching
/// (a point reaching a wall, eqs. 67-70), each kept, rejected on its error,
/// or rejected unconverged; indexed `2 * outcome + switching`.
static TRIES: std::sync::Mutex<[u32; 6]> = std::sync::Mutex::new([0; 6]);

pub(super) fn add_try(switching: bool, outcome: usize) {
    TRIES.lock().expect("tries lock")[2 * outcome + usize::from(switching)] += 1;
}

pub(crate) fn take_tries() -> [u32; 6] {
    std::mem::take(&mut *TRIES.lock().expect("tries lock"))
}

/// Whether a probe is armed that a try's thread or the tries' order would
/// change: the per-thread trace, homotopy, fold and torque records (read on
/// the calling thread), the records kept in call order (condition numbers,
/// factors built, GMRES replays, the sampled whole step's estimate), the
/// viscous work (the last solve's), and the factor prints of the control
/// trace. `controlled_step` then runs its tries one after the other.
pub(super) fn order_sensitive() -> bool {
    on() || homotopy() > 0
        || fold()
        || torque_on()
        || CONDITION.lock().expect("condition lock").0 > 0
        || preconditioned_wanted()
        || FACTORS_BUILT.lock().expect("factors lock").is_some()
        || gmres_replay()
        || lobatto_wanted()
        || viscosity() != 0.0
        || control_trace()
}

/// The error estimate's measurement (`estimate`, `step_control`): every
/// `every`-th pair of the step controller's tries is sampled (0: off; the
/// default read once from `EMERGE_PROBE_EFFECTIVITY`), and every
/// `halving`-th sampled pair also runs the step-halving check (0: never).
static EFFECTIVITY: std::sync::Mutex<Option<(u32, u32, u32)>> = std::sync::Mutex::new(None);

pub(crate) fn set_effectivity(every: u32, halving: u32) {
    *EFFECTIVITY.lock().expect("effectivity lock") = Some((every, halving, 0));
}

/// `Some(halving)` when this pair is sampled.
pub(super) fn effectivity_sample() -> Option<bool> {
    let mut state = EFFECTIVITY.lock().expect("effectivity lock");
    let (every, halving, count) = state.get_or_insert_with(|| {
        let every = std::env::var("EMERGE_PROBE_EFFECTIVITY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        (every, 0, 0)
    });
    if *every == 0 {
        return None;
    }
    *count += 1;
    if *count % *every != 0 {
        return None;
    }
    let sampled = *count / *every;
    Some(*halving > 0 && sampled % *halving == 0)
}

/// The last converged solve's estimate, while a sampled whole step runs.
static LOBATTO: std::sync::Mutex<(bool, Option<super::estimate::ParticleError>)> =
    std::sync::Mutex::new((false, None));

pub(super) fn want_lobatto(on: bool) {
    *LOBATTO.lock().expect("lobatto lock") = (on, None);
}

pub(super) fn lobatto_wanted() -> bool {
    LOBATTO.lock().expect("lobatto lock").0
}

pub(super) fn record_lobatto(error: super::estimate::ParticleError) {
    LOBATTO.lock().expect("lobatto lock").1 = Some(error);
}

pub(super) fn take_lobatto() -> Option<super::estimate::ParticleError> {
    let mut state = LOBATTO.lock().expect("lobatto lock");
    state.0 = false;
    state.1.take()
}

/// One sampled pair (`step_control`), every size in the controller's norm:
/// the step `dt`; whether the pair is switching-class, and whether its
/// whole step held a contact; the estimate of the
/// whole step (`estimate`); the whole step's error against the 64-substep
/// reference; the doubling's estimate of the
/// halves and the halves' error against the reference; and, on halving
/// samples, `(h, estimate, reference error)` at `dt`, `dt/2`, `dt/4`,
/// `dt/8`.
#[derive(Clone, Debug)]
pub(crate) struct EffectivityRow {
    pub(crate) dt: f64,
    pub(crate) switching: bool,
    /// Whether the whole step held a contact (`StepReport::contacts`).
    pub(crate) held: bool,
    /// The whole step's largest particle speeds: start, mean, end
    /// (`estimate::ParticleError`).
    pub(crate) speeds: [f64; 3],
    /// The frame the pair belongs to (`set_effectivity_frame`), the
    /// controller's target and the error it compared with it (eq. 63's or
    /// eq. 67's), and the plastic work of the whole step.
    pub(crate) frame: u32,
    pub(crate) target: f64,
    pub(crate) compared: f64,
    pub(crate) plastic: f64,
    pub(crate) estimate: f64,
    pub(crate) whole_error: f64,
    pub(crate) doubling: f64,
    pub(crate) halves_error: f64,
    pub(crate) halving: Vec<(f64, f64, f64)>,
}

static EFFECTIVITY_ROWS: std::sync::Mutex<Vec<EffectivityRow>> = std::sync::Mutex::new(Vec::new());

/// The frame the next sampled pairs belong to (`EffectivityRow::frame`).
static EFFECTIVITY_FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub(crate) fn set_effectivity_frame(frame: u32) {
    EFFECTIVITY_FRAME.store(frame, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn effectivity_frame() -> u32 {
    EFFECTIVITY_FRAME.load(std::sync::atomic::Ordering::Relaxed)
}

pub(super) fn record_effectivity(row: EffectivityRow) {
    EFFECTIVITY_ROWS.lock().expect("rows lock").push(row);
}

pub(crate) fn take_effectivity() -> Vec<EffectivityRow> {
    std::mem::take(&mut *EFFECTIVITY_ROWS.lock().expect("rows lock"))
}

/// The solve's parts, summed for the cost probes (test builds only):
/// 0 Jacobian products, 1 their vector setup s, 2 their mass products s,
/// 3 their internal-force products s, 4 their masking s, 5 linearisations,
/// 6 residual evaluations, 7 solves, 8 the solves' wall time s, 9 Newton
/// iterations.
pub(crate) static PARTS: std::sync::Mutex<[f64; 10]> = std::sync::Mutex::new([0.0; 10]);

pub(crate) fn add_part(i: usize, v: f64) {
    PARTS.lock().expect("parts")[i] += v;
}

pub(crate) fn take_parts() -> [f64; 10] {
    std::mem::take(&mut *PARTS.lock().expect("parts"))
}

/// Over the kept and tried steps since
/// the last take, how many held conditions' allowances were bound by the
/// relative term, the round-off and the resolution, and the largest
/// relative term, m.
static ALLOWANCE_TERMS: std::sync::Mutex<[f64; 4]> = std::sync::Mutex::new([0.0; 4]);

pub(crate) fn add_allowance_term(binding: usize, relative: f64) {
    let mut terms = ALLOWANCE_TERMS.lock().expect("allowance terms");
    terms[binding] += 1.0;
    terms[3] = terms[3].max(relative);
}

pub(crate) fn take_allowance_terms() -> [f64; 4] {
    std::mem::take(&mut *ALLOWANCE_TERMS.lock().expect("allowance terms"))
}

/// One held contact of one step in the probes' contact trace: its key, its
/// multiplier at the step's end, its weighted normal velocity `G v` at the
/// step's start and end (positive separating), the gap allowance it was held
/// to (`contact_allowance`) and that allowance's resolution term
/// (`gap_resolution`), and its push on each point it spreads to, the force
/// the step applies over its length.
#[derive(Clone, Debug)]
pub(crate) struct ContactRow {
    pub(crate) key: super::ContactKey,
    pub(crate) multiplier: f64,
    pub(crate) start: f64,
    pub(crate) end: f64,
    pub(crate) allowance: f64,
    pub(crate) resolution: f64,
    pub(crate) push: Vec<(usize, glam::DVec2)>,
}

/// A step of the contact trace: its length and its contacts' rows.
pub(crate) type TracedStep = (f64, Vec<ContactRow>);

/// The contact trace: every solve's rows by id while a controlled step
/// runs, and the kept steps' rows in order.
type ContactTrace = Option<(u64, Vec<(u64, TracedStep)>, Vec<TracedStep>)>;

static CONTACT_TRACE: std::sync::Mutex<ContactTrace> = std::sync::Mutex::new(None);

pub(crate) fn watch_contact_rows(on: bool) {
    *CONTACT_TRACE.lock().expect("contact trace lock") = on.then(|| (0, Vec::new(), Vec::new()));
}

pub(super) fn contact_rows_on() -> bool {
    CONTACT_TRACE.lock().expect("contact trace lock").is_some()
}

/// Records one solve's rows; returns its id (`StepReport::trace_id`).
pub(super) fn record_contact_rows(dt: f64, rows: Vec<ContactRow>) -> u64 {
    let mut trace = CONTACT_TRACE.lock().expect("contact trace lock");
    let Some((next, pending, _)) = trace.as_mut() else {
        return 0;
    };
    *next += 1;
    pending.push((*next, (dt, rows)));
    *next
}

/// Keeps the rows of a controlled step's kept solves, in order, and drops
/// the others (rejected tries, error estimates).
pub(super) fn keep_contact_rows(kept: &[super::StepReport]) {
    let mut trace = CONTACT_TRACE.lock().expect("contact trace lock");
    let Some((_, pending, steps)) = trace.as_mut() else {
        return;
    };
    for report in kept {
        if let Some(i) = pending.iter().position(|(id, _)| *id == report.trace_id) {
            steps.push(pending.swap_remove(i).1);
        }
    }
    pending.clear();
}

pub(crate) fn take_contact_rows() -> Vec<TracedStep> {
    CONTACT_TRACE
        .lock()
        .expect("contact trace lock")
        .as_mut()
        .map(|(_, _, steps)| std::mem::take(steps))
        .unwrap_or_default()
}

/// A contact's weighted normal velocity `G v`, positive separating, over
/// its shares (`contact_geometry`).
fn normal_velocity(shares: &[super::Share], v: &[glam::DVec2]) -> f64 {
    shares
        .iter()
        .map(|s| {
            let relative: glam::DVec2 = s.spread.iter().map(|&(r, w)| w * v[r]).sum();
            s.weight * s.normal.dot(relative)
        })
        .sum()
}

/// The contact trace's rows at a step's start (`step_total_lagrangian_
/// contact`, before the particles' update), each with its shares at the
/// start positions, as the step measures them; `None` when the trace is off.
pub(super) fn contact_rows_start(
    grid: &super::Grid,
    (x, v, used, u): (&[glam::DVec2], &[glam::DVec2], &[super::Plane], &[f64]),
    contacts: &[super::Contact],
    (penalty, residual): (&[f64], f64),
    (tolerance, dt): (f64, f64),
) -> Option<Vec<(ContactRow, Vec<super::Share>)>> {
    contact_rows_on().then(|| {
        contacts
            .iter()
            .map(|c| {
                let (_, shares) = super::contact_geometry(grid, x, used, u, c);
                let resolution = super::gap_resolution(c, penalty, residual);
                // The force as the step spreads it (`step_total_lagrangian_
                // contact`'s torque probe): the frictionless walls' part.
                let push = shares
                    .iter()
                    .flat_map(|s| {
                        let total =
                            s.weight * (c.multiplier * s.normal + c.tangential * s.normal.perp());
                        s.spread.map(|(r, w)| (r, w * total))
                    })
                    .collect();
                let row = ContactRow {
                    key: c.key,
                    multiplier: c.multiplier,
                    start: normal_velocity(&shares, v),
                    end: 0.0,
                    allowance: super::contact_allowance(
                        grid,
                        (x, v),
                        used,
                        u,
                        &shares,
                        (tolerance, dt, resolution),
                    ),
                    resolution,
                    push,
                };
                (row, shares)
            })
            .collect()
    })
}

/// The rows completed with the end velocities, after the update.
pub(super) fn contact_rows_end(
    traced: Vec<(ContactRow, Vec<super::Share>)>,
    v: &[glam::DVec2],
) -> Vec<ContactRow> {
    traced
        .into_iter()
        .map(|(row, shares)| ContactRow {
            end: normal_velocity(&shares, v),
            ..row
        })
        .collect()
}

/// Each particle's body and each body's own
/// tolerance energy `E0_b`, set at the path's start by the solids layer
/// when `EMERGE_PROBE_TOL_PER_BODY` is on; the controller's error then
/// keeps every body within `tol sqrt(E0_b)` (`step_control`'s `norm`).
pub(crate) type BodyScales = std::rc::Rc<(Vec<usize>, Vec<f64>)>;

thread_local! {
    static BODY_SCALES: RefCell<Option<BodyScales>> = const { RefCell::new(None) };
}

pub(crate) fn set_body_scales(scales: Option<(Vec<usize>, Vec<f64>)>) {
    BODY_SCALES.with(|b| *b.borrow_mut() = scales.map(std::rc::Rc::new));
}

pub(crate) fn body_scales() -> Option<BodyScales> {
    BODY_SCALES.with(|b| b.borrow().clone())
}

/// A grid axis whose every face the
/// contact step's grid holds at zero velocity (`Held`), so a bar's motion is
/// 1D (laterally confined, rollers on its long sides); `usize::MAX` off. A
/// process-wide value: the grid may be built on a worker thread.
static HELD_AXIS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

pub(crate) fn set_held_axis(axis: Option<usize>) {
    HELD_AXIS.store(
        axis.unwrap_or(usize::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

pub(crate) fn held_axis() -> Option<usize> {
    let axis = HELD_AXIS.load(std::sync::atomic::Ordering::Relaxed);
    (axis != usize::MAX).then_some(axis)
}

/// `EMERGE_PROBE_TANGENT_CHECK` set (read once): every exact internal-force
/// product compared with central differences of the force on the same
/// iterate, the largest gap printed relative to the product's size.
pub(super) fn tangent_check() -> bool {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("EMERGE_PROBE_TANGENT_CHECK").is_some())
}

/// The preconditioner builds' micro-count, summed
/// since the last `take_band_builds`: builds, `n`, `width`, and seconds in the
/// ordering, the assembly and the factorization.
static BAND_BUILDS: std::sync::Mutex<[f64; 6]> = std::sync::Mutex::new([0.0; 6]);

pub(crate) fn add_band_build(
    (n, width): (usize, usize),
    (ordering, assembly, factor): (f64, f64, f64),
) {
    let mut b = BAND_BUILDS.lock().expect("band builds lock");
    b[0] += 1.0;
    b[1] += n as f64;
    b[2] += width as f64;
    b[3] += ordering;
    b[4] += assembly;
    b[5] += factor;
}

pub(crate) fn take_band_builds() -> [f64; 6] {
    std::mem::take(&mut *BAND_BUILDS.lock().expect("band builds lock"))
}

/// The points' reach lists, expanded (one entry
/// per face folded in) and merged by unknown: count, expanded sum, merged sum.
static REACH_LENGTHS: std::sync::Mutex<[u64; 3]> = std::sync::Mutex::new([0; 3]);

pub(crate) fn add_reach_lengths(expanded: usize, merged: usize) {
    let mut r = REACH_LENGTHS.lock().expect("reach lengths lock");
    r[0] += 1;
    r[1] += expanded as u64;
    r[2] += merged as u64;
}

pub(crate) fn take_reach_lengths() -> [u64; 3] {
    std::mem::take(&mut *REACH_LENGTHS.lock().expect("reach lengths lock"))
}

/// The held rows' projection checks (`step_control::held_rows_energy`),
/// off unless a probe turns them on: per try pair with a held row, `E_rows
/// / E_kin` (NaN when `S` was not positive definite), the relative gap
/// between the particles' kinetic sum of the difference and `1/2 dv_g^T M_c
/// dv_g` (`dv_g` its `M_c` projection on the grid), and the largest gap
/// between a row's rate read at the contact points and `G dv_g`, relative
/// to the largest rate. Both gaps are round-off when the velocities lie in
/// the basis, the premise of `E_rows <= E_kin`.
#[derive(Clone, Debug, Default)]
pub(crate) struct RowsCheck {
    pub(crate) shares: Vec<f64>,
    pub(crate) kinetic_gaps: Vec<f64>,
    pub(crate) rate_gaps: Vec<f64>,
    pub(crate) dependent: u32,
}

static ROWS_CHECK: std::sync::Mutex<Option<RowsCheck>> = std::sync::Mutex::new(None);

pub(crate) fn set_rows_check(on: bool) {
    *ROWS_CHECK.lock().expect("rows check lock") = on.then(RowsCheck::default);
}

pub(super) fn rows_check_on() -> bool {
    ROWS_CHECK.lock().expect("rows check lock").is_some()
}

pub(super) fn record_rows_check(share: f64, kinetic_gap: f64, rate_gap: f64, dependent: bool) {
    if let Some(check) = ROWS_CHECK.lock().expect("rows check lock").as_mut() {
        check.shares.push(share);
        check.kinetic_gaps.push(kinetic_gap);
        check.rate_gaps.push(rate_gap);
        check.dependent += u32::from(dependent);
    }
}

pub(crate) fn take_rows_check() -> RowsCheck {
    ROWS_CHECK
        .lock()
        .expect("rows check lock")
        .take()
        .unwrap_or_default()
}

/// The tries split by branch for the K counts: free (no point beyond a
/// wall, no contact held), held (a contact held, no point beyond a wall),
/// reaching (a point beyond a wall at a try's end); each kept, rejected on
/// its error, rejected unconverged, and kept at the estimator's floor.
static TRY_CLASSES: std::sync::Mutex<[[u32; 4]; 3]> = std::sync::Mutex::new([[0; 4]; 3]);

pub(super) fn add_try_class(reaching: bool, held: bool, outcome: usize, at_floor: bool) {
    if let Some(records) = ANATOMY.lock().expect("anatomy lock").as_mut()
        && let Some(last) = records.last_mut()
        && last[8].is_nan()
    {
        last[8] = outcome as f64;
    }
    let class = if reaching { 2 } else { usize::from(held) };
    let mut counts = TRY_CLASSES.lock().expect("try classes lock");
    counts[class][outcome] += 1;
    if at_floor {
        counts[class][3] += 1;
    }
}

pub(crate) fn take_try_classes() -> [[u32; 4]; 3] {
    std::mem::take(&mut *TRY_CLASSES.lock().expect("try classes lock"))
}

/// The internal force's evaluations by caller (`solve`), for the cost
/// counts: 0 the start's residual, 1 the scale's force at zero, 2 the
/// starts compared (zero and the linear start), 3 a line-search trial at
/// the full step, 4 a backtracked trial.
static EVALUATIONS: std::sync::Mutex<[u64; 5]> = std::sync::Mutex::new([0; 5]);

pub(super) fn add_evaluation(kind: usize) {
    EVALUATIONS.lock().expect("evaluations lock")[kind] += 1;
}

pub(crate) fn take_evaluations() -> [u64; 5] {
    std::mem::take(&mut *EVALUATIONS.lock().expect("evaluations lock"))
}

/// The calls to the step stress's tangent by central differences
/// (`Elastic::step_stress_tangent_by_differences`), for the cost counts.
static DIFFERENCED_TANGENTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn add_differenced_tangent() {
    DIFFERENCED_TANGENTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn take_differenced_tangents() -> u64 {
    DIFFERENCED_TANGENTS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// The tries' wall times, s, summed: 0 the whole tries, 1 the halves
/// (`controlled_step`), for the critical path of a pair run at once.
static TRY_WALLS: std::sync::Mutex<[f64; 2]> = std::sync::Mutex::new([0.0; 2]);

pub(super) fn add_try_wall(which: usize, seconds: f64) {
    TRY_WALLS.lock().expect("try walls lock")[which] += seconds;
}

pub(crate) fn take_try_walls() -> [f64; 2] {
    std::mem::take(&mut *TRY_WALLS.lock().expect("try walls lock"))
}

/// The count-only cycling reading of a joint (primal-dual) active-set
/// Newton: each solve's active set
/// at every Newton iterate (`lambda - k g > 0`, `solve`'s `branches`), per
/// thread, folded when the thread's next solve starts. Counts: solves with a
/// held contact, iterates, set changes between iterates, changes back to a
/// set seen earlier in the same solve (cycles), solves whose first set was
/// already the last, and solves with at least one cycle.
static CYCLING: std::sync::Mutex<[u64; 6]> = std::sync::Mutex::new([0; 6]);

thread_local! {
    static PRESSED: std::cell::RefCell<Vec<Vec<bool>>> = const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    static LAST_SET: std::cell::RefCell<Option<Vec<bool>>> = const { std::cell::RefCell::new(None) };
}

/// Between solves on one thread (the passes of a step, then the next try):
/// solves whose first set differs from the previous solve's last set, of
/// the same size (the same contacts), counted in `CYCLING[6..8]`.
static BETWEEN: std::sync::Mutex<[u64; 2]> = std::sync::Mutex::new([0; 2]);

fn fold_pressed(history: &[Vec<bool>]) {
    if history.is_empty() {
        return;
    }
    LAST_SET.with(|last| {
        let mut last = last.borrow_mut();
        if let Some(previous) = last.as_ref().filter(|p| p.len() == history[0].len()) {
            let mut between = BETWEEN.lock().expect("between lock");
            between[0] += 1;
            between[1] += u64::from(*previous != history[0]);
        }
        *last = history.last().cloned();
    });
    let changes = history.windows(2).filter(|w| w[0] != w[1]).count() as u64;
    let cycles = (1..history.len())
        .filter(|&i| history[i] != history[i - 1] && history[..i - 1].contains(&history[i]))
        .count() as u64;
    let mut counts = CYCLING.lock().expect("cycling lock");
    counts[0] += 1;
    counts[1] += history.len() as u64;
    counts[2] += changes;
    counts[3] += cycles;
    counts[4] += u64::from(history.first() == history.last());
    counts[5] += u64::from(cycles > 0);
}

pub(super) fn start_pressed() {
    PRESSED.with(|p| {
        let mut p = p.borrow_mut();
        fold_pressed(&p);
        p.clear();
    });
}

pub(super) fn record_pressed(set: Vec<bool>) {
    PRESSED.with(|p| p.borrow_mut().push(set));
}

pub(crate) fn take_cycling() -> [u64; 6] {
    PRESSED.with(|p| {
        let mut p = p.borrow_mut();
        fold_pressed(&p);
        p.clear();
    });
    std::mem::take(&mut *CYCLING.lock().expect("cycling lock"))
}

pub(crate) fn take_between() -> [u64; 2] {
    std::mem::take(&mut *BETWEEN.lock().expect("between lock"))
}

/// The count-only reading of the contact set across the passes of one
/// resolution (`step`'s pass loop, one per thread at a time): at the end of
/// each pass, the pressed contacts (`lambda > 0`) with their stick status,
/// folded when the thread's next resolution starts. Counts: resolutions,
/// passes, changes between passes `k` and `k + 1` (any, and of the pressed
/// contacts themselves), returns to a set seen earlier in the same
/// resolution after a change (cycles), resolutions with a cycle, and the
/// resolutions by their number of passes (1, 2, 3 to 5, 6 to 10, more);
/// then the resolutions that ran to the pass loop's cap (400 passes,
/// `step`) and those of them with a cycle; then the stick/slip flips of a
/// contact pressed in two passes in a row, and those of them within a
/// relative 1e-8 of the cone's edge in either pass (round-off class).
static PASS_SETS: std::sync::Mutex<[u64; 15]> = std::sync::Mutex::new([0; 15]);

/// A pressed contact at a pass's end: its key, whether it sticks, whether
/// its status is within round-off of the cone's edge.
type PassSet = Vec<(super::contact::ContactKey, bool, bool)>;

thread_local! {
    static PASSES: std::cell::RefCell<Vec<PassSet>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn fold_passes(raw: &[PassSet]) {
    if raw.is_empty() {
        return;
    }
    let history: Vec<Vec<_>> = raw
        .iter()
        .map(|set| set.iter().map(|e| (e.0, e.1)).collect())
        .collect();
    let keys = |set: &Vec<_>| set.iter().map(|e: &(_, bool)| e.0).collect::<Vec<_>>();
    let changes = history.windows(2).filter(|w| w[0] != w[1]).count() as u64;
    let pressed_changes = history
        .windows(2)
        .filter(|w| keys(&w[0]) != keys(&w[1]))
        .count() as u64;
    let cycles = (1..history.len())
        .filter(|&i| history[i] != history[i - 1] && history[..i - 1].contains(&history[i]))
        .count() as u64;
    let (mut flips, mut near_flips) = (0u64, 0u64);
    for w in raw.windows(2) {
        for &(key, sticks, near) in &w[1] {
            if let Some(&(_, before, near_before)) = w[0].iter().find(|e| e.0 == key)
                && before != sticks
            {
                flips += 1;
                near_flips += u64::from(near || near_before);
            }
        }
    }
    let capped = history.len() == 400;
    let bin = match history.len() {
        1 => 6,
        2 => 7,
        3..=5 => 8,
        6..=10 => 9,
        _ => 10,
    };
    let mut counts = PASS_SETS.lock().expect("pass sets lock");
    counts[0] += 1;
    counts[1] += history.len() as u64;
    counts[2] += changes;
    counts[3] += pressed_changes;
    counts[4] += cycles;
    counts[5] += u64::from(cycles > 0);
    counts[bin] += 1;
    counts[11] += u64::from(capped);
    counts[12] += u64::from(capped && cycles > 0);
    counts[13] += flips;
    counts[14] += near_flips;
}

pub(super) fn start_passes() {
    PASSES.with(|p| {
        let mut p = p.borrow_mut();
        fold_passes(&p);
        p.clear();
    });
}

pub(super) fn record_pass_set(mut set: PassSet) {
    set.sort_unstable();
    PASSES.with(|p| p.borrow_mut().push(set));
}

pub(crate) fn take_pass_sets() -> [u64; 15] {
    start_passes();
    std::mem::take(&mut *PASS_SETS.lock().expect("pass sets lock"))
}

/// Count-only: the contact passes' exits with a contact beyond its
/// tolerance (`step`), at the pass cap or on a failed solve, with the
/// largest `deepest` (the worst condition over its tolerance); and the
/// solves the step controller kept unconverged (at its floor).
static UNSETTLED: std::sync::Mutex<(u64, u64, f64, u64)> = std::sync::Mutex::new((0, 0, 0.0, 0));

pub(super) fn add_unsettled_exit(capped: bool, deepest: f64) {
    let mut u = UNSETTLED.lock().expect("unsettled lock");
    if capped {
        u.0 += 1;
    } else {
        u.1 += 1;
    }
    u.2 = u.2.max(deepest);
}

pub(super) fn add_kept_unconverged(count: usize) {
    UNSETTLED.lock().expect("unsettled lock").3 += count as u64;
}

/// (cap exits, failed exits, largest `deepest` among them, kept
/// unconverged solves).
pub(crate) fn take_unsettled() -> (u64, u64, f64, u64) {
    std::mem::take(&mut *UNSETTLED.lock().expect("unsettled lock"))
}

/// The count-only reading of repeated internal-force evaluations: each
/// evaluation's inputs hashed bit for bit (the solve's start `x`, `v`, `F`,
/// `dt` and mode, and the unknowns `u`). The particles' material state is
/// not hashed: within a run, a step start with the same `x`, `v` and `F`
/// is taken to carry the same state. Counts: evaluations, repeats of an
/// input seen earlier in the same solve, repeats of an input first seen in
/// another solve.
/// The repeated-input recorders (`record_internal_input`,
/// `record_linearise_input`, `set_piece`), off unless a probe turns them on
/// (`set_repeats`): each hashes a solve's inputs and keeps every hash, a
/// cost in time and memory no other test should pay.
static REPEATS_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_repeats(on: bool) {
    REPEATS_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn repeats_on() -> bool {
    REPEATS_ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// Piece = (pieces of the try, index): (1, 0) a whole try, (2, 0) and
/// (2, 1) its halves.
type Piece = (usize, usize);
static INPUTS_SEEN: std::sync::Mutex<Option<std::collections::HashMap<u64, (u64, Piece)>>> =
    std::sync::Mutex::new(None);
/// The fully repeated solves by (the piece first seen, the repeating piece).
static REPEATED_PIECES: std::sync::Mutex<std::collections::BTreeMap<(Piece, Piece), u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
/// Then, per solve with at least one evaluation: solves, solves whose every
/// evaluation repeated an earlier one, solves with some repeated, and the
/// evaluations of the fully repeated solves.
static INTERNAL_REPEATS: std::sync::Mutex<[u64; 7]> = std::sync::Mutex::new([0; 7]);
static SOLVE_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    static SOLVE_INPUTS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    /// This thread's current solve: (evaluations, repeated).
    static SOLVE_REPEATS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    /// This thread's current piece (`set_piece`), and the piece its solve's
    /// first repeated evaluation was first seen in.
    static PIECE: std::cell::Cell<(Piece, Option<Piece>)> = const { std::cell::Cell::new(((0, 0), None)) };
}

pub(super) fn set_piece(piece: Piece) {
    if !repeats_on() {
        return;
    }
    fold_solve_repeats();
    PIECE.with(|p| p.set((piece, None)));
}

fn fold_solve_repeats() {
    let (evaluations, repeated) = SOLVE_REPEATS.with(|s| s.replace((0, 0)));
    if evaluations == 0 {
        return;
    }
    let mut counts = INTERNAL_REPEATS.lock().expect("repeats lock");
    counts[3] += 1;
    if repeated == evaluations {
        counts[4] += 1;
        counts[6] += evaluations;
        let (piece, first) = PIECE.with(std::cell::Cell::get);
        if let Some(first) = first {
            *REPEATED_PIECES
                .lock()
                .expect("pieces lock")
                .entry((first, piece))
                .or_default() += 1;
        }
    } else if repeated > 0 {
        counts[5] += 1;
    }
}

pub(super) fn start_solve_inputs(
    x: &[glam::DVec2],
    v: &[glam::DVec2],
    f: &[glam::DMat2],
    dt: f64,
    mode: (bool, bool),
) {
    if !repeats_on() {
        return;
    }
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for p in x.iter().chain(v) {
        p.x.to_bits().hash(&mut h);
        p.y.to_bits().hash(&mut h);
    }
    for m in f {
        for e in m.to_cols_array() {
            e.to_bits().hash(&mut h);
        }
    }
    dt.to_bits().hash(&mut h);
    mode.hash(&mut h);
    fold_solve_repeats();
    PIECE.with(|p| p.set((p.get().0, None)));
    let id = SOLVE_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    LINEARISE_IN_SOLVE.with(|c| c.set(0));
    SOLVE_INPUTS.with(|s| s.set((id, h.finish())));
}

pub(super) fn record_internal_input(u: &[f64]) {
    if !repeats_on() {
        return;
    }
    use std::hash::{Hash, Hasher};
    let (id, context) = SOLVE_INPUTS.with(std::cell::Cell::get);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    context.hash(&mut h);
    for e in u {
        e.to_bits().hash(&mut h);
    }
    let key = h.finish();
    let mut seen = INPUTS_SEEN.lock().expect("inputs lock");
    let mut counts = INTERNAL_REPEATS.lock().expect("repeats lock");
    counts[0] += 1;
    let repeated = seen.get_or_insert_with(Default::default).contains_key(&key);
    SOLVE_REPEATS.with(|s| {
        let (e, r) = s.get();
        s.set((e + 1, r + u64::from(repeated)));
    });
    match seen.get_or_insert_with(Default::default).entry(key) {
        std::collections::hash_map::Entry::Occupied(first) => {
            let (first_id, first_piece) = *first.get();
            PIECE.with(|p| {
                let (piece, seen) = p.get();
                p.set((piece, seen.or(Some(first_piece))));
            });
            if first_id == id {
                counts[1] += 1;
            } else {
                counts[2] += 1;
            }
        }
        std::collections::hash_map::Entry::Vacant(slot) => {
            slot.insert((id, PIECE.with(std::cell::Cell::get).0));
        }
    }
}

pub(crate) fn take_repeated_pieces() -> std::collections::BTreeMap<(Piece, Piece), u64> {
    std::mem::take(&mut *REPEATED_PIECES.lock().expect("pieces lock"))
}

pub(crate) fn take_internal_repeats() -> [u64; 7] {
    fold_solve_repeats();
    *INPUTS_SEEN.lock().expect("inputs lock") = None;
    std::mem::take(&mut *INTERNAL_REPEATS.lock().expect("repeats lock"))
}

/// The reused halves (`step_control`'s `kept_half`): whole tries taken
/// from a refused pair's first half, and with `EMERGE_PROBE_SHADOW_REUSE`
/// the shadow checks run, their mismatches in what the step carries
/// forward, and their factors holding other systems.
static REUSED: std::sync::Mutex<[u64; 6]> = std::sync::Mutex::new([0; 6]);

pub(super) fn shadow_reuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("EMERGE_PROBE_SHADOW_REUSE").is_some())
}

pub(super) fn no_reuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("EMERGE_PROBE_NO_REUSE").is_some())
}

/// A kept half matched by its step: replayed exactly (`[4]`) or not
/// (`[5]`, the guard's fallbacks to running the try).
pub(super) fn add_reuse_guard(exact: bool) {
    REUSED.lock().expect("reused lock")[if exact { 4 } else { 5 }] += 1;
}

pub(super) fn add_reused_try() {
    REUSED.lock().expect("reused lock")[0] += 1;
}

pub(super) fn record_reuse_check((state, systems): (bool, bool)) {
    let mut r = REUSED.lock().expect("reused lock");
    r[1] += 1;
    r[2] += u64::from(!state);
    r[3] += u64::from(!systems);
}

/// (reused tries, shadow checks, state mismatches, factor mismatches,
/// exact replays, guard fallbacks).
pub(crate) fn take_reused() -> [u64; 6] {
    std::mem::take(&mut *REUSED.lock().expect("reused lock"))
}

/// The exact factors asked for (`solve`'s `exact_factor`): built, and
/// fallen back to the approximate band, since the last take.
static EXACT_FACTORS: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));

pub(super) fn record_exact_factor(built: bool) {
    let mut f = EXACT_FACTORS.lock().expect("exact factors lock");
    if built {
        f.0 += 1;
    } else {
        f.1 += 1;
    }
}

/// The approximate band's use per solve (`solve`): solves, those that
/// read its values (the linear start or the fallback preconditioner), and
/// the band builds made by solves that never read them.
static BAND_READS: std::sync::Mutex<(u64, u64, u64)> = std::sync::Mutex::new((0, 0, 0));

pub(super) fn record_band_read(built: bool, read: bool) {
    // `EMERGE_PROBE_BAND_READS`: each solve that read the band's values
    // printed, for a whole test run to count them.
    static PRINT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if read && *PRINT.get_or_init(|| std::env::var_os("EMERGE_PROBE_BAND_READS").is_some()) {
        println!("APPROXIMATE BAND READ");
    }
    let mut b = BAND_READS.lock().expect("band reads lock");
    b.0 += 1;
    if read {
        b.1 += 1;
    } else if built {
        b.2 += 1;
    }
}

pub(crate) fn take_band_reads() -> (u64, u64, u64) {
    std::mem::take(&mut *BAND_READS.lock().expect("band reads lock"))
}

/// The exact factor's cache misses (`solve`): systems never seen in the
/// run, and systems seen before but no longer kept. Keys are the
/// coefficient's bits and the springs' debug form (test builds only).
static EXACT_MISSES: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));
static EXACT_SEEN: std::sync::Mutex<Option<std::collections::HashSet<String>>> =
    std::sync::Mutex::new(None);

pub(super) fn record_exact_miss(key: String) {
    let mut seen = EXACT_SEEN.lock().expect("exact seen lock");
    let fresh = seen.get_or_insert_with(Default::default).insert(key);
    let mut m = EXACT_MISSES.lock().expect("exact misses lock");
    if fresh {
        m.0 += 1;
    } else {
        m.1 += 1;
    }
}

pub(crate) fn take_exact_misses() -> (u64, u64) {
    std::mem::take(&mut *EXACT_MISSES.lock().expect("exact misses lock"))
}

pub(crate) fn take_exact_factors() -> (u64, u64) {
    std::mem::take(&mut *EXACT_FACTORS.lock().expect("exact factors lock"))
}

/// The exact Jacobian's products against the step's (`solve`'s
/// `exact_check`): how many compared, how many with no assembled form
/// (`NaN`), and the largest relative gap, since the last take.
static EXACT_GAPS: std::sync::Mutex<(u64, u64, f64)> = std::sync::Mutex::new((0, 0, 0.0));

pub(super) fn record_exact_gap(gap: f64) {
    let mut g = EXACT_GAPS.lock().expect("exact gaps lock");
    if gap.is_nan() {
        g.1 += 1;
    } else {
        g.0 += 1;
        g.2 = g.2.max(gap);
    }
}

pub(crate) fn take_exact_gaps() -> (u64, u64, f64) {
    std::mem::take(&mut *EXACT_GAPS.lock().expect("exact gaps lock"))
}

/// The multipliers' responses' time, summed over every try a controlled
/// step ran and over the tries it kept (`step_control`): their difference
/// is the time of responses no kept try carries, the floor of what solving
/// them only when used would save.
static RESPONSES: std::sync::Mutex<(f64, f64)> = std::sync::Mutex::new((0.0, 0.0));

pub(super) fn count_responses(all: f64, kept: f64) {
    let mut sums = RESPONSES.lock().expect("responses lock");
    sums.0 += all;
    sums.1 += kept;
}

/// The contact responses solved and those a multipliers' Newton step read
/// (`solve`, `newton_on_multipliers`), since the last take.
static RESPONSE_USE: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));

pub(super) fn add_responses_solved(count: usize) {
    RESPONSE_USE.lock().expect("response use lock").0 += count as u64;
}

pub(super) fn add_responses_read(count: usize) {
    RESPONSE_USE.lock().expect("response use lock").1 += count as u64;
}

/// The solves run again to form the responses a pass reads (`step`): how
/// many, their Newton iterations, and how many ended away from the pass's
/// solution, since the last take.
static RESPONSE_RESOLVES: std::sync::Mutex<[u64; 3]> = std::sync::Mutex::new([0; 3]);

pub(super) fn add_response_resolve(newton: u32, moved: bool) {
    let mut sums = RESPONSE_RESOLVES.lock().expect("response resolves lock");
    sums[0] += 1;
    sums[1] += u64::from(newton);
    sums[2] += u64::from(moved);
}

pub(crate) fn take_response_resolves() -> [u64; 3] {
    std::mem::take(&mut *RESPONSE_RESOLVES.lock().expect("response resolves lock"))
}

pub(crate) fn take_response_use() -> (u64, u64) {
    std::mem::take(&mut *RESPONSE_USE.lock().expect("response use lock"))
}

/// The lazy slope (`solve`'s line search): its decisions, the slopes it had
/// to form, and, with the check on, the trials whose bracket decision
/// differed from the formed slope's (expected none).
static SLOPE: std::sync::Mutex<[u64; 3]> = std::sync::Mutex::new([0; 3]);
static SLOPE_CHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn add_slope_decision() {
    SLOPE.lock().expect("slope lock")[0] += 1;
}

pub(super) fn add_slope_product() {
    SLOPE.lock().expect("slope lock")[1] += 1;
}

pub(super) fn add_slope_mismatch(count: usize) {
    SLOPE.lock().expect("slope lock")[2] += count as u64;
}

pub(crate) fn check_slope(on: bool) {
    SLOPE_CHECK.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn slope_check() -> bool {
    SLOPE_CHECK.load(std::sync::atomic::Ordering::Relaxed)
}

/// `[decisions, slopes formed, mismatches]` since the last call.
pub(crate) fn take_slope() -> [u64; 3] {
    std::mem::take(&mut *SLOPE.lock().expect("slope lock"))
}

/// The smallest margin of a bracket decision (`solve`'s line search): the
/// merit's distance beyond the edge it was decided against, in half-widths.
static SLOPE_MARGIN: std::sync::Mutex<f64> = std::sync::Mutex::new(f64::INFINITY);

pub(super) fn add_slope_margin(margin: f64) {
    let mut least = SLOPE_MARGIN.lock().expect("slope margin lock");
    *least = least.min(margin);
}

/// The smallest margin since the last call (infinite: none).
pub(crate) fn take_slope_margin() -> f64 {
    std::mem::replace(
        &mut *SLOPE_MARGIN.lock().expect("slope margin lock"),
        f64::INFINITY,
    )
}

pub(crate) fn take_responses() -> (f64, f64) {
    std::mem::take(&mut *RESPONSES.lock().expect("responses lock"))
}

/// The held refusals' anatomy (`step_control`): per try, when on, `[dt,
/// error / goal, rows / goal^2, rest / (divisor^2 goal^2), order, unclamped
/// deadbeat ratio, held, reaching, outcome]` (outcome 0 kept, 1 refused on
/// its error, 2 refused unconverged; set by `add_try_class`).
static ANATOMY: std::sync::Mutex<Option<Vec<[f64; 14]>>> = std::sync::Mutex::new(None);

thread_local! {
    /// The last pair's rows' energy split (`held_rows_energy`): the rows
    /// held at the start and at both tries' ends, the others, and four times
    /// the held-through rows' start kinetic energy (the order-0 prediction
    /// `E_rows = 4 K_rows(n)` for rows the hold reverses each piece).
    static ROWS_SPLIT: std::cell::Cell<[f64; 5]> = const { std::cell::Cell::new([0.0; 5]) };
}

pub(super) fn set_rows_split(split: [f64; 5]) {
    ROWS_SPLIT.with(|s| s.set(split));
}

pub(super) fn take_rows_split() -> [f64; 5] {
    ROWS_SPLIT.with(|s| s.replace([0.0; 5]))
}

pub(crate) fn set_anatomy(on: bool) {
    *ANATOMY.lock().expect("anatomy lock") = on.then(Vec::new);
}

pub(super) fn anatomy_try(fields: [f64; 13]) {
    if let Some(records) = ANATOMY.lock().expect("anatomy lock").as_mut() {
        let mut row = [f64::NAN; 14];
        row[..8].copy_from_slice(&fields[..8]);
        row[9..].copy_from_slice(&fields[8..]);
        records.push(row);
    }
}

pub(crate) fn take_anatomy() -> Vec<[f64; 14]> {
    ANATOMY
        .lock()
        .expect("anatomy lock")
        .replace(Vec::new())
        .unwrap_or_default()
}

/// The kept pairs classed reaching (`step_control`): `[dt, deepest point
/// beyond a wall at the kept end, kinetic part / target, elastic part /
/// target, a point free and approaching at the start, a point beyond at the
/// start]`.
static KEPT_REACHING: std::sync::Mutex<Vec<[f64; 6]>> = std::sync::Mutex::new(Vec::new());

/// The kept-reaching recorder, off unless its probe turns it on: it keeps
/// a row per kept reaching pair.
static KEPT_REACHING_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_kept_reaching(on: bool) {
    KEPT_REACHING_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn kept_reaching(row: [f64; 6]) {
    if !KEPT_REACHING_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    KEPT_REACHING.lock().expect("kept reaching lock").push(row);
}

pub(crate) fn take_kept_reaching() -> Vec<[f64; 6]> {
    std::mem::take(&mut *KEPT_REACHING.lock().expect("kept reaching lock"))
}

/// The linearisations' inputs hashed bit for bit as `record_internal_input`
/// hashes the force's (the solve's start, `dt`, mode, and `u`): counts of
/// linearisations, repeats within a solve, repeats from another solve.
static LINEARISE_SEEN: std::sync::Mutex<Option<std::collections::HashMap<u64, u64>>> =
    std::sync::Mutex::new(None);
static LINEARISE_REPEATS: std::sync::Mutex<[u64; 5]> = std::sync::Mutex::new([0; 5]);

thread_local! {
    /// This solve's linearisations so far (`start_solve_inputs` resets it).
    static LINEARISE_IN_SOLVE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) fn record_linearise_input(u: &[f64]) {
    if !repeats_on() {
        return;
    }
    use std::hash::{Hash, Hasher};
    let (id, context) = SOLVE_INPUTS.with(std::cell::Cell::get);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    context.hash(&mut h);
    for e in u {
        e.to_bits().hash(&mut h);
    }
    let key = h.finish();
    let first_in_solve = LINEARISE_IN_SOLVE.with(|c| {
        let n = c.get();
        c.set(n + 1);
        n == 0
    });
    let mut seen = LINEARISE_SEEN.lock().expect("linearise lock");
    let mut counts = LINEARISE_REPEATS.lock().expect("linearise repeats lock");
    counts[0] += 1;
    match seen.get_or_insert_with(Default::default).entry(key) {
        std::collections::hash_map::Entry::Occupied(first) => {
            if *first.get() == id {
                counts[1] += 1;
            } else {
                counts[2] += 1;
                // [3]: the repeat is the solve's first linearisation (its
                // start iterate); [4]: a later one.
                counts[if first_in_solve { 3 } else { 4 }] += 1;
            }
        }
        std::collections::hash_map::Entry::Vacant(slot) => {
            slot.insert(id);
        }
    }
}

pub(crate) fn take_linearise_repeats() -> [u64; 5] {
    *LINEARISE_SEEN.lock().expect("linearise lock") = None;
    std::mem::take(&mut *LINEARISE_REPEATS.lock().expect("linearise repeats lock"))
}

/// The reaching pair's contract (`EMERGE_PROBE_REACH_CONTRACT`), counts
/// over the run: [pairs it refused, pairs kept at the estimator's floor in
/// breach, positions-only waivers granted, reaching pairs taken at order
/// 2 (no impact at the start velocity), held or beyond points that sank
/// past their start beyond the free-point allowance (a measurement, not a
/// decision)].
static REACH_CONTRACT: [std::sync::atomic::AtomicU64; 5] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

pub(crate) fn add_reach_contract(which: usize, count: u64) {
    REACH_CONTRACT[which].fetch_add(count, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn take_reach_contract() -> [u64; 5] {
    std::array::from_fn(|k| REACH_CONTRACT[k].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether the reaching pair's contract decides (`EMERGE_PROBE_REACH_CONTRACT`).
pub(crate) fn reach_contract_on() -> bool {
    std::env::var_os("EMERGE_PROBE_REACH_CONTRACT").is_some()
}

/// Wall conditions admitted at a piece's end (`end_admission`), over the run.
static END_ADMISSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Per wall plane index (0..8), the admissions since the last take.
static END_ADMISSIONS_BY_PLANE: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// The admitted conditions' (largest start gap, largest end depth) since
/// the last take, m.
static END_ADMISSION_GAPS: std::sync::Mutex<(f64, f64)> = std::sync::Mutex::new((0.0, 0.0));

pub(crate) fn add_end_admission(plane: usize, start_gap: f64, depth: f64) {
    END_ADMISSIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    END_ADMISSIONS_BY_PLANE[plane.min(7)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut g = END_ADMISSION_GAPS.lock().expect("admission gaps");
    g.0 = g.0.max(start_gap);
    g.1 = g.1.max(depth);
}

pub(crate) fn take_end_admission_gaps() -> (f64, f64) {
    std::mem::take(&mut *END_ADMISSION_GAPS.lock().expect("admission gaps"))
}

pub(crate) fn take_end_admissions_by_plane() -> [u64; 8] {
    std::array::from_fn(|k| {
        END_ADMISSIONS_BY_PLANE[k].swap(0, std::sync::atomic::Ordering::Relaxed)
    })
}

pub(crate) fn take_end_admissions() -> u64 {
    END_ADMISSIONS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Newton descent searches that failed (no trial accepted) with a descent slope and in which
/// every tried step `u + t * delta` was inadmissible: `t` halves from 1 while
/// `t >= 1e-12`, and the search is counted when `only_inadmissible && descent` holds after
/// it (`solve`). A search that had at least one admissible trial refused by the
/// sufficient-decrease test is not counted.
static INADMISSIBLE_EXITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn add_inadmissible_exit() {
    INADMISSIBLE_EXITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn take_inadmissible_exits() -> u64 {
    INADMISSIBLE_EXITS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// The last counted exit's refusing point (`add_inadmissible_exit`): the first point of
/// positive reference volume that refuses `u + 1e-12 * delta`, the shortest step length,
/// shorter than the last trial tried (index, det F at the iterate, det F at that step, v0).
/// Not set when that step is admissible, though the exit is counted.
static INADMISSIBLE_POINT: std::sync::Mutex<Option<(usize, f64, f64, f64)>> =
    std::sync::Mutex::new(None);

pub(crate) fn set_inadmissible_point(point: (usize, f64, f64, f64)) {
    *INADMISSIBLE_POINT.lock().expect("inadmissible point") = Some(point);
}

pub(crate) fn take_inadmissible_point() -> Option<(usize, f64, f64, f64)> {
    INADMISSIBLE_POINT
        .lock()
        .expect("inadmissible point")
        .take()
}

/// Counts for the band ordering (lever L-B, `basis::build_empty_band`):
/// the widest band and the largest unknown count built, and the pivots the
/// factor lifted to its floor (`band.rs`), since the last `take_band_counts`.
static BAND_WIDEST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static BAND_LARGEST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static BAND_LIFTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn record_band(n: usize, width: usize) {
    BAND_WIDEST.fetch_max(width, std::sync::atomic::Ordering::Relaxed);
    BAND_LARGEST.fetch_max(n, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn add_lifted_pivot() {
    BAND_LIFTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// `(largest n, widest band, lifted pivots)`, and resets them.
pub(crate) fn take_band_counts() -> (usize, usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        BAND_LARGEST.swap(0, Relaxed),
        BAND_WIDEST.swap(0, Relaxed),
        BAND_LIFTED.swap(0, Relaxed),
    )
}

/// The collapsed branch tangents against their per-branch form
/// (`EMERGE_PROBE_COLLAPSE_CHECK`): the largest relative gap and the count.
static COLLAPSE: std::sync::Mutex<(f64, u64)> = std::sync::Mutex::new((0.0, 0));

pub(super) fn collapse_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("EMERGE_PROBE_COLLAPSE_CHECK").is_some())
}

pub(super) fn record_collapse_gap(gap: f64) {
    let mut c = COLLAPSE.lock().expect("collapse lock");
    c.0 = c.0.max(gap);
    c.1 += 1;
}

pub(crate) fn take_collapse() -> (f64, u64) {
    std::mem::take(&mut *COLLAPSE.lock().expect("collapse lock"))
}

/// How the damage solves ended since the last call (`damage::step_damage`):
/// at a Kuhn-Tucker point to round-off (first order), on the model's step
/// below the subproblem's tolerance, and on a predicted decrease below the
/// exact change's round-off.
static DAMAGE_STOPS: std::sync::Mutex<[u64; 3]> = std::sync::Mutex::new([0; 3]);

pub(crate) fn add_damage_stop(kind: usize) {
    DAMAGE_STOPS.lock().expect("damage stops lock")[kind] += 1;
}

/// `[first order, step zero, round-off]` since the last call.
pub(crate) fn take_damage_stops() -> [u64; 3] {
    std::mem::take(&mut *DAMAGE_STOPS.lock().expect("damage stops lock"))
}

/// The modal segments judged by their energy residual since the last call
/// (`flown_energy_kept`): `[judged, kept under the committed budget
/// (rho tol)^2 E0, kept under the derived first-order bound 2 rho tol
/// sqrt(E E0) + (rho tol)^2 E0]`.
static MODAL_BUDGET: std::sync::Mutex<[u64; 3]> = std::sync::Mutex::new([0; 3]);

pub(crate) fn add_modal_budget(committed: bool, derived: bool) {
    let mut counts = MODAL_BUDGET.lock().expect("modal budget lock");
    counts[0] += 1;
    counts[1] += u64::from(committed);
    counts[2] += u64::from(derived);
}

pub(crate) fn take_modal_budget() -> [u64; 3] {
    std::mem::take(&mut *MODAL_BUDGET.lock().expect("modal budget lock"))
}

/// The walls' passes and their Newton iterations since the last call
/// (`step`): `[first passes, their iterations, later passes, theirs]`.
static PASS_NEWTON: std::sync::Mutex<[u64; 4]> = std::sync::Mutex::new([0; 4]);

pub(crate) fn add_pass_newton(later: bool, newton: u32) {
    let mut counts = PASS_NEWTON.lock().expect("pass newton lock");
    let at = if later { 2 } else { 0 };
    counts[at] += 1;
    counts[at + 1] += u64::from(newton);
}

pub(crate) fn take_pass_newton() -> [u64; 4] {
    std::mem::take(&mut *PASS_NEWTON.lock().expect("pass newton lock"))
}

/// The per-frame ledger check (test builds): each frame's balance change
/// against its own allowance, on by default in every test, a breach failing
/// it. `EMERGE_PROBE_FRAME_LEDGER=print` reports without failing,
/// `EMERGE_PROBE_FRAME_LEDGER=off` turns it off (a probe that breaks the
/// books on purpose).
pub(crate) fn frame_ledger_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("EMERGE_PROBE_FRAME_LEDGER").as_deref() != Ok("off"))
}
