//! What a frame on the total Lagrangian path reports to its caller.

use crate::spacetime::total_lagrangian::{Stall, Timing};
use glam::DVec2;

/// What the last frame did, for the caller's checks: the controlled steps
/// it took and rejected, the steps taken at the estimator's floor (its
/// failure, not an accuracy reached), the solids' energy (kinetic, stored,
/// gravity's) at its end, the heat friction made since the start, the
/// energy at the start, and the balance `energy + heat - start`; every
/// energy and work in J per metre of depth.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TotalLagrangianFrame {
    pub steps: u32,
    pub rejected: u32,
    pub at_floor: u32,
    pub energy: f64,
    /// The heat friction made, counted in `f64` when made. The particles'
    /// temperatures lag it by their `f32` debt below the explicit path's
    /// smallest applied rise: the ledger is exact, the temperature is not
    /// yet all of it.
    pub heat: f64,
    pub start_energy: f64,
    /// The energy the step tolerance is relative to (`tolerance_energy`),
    /// J/m: invariant under a translation of the scene, unlike
    /// `start_energy`, whose gravity part is measured from the grid's
    /// corner.
    pub tolerance_energy: f64,
    /// `energy + heat - start_energy - active_total - external_total`: zero
    /// when every joule is accounted for.
    pub balance: f64,
    /// The work the active muscle fibers did, this frame and since the
    /// start, J/m: energy put in, which the balance adds to the start.
    pub active_work: f64,
    pub active_total: f64,
    /// The work of the impulses given from outside since the start
    /// (`Simulation::kick_total_lagrangian_body`), J/m: energy put in, as
    /// the muscles'.
    pub external_total: f64,
    /// This frame's work of the friction and of the contacts' normal push
    /// (the steps' own accounts, to compare with the heat deposited and the
    /// energy's change).
    pub friction_work: f64,
    pub contact_work: f64,
    /// This frame's energy dissipated by the solids' Kelvin-Voigt
    /// dashpots, J/m, counted in `heat`.
    pub dissipated: f64,
    /// The energy's parts at the frame's end: kinetic, stored, gravity's.
    pub parts: [f64; 3],
    /// Newton's iterations, GMRES's iterations, and the kept steps Newton
    /// left unconverged.
    pub newton: u32,
    pub gmres: u32,
    /// Kept steps whose Newton stagnated on its residual's noise: a
    /// reported failure (`StepReport::stagnated`).
    pub stagnated: u32,
    /// Kept steps that broke their energy identity at the estimator's floor
    /// (`ledger_guard`): the flag a host reads.
    #[cfg(all(test, feature = "experimental"))]
    pub ledger_breaches: u32,
    pub unconverged: u32,
    /// Tries rejected because Newton did not converge, and kept steps
    /// where a point reached a wall (Acary's order-0 estimate).
    pub rejected_unconverged: u32,
    pub reaching: u32,
    /// The kept steps' contact passes (Uzawa's and the multipliers'
    /// Newton's) and the most contacts any of them held.
    pub passes: u32,
    pub contacts: usize,
    /// The frame's bound on the energy its steps' solves can leave
    /// unbalanced, J/m: their residuals' (`StepReport::residual_work`) and
    /// their contacts' normal work (`StepReport::contact_work_bound`). The
    /// balance can drift by their sum per frame and no more.
    pub residual_work: f64,
    pub contact_work_bound: f64,
    /// The frame's wall time, s, and its parts summed over every step's
    /// tries (`Timing`): a profile per frame, always on.
    pub wall: f64,
    pub timing: Timing,
    /// The frame's plastic dissipation, J/m (turned into heat).
    pub plastic_work: f64,
    /// The frame's heat from the relaxation branches, J/m
    /// (`StepReport::relaxation`); the largest Green strain a particle with
    /// branches ended a kept step at, and the particle-steps beyond their
    /// record's validity limit (`StepReport::relaxation_beyond`).
    pub relaxation_heat: f64,
    /// The phase-field damage's surface functional's change over the
    /// frame's kept steps (`StepReport::crack_energy`), and since the start:
    /// reported beside the fracture work, not counted in the balance.
    pub crack_energy: f64,
    pub crack_total: f64,
    /// The frame's fracture work, J/m (`StepReport::fracture_work`): turned
    /// into the particles' heat, so the balance counts it through `heat`.
    pub fracture_work: f64,
    /// The damage's counts over the frame (`StepReport`): alternations, those
    /// whose error did not fall, refused tries and the structural guard's
    /// among them, sign ties of the drive, and fully broken particles
    /// compressed (a model gap until crack faces carry contact).
    pub damage_alternations: u32,
    pub damage_cycles: u32,
    pub damage_refusals: u32,
    pub damage_guard_refusals: u32,
    pub damage_sign_ties: u32,
    /// The largest damage Kuhn-Tucker residual over the kept steps
    /// (`StepReport::damage_kkt`) and the unresolved multipliers summed.
    pub damage_kkt: f64,
    pub damage_unresolved: usize,
    pub broken_compressed: u32,
    /// The largest ratio of a kept step's damage error to its a priori bound
    /// (`StepReport::damage_error`): at most 1; near 1 in every step would
    /// show the stop always landing on its bound.
    pub damage_error_ratio: f64,
    /// The body stopped on a gap of the model (`ControlledStep::model_gap`):
    /// a fully broken zone crushed through zero volume. Set from that frame
    /// on; the precise path no longer steps until crack faces carry contact.
    pub model_gap: bool,
    /// The time (s) at which a try failed at the estimator's floor, and that
    /// try (`ControlledStep::stall`). Set from that frame on: the precise
    /// path no longer steps rather than keep a state that does not solve the
    /// step's equations.
    pub stall: Option<(f64, Stall)>,
    pub relaxation_strain: f64,
    pub relaxation_beyond: u32,
    /// The most iterations Norton's return took at a particle in the
    /// frame's kept steps (`j2_hencky::norton_return`).
    pub norton_iterations: u32,
    /// The frame's particle-steps whose Norton flow left what its record
    /// covers (`StepReport::norton_slower` and the others): slower than its
    /// measured rates, faster, or under a tensile mean stress.
    pub norton_slower: u32,
    pub norton_faster: u32,
    pub norton_tension: u32,
    /// The particles' angular momentum about their centre of mass at the
    /// frame's end, kg m^2/s per metre of depth, from the path's own `f64`
    /// state; and their moment of inertia about it, kg m^2 per metre.
    pub angular_momentum: f64,
    pub moment_of_inertia: f64,
    /// The particles' momentum at the frame's end and at the start, kg m/s
    /// per metre of depth, from the path's own `f64` state.
    pub momentum: DVec2,
    pub start_momentum: DVec2,
    /// What this frame's solves can leave of the momentum unbalanced, per
    /// axis, N s/m: each kept step's `dt |StepReport::residual_force|`;
    /// and their round-off, `dt StepReport::force_round_off`. The momentum
    /// can drift by their sum, beyond the external and wall impulses.
    pub residual_impulse: DVec2,
    pub impulse_round_off: f64,
    /// The round-off of a pushed frame's work, J/m
    /// (`Simulation::push_total_lagrangian_each`): the work `m a . (x_1 -
    /// x_0)` reads the stored positions, each step rounding a position by
    /// up to `eps / 2` of its size, while the displacement can be many
    /// orders smaller (the difference itself is exact, Sterbenz); so `eps /
    /// 2 (steps + 1) sum_p m_p |a_p| max(|x_0|, |x_1|)`, the one more for a
    /// flight's update. Gravity's needs no such term: its potential `m g .
    /// x` is summed from the positions themselves, inside the energy sums'
    /// round-off. Zero in a frame with no push.
    pub push_round_off: f64,
    /// Whether the frame was a flight carried by the body's modes, with no
    /// step (`TotalLagrangianConfig::modal_flight`); and then its energy's
    /// change under the material's own law, J/m, which the linear modes do
    /// not keep (the law's nonlinearity; zero in a stepped frame).
    pub modal: bool,
    pub modal_energy_change: f64,
    /// The bound the frame's modal segments were held to, J/m: the step's
    /// own energy bound per kept segment (`modal_energy_kept`), fixed before
    /// the segments run, so a ledger check against it can fail. And since
    /// the start, the segments refused for exceeding it (stepped instead).
    pub modal_energy_bound: f64,
    pub modal_energy_refused: u64,
    /// The kinetic energy a rest started this frame left out, J/m: the
    /// velocity's part outside the held set's constrained span (a
    /// zero-restitution projection), which the step leaves at the held
    /// points and the exact flow does not have. Lost from the ledger, not
    /// heat and not counted in `modal_energy_change` (declared; removal:
    /// the rest booking it as the material's heat once its modes have
    /// decayed in the exact flow, or the step not leaving it). Reported
    /// only: the segment's energy bound already tolerates it
    /// (`modal_energy_bound`, `modal_energy_kept`), so it is not added to
    /// `ledger_allowance`.
    pub rest_entry_loss: f64,
    /// In a frame not flown whole, the time flown by the modes before and
    /// after its contact (`TotalLagrangianConfig::subframe_handoff`), s.
    pub flown: f64,
    /// Since the start: the frames flown by the modes, and the flights
    /// ended at a frame the body could touch a wall (handed to the step).
    pub modal_frames: u64,
    pub hand_backs: u64,
    /// Whether the frame was a rest carried by the constrained modes, with
    /// no step (`TotalLagrangianConfig::modal_rest`; its energy change in
    /// `modal_energy_change`); and since the start, the rest frames and the
    /// rests ended (handed to the step).
    pub modal_rest: bool,
    pub modal_rest_frames: u64,
    pub rest_hand_backs: u64,
    /// Since the start, the frames a lone body was free to fly
    /// (`TotalLagrangianConfig::modal_flight`) but had no modes to fly by; the
    /// step took the frame. The sum of the three causes below.
    pub modal_refused: u64,
    /// Of those, a law the modes do not carry: a dashpot, Norton's flow,
    /// J2 with relaxation branches, relaxation branches that do not
    /// decouple on them (two spectra in one body, a record whose shear and
    /// P weights differ).
    pub modal_refused_law: u64,
    /// Of those, a J2 body that has yielded (its stress-free configuration
    /// is no longer the modes' reference).
    pub modal_refused_yielded: u64,
    /// Of those, a flight whose strain bound could pass a damped record's
    /// strain limit or a J2 particle's yield (`HenckyJ2::elastic_within`).
    pub modal_refused_bound: u64,
    /// Since the start, the damped frames whose computed propagator
    /// lengthened a mode's state (the exact one never does; `flight`), handed
    /// to the step.
    pub modal_check_failed: u64,
    /// Since the start, the rests refused (`TotalLagrangianConfig::modal_rest`):
    /// branches the constrained modes do not carry, or a linear model whose
    /// force error could pass the tolerance (`Rest::linearisation_error`).
    pub modal_rest_refused: u64,
    /// Since the start, the rest frames of a body with relaxation branches
    /// whose strain bound passed the record's measured linear range: the
    /// record applied outside its data, as the step reports it
    /// (`relaxation_beyond`), not a refusal.
    pub rest_beyond_record: u64,
    /// Since the start, the rest entries that waited for every mode to
    /// decay in the exact flow (`TotalLagrangianConfig::rest_dissipation`).
    pub rest_waiting: u64,
}

impl TotalLagrangianFrame {
    /// The energy this frame may leave unbalanced, J/m, by what it
    /// declares: its solves' residual work and contact work bound, its
    /// modal segments' energy bound (`modal_energy_bound`), which holds a rest
    /// entry's projection loss (`rest_entry_loss`) inside it, and a push's
    /// round-off (`push_round_off`). A ledger that accumulates it bounds the
    /// balance, beside the energy sums' round-off.
    pub fn ledger_allowance(&self) -> f64 {
        self.residual_work + self.contact_work_bound + self.modal_energy_bound + self.push_round_off
    }
}

/// One particle's share of the step's energy, J/m: its kinetic energy, the
/// law's stored energy and gravity's work term `m g . x` (the energy is
/// `kinetic + stored - m g . x`). The one definition the step's energy and
/// the turning flight's energy check read.
pub(super) fn particle_energy(
    state: &super::TotalLagrangianState,
    gravity: DVec2,
    p: usize,
) -> (f64, f64, f64) {
    (
        0.5 * state.mass[p] * state.v[p].length_squared(),
        state.v0[p] * state.solids[p].energy(state.f[p]),
        state.mass[p] * gravity.dot(state.x[p]),
    )
}

/// Work counts over a run's frames, for the speed levers' predictions
/// (test builds): frames' steps, rejected tries, passes, Newton
/// iterations, stagnated solves, modal flight and rest frames and
/// refusals, plus the hooks' line-search trials, pass split and modal
/// budgets, taken at the end.
#[cfg(all(test, feature = "experimental"))]
#[derive(Default)]
pub(crate) struct LeverCounts {
    frames: u64,
    steps: u64,
    rejected: u64,
    passes: u64,
    newton: u64,
    stagnated: u64,
    modal: u64,
}

#[cfg(all(test, feature = "experimental"))]
impl LeverCounts {
    /// Resets the hooks' counters, before the run.
    pub(crate) fn start() -> Self {
        let _ = crate::spacetime::total_lagrangian::hooks::take_evaluations();
        let _ = crate::spacetime::total_lagrangian::hooks::take_modal_budget();
        let _ = crate::spacetime::total_lagrangian::hooks::take_pass_newton();
        let _ = crate::spacetime::total_lagrangian::hooks::take_response_use();
        Self::default()
    }

    pub(crate) fn add(&mut self, f: &TotalLagrangianFrame) {
        self.frames += 1;
        self.steps += u64::from(f.steps);
        self.rejected += u64::from(f.rejected);
        self.passes += u64::from(f.passes);
        self.newton += u64::from(f.newton);
        self.stagnated += u64::from(f.stagnated);
        self.modal += u64::from(f.modal);
    }

    /// The counts' line, labelled.
    pub(crate) fn line(&self, label: &str, last: &TotalLagrangianFrame) -> String {
        use crate::spacetime::total_lagrangian::hooks;
        let e = hooks::take_evaluations();
        let [judged, kept, derived] = hooks::take_modal_budget();
        let [first, first_newton, later, later_newton] = hooks::take_pass_newton();
        let (solved, read) = hooks::take_response_use();
        format!(
            "lever counts {label}: frames {} steps {} rejected {} passes {} newton {} stagnated {} | evaluations by kind {:?} (3 full trials, 4 halved) | passes first {first} ({:.2} newton each), later {later} ({:.2} newton each) | modal frames {} hand-backs {} refused law {} yielded {} bound {} | rest frames {} hand-backs {} refused {} | modal segments judged {judged}, kept under (rho tol)^2 E0 {kept}, under the derived bound {derived} | responses solved {solved} read {read}",
            self.frames,
            self.steps,
            self.rejected,
            self.passes,
            self.newton,
            self.stagnated,
            e,
            first_newton as f64 / first.max(1) as f64,
            later_newton as f64 / later.max(1) as f64,
            self.modal,
            last.hand_backs,
            last.modal_refused_law,
            last.modal_refused_yielded,
            last.modal_refused_bound,
            last.modal_rest_frames,
            last.rest_hand_backs,
            last.modal_rest_refused
        )
    }
}
