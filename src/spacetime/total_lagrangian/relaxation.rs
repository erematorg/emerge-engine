//! A solid's relaxation branches (`materials::relaxation`) on the step: each
//! mechanism's Maxwell branch on each part of the corotated law, its
//! internal variable advanced by the exponential recurrence of Taylor,
//! Pister and Goudreau (1970), as given by Simo and Hughes (Computational
//! Inelasticity, 1998, sec. 10.3.2, eq. 10.3.16, read), with an
//! energy-consistent step stress.
//!
//! Per branch of modulus `mu_b` and viscosity `eta_b` on a part whose second
//! Piola-Kirchhoff stress is `S_P(C)` (`corotated_second_pk` with that
//! part's modulus alone), with the internal strain held as `E = Gamma - I`:
//! - the conjugate `Q(C, E) = S_P(C) - mu_b E` and the branch energy
//!   `Ups = |Q|^2 / (4 mu_b)` (Liu and Guan, arXiv 2305.15812, eq. 2.2 with
//!   `S_0 = 0`: the body starts unstrained, `C = I`, `Gamma = I`);
//! - the flow `eta_b dE/dt = Q`, so `Q' + theta Q = S_P'`, `theta = mu_b /
//!   eta_b`; with `S_P` linear in time over the step it is solved exactly
//!   (Simo and Hughes eq. 10.3.16): `Q_n+1 = e^(-h) Q_n + (1 - e^(-h)) / h
//!   dS`, `h = theta dt`, `dS = S_P(C_n+1) - S_P(C_n)`. Its eigenvalue is
//!   exactly `e^(-h)` at every step length: a branch faster than the step
//!   relaxes (the midpoint's `(1 - h/2)/(1 + h/2)` tends to -1 and kept the
//!   branch flipping). That is the branch's own variable, not the body's
//!   mode: a mode faster than the step is still kept, nearly undamped. In
//!   the linear limit with `omega dt >> 1` and every `h >> 1`, the step's map
//!   of one mode has an eigenvalue `-(1 - eps)`, `eps ~ 4 / (omega^2 dt sum
//!   kappa / theta)` (derived on the page from this file's formulas): a
//!   step-point velocity flipping sign every step, which the branches, fed
//!   the step's mean rate, do not see. Measured: a resting clay
//!   slab's 4.7 kHz modes kept 99.2 % per frame against the record's
//!   `e^-61`. A one-step map exact on undamped oscillators tends to modulus
//!   1 at infinity in every direction, so no such step damps them; the
//!   energy stays booked, its split between motion and heat is wrong
//!   (declared; removal: the modes' exact propagation, as the modal rest
//!   carries it);
//! - the heat, that path's exact dissipation `eta_b int |dE/dt|^2 dt`, never
//!   negative;
//! - the step's stress: the branch force at the step's mean conjugate
//!   `Q_bar = phi1 Q_n + phi2 dS` (`phi1 = (1 - e^(-h)) / h`, `phi2 = (1 -
//!   phi1) / h`, the mean of the exact `Q(t)`), `S_neq = (1 / mu_b)
//!   dS_P/dC [Q_bar]` at `C_n+1/2` (Liu and Guan's eq. 2.8 form), projected
//!   along `Z = dC / 2` so that `Z : S = Ups(C_n+1, E_n+1) - Ups(C_n, E_n) +
//!   heat` exactly (the discrete-gradient structure of their eqs.
//!   4.25-4.26).
//!
//! Adaptations, declared:
//! - the step stress is derived here, not taken from a source: Simo and
//!   Hughes give the recurrence, Liu and Guan the energy-consistent form for
//!   the midpoint update; no read source pairs the exponential recurrence
//!   with a discrete-gradient stress (Muller, Gross and Betsch 2009 and Gross
//!   and Betsch 2005 keep a midpoint or time-finite-element evolution).
//!   `Q_bar` is the exact mean force in the linear limit; at finite strain
//!   the chord's error is second order in smooth motion. Measured: the
//!   Zener gates (`tests/zener_*`) against the exact solution, and the impact
//!   bench converging monotonically in the steps (light_on_heavy: 0.76,
//!   0.13, 0.12, 0.007 % at 86, 185, 370, 1179 steps);
//! - theirs is three-dimensional, incompressible and isochoric (`C~`); here
//!   the plane strain `C` itself, each part of the compressible corotated law
//!   carrying its own branches;
//! - the energy difference in the quotient is formed from the increment
//!   `S_P(C_n+1) - S_P(C_n)` (`corotated_second_pk_increment`), so its
//!   round-off is relative to the change, as for the elastic law
//!   (`Elastic::algorithmic_stress`); and the quotient is formed above this
//!   engine's own `|dC|^2 > 1e-28` (Liu and Guan's sec. 6, item 6, uses `|Z|
//!   > 1e-10`).

use super::*;
use crate::matter::materials::relaxation::{
    Branch, MAX_MECHANISMS, Mechanism, RelaxationError, RelaxationSpectrum,
};
use crate::matter::materials::solid::corotated::stress::{
    CorotatedAt, corotated_second_pk, corotated_second_pk_increment, corotated_second_pk_tangent,
};

#[cfg(all(test, feature = "experimental"))]
#[path = "probes/branch_update_probes.rs"]
mod branch_update;

/// One branch on the step: its spring and dashpot, and its internal strain
/// `E = Gamma - I`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BranchState {
    branch: Branch,
    strain: DMat2,
}

/// A particle's relaxation branches: per mechanism, one on the corotated
/// law's shear part and one on its volume part (`None` where that part
/// stores nothing or takes no weight). Empty: no relaxation, and no
/// arithmetic on any path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Relaxation {
    count: usize,
    branches: [[Option<BranchState>; 2]; MAX_MECHANISMS],
    /// The spectrum's mechanisms the branches were built from.
    mechanisms: [Mechanism; MAX_MECHANISMS],
    /// The record's validity limit on the strain (`RelaxationSpectrum::
    /// strain_limit`).
    strain_limit: f64,
}

/// One mechanism's memory across a modal frame (`Relaxation::carried`):
/// `e^(-theta dt)`, its weight `kappa`, and the memory strains `eps_l =
/// sum_i sym(grad phi_i) s_il` at the frame's start and end.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CarriedMemory {
    pub(crate) decay: f64,
    pub(crate) kappa: f64,
    pub(crate) start: DMat2,
    pub(crate) end: DMat2,
}

/// What a kept step did to a particle's branches.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Relaxed {
    /// The heat the branches made over the step, per reference volume.
    pub(crate) heat: f64,
    /// The Green strain's size `|C_n+1 - I| / 2` at the step's end.
    pub(crate) strain: f64,
    /// Whether that strain is beyond the record's validity limit.
    pub(crate) beyond: bool,
}

impl Relaxation {
    pub(crate) const fn none() -> Self {
        Self {
            count: 0,
            branches: [[None; 2]; MAX_MECHANISMS],
            mechanisms: [Mechanism {
                theta: 0.0,
                kappa_shear: 0.0,
                kappa_p: 0.0,
            }; MAX_MECHANISMS],
            strain_limit: 0.0,
        }
    }

    /// The branches of `spectrum` on the corotated law of relaxed Lame
    /// moduli `(lambda, mu)`, unstrained.
    pub(crate) fn corotated(
        spectrum: &RelaxationSpectrum,
        lambda: f64,
        mu: f64,
    ) -> Result<Self, RelaxationError> {
        let weights = spectrum.part_weights(lambda, mu)?;
        let mut out = Self::none();
        out.count = spectrum.mechanisms().len();
        out.mechanisms[..out.count].copy_from_slice(spectrum.mechanisms());
        out.strain_limit = spectrum.strain_limit;
        for (l, m) in spectrum.mechanisms().iter().enumerate() {
            let (shear, volume) = weights[l];
            let state = |modulus: f64, kappa: f64| {
                (modulus > 0.0 && kappa > 0.0).then(|| BranchState {
                    branch: Branch::of_part(modulus, kappa, m.theta),
                    strain: DMat2::ZERO,
                })
            };
            out.branches[l] = [state(mu, shear), state(lambda, volume)];
        }
        Ok(out)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// `1 + sum kappa_p`: the P-wave modulus's unrelaxed over relaxed ratio,
    /// the instantaneous stiffness a fast event meets (every branch adding
    /// its weight before it relaxes).
    pub(crate) fn unrelaxed_p_ratio(&self) -> f64 {
        1.0 + self.mechanisms[..self.count]
            .iter()
            .map(|m| m.kappa_p)
            .sum::<f64>()
    }

    /// The mechanisms and the strain limit, when every mechanism weighs the
    /// shear and the P wave alike (`kappa_shear == kappa_p`): a proportional
    /// record, whose part weights are then `(kappa, kappa)` on any law, so
    /// the branches act through the law's own stiffness (`modes`).
    pub(crate) fn proportional(&self) -> Option<(&[Mechanism], f64)> {
        let mechanisms = &self.mechanisms[..self.count];
        mechanisms
            .iter()
            .all(|m| m.kappa_shear == m.kappa_p)
            .then_some((mechanisms, self.strain_limit))
    }

    /// Per mechanism, the branches' stress linearised at rest: `sum_P
    /// dS_P/dC|_I [Q_P] / mu_b` with `Q_P = S_P(C) - mu_b E` at `C`, the
    /// step's `S_neq` (eq. 2.8) at `C = I`. Its contraction with a mode's
    /// gradient is that mode's share of the mechanism's force (`flight`).
    pub(crate) fn linear_stress(&self, c: DMat2, moduli: (f64, f64)) -> [DMat2; MAX_MECHANISMS] {
        let mut out = [DMat2::ZERO; MAX_MECHANISMS];
        for (l, pair) in self.branches[..self.count].iter().enumerate() {
            for (b, (lambda, mu)) in pair
                .iter()
                .zip([(0.0, moduli.1), (moduli.0, 0.0)])
                .filter_map(|(b, part)| b.as_ref().map(|b| (b, part)))
            {
                let q = corotated_second_pk(c, lambda, mu) - b.strain * b.branch.modulus;
                out[l] += corotated_second_pk_tangent(DMat2::IDENTITY, q, lambda, mu)
                    * b.branch.modulus.recip();
            }
        }
        out
    }

    /// The branches carried across a modal frame from `C_0` to `C_1`, in the
    /// linear limit, exactly; returns the heat their part outside the modes
    /// made, per reference volume.
    ///
    /// Derived on the page. Linearised at rest, a branch's conjugate obeys
    /// `Q' + theta Q = S_P,lin(eps')` (`eta_b E' = Q`, `mu_b / eta_b =
    /// theta`), so over the frame `Q_1 = e^(-theta dt) Q_0 + S_P,lin(int_0^dt
    /// e^(-theta (dt - t)) eps'(t) dt)`. With the body-frame strain `eps =
    /// sum_i sym(grad phi_i) q_i` and the modal memory `s_il' + theta s_il =
    /// kappa q_i'`, the integral is `sum_i sym(grad phi_i) (s_il(dt) -
    /// e^(-theta dt) s_il(0)) / kappa`, i.e. `(end - decay start) / kappa`
    /// in `memory`. The internal strain follows from its definition, `E_1 =
    /// (S_P(C_1) - Q_1) / mu_b`.
    ///
    /// `Q_0` splits into the modal part `S_P,lin(start) / kappa`, whose
    /// energy the modes carry, and the rest, which no mode sees: its
    /// linearised force is zero, so it is orthogonal to the modal part in
    /// the branch energy `|Q|^2 / (4 mu_b)` and decays alone as `e^(-theta
    /// t)`, its energy becoming heat, `(1 - e^(-2 theta dt))` of it.
    pub(crate) fn carried(
        &mut self,
        (c0, c1): (DMat2, DMat2),
        (lambda, mu): (f64, f64),
        memory: &[CarriedMemory],
    ) -> f64 {
        let mut heat = 0.0;
        for (pair, m) in self.branches[..self.count].iter_mut().zip(memory) {
            for (b, (l, u)) in pair
                .iter_mut()
                .zip([(0.0, mu), (lambda, 0.0)])
                .filter_map(|(b, part)| b.as_mut().map(|b| (b, part)))
            {
                let mu_b = b.branch.modulus;
                let linear = |eps: DMat2| {
                    corotated_second_pk_tangent(DMat2::IDENTITY, eps * 2.0, l, u) * m.kappa.recip()
                };
                let q0 = corotated_second_pk(c0, l, u) - b.strain * mu_b;
                let outside = q0 - linear(m.start);
                heat += colon(outside, outside) / (4.0 * mu_b) * (1.0 - m.decay * m.decay);
                let q1 = q0 * m.decay + linear(m.end - m.start * m.decay);
                b.strain = (corotated_second_pk(c1, l, u) - q1) * mu_b.recip();
            }
        }
        heat
    }

    /// Each branch with its part's moduli, `(0, mu)` (shear) or `(lambda,
    /// 0)` (volume).
    fn each(&self, (lambda, mu): (f64, f64)) -> impl Iterator<Item = (&BranchState, (f64, f64))> {
        self.branches[..self.count].iter().flat_map(move |pair| {
            pair[0]
                .iter()
                .map(move |b| (b, (0.0, mu)))
                .chain(pair[1].iter().map(move |b| (b, (lambda, 0.0))))
        })
    }

    /// The branches' stored energy at `C`, per reference volume.
    pub(crate) fn energy(&self, c: DMat2, moduli: (f64, f64)) -> f64 {
        self.each(moduli)
            .map(|(b, (l, m))| {
                let q = corotated_second_pk(c, l, m) - b.strain * b.branch.modulus;
                colon(q, q) / (4.0 * b.branch.modulus)
            })
            .sum()
    }

    /// The branches' stress at `C` in their present state, `2 dPsi/dC` of
    /// `energy`: per branch `S_P'(C)[q] / mu_b`, `q = S_P(C) - mu_b E` (the
    /// step stress's `s_neq` at one point). For the error estimate's
    /// accelerations (`estimate`).
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn stress(&self, c: DMat2, moduli: (f64, f64)) -> DMat2 {
        self.each(moduli)
            .map(|(b, (l, m))| {
                let q = corotated_second_pk(c, l, m) - b.strain * b.branch.modulus;
                corotated_second_pk_tangent(c, q, l, m) * b.branch.modulus.recip()
            })
            .fold(DMat2::ZERO, |sum, s| sum + s)
    }

    /// What the branches' step from `C_n` over `dt` starts from, fixed while
    /// a step is solved (`BranchStart`): each part's `S_P(C_n)` and each
    /// branch's `(S_P(C_n) - mu_b E_n) phi1`, the same expressions as formed
    /// in place.
    pub(crate) fn start(&self, c0: DMat2, dt: f64, (lambda, mu): (f64, f64)) -> BranchStart {
        let parts = [(0.0, mu), (lambda, 0.0)];
        let on = |part: usize| {
            self.branches[..self.count]
                .iter()
                .any(|b| b[part].is_some())
        };
        let s0 = [0, 1].map(|k| on(k).then(|| corotated_second_pk(c0, parts[k].0, parts[k].1)));
        let mut held = [[DMat2::ZERO; 2]; MAX_MECHANISMS];
        for (pair, out) in self.branches[..self.count].iter().zip(&mut held) {
            for k in 0..2 {
                if let (Some(b), Some(s0)) = (&pair[k], s0[k]) {
                    out[k] = branch_held(b, s0, dt);
                }
            }
        }
        BranchStart { s0, held }
    }

    /// The branches' step stress between `C_n` and `C_{n+1}` over `dt`.
    pub(crate) fn step_stress(&self, c0: DMat2, c1: DMat2, dt: f64, moduli: (f64, f64)) -> DMat2 {
        self.step_stress_from(c0, c1, dt, moduli, &self.start(c0, dt, moduli))
    }

    /// `step_stress` from its start parts (`start`, at the same `C_n`, `dt`
    /// and moduli).
    pub(crate) fn step_stress_from(
        &self,
        c0: DMat2,
        c1: DMat2,
        dt: f64,
        moduli: (f64, f64),
        start: &BranchStart,
    ) -> DMat2 {
        let dc = c1 - c0;
        let z = dc * 0.5;
        let norm2 = colon(z, z);
        let mid = 0.5 * (c0 + c1);
        // The part law's derivatives at the midpoint, formed once for every
        // branch (`CorotatedAt`: the same expressions as
        // `corotated_second_pk_tangent`, so the same bits).
        let at_mid = CorotatedAt::new(mid);
        // A part's stresses at both ends and at the midpoint, and its
        // increment, are the same for every branch on that part: formed once
        // per part, the same expressions on the same inputs, so the sum is
        // bitwise the per-branch one.
        let (lambda, mu) = moduli;
        let on = |part: usize| {
            self.branches[..self.count]
                .iter()
                .any(|b| b[part].is_some())
        };
        let part = |k: usize, (l, m): (f64, f64)| {
            (
                start.s0[k].expect("formed for each part a branch is on"),
                corotated_second_pk(c1, l, m),
                corotated_second_pk_increment(c0, c1, l, m),
            )
        };
        let parts = [(0.0, mu), (lambda, 0.0)];
        let formed = [
            on(0).then(|| part(0, parts[0])),
            on(1).then(|| part(1, parts[1])),
        ];
        #[cfg(all(test, feature = "experimental"))]
        if let Some(update) = branch_update::active() {
            return self.branches[..self.count]
                .iter()
                .flat_map(|pair| (0..2).filter_map(move |k| pair[k].as_ref().map(|b| (b, k))))
                .map(|(b, k)| {
                    let (s0, s1, _) = formed[k].expect("formed for each part a branch is on");
                    branch_update::stress(b, (s0, s1), (c0, c1, dt), parts[k], update)
                })
                .fold(DMat2::ZERO, |sum, s| sum + s);
        }
        // Each part's branches summed into `BranchSums` (`q` and `work`), then
        // the part's stress formed once from the sums: `branch_step_stress`
        // is linear in each branch's `Q_bar / mu_b` (through `T`, linear) and
        // in its `work`, the projection's coefficients (`z`, `|z|^2`) shared,
        // so `sum_b [T(q_b) + z (work_b - <T(q_b), z>) / |z|^2] = T(Q) + z (W -
        // <T(Q), z>) / |z|^2`. The same sum in another order: equal to
        // round-off; the discrete gradient's identity `Z : S = sum work_b`
        // holds in exact arithmetic as before (this engine's rearrangement,
        // declared).
        let guarded = 4.0 * norm2 <= 1e-28;
        let mut sums: [Option<BranchSums>; 2] = [None, None];
        for (b, k, i) in self.branches[..self.count]
            .iter()
            .enumerate()
            .flat_map(|(i, pair)| (0..2).filter_map(move |k| pair[k].as_ref().map(|b| (b, k, i))))
        {
            let (s0, s1, ds) = formed[k].expect("formed for each part a branch is on");
            let one = branch_stress_sums(b, (s0, s1, ds), (dt, start.held[i][k]), guarded);
            sums[k] = Some(sums[k].map_or(one, |sum| sum.add(one)));
        }
        let mut out = DMat2::ZERO;
        for k in 0..2 {
            let Some(sum) = sums[k] else { continue };
            let (l, m) = parts[k];
            let s_neq = at_mid.tangent(sum.q, l, m);
            out += if guarded {
                s_neq
            } else {
                s_neq + z * ((sum.work - colon(s_neq, z)) / norm2)
            };
        }
        out
    }

    /// The derivative of `step_stress` in `C_{n+1}` along each of `dcs`,
    /// `C_n` and the internal strains held (the branches' share of
    /// `Elastic::step_stress_tangents`). Derived here for this module's own
    /// update (`tmp` derivation, declared): the force at `Q_bar` and its
    /// projection differentiated term by term (`branch_step_stress_tangents`).
    /// Valid for branches whose `(mu_b, eta_b)` do not depend on the state:
    /// `h`, `phi1`, `phi2`, the decay and the lag are then constant in
    /// `C_{n+1}`; a strain- or temperature-dependent record would add terms
    /// in `dh/dC`. `at_mid` is `CorotatedAt::new` of the midpoint `C_m =
    /// (C_n + C_{n+1}) / 2`, formed by the caller and shared with the law's
    /// own tangent there (`Elastic::step_stress_tangents`).
    pub(crate) fn step_stress_tangents<const N: usize>(
        &self,
        c0: DMat2,
        c1: DMat2,
        dt: f64,
        moduli: (f64, f64),
        dcs: [DMat2; N],
        (at_mid, start): (&CorotatedAt, &BranchStart),
    ) -> [DMat2; N] {
        let dc = c1 - c0;
        let z = dc * 0.5;
        let norm2 = colon(z, z);
        let (lambda, mu) = moduli;
        let on = |part: usize| {
            self.branches[..self.count]
                .iter()
                .any(|b| b[part].is_some())
        };
        let parts = [(0.0, mu), (lambda, 0.0)];
        let at_end = CorotatedAt::new(c1);
        let formed = |k: usize, (l, m): (f64, f64)| {
            (
                start.s0[k].expect("formed for each part a branch is on"),
                corotated_second_pk(c1, l, m),
                corotated_second_pk_increment(c0, c1, l, m),
                dcs.map(|a| at_end.tangent(a, l, m)),
            )
        };
        let formed = [
            on(0).then(|| formed(0, parts[0])),
            on(1).then(|| formed(1, parts[1])),
        ];
        // Each part's branches summed into `BranchSums`, then the part's
        // derivative formed once from the sums (`collapsed_step_stress_tangents`).
        let guarded = 4.0 * norm2 <= 1e-28;
        let mut sums: [Option<BranchSums>; 2] = [None, None];
        for (b, k, i) in self.branches[..self.count]
            .iter()
            .enumerate()
            .flat_map(|(i, pair)| (0..2).filter_map(move |k| pair[k].as_ref().map(|b| (b, k, i))))
        {
            let (s0, s1, ds, _) = formed[k].expect("formed for each part a branch is on");
            let one = branch_sums(b, (s0, s1, ds), (dt, start.held[i][k]), guarded);
            sums[k] = Some(sums[k].map_or(one, |sum| sum.add(one)));
        }
        let mut out = [DMat2::ZERO; N];
        for k in 0..2 {
            if let (Some(sum), Some((_, _, _, s1_along))) = (sums[k], &formed[k]) {
                let terms = collapsed_step_stress_tangents(
                    sum,
                    s1_along,
                    (z, norm2, at_mid),
                    parts[k],
                    dcs,
                    guarded,
                );
                for (o, t) in out.iter_mut().zip(terms) {
                    *o += t;
                }
            }
        }
        // The per-branch form it collapses, compared when asked: the gap
        // relative to the sum of the branches' own sizes (branches of one
        // part may cancel).
        #[cfg(all(test, feature = "experimental"))]
        if hooks::collapse_check() {
            let mut old = [DMat2::ZERO; N];
            let mut size = [0.0f64; N];
            for (b, k) in self.branches[..self.count]
                .iter()
                .flat_map(|pair| (0..2).filter_map(move |k| pair[k].as_ref().map(|b| (b, k))))
            {
                let (s0, s1, ds, s1_along) =
                    formed[k].expect("formed for each part a branch is on");
                let terms = branch_step_stress_tangents(
                    b,
                    (s0, s1, ds, &s1_along),
                    (z, norm2, at_mid),
                    dt,
                    parts[k],
                    dcs,
                );
                for i in 0..N {
                    old[i] += terms[i];
                    size[i] += largest_entry(terms[i]);
                }
            }
            for i in 0..N {
                hooks::record_collapse_gap(
                    largest_entry(out[i] - old[i]) / size[i].max(f64::MIN_POSITIVE),
                );
            }
        }
        out
    }

    /// Every branch relaxed at `C`: its internal strain `E = S_P(C) / mu_b`,
    /// so its conjugate `Q = S_P(C) - mu_b E` is zero and the branch stores
    /// and pushes nothing (`energy`, `step_stress` at `C_n = C_{n+1} = C`).
    /// The state a branch reaches held at `C` long enough: Liu and Guan's
    /// eq. 4.23 at constant `C` decays `Q` as `e^(-theta t)`. For the static
    /// mode's end state (`Elastic::static_stress`), an initial condition.
    pub(crate) fn relax_at(&mut self, c: DMat2, (lambda, mu): (f64, f64)) {
        for pair in self.branches[..self.count].iter_mut() {
            for (b, (l, m)) in pair
                .iter_mut()
                .zip([(0.0, mu), (lambda, 0.0)])
                .filter_map(|(b, moduli)| b.as_mut().map(|b| (b, moduli)))
            {
                b.strain = corotated_second_pk(c, l, m) * b.branch.modulus.recip();
            }
        }
    }

    /// The branches after a kept step from `C_n` to `C_{n+1}` of length
    /// `dt`, and what the step did (the heat, the strain against the
    /// record's limit).
    pub(crate) fn committed(
        &self,
        c0: DMat2,
        c1: DMat2,
        dt: f64,
        (lambda, mu): (f64, f64),
    ) -> (Self, Relaxed) {
        let mut next = *self;
        let mut heat = 0.0;
        for pair in next.branches[..self.count].iter_mut() {
            for (b, (l, m)) in pair
                .iter_mut()
                .zip([(0.0, mu), (lambda, 0.0)])
                .filter_map(|(b, moduli)| b.as_mut().map(|b| (b, moduli)))
            {
                let (s0, s1) = (corotated_second_pk(c0, l, m), corotated_second_pk(c1, l, m));
                #[cfg(all(test, feature = "experimental"))]
                if let Some(update) = branch_update::active() {
                    let (end, branch_heat) = branch_update::advance(b, (s0, s1), dt, update);
                    branch_update::count_negative(branch_heat);
                    heat += branch_heat;
                    b.strain = end;
                    continue;
                }
                let (end, made) = exponential_step(
                    b,
                    (s0, s1),
                    &step_constants(dt * b.branch.modulus / b.branch.viscosity),
                );
                heat += made;
                b.strain = end;
            }
        }
        let green = (c1 - DMat2::IDENTITY) * 0.5;
        let strain = colon(green, green).sqrt();
        (
            next,
            Relaxed {
                heat,
                strain,
                beyond: strain > self.strain_limit,
            },
        )
    }
}

/// A branch's constants for one `h = theta dt`: the decay `e^-h`, the lag
/// `1 + expm1(-h) / h`, the mean weights (`mean_weights`), and at the 6-point
/// Gauss nodes `s_i = h (x_i + 1) / 2` the values `e^-s_i` and `expm1(-s_i) /
/// h`. They depend on `h` alone, the same for every particle of a step: formed
/// once per distinct `h` (`step_constants`), by the same expressions, so every
/// value is bitwise the one formed in place.
#[derive(Clone, Copy)]
struct StepConstants {
    h: f64,
    decay: f64,
    lag: f64,
    weights: (f64, f64),
    gauss: [(f64, f64); 6],
}

impl StepConstants {
    fn new(h: f64) -> Self {
        let mut gauss = [(0.0, 0.0); 6];
        for (g, &x) in gauss.iter_mut().zip(GAUSS_NODES.iter()) {
            let s = 0.5 * h * (x + 1.0);
            *g = ((-s).exp(), (-s).exp_m1() / h);
        }
        Self {
            h,
            decay: (-h).exp(),
            lag: 1.0 + (-h).exp_m1() / h,
            weights: mean_weights(h),
            gauss,
        }
    }
}

/// `StepConstants` for `h`, from a small per-thread cache keyed by `h`'s bits
/// (a step's branches take a handful of distinct `h`).
fn step_constants(h: f64) -> StepConstants {
    // `EMERGE_PROBE_NO_BRANCH_CONSTANTS` (test builds): formed in place, for
    // the cache's timing.
    #[cfg(all(test, feature = "experimental"))]
    {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| std::env::var_os("EMERGE_PROBE_NO_BRANCH_CONSTANTS").is_some()) {
            return StepConstants::new(h);
        }
    }
    const SLOTS: usize = 8;
    thread_local! {
        static KEPT: std::cell::RefCell<(usize, [Option<StepConstants>; SLOTS], usize)> =
            const { std::cell::RefCell::new((0, [None; SLOTS], 0)) };
    }
    KEPT.with(|kept| {
        let mut kept = kept.borrow_mut();
        // From the slot after the last one found: the branches ask in the
        // same cycle every call, so the next one asked is usually there.
        let from = kept.2;
        for i in (0..SLOTS).map(|i| (from + i) % SLOTS) {
            if let Some(found) = kept.1[i].filter(|c| c.h.to_bits() == h.to_bits()) {
                kept.2 = (i + 1) % SLOTS;
                return found;
            }
        }
        let made = StepConstants::new(h);
        let slot = kept.0;
        kept.1[slot] = Some(made);
        kept.0 = (slot + 1) % SLOTS;
        made
    })
}

/// The branch over a step of length `dt` from `S_P(C_n) = s0` to
/// `S_P(C_n+1) = s1`, `S_P` linear in time over the step, solved exactly
/// (Simo and Hughes 1998, eq. 10.3.16): returns `E_n+1` and the step's heat.
/// With `h = theta dt` and the target `E* = S_P / mu_b`,
/// `E_n+1 = e^(-h) E_n + (1 - e^(-h)) E*_n + (1 - (1 - e^(-h)) / h)
/// (E*_n+1 - E*_n)`; the heat is `mu_b / 2 int_0^h |e(s)|^2 ds` (`s` in units
/// of `1 / theta`), with the lag behind the target
/// `e(s) = (E_n - E*_n) e^(-s) + (E*_n+1 - E*_n) expm1(-s) / h`, in closed
/// form above `h = 0.1` and by 6-point Gauss-Legendre below (no
/// cancellation).
fn exponential_step(
    b: &BranchState,
    (s0, s1): (DMat2, DMat2),
    constants: &StepConstants,
) -> (DMat2, f64) {
    let mu = b.branch.modulus;
    let h = constants.h;
    let (target0, target1) = (s0 * mu.recip(), s1 * mu.recip());
    let e0 = b.strain;
    let decay = constants.decay;
    let rise = target1 - target0;
    // `1 - (1 - e^-h) / h`, the lag behind a moving target.
    let lag = constants.lag;
    let e1 = e0 * decay + target0 * (1.0 - decay) + rise * lag;
    let e00 = e0 - target0;
    let heat = if h > 0.1 {
        // Closed form with `u = e00 + rise / h`, `v = rise / h`.
        let v = rise * h.recip();
        let u = e00 + v;
        0.5 * mu
            * (0.5 * colon(u, u) * (1.0 - decay * decay) - 2.0 * colon(u, v) * (1.0 - decay)
                + colon(v, v) * h)
    } else {
        let integral: f64 = constants
            .gauss
            .iter()
            .zip(GAUSS_WEIGHTS)
            .map(|(&(decay_s, lag_s), w)| {
                let e = e00 * decay_s + rise * lag_s;
                w * colon(e, e)
            })
            .sum::<f64>()
            * 0.5
            * h;
        0.5 * mu * integral
    };
    (e1, heat)
}

/// 6-point Gauss-Legendre nodes and weights on `[-1, 1]`.
const GAUSS_NODES: [f64; 6] = [
    -0.932_469_514_203_152,
    -0.661_209_386_466_265,
    -0.238_619_186_083_197,
    0.238_619_186_083_197,
    0.661_209_386_466_265,
    0.932_469_514_203_152,
];
const GAUSS_WEIGHTS: [f64; 6] = [
    0.171_324_492_379_170,
    0.360_761_573_048_139,
    0.467_913_934_572_691,
    0.467_913_934_572_691,
    0.360_761_573_048_139,
    0.171_324_492_379_170,
];

/// `(phi1, phi2)`: `(1 - e^-h) / h` and
/// `(1 - phi1) / h = int_0^1 s e^(-h (1 - s)) ds`, the weights of the step's
/// mean conjugate `Q_bar = phi1 Q_n + phi2 dS`; by their closed forms above
/// `h = 0.1`, by Gauss-Legendre below.
fn mean_weights(h: f64) -> (f64, f64) {
    if h > 0.1 {
        let phi1 = -(-h).exp_m1() / h;
        (phi1, (1.0 - phi1) / h)
    } else {
        GAUSS_NODES
            .iter()
            .zip(GAUSS_WEIGHTS)
            .fold((0.0, 0.0), |(p1, p2), (&x, w)| {
                let s = 0.5 * (x + 1.0);
                let decay = (-h * (1.0 - s)).exp();
                (p1 + 0.5 * w * decay, p2 + 0.5 * w * s * decay)
            })
    }
}

/// `Ups(C, E2) - Ups(C, E1)` at the part stress `s = S_P(C)`, from the change.
fn ups_change(s: DMat2, (e1, e2): (DMat2, DMat2), mu: f64) -> f64 {
    colon(e1 - e2, s * 2.0 - (e1 + e2) * mu) / 4.0
}

/// One branch's step stress (the module's header): the force at `Q_bar`
/// at the midpoint (`at_mid`, the part law's derivatives there), projected
/// along `z` (`norm2 = |z|^2`) so that `Z : S` is `Ups`'s change over the
/// step plus the exponential step's heat.
#[cfg(test)]
fn branch_step_stress(
    b: &BranchState,
    (s0, s1, ds): (DMat2, DMat2, DMat2),
    (at_mid, z, norm2): (&CorotatedAt, DMat2, f64),
    dt: f64,
    (l, m): (f64, f64),
) -> DMat2 {
    let mu_b = b.branch.modulus;
    let constants = step_constants(dt * mu_b / b.branch.viscosity);
    let (phi1, phi2) = constants.weights;
    let q_bar = (s0 - b.strain * mu_b) * phi1 + (s1 - s0) * phi2;
    let s_neq = at_mid.tangent(q_bar, l, m) * mu_b.recip();
    if 4.0 * norm2 <= 1e-28 {
        return s_neq;
    }
    let (e1, heat) = exponential_step(b, (s0, s1), &constants);
    // `Ups(C_n+1, E_n+1) - Ups(C_n, E_n+1)` from the increment, plus
    // `Ups(C_n, E_n+1) - Ups(C_n, E_n)`, plus the heat.
    let work = colon(ds, s0 + s1 - e1 * (2.0 * mu_b)) / (4.0 * mu_b)
        + ups_change(s0, (b.strain, e1), mu_b)
        + heat;
    s_neq + z * ((work - colon(s_neq, z)) / norm2)
}

/// One part's branches summed: `q = sum Q_bar_b / mu_b`, `p = sum phi2_b /
/// mu_b`, `work = sum work_b` and `gradient = sum W_b` (each branch's
/// `work'` gradient, `branch_step_stress_tangents`). Every per-branch term
/// of that function's derivative enters through these four, linearly: `T =
/// CorotatedAt::tangent` is linear in its argument and `second_along` in
/// `x`, and the projection's `k`, `k'` are linear in the numerators with
/// coefficients the branches share (`z`, `|z|^2`). So the part's derivative
/// is the per-branch sum's, formed once (`collapsed_step_stress_tangents`):
/// the same expression summed in another order, equal to round-off (this
/// engine's rearrangement, declared; checked against the per-branch form).
#[derive(Clone, Copy)]
struct BranchSums {
    q: DMat2,
    p: f64,
    work: f64,
    gradient: DMat2,
}

impl BranchSums {
    fn add(self, other: Self) -> Self {
        Self {
            q: self.q + other.q,
            p: self.p + other.p,
            work: self.work + other.work,
            gradient: self.gradient + other.gradient,
        }
    }
}

/// A branch's part of `Q_bar` fixed by the step's start, `(S_P(C_n) - mu_b
/// E_n) phi1` (`BranchStart`).
fn branch_held(b: &BranchState, s0: DMat2, dt: f64) -> DMat2 {
    let mu_b = b.branch.modulus;
    let constants = step_constants(dt * mu_b / b.branch.viscosity);
    (s0 - b.strain * mu_b) * constants.weights.0
}

/// What a particle's branches start a step from, fixed while it is solved
/// (`Relaxation::start`): each part's `S_P(C_n)` (none where no branch is
/// on it) and each branch's `(S_P(C_n) - mu_b E_n) phi1`.
#[derive(Clone, Copy)]
pub(crate) struct BranchStart {
    s0: [Option<DMat2>; 2],
    held: [[DMat2; 2]; MAX_MECHANISMS],
}

/// One branch's share of the step stress's sums (`Relaxation::step_stress`):
/// `q = Q_bar / mu_b` and its `work`, `branch_step_stress`'s own expressions;
/// below the quotient's guard `q` alone.
fn branch_stress_sums(
    b: &BranchState,
    (s0, s1, ds): (DMat2, DMat2, DMat2),
    (dt, held): (f64, DMat2),
    guarded: bool,
) -> BranchSums {
    let mu_b = b.branch.modulus;
    let constants = step_constants(dt * mu_b / b.branch.viscosity);
    let (_, phi2) = constants.weights;
    let q_bar = held + (s1 - s0) * phi2;
    let q = q_bar * mu_b.recip();
    let work = if guarded {
        0.0
    } else {
        let (e1, heat) = exponential_step(b, (s0, s1), &constants);
        colon(ds, s0 + s1 - e1 * (2.0 * mu_b)) / (4.0 * mu_b)
            + ups_change(s0, (b.strain, e1), mu_b)
            + heat
    };
    BranchSums {
        q,
        p: 0.0,
        work,
        gradient: DMat2::ZERO,
    }
}

/// One branch's share of `BranchSums`; below the quotient's guard only `q`
/// and `p` (the projection is not formed there).
fn branch_sums(
    b: &BranchState,
    (s0, s1, ds): (DMat2, DMat2, DMat2),
    (dt, held): (f64, DMat2),
    guarded: bool,
) -> BranchSums {
    let mu_b = b.branch.modulus;
    let h = dt * mu_b / b.branch.viscosity;
    let constants = step_constants(h);
    let (_, phi2) = constants.weights;
    let q_bar = held + (s1 - s0) * phi2;
    let (q, p) = (q_bar * mu_b.recip(), phi2 * mu_b.recip());
    if guarded {
        return BranchSums {
            q,
            p,
            work: 0.0,
            gradient: DMat2::ZERO,
        };
    }
    let (e1, heat) = exponential_step(b, (s0, s1), &constants);
    let work = colon(ds, s0 + s1 - e1 * (2.0 * mu_b)) / (4.0 * mu_b)
        + ups_change(s0, (b.strain, e1), mu_b)
        + heat;
    let (decay, lag) = (constants.decay, constants.lag);
    let rise = (s1 - s0) * mu_b.recip();
    let e00 = b.strain - s0 * mu_b.recip();
    let heat_gradient = if h > 0.1 {
        let v = rise * h.recip();
        let u = e00 + v;
        (u * (1.0 - decay * decay) - (v + u) * (2.0 * (1.0 - decay)) + v * (2.0 * h)) * (0.5 / h)
    } else {
        constants
            .gauss
            .iter()
            .zip(GAUSS_WEIGHTS)
            .fold(DMat2::ZERO, |sum, (&(decay_s, f), w)| {
                let e = e00 * decay_s + rise * f;
                sum + e * (w * f)
            })
            * (0.5 * h)
    };
    let ups_gradient =
        -(s0 * 2.0 - (b.strain + e1) * mu_b + (b.strain - e1) * mu_b) * (lag / (4.0 * mu_b));
    let gradient = (s0 + s1 - e1 * (2.0 * mu_b) + ds - ds * (2.0 * lag)) * (4.0 * mu_b).recip()
        + ups_gradient
        + heat_gradient;
    BranchSums {
        q,
        p,
        work,
        gradient,
    }
}

/// A part's branches' derivative along each of `dcs` from their sums
/// (`BranchSums`): `branch_step_stress_tangents`' expressions with `Q_bar /
/// mu_b`, `phi2 / mu_b`, `work` and its gradient replaced by the sums.
fn collapsed_step_stress_tangents<const N: usize>(
    sum: BranchSums,
    s1_along: &[DMat2; N],
    (z, norm2, at_mid): (DMat2, f64, &CorotatedAt),
    (l, m): (f64, f64),
    dcs: [DMat2; N],
    guarded: bool,
) -> [DMat2; N] {
    let second = at_mid.second_along(dcs.map(|a| a * 0.5), sum.q, l, m);
    let dsn: [DMat2; N] =
        std::array::from_fn(|i| at_mid.tangent(s1_along[i], l, m) * sum.p + second[i]);
    if guarded {
        return dsn;
    }
    let s_neq = at_mid.tangent(sum.q, l, m);
    let numerator = sum.work - colon(s_neq, z);
    let k = numerator / norm2;
    std::array::from_fn(|i| {
        let work_p = colon(sum.gradient, s1_along[i]);
        let zp = dcs[i] * 0.5;
        let norm2_p = 2.0 * colon(z, zp);
        let numerator_p = work_p - colon(dsn[i], z) - colon(s_neq, zp);
        let k_p = (numerator_p * norm2 - numerator * norm2_p) / (norm2 * norm2);
        dsn[i] + zp * k + z * k_p
    })
}

/// The largest entry's size.
#[cfg(all(test, feature = "experimental"))]
fn largest_entry(a: DMat2) -> f64 {
    a.to_cols_array().iter().fold(0.0f64, |m, e| m.max(e.abs()))
}

/// One branch's `branch_step_stress` differentiated in `C_{n+1}` along each
/// of `dcs` (`s1_along` the part stress's tangent at `C_{n+1}` along each):
/// `Q_bar' = phi2 S_P'(C_n+1)[a]` (the exponential update's tangent: the
/// elastic tangent of the driving stress times a factor of `h`, the structure
/// of Simo 1987, CMAME 60, eqs. 3.14-3.15), `S_neq' = (S_P'(mid)[Q_bar'] +
/// S_P''(mid)[a/2, Q_bar]) / mu_b`, and below the quotient's guard that alone
/// (the same branch as the stress); above it the projection's terms, `work'`
/// from `E_n+1' = lag S_P'(C_n+1)[a] / mu_b` and the heat's derivative in the
/// heat's own branch (`h` decides, not the direction). The second derivative
/// and the projection are this engine's derivation, declared.
/// Kept, test builds only, as the oracle of its collapsed form
/// (`collapsed_step_stress_tangents`).
#[cfg(all(test, feature = "experimental"))]
fn branch_step_stress_tangents<const N: usize>(
    b: &BranchState,
    (s0, s1, ds, s1_along): (DMat2, DMat2, DMat2, &[DMat2; N]),
    (z, norm2, at_mid): (DMat2, f64, &CorotatedAt),
    dt: f64,
    (l, m): (f64, f64),
    dcs: [DMat2; N],
) -> [DMat2; N] {
    let mu_b = b.branch.modulus;
    let h = dt * mu_b / b.branch.viscosity;
    let constants = step_constants(h);
    let (phi1, phi2) = constants.weights;
    let q_bar = (s0 - b.strain * mu_b) * phi1 + (s1 - s0) * phi2;
    let s_neq = at_mid.tangent(q_bar, l, m) * mu_b.recip();
    let second = at_mid.second_along(dcs.map(|a| a * 0.5), q_bar, l, m);
    let s_neq_along =
        |i: usize| (at_mid.tangent(s1_along[i] * phi2, l, m) + second[i]) * mu_b.recip();
    if 4.0 * norm2 <= 1e-28 {
        return std::array::from_fn(s_neq_along);
    }
    let (e1, heat) = exponential_step(b, (s0, s1), &constants);
    let work = colon(ds, s0 + s1 - e1 * (2.0 * mu_b)) / (4.0 * mu_b)
        + ups_change(s0, (b.strain, e1), mu_b)
        + heat;
    let numerator = work - colon(s_neq, z);
    let k = numerator / norm2;
    // `work` is affine in `S_P(C_n+1)` through `s1`, `ds`, `E_n+1` and the
    // heat (`E_n+1' = lag s1' / mu_b`), so `work' = W : s1'` with its
    // gradient `W` formed once: the heat's in its own branch (`h` decides),
    // `Ups`'s change and the increment's terms.
    let (decay, lag) = (constants.decay, constants.lag);
    let rise = (s1 - s0) * mu_b.recip();
    let e00 = b.strain - s0 * mu_b.recip();
    let heat_gradient = if h > 0.1 {
        let v = rise * h.recip();
        let u = e00 + v;
        (u * (1.0 - decay * decay) - (v + u) * (2.0 * (1.0 - decay)) + v * (2.0 * h)) * (0.5 / h)
    } else {
        constants
            .gauss
            .iter()
            .zip(GAUSS_WEIGHTS)
            .fold(DMat2::ZERO, |sum, (&(decay_s, f), w)| {
                let e = e00 * decay_s + rise * f;
                sum + e * (w * f)
            })
            * (0.5 * h)
    };
    let ups_gradient =
        -(s0 * 2.0 - (b.strain + e1) * mu_b + (b.strain - e1) * mu_b) * (lag / (4.0 * mu_b));
    let work_gradient = (s0 + s1 - e1 * (2.0 * mu_b) + ds - ds * (2.0 * lag))
        * (4.0 * mu_b).recip()
        + ups_gradient
        + heat_gradient;
    std::array::from_fn(|i| {
        let work_p = colon(work_gradient, s1_along[i]);
        let dsn = s_neq_along(i);
        let zp = dcs[i] * 0.5;
        let norm2_p = 2.0 * colon(z, zp);
        let numerator_p = work_p - colon(dsn, z) - colon(s_neq, zp);
        let k_p = (numerator_p * norm2 - numerator * norm2_p) / (norm2 * norm2);
        dsn + zp * k + z * k_p
    })
}

fn colon(a: DMat2, b: DMat2) -> f64 {
    a.x_axis.dot(b.x_axis) + a.y_axis.dot(b.y_axis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::materials::relaxation::Mechanism;

    fn branches(kappa_p: f64) -> Relaxation {
        let spectrum = RelaxationSpectrum::new(
            &[
                Mechanism {
                    theta: 650.0,
                    kappa_shear: 0.38,
                    kappa_p,
                },
                Mechanism {
                    theta: 25000.0,
                    kappa_shear: 0.75,
                    kappa_p: 2.0 * kappa_p,
                },
            ],
            1e-5,
        )
        .expect("positive");
        Relaxation::corotated(&spectrum, 2.0e6, 1.3e6).expect("positive part weights")
    }

    /// A proportional record's branches (shear and P weights alike).
    fn proportional() -> Relaxation {
        let spectrum = RelaxationSpectrum::new(
            &[
                Mechanism {
                    theta: 650.0,
                    kappa_shear: 0.38,
                    kappa_p: 0.38,
                },
                Mechanism {
                    theta: 25000.0,
                    kappa_shear: 0.75,
                    kappa_p: 0.75,
                },
            ],
            1e-5,
        )
        .expect("positive");
        Relaxation::corotated(&spectrum, 2.0e6, 1.3e6).expect("positive part weights")
    }

    /// `carried` against the step itself in the linear limit: a strain
    /// history `eps(t) = eps_a sin(omega t)` of size 1e-7 from rest over one
    /// frame, stepped by the exponential update in 20000 steps, and carried
    /// at once with the memory strain `kappa int e^(-theta (T - t)) eps'(t)
    /// dt` in closed form. Criteria fixed before measuring: each branch's
    /// internal strain within 1e-5 of the stepped one's size (the steps'
    /// second-order error and the law's nonlinearity at 1e-7 are both far
    /// below).
    #[test]
    fn carried_branches_are_the_stepped_ones_in_the_linear_limit() {
        let moduli = (2.0e6, 1.3e6);
        let amplitude = DMat2::from_cols(DVec2::new(1.0e-7, 0.4e-7), DVec2::new(0.4e-7, -0.6e-7));
        let (omega, frame, steps) = (2000.0, 1e-3, 20_000);
        let c = |t: f64| DMat2::IDENTITY + amplitude * (2.0 * (omega * t).sin());
        let mut stepped = proportional();
        let h = frame / steps as f64;
        for k in 0..steps {
            let (t0, t1) = (k as f64 * h, (k + 1) as f64 * h);
            stepped = stepped.committed(c(t0), c(t1), h, moduli).0;
        }
        let mut carried = proportional();
        let memory: Vec<CarriedMemory> = carried
            .proportional()
            .expect("proportional")
            .0
            .iter()
            .map(|m| {
                let theta = m.theta;
                // `int_0^T e^(-theta (T - t)) omega cos(omega t) dt`.
                let integral = omega
                    * (theta * (omega * frame).cos() + omega * (omega * frame).sin()
                        - theta * (-theta * frame).exp())
                    / (theta * theta + omega * omega);
                CarriedMemory {
                    decay: (-theta * frame).exp(),
                    kappa: m.kappa_shear,
                    start: DMat2::ZERO,
                    end: amplitude * (m.kappa_shear * integral),
                }
            })
            .collect();
        let null = carried.carried((DMat2::IDENTITY, c(frame)), moduli, &memory);
        assert_eq!(null, 0.0, "unstrained branches: nothing outside the modes");
        for (a, b) in carried
            .branches
            .iter()
            .flatten()
            .zip(stepped.branches.iter().flatten())
        {
            let (Some(a), Some(b)) = (a, b) else {
                assert!(a.is_none() && b.is_none());
                continue;
            };
            let off = colon(a.strain - b.strain, a.strain - b.strain).sqrt();
            let size = colon(b.strain, b.strain).sqrt();
            assert!(off <= 1e-5 * size, "off by {off:e} of {size:e}");
        }
    }

    /// The branch stress no mode sees decays alone: with no motion and no
    /// memory, `Q_1 = e^(-theta dt) Q_0` and its energy's loss is the heat,
    /// to round-off.
    #[test]
    fn branch_stress_outside_the_modes_decays_into_heat() {
        let moduli = (2.0e6, 1.3e6);
        let c0 = DMat2::from_cols(DVec2::new(1.0 + 2e-6, 1e-6), DVec2::new(1e-6, 1.0 - 1e-6));
        let mut branches = proportional();
        branches = branches.committed(DMat2::IDENTITY, c0, 1e-4, moduli).0;
        let before = branches.energy(c0, moduli);
        let dt = 1e-4;
        let memory: Vec<CarriedMemory> = branches
            .proportional()
            .expect("proportional")
            .0
            .iter()
            .map(|m| CarriedMemory {
                decay: (-m.theta * dt).exp(),
                kappa: m.kappa_shear,
                start: DMat2::ZERO,
                end: DMat2::ZERO,
            })
            .collect();
        let heat = branches.carried((c0, c0), moduli, &memory);
        let after = branches.energy(c0, moduli);
        assert!(heat > 0.0);
        assert!(
            (before - after - heat).abs() <= 1e-12 * before,
            "energy {before:e} -> {after:e}, heat {heat:e}"
        );
    }

    /// The energy identity the step stress is built to (the module's header,
    /// after Liu and Guan's Lemma 4 with eqs. 4.25-4.26) on every branch: the
    /// step's stress contracted with `Z` is the branches' energy change plus
    /// the heat, to round-off, on large and small steps, from a strained state
    /// with strained branches.
    #[test]
    fn the_step_stress_carries_the_energy_change_and_the_heat_exactly() {
        let moduli = (2.0e6, 1.3e6);
        let c0 = DMat2::from_cols(DVec2::new(1.08, 0.03), DVec2::new(0.03, 0.95));
        let mut start = branches(0.5);
        // Strain the branches: one kept step from rest to `c0`.
        start = start.committed(DMat2::IDENTITY, c0, 1e-3, moduli).0;
        let direction = DMat2::from_cols(DVec2::new(0.3, -0.5), DVec2::new(-0.5, 0.8));
        for (h, dt) in [(5e-2, 1e-3), (1e-4, 1e-5), (1e-9, 1e-7)] {
            let c1 = c0 + direction * h;
            let z = (c1 - c0) * 0.5;
            let stress = start.step_stress(c0, c1, dt, moduli);
            let (next, relaxed) = start.committed(c0, c1, dt, moduli);
            let change = next.energy(c1, moduli) - start.energy(c0, moduli);
            let work = colon(stress, z);
            let scale = start.energy(c0, moduli) * f64::EPSILON * 64.0
                + (colon(stress, stress) * colon(z, z)).sqrt() * 1e-12;
            assert!(
                (work - change - relaxed.heat).abs() <= scale,
                "step {h}: work {work:e}, energy change {change:e} + heat {:e}",
                relaxed.heat
            );
            assert!(relaxed.heat >= 0.0);
        }
    }

    /// The step stress branch by branch, each forming its part's stresses
    /// itself (the earlier form), and the sum of the branches' sizes: the
    /// oracle the part-summed form must match to round-off.
    fn step_stress_per_branch(
        r: &Relaxation,
        c0: DMat2,
        c1: DMat2,
        dt: f64,
        moduli: (f64, f64),
    ) -> (DMat2, f64) {
        let z = (c1 - c0) * 0.5;
        let norm2 = colon(z, z);
        let mid = 0.5 * (c0 + c1);
        let at_mid = CorotatedAt::new(mid);
        r.each(moduli)
            .map(|(b, (l, m))| {
                let (s0, s1, ds) = (
                    corotated_second_pk(c0, l, m),
                    corotated_second_pk(c1, l, m),
                    corotated_second_pk_increment(c0, c1, l, m),
                );
                branch_step_stress(b, (s0, s1, ds), (&at_mid, z, norm2), dt, (l, m))
            })
            .fold((DMat2::ZERO, 0.0), |(sum, size), s| {
                (
                    sum + s,
                    size + s.to_cols_array().iter().fold(0.0f64, |m, e| m.max(e.abs())),
                )
            })
    }

    /// The part-summed step stress matches the per-branch one to round-off,
    /// over strained branches (both parts, the
    /// shear part alone, a proportional record, Crandall's), random `C_n`, `C_n+1`
    /// (steps from 1e-12 to 1e-1, the quotient's cut at 0 included) and step
    /// lengths from 1e-7 to 1e-2 s.
    #[test]
    fn the_part_summed_step_stress_matches_the_per_branch_one_to_round_off() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut uniform = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let mut checked = 0;
        let mut worst = 0.0f64;
        let crandall = RelaxationSpectrum::plasticine_crandall_1970();
        let records = [
            (branches(0.5), (2.0e6, 1.3e6)),
            (proportional(), (2.0e6, 1.3e6)),
            (
                Relaxation::corotated(&crandall, 2.0e6, 1.3e6).expect("positive part weights"),
                (2.0e6, 1.3e6),
            ),
            // No volume part (`lambda = 0`): the shear branches alone.
            (
                Relaxation::corotated(&crandall, 0.0, 1.3e6).expect("positive part weights"),
                (0.0, 1.3e6),
            ),
        ];
        for (record, moduli) in records {
            for _ in 0..400 {
                let gradient = |u: &mut dyn FnMut() -> f64, size: f64| {
                    DMat2::IDENTITY
                        + DMat2::from_cols(DVec2::new(u(), u()), DVec2::new(u(), u())) * size
                };
                let f0 = gradient(&mut uniform, 0.2);
                let c0 = f0.transpose() * f0;
                let step = 10f64.powf(-12.0 + 11.0 * (0.5 + 0.5 * uniform()));
                let f1 = f0
                    + DMat2::from_cols(
                        DVec2::new(uniform(), uniform()),
                        DVec2::new(uniform(), uniform()),
                    ) * step;
                let c1 = if uniform() > 0.9 {
                    c0
                } else {
                    f1.transpose() * f1
                };
                let dt = 10f64.powf(-7.0 + 5.0 * (0.5 + 0.5 * uniform()));
                let strained = record.committed(DMat2::IDENTITY, c0, 1e-3, moduli).0;
                let shared = strained.step_stress(c0, c1, dt, moduli);
                let (oracle, size) = step_stress_per_branch(&strained, c0, c1, dt, moduli);
                let gap = (shared - oracle)
                    .to_cols_array()
                    .iter()
                    .fold(0.0f64, |m, e| m.max(e.abs()))
                    / size.max(f64::MIN_POSITIVE);
                worst = worst.max(gap);
                // The same sum in another order (`Relaxation::step_stress`):
                // a few units of round-off per branch summed, against the
                // branches' own sizes (they may cancel). Measured: 9.4e-16.
                assert!(
                    gap <= 64.0 * f64::EPSILON,
                    "C_n {c0:?}, C_n+1 {c1:?}, dt {dt:e}: relative gap {gap:e}"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 1600);
        println!(
            "part-summed step stress against the per-branch form: largest relative gap {worst:.3e}"
        );
    }
}

#[cfg(test)]
mod tangent_tests {
    use super::*;
    use crate::matter::materials::relaxation::Mechanism;
    use crate::matter::materials::solid::corotated::stress::corotated_second_pk_second_derivative;

    /// Two mechanisms on both parts, as the module's tests (`tests::branches`).
    fn branches() -> Relaxation {
        let spectrum = RelaxationSpectrum::new(
            &[
                Mechanism {
                    theta: 650.0,
                    kappa_shear: 0.38,
                    kappa_p: 0.5,
                },
                Mechanism {
                    theta: 25000.0,
                    kappa_shear: 0.75,
                    kappa_p: 1.0,
                },
            ],
            1e-5,
        )
        .expect("positive");
        Relaxation::corotated(&spectrum, 2.0e6, 1.3e6).expect("positive part weights")
    }

    fn size(m: DMat2) -> f64 {
        colon(m, m).sqrt()
    }

    /// The second derivative is symmetric to round-off and agrees with
    /// central differences of the tangent: the smallest gap over three
    /// difference steps below 1e-6 of its size, on strained states, both
    /// parts.
    #[test]
    fn the_part_stress_second_derivative_is_symmetric_and_matches_differences() {
        let states = [
            DMat2::from_cols(DVec2::new(1.08, 0.03), DVec2::new(0.03, 0.95)),
            DMat2::from_cols(DVec2::new(0.7, -0.2), DVec2::new(-0.2, 1.4)),
            DMat2::IDENTITY,
        ];
        let x = DMat2::from_cols(DVec2::new(0.3, -0.5), DVec2::new(-0.5, 0.8));
        let y = DMat2::from_cols(DVec2::new(-0.9, 0.2), DVec2::new(0.2, 0.4));
        for c in states {
            for (l, m) in [(0.0, 1.3e6), (2.0e6, 0.0)] {
                let d2 = corotated_second_pk_second_derivative(c, y, x, l, m);
                let swapped = corotated_second_pk_second_derivative(c, x, y, l, m);
                let along = CorotatedAt::new(c).second_along([y], x, l, m)[0];
                assert!(
                    size(along - d2) <= 1e-12 * size(d2).max(1.0),
                    "the shared form {along:?} against {d2:?}"
                );
                assert!(
                    size(d2 - swapped) <= 1e-10 * size(d2).max(1.0),
                    "not symmetric: {d2:?} against {swapped:?}"
                );
                let gap = [1e-3, 1e-4, 1e-5]
                    .iter()
                    .map(|&e| {
                        let fd = (corotated_second_pk_tangent(c + y * e, x, l, m)
                            - corotated_second_pk_tangent(c - y * e, x, l, m))
                            * (0.5 / e);
                        size(fd - d2)
                    })
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    gap <= 1e-6 * size(d2).max(1.0),
                    "gap {gap:e} against {:e}",
                    size(d2)
                );
            }
        }
    }

    /// The branches' derived tangent against central differences of their
    /// step stress in `C_n+1`, on strained branches: steps from 5e-2 to 1e-5
    /// (above the quotient's guard), step lengths on both sides of `h = 0.1`
    /// for both mechanisms; the smallest gap over three difference steps below
    /// 1e-6 of the tangent's size.
    #[test]
    fn the_branch_tangent_matches_differences_of_the_step_stress() {
        let moduli = (2.0e6, 1.3e6);
        let c0 = DMat2::from_cols(DVec2::new(1.08, 0.03), DVec2::new(0.03, 0.95));
        let start = branches().committed(DMat2::IDENTITY, c0, 1e-3, moduli).0;
        let direction = DMat2::from_cols(DVec2::new(0.3, -0.5), DVec2::new(-0.5, 0.8));
        let units = [
            DMat2::from_cols(DVec2::X, DVec2::ZERO),
            DMat2::from_cols(DVec2::ZERO, DVec2::Y),
            DMat2::from_cols(DVec2::Y, DVec2::X),
        ];
        for step in [5e-2, 1e-3, 1e-5] {
            for dt in [1e-3, 1e-5, 1e-7] {
                let c1 = c0 + direction * step;
                let at_mid = CorotatedAt::new(0.5 * (c0 + c1));
                let derived = start.step_stress_tangents(
                    c0,
                    c1,
                    dt,
                    moduli,
                    units,
                    (&at_mid, &start.start(c0, dt, moduli)),
                );
                for (a, t) in units.iter().zip(derived) {
                    let gap = [1e-6, 1e-7, 1e-8]
                        .iter()
                        .map(|&e| {
                            let fd = (start.step_stress(c0, c1 + *a * e, dt, moduli)
                                - start.step_stress(c0, c1 - *a * e, dt, moduli))
                                * (0.5 / e);
                            size(fd - t)
                        })
                        .fold(f64::INFINITY, f64::min);
                    assert!(
                        gap <= 1e-6 * size(t).max(1.0),
                        "step {step:e}, dt {dt:e}: gap {gap:e} against {:e}",
                        size(t)
                    );
                }
            }
        }
    }
}
