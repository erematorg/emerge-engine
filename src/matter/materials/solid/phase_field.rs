//! Strength-based phase-field fracture's law on the corotated solid: the
//! degradation of the stored energy by the damage, the material's strength
//! surface, and the driving force that makes the crack nucleate on that
//! surface.
//!
//! Sources (read; formulas checked on the PDF pages, the text extraction
//! drops their square roots):
//! - Kamarei, Kumar and Lopez-Pamies 2024 (arXiv 2402.06785): the
//!   Drucker-Prager strength surface on the Biot stress, eqs. 2-3; the
//!   driving force `c_hat_e`, eq. 18, with its values `W_ts`, `W_hs` of the
//!   stored energy at the uniaxial and hydrostatic strengths, eq. 15; the
//!   coefficient `delta`'s fitted form, eq. 25; the stress degraded whole by
//!   `z^2`, eq. 19.
//! - Larsen, Dolbow and Lopez-Pamies 2024 (arXiv 2401.13938): the damage at
//!   fixed deformation minimises a fracture functional, eq. 14, alternated
//!   with the deformation's own energy, eq. 10 (sec. 2.3).
//!
//! The damage `d = 1 - z` is 0 intact and 1 broken (Kamarei's `z` is 1
//! intact). With it, integrating Kamarei's eq. 20 (its inequalities kept,
//! no penalty) gives the fracture functional of one particle
//!
//! `(1 - d)^2 W H(I1) - (1 - d)^3 c_0 / 3 + (3/8) delta Gc (d / eps + eps
//! |grad d|^2)`,
//!
//! where `c_0 = A R + B I1` is the undamaged Drucker-Prager part of eq. 18
//! (`DruckerPragerDrive`), `I1` and `R = sqrt(I1^2/3 - I2)` the undamaged
//! Biot stress invariants, and `H(I1) = 1` for `I1 > 0`, 0 otherwise: eq.
//! 18's term `z (1 - sqrt(I1^2) / I1) W` cancels the elastic drive where the
//! mean Biot stress is compressive. `H(0)` is a measure-zero choice
//! (Kamarei's expression is undefined there), declared.
//!
//! Adaptation, declared: Kamarei writes the law as `W(I1, J)`. The
//! corotated law is not a function of `(I1, J)`; it is written here in
//! principal stretches. For an isotropic law the Biot stress `dW/dU` is
//! coaxial with `U`, with principal values `t_i = dW/ds_i`, so this is
//! Kamarei's eq. 11 specialised, not changed. The engine's plane-strain
//! corotated law is the 3D corotated law at `s_3 = 1`, so `t_3 = lambda (J -
//! 1) J` enters the invariants, and `W_ts`, `W_hs` are that 3D law's.

use glam::{DMat2, DVec2};

/// The principal stretches `s_i = sqrt(lambda_i(C))` of a symmetric positive
/// definite `C`, ascending, with their unit eigenvectors (`C n_i = s_i^2
/// n_i`). The 2 by 2 symmetric eigenproblem in closed form.
pub fn principal_stretches(c: DMat2) -> ([f64; 2], [DVec2; 2]) {
    let (a, b, d) = (c.x_axis.x, 0.5 * (c.x_axis.y + c.y_axis.x), c.y_axis.y);
    let mean = 0.5 * (a + d);
    let radius = (0.25 * (a - d) * (a - d) + b * b).sqrt();
    let (low, high) = (mean - radius, mean + radius);
    // The eigenvector of the larger eigenvalue, from whichever row is
    // better conditioned; the other is its perpendicular.
    let n_high = if radius == 0.0 {
        DVec2::X
    } else if a >= d {
        DVec2::new(high - d, b).normalize()
    } else {
        DVec2::new(b, high - a).normalize()
    };
    let n_low = n_high.perp();
    ([low.max(0.0).sqrt(), high.max(0.0).sqrt()], [n_low, n_high])
}

/// The degradation of the stored energy, `omega(d) = (1 - d)^2` (Kamarei
/// eq. 19, `z^2`), and its derivative in `d`.
pub fn degradation(d: f64) -> (f64, f64) {
    ((1.0 - d) * (1.0 - d), -2.0 * (1.0 - d))
}

/// The principal Biot stresses of the 3D corotated law `mu sum_i (s_i -
/// 1)^2 + lambda/2 (J - 1)^2` at the principal stretches `s`, `t_i = 2 mu
/// (s_i - 1) + lambda (J - 1) dJ/ds_i`, `dJ/ds_i` the product of the two
/// other stretches (`J / s_i` without the division, which a stretch at 0
/// would turn into 0/0: measured, a broken particle crushed to a zero
/// stretch made the whole damage problem NaN).
pub fn corotated_biot_principal(s: [f64; 3], lambda: f64, mu: f64) -> [f64; 3] {
    let j = s[0] * s[1] * s[2];
    let others = [s[1] * s[2], s[0] * s[2], s[0] * s[1]];
    [0, 1, 2].map(|i| 2.0 * mu * (s[i] - 1.0) + lambda * (j - 1.0) * others[i])
}

/// The undamaged principal Biot stresses at the plane-strain state `C`
/// (the 2D principal stretches and `s_3 = 1`).
pub fn plane_strain_biot_principal(c: DMat2, lambda: f64, mu: f64) -> [f64; 3] {
    let (s, _) = principal_stretches(c);
    corotated_biot_principal([s[0], s[1], 1.0], lambda, mu)
}

/// The Biot invariants Kamarei's surface reads (eq. 3): `I1 = t_1 + t_2 +
/// t_3` and `R = sqrt(I1^2 / 3 - I2)`, the latter in its difference form
/// `sqrt(sum_{i<j} (t_i - t_j)^2 / 6)` (equal, without the cancellation).
pub fn biot_invariants(t: [f64; 3]) -> (f64, f64) {
    let spread = (t[0] - t[1]).powi(2) + (t[0] - t[2]).powi(2) + (t[1] - t[2]).powi(2);
    (t[0] + t[1] + t[2], (spread / 6.0).sqrt())
}

/// The corotated law's volumetric part in compression, the part fully broken
/// matter keeps: `W- = lambda/2 (J - 1)^2` for `J < 1`, zero for `J >= 1`,
/// `J = sqrt(det C)` (the law's own volume term,
/// `corotated::stress::corotated_second_pk`'s `(lambda, 0)` part, restricted
/// to compression).
///
/// Sources (read): Chambolle, Conti and Francfort 2018 (arXiv 1709.04208),
/// eq. 3 and Remark 2: the phase field degrades the deviatoric and the
/// expansive volumetric energy and never the compressive one, and the
/// regularised energy converges to brittle fracture with
/// non-interpenetration (their Theorem 1: two dimensions, linearised
/// strain). Their Remark 2: the same limit holds when only `k (div- u)^2`
/// is kept, for any `0 < k <= K`, the bulk modulus `K = lambda + 2 mu / n`.
/// Amor, Marigo and Maurini 2009 (JMPS 57, 1209-1229), eq. 35, keep
/// `K tr-(eps)^2 / 2`: the `k = K` member of that family.
///
/// Adaptation, declared: the split is applied to the corotated law's own
/// terms as they are, the shear term `mu sum (s_i - 1)^2` degraded whole and
/// the volume term kept in compression. In the linear limit this is their
/// Remark 2 with `k = lambda` (the shear term's non-isochoric part is the
/// `(K - k)` part it lets one degrade); at finite strain, with Kumar's
/// strength and the AT1 surface term, its convergence is measured, not
/// proven. At `lambda = 0` nothing is kept, outside Remark 2's `k > 0`.
///
/// Confined compression (oedometer, derived from the energies above in the
/// linear limit, strain `e` along the load): fully broken matter carries
/// `lambda e` here, `K e` in Amor's form, `(lambda + 2 mu) e` intact. The
/// softer response is
/// confined to the damaged band, whose width shrinks with the length `eps`
/// of the regularisation, so all three tend to the intact closed crack.
pub fn corotated_compression_energy(c: DMat2, lambda: f64) -> f64 {
    let j = c.determinant().max(0.0).sqrt();
    if j < 1.0 {
        0.5 * lambda * (j - 1.0) * (j - 1.0)
    } else {
        0.0
    }
}

/// `corotated_compression_energy`'s stress, `S- = 2 dW-/dC = lambda (1 -
/// 1/J) adj(C)` for `J < 1` (`J (J - 1) C^-1 = (1 - 1/J) adj C`, the law's
/// own form), zero for `J >= 1` and at `J <= MIN_J`, as the law's stress.
pub fn corotated_compression_second_pk(c: DMat2, lambda: f64) -> DMat2 {
    let j = c.determinant().max(0.0).sqrt();
    if j >= 1.0 || j <= f64::from(crate::matter::kinematics::volume_ratio::MIN_J) {
        return DMat2::ZERO;
    }
    let tr = c.x_axis.x + c.y_axis.y;
    (DMat2::IDENTITY * tr - c) * (lambda * (1.0 - j.recip()))
}

/// The derivative of `corotated_compression_second_pk` at `C` along `E`:
/// for `J < 1`, `lambda [adj(C) : E / (2 J^3)] adj(C) + lambda (1 - 1/J)
/// adj(E)` (derived: `dJ = J C^-1 : E / 2 = adj(C) : E / (2 J)`, `d(1 - 1/J) =
/// dJ / J^2`, and `adj` is linear on 2 x 2 matrices, `adj(E) = tr(E) I - E`);
/// zero where the stress is (`J >= 1`, `J <= MIN_J`). The stress is
/// continuous at `J = 1` and its derivative jumps there, as the law's
/// switches do.
pub fn corotated_compression_second_pk_tangent(c: DMat2, e: DMat2, lambda: f64) -> DMat2 {
    let j = c.determinant().max(0.0).sqrt();
    if j >= 1.0 || j <= f64::from(crate::matter::kinematics::volume_ratio::MIN_J) {
        return DMat2::ZERO;
    }
    let adj = |m: DMat2| DMat2::IDENTITY * (m.x_axis.x + m.y_axis.y) - m;
    let a = adj(c);
    let a_e = a.x_axis.dot(e.x_axis) + a.y_axis.dot(e.y_axis);
    a * (lambda * a_e / (2.0 * j * j * j)) + adj(e) * (lambda * (1.0 - j.recip()))
}

/// `corotated_compression_energy(c1) - corotated_compression_energy(c0)`
/// from the increment `dC` itself, so its round-off is relative to the
/// change (`corotated::stress::corotated_energy_increment`'s reason): `dJ =
/// d(det C) / (J_0 + J_1)`, `d(det C) = tr(adj(C_0) dC) + det(dC)`; both ends
/// below 1, `lambda/2 dJ (J_0 + J_1 - 2)`; crossing 1, the end below's
/// `lambda/2 (J - 1)^2` with its sign, `J - 1 = (det C - 1) / (J + 1)`.
pub fn corotated_compression_increment(c0: DMat2, c1: DMat2, lambda: f64) -> f64 {
    let dc = c1 - c0;
    let (a, b, c, d) = (c0.x_axis.x, c0.y_axis.x, c0.x_axis.y, c0.y_axis.y);
    let (da, db, dcc, dd) = (dc.x_axis.x, dc.y_axis.x, dc.x_axis.y, dc.y_axis.y);
    let det_change = a * dd + d * da - b * dcc - c * db + (da * dd - db * dcc);
    let (det0, det1) = (c0.determinant(), c1.determinant());
    let (j0, j1) = (det0.max(0.0).sqrt(), det1.max(0.0).sqrt());
    let below = |j: f64| j < 1.0;
    let excess = |det: f64, j: f64| (det - 1.0) / (j + 1.0);
    match (below(j0), below(j1)) {
        (true, true) => {
            let dj = if j0 + j1 > 0.0 {
                det_change / (j0 + j1)
            } else {
                0.0
            };
            0.5 * lambda * dj * (j0 + j1 - 2.0)
        }
        (true, false) => -0.5 * lambda * excess(det0, j0).powi(2),
        (false, true) => 0.5 * lambda * excess(det1, j1).powi(2),
        (false, false) => 0.0,
    }
}

/// A material's strength: its uniaxial tensile and hydrostatic strengths,
/// Pa, the critical nominal stresses at which fracture nucleates under
/// uniform uniaxial tension and uniform hydrostatic tension (Kamarei sec.
/// 2.2.2). Measured values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strength {
    pub tensile: f64,
    pub hydrostatic: f64,
}

impl Strength {
    /// The Drucker-Prager strength surface, Kamarei eq. 2, `F = R + gamma1
    /// I1 + gamma0`, `gamma0 = -sqrt(3) s_hs s_ts / (3 s_hs - s_ts)`,
    /// `gamma1 = s_ts / (sqrt(3) (3 s_hs - s_ts))`: `F >= 0` violates the
    /// strength when `3 s_hs > s_ts` (Kamarei Remark 3).
    pub fn surface(&self, t: [f64; 3]) -> f64 {
        let (ts, hs) = (self.tensile, self.hydrostatic);
        let (i1, r) = biot_invariants(t);
        let gamma0 = -3f64.sqrt() * hs * ts / (3.0 * hs - ts);
        let gamma1 = ts / (3f64.sqrt() * (3.0 * hs - ts));
        r + gamma1 * i1 + gamma0
    }
}

/// Newton's iteration on a small system from its start until the residual
/// stops decreasing (its round-off floor: the convergence is quadratic),
/// at most `cap` iterations; `None` if it never decreased to a root (the
/// residual larger than its own scale `scale` times the round-off allowance
/// `64 eps`, the tests' allowance for sums of a few terms).
fn newton<const N: usize>(
    mut x: [f64; N],
    residual: impl Fn([f64; N]) -> ([f64; N], [[f64; N]; N]),
    scale: f64,
) -> Option<[f64; N]> {
    let size = |r: &[f64; N]| r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let (mut r, mut jac) = residual(x);
    for _ in 0..100 {
        let step = match N {
            1 => {
                let mut s = [0.0; N];
                s[0] = r[0] / jac[0][0];
                s
            }
            2 => {
                let det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
                let mut s = [0.0; N];
                s[0] = (jac[1][1] * r[0] - jac[0][1] * r[1]) / det;
                s[1] = (jac[0][0] * r[1] - jac[1][0] * r[0]) / det;
                s
            }
            _ => unreachable!("one or two unknowns"),
        };
        let mut next = x;
        for (xi, si) in next.iter_mut().zip(&step) {
            *xi -= si;
        }
        let (r_next, jac_next) = residual(next);
        // Stop unless the residual decreased (a NaN does not decrease).
        if size(&r_next).partial_cmp(&size(&r)) != Some(std::cmp::Ordering::Less) {
            break;
        }
        (x, r, jac) = (next, r_next, jac_next);
    }
    (size(&r) <= 64.0 * f64::EPSILON * scale).then_some(x)
}

/// `W_ts`, the 3D corotated law's stored energy at uniform uniaxial tension
/// `s_ts` (Kamarei eq. 15_1): the stretches `(a, l, l)`, the root closest
/// to `(1, 1)` of `t_1 = s_ts`, `t_2 = 0`, by Newton from `(1, 1)`. `None`
/// if there is none (a strength past the law's peak stress: the record is
/// inconsistent).
pub fn corotated_uniaxial_energy(s_ts: f64, lambda: f64, mu: f64) -> Option<f64> {
    let [a, l] = uniaxial_stretches(s_ts, lambda, mu)?;
    let j = a * l * l;
    Some(mu * ((a - 1.0).powi(2) + 2.0 * (l - 1.0).powi(2)) + 0.5 * lambda * (j - 1.0).powi(2))
}

/// The stretches `(a, l)` of `corotated_uniaxial_energy`.
fn uniaxial_stretches(s_ts: f64, lambda: f64, mu: f64) -> Option<[f64; 2]> {
    // With `J = a l^2`: `t_1 = 2 mu (a - 1) + lambda (J - 1) l^2`, `t_2 = 2
    // mu (l - 1) + lambda (J - 1) a l`, and their derivatives.
    newton(
        [1.0, 1.0],
        |[a, l]| {
            let j = a * l * l;
            (
                [
                    2.0 * mu * (a - 1.0) + lambda * (j - 1.0) * l * l - s_ts,
                    2.0 * mu * (l - 1.0) + lambda * (j - 1.0) * a * l,
                ],
                [
                    [
                        2.0 * mu + lambda * l.powi(4),
                        lambda * (2.0 * a * l.powi(3) + 2.0 * l * (j - 1.0)),
                    ],
                    [
                        lambda * (a * l.powi(3) + l * (j - 1.0)),
                        2.0 * mu + lambda * (2.0 * a * a * l * l + a * (j - 1.0)),
                    ],
                ],
            )
        },
        s_ts + 2.0 * mu + lambda,
    )
}

/// `W_hs`, the 3D corotated law's stored energy at uniform hydrostatic
/// tension `s_hs` (Kamarei eq. 15_2): the stretch `s` closest to 1 with `2
/// mu (s - 1) + lambda (s^3 - 1) s^2 = s_hs`, by Newton from 1.
pub fn corotated_hydrostatic_energy(s_hs: f64, lambda: f64, mu: f64) -> Option<f64> {
    let [s] = newton(
        [1.0],
        |[s]| {
            (
                [2.0 * mu * (s - 1.0) + lambda * (s.powi(3) - 1.0) * s * s - s_hs],
                [[2.0 * mu + lambda * (5.0 * s.powi(4) - 2.0 * s)]],
            )
        },
        s_hs + 2.0 * mu + lambda,
    )?;
    Some(3.0 * mu * (s - 1.0).powi(2) + 0.5 * lambda * (s.powi(3) - 1.0).powi(2))
}

/// The undamaged Drucker-Prager part of Kamarei's driving force, eq. 18,
/// `c_0 = A R + B I1` in Kamarei's sign:
/// `A = -sqrt(3) (3 s_hs - s_ts) / (s_hs s_ts) delta Gc / (8 eps) - 2 W_hs /
/// (sqrt(3) s_hs) + 2 sqrt(3) W_ts / s_ts`,
/// `B = -delta Gc / (8 eps s_hs) + 2 W_hs / (3 s_hs)`.
/// `c_hat_e` itself (eq. 18), not `c_e` (eq. 17): the latter's `(delta - 1)`
/// terms are the surface term's `delta`, which the fracture functional
/// carries already.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DruckerPragerDrive {
    pub a: f64,
    pub b: f64,
}

impl DruckerPragerDrive {
    /// The coefficients for the strength `strength`, the law's `W_ts` and
    /// `W_hs`, and the crack's `delta`, `Gc` (J/m^2) and `eps` (m).
    pub fn new(
        strength: Strength,
        (w_ts, w_hs): (f64, f64),
        (delta, gc, eps): (f64, f64, f64),
    ) -> Self {
        let (ts, hs) = (strength.tensile, strength.hydrostatic);
        let k = delta * gc / (8.0 * eps);
        let r3 = 3f64.sqrt();
        Self {
            a: -r3 * (3.0 * hs - ts) / (hs * ts) * k - 2.0 * w_hs / (r3 * hs)
                + 2.0 * r3 * w_ts / ts,
            b: -k / hs + 2.0 * w_hs / (3.0 * hs),
        }
    }

    /// `c_0` at the undamaged Biot stresses `t`.
    pub fn undamaged(&self, t: [f64; 3]) -> f64 {
        let (i1, r) = biot_invariants(t);
        self.a * r + self.b * i1
    }
}

/// Kamarei's fitted `delta`, eq. 25: `(s_ts + (1 + 2 sqrt(3)) s_hs) / ((8 +
/// 3 sqrt(3)) s_hs) * 3 Gc / (16 W_ts eps) + 2/5`. Fitted on their
/// first-order finite elements at `h / eps = 1/5` with their penalty; this
/// engine's `delta` comes from its own pure-shear calibration (their sec.
/// 3.4 procedure), this one only its start and cross-check.
pub fn kamarei_fitted_delta(strength: Strength, w_ts: f64, gc: f64, eps: f64) -> f64 {
    let (ts, hs) = (strength.tensile, strength.hydrostatic);
    let r3 = 3f64.sqrt();
    (ts + (1.0 + 2.0 * r3) * hs) / ((8.0 + 3.0 * r3) * hs) * 3.0 * gc / (16.0 * w_ts * eps) + 0.4
}

#[cfg(test)]
mod tests {
    use super::*;

    const STRENGTH: Strength = Strength {
        tensile: 0.24e6,
        hydrostatic: 0.36e6,
    };

    /// The degradation is 1 intact, 0 broken, decreasing, with its
    /// derivative.
    #[test]
    fn the_degradation_falls_from_one_to_zero() {
        assert_eq!(degradation(0.0), (1.0, -2.0));
        assert_eq!(degradation(1.0), (0.0, 0.0));
        let (g, dg) = degradation(0.3);
        assert!((g - 0.49).abs() < 1e-15 && (dg + 1.4).abs() < 1e-15);
    }

    /// The surface passes through its two defining states (Kamarei eq. 2
    /// and the strengths' definition) and is negative at rest.
    #[test]
    fn the_surface_passes_through_its_strengths() {
        let s = STRENGTH;
        let scale = s.tensile;
        assert!(s.surface([s.tensile, 0.0, 0.0]).abs() <= 1e-15 * scale * 4.0);
        assert!(s.surface([s.hydrostatic; 3]).abs() <= 1e-15 * scale * 4.0);
        assert!(s.surface([0.0; 3]) < 0.0);
    }

    /// With `lambda = 0` the uniaxial state is `a = 1 + s / (2 mu)`, `l =
    /// 1`, so `W_ts = s^2 / (4 mu)`; the hydrostatic one `W_hs = 3 s^2 /
    /// (4 mu)`.
    #[test]
    fn the_strength_energies_at_zero_lambda() {
        let mu = 1.3e6;
        let s = 0.24e6;
        let w_ts = corotated_uniaxial_energy(s, 0.0, mu).unwrap();
        assert!((w_ts / (s * s / (4.0 * mu)) - 1.0).abs() < 1e-14, "{w_ts}");
        let w_hs = corotated_hydrostatic_energy(s, 0.0, mu).unwrap();
        assert!((w_hs / (3.0 * s * s / (4.0 * mu)) - 1.0).abs() < 1e-14);
    }

    /// With `lambda > 0`, the stretches Newton found give back the two
    /// stress states (`t = (s_ts, 0, 0)` and `(s_hs, s_hs, s_hs)`).
    #[test]
    fn the_strength_energies_solve_their_states() {
        let (lambda, mu) = (2.0e6, 1.3e6);
        let w_ts = corotated_uniaxial_energy(STRENGTH.tensile, lambda, mu).unwrap();
        let w_hs = corotated_hydrostatic_energy(STRENGTH.hydrostatic, lambda, mu).unwrap();
        assert!(w_ts > 0.0 && w_hs > 0.0);
        let [a, l] = uniaxial_stretches(STRENGTH.tensile, lambda, mu).unwrap();
        let t = corotated_biot_principal([a, l, l], lambda, mu);
        let scale = STRENGTH.tensile;
        assert!((t[0] - scale).abs() <= 1e-12 * scale, "{t:?}");
        assert!(
            t[1].abs() <= 1e-12 * scale && t[2].abs() <= 1e-12 * scale,
            "{t:?}"
        );
        assert!(a > 1.0 && l < 1.0);
    }

    /// Kamarei's conditions (14), in the fracture functional's form: at
    /// both defining states the undamaged drive gives `2 W - c_0 - b = 0`
    /// with `b = 3 delta Gc / (8 eps)`, for any `delta` and `eps`.
    #[test]
    fn the_drive_vanishes_at_both_strengths() {
        let (lambda, mu) = (2.0e6, 1.3e6);
        let w_ts = corotated_uniaxial_energy(STRENGTH.tensile, lambda, mu).unwrap();
        let w_hs = corotated_hydrostatic_energy(STRENGTH.hydrostatic, lambda, mu).unwrap();
        let gc = 75.0;
        for (delta, eps) in [(1.0, 1e-3), (7.5, 2e-4), (40.0, 5e-5)] {
            let drive = DruckerPragerDrive::new(STRENGTH, (w_ts, w_hs), (delta, gc, eps));
            let b = 3.0 * delta * gc / (8.0 * eps);
            let uniaxial = 2.0 * w_ts - drive.undamaged([STRENGTH.tensile, 0.0, 0.0]) - b;
            let hydro = 2.0 * w_hs - drive.undamaged([STRENGTH.hydrostatic; 3]) - b;
            assert!(uniaxial.abs() <= 1e-12 * b, "{delta} {eps}: {uniaxial:e}");
            assert!(hydro.abs() <= 1e-12 * b, "{delta} {eps}: {hydro:e}");
        }
    }

    /// The compression part: zero in expansion; in compression its stress is
    /// twice its energy's derivative in `C` (central differences), and its
    /// increment matches the energies' difference across `J = 1`.
    #[test]
    fn the_compression_part_is_the_volume_term_below_one() {
        let lambda = 2.0e6;
        let expanded = DMat2::from_diagonal(DVec2::new(1.1f64.powi(2), 1.05f64.powi(2)));
        assert_eq!(corotated_compression_energy(expanded, lambda), 0.0);
        assert_eq!(
            corotated_compression_second_pk(expanded, lambda),
            DMat2::ZERO
        );
        let c = DMat2::from_cols(DVec2::new(0.81, 0.02), DVec2::new(0.02, 0.9));
        let s = corotated_compression_second_pk(c, lambda);
        let h = 1e-7;
        for dir in [
            DMat2::from_cols(DVec2::new(1.0, 0.0), DVec2::ZERO),
            DMat2::from_cols(DVec2::ZERO, DVec2::new(0.0, 1.0)),
            DMat2::from_cols(DVec2::new(0.0, 0.5), DVec2::new(0.5, 0.0)),
        ] {
            let fd = (corotated_compression_energy(c + dir * h, lambda)
                - corotated_compression_energy(c - dir * h, lambda))
                / (2.0 * h);
            let half = 0.5 * (s.x_axis.dot(dir.x_axis) + s.y_axis.dot(dir.y_axis));
            assert!((half - fd).abs() <= 1e-6 * s.x_axis.length(), "{half} {fd}");
        }
        let pairs = [(0.8, 0.85), (0.95, 1.02), (1.03, 0.97), (1.02, 1.05)];
        for (j0, j1) in pairs {
            let c0 = DMat2::from_diagonal(DVec2::new(j0, j0));
            let c1 = DMat2::from_diagonal(DVec2::new(j1, j1));
            let exact =
                corotated_compression_energy(c1, lambda) - corotated_compression_energy(c0, lambda);
            let increment = corotated_compression_increment(c0, c1, lambda);
            assert!(
                (increment - exact).abs() <= 1e-9 * lambda * 1e-3,
                "{j0} -> {j1}: {increment} against {exact}"
            );
        }
    }

    /// The compression stress's tangent against central differences of the
    /// stress, inside compression.
    #[test]
    fn the_compression_tangent_is_the_stress_derivative() {
        let lambda = 2.0e6;
        let c = DMat2::from_cols(DVec2::new(0.81, 0.03), DVec2::new(0.03, 0.88));
        let e = DMat2::from_cols(DVec2::new(1.0, 0.4), DVec2::new(0.4, -0.7));
        let h = 1e-7;
        let fd = (corotated_compression_second_pk(c + e * h, lambda)
            - corotated_compression_second_pk(c - e * h, lambda))
            * (0.5 / h);
        let t = corotated_compression_second_pk_tangent(c, e, lambda);
        let size = |m: DMat2| m.x_axis.length() + m.y_axis.length();
        assert!(size(t - fd) <= 1e-6 * size(t), "{t:?} against {fd:?}");
    }

    /// The plane-strain Biot stresses: the third is `lambda (J - 1) J`, zero
    /// at `lambda = 0`; the first two are the corotated law's `dW/ds_i`.
    #[test]
    fn the_plane_strain_biot_stress_has_its_third_component() {
        let c = DMat2::from_diagonal(DVec2::new(1.1f64.powi(2), 0.97f64.powi(2)));
        let t = plane_strain_biot_principal(c, 2.0, 1.0);
        let j = 1.1 * 0.97;
        assert!((t[2] - 2.0 * (j - 1.0) * j).abs() < 1e-15);
        assert!((t[1] - (2.0 * 0.1 + 2.0 * (j - 1.0) * j / 1.1)).abs() < 1e-14);
        let t0 = plane_strain_biot_principal(c, 0.0, 1.0);
        assert_eq!(t0[2], 0.0);
    }

    /// Confined compression (oedometer): the stress fully broken matter
    /// carries against the intact law's, at the stretch `s = 1 - e` along
    /// the load, the other two at 1 (plane strain), Poisson 0.434
    /// (`ViscoelasticRecord::plasticine_crandall_1970_fresh`). The real
    /// reference is the intact one: a closed crack with no gap transmits
    /// like intact matter. Stresses `dW/ds` by central differences of each
    /// energy. Kept here, `corotated_compression_energy`; Amor's form at
    /// finite strain (derived, an adaptation: the law at the pure dilation of
    /// the same `J`), `2 mu (sqrt J - 1)^2 + lambda/2 (J - 1)^2`. The linear
    /// limits are `lambda / (lambda + 2 mu)` and `(lambda + mu) / (lambda + 2
    /// mu)`. What Amor's form leaves to degrade, `W - W-`, must not be
    /// negative over the range (it is not where a stretch falls below 1/2).
    #[test]
    fn the_oedometer_ratios_of_broken_to_intact() {
        let nu = 0.434;
        let mu = 1.0e6;
        let lambda = 2.0 * mu * nu / (1.0 - 2.0 * nu);
        let intact = |s: f64| (mu + 0.5 * lambda) * (s - 1.0).powi(2);
        let ours = |s: f64| {
            corotated_compression_energy(DMat2::from_diagonal(DVec2::new(s * s, 1.0)), lambda)
        };
        let amor = |s: f64| {
            let j: f64 = s;
            if j < 1.0 {
                2.0 * mu * (j.sqrt() - 1.0).powi(2) + 0.5 * lambda * (j - 1.0).powi(2)
            } else {
                0.0
            }
        };
        let stress = |w: &dyn Fn(f64) -> f64, s: f64| {
            let h = 1e-6 * s;
            (w(s + h) - w(s - h)) / (2.0 * h)
        };
        let linear = (
            lambda / (lambda + 2.0 * mu),
            (lambda + mu) / (lambda + 2.0 * mu),
        );
        println!(
            "oedometer, Poisson {nu}: linear limits ours {:.4} Amor {:.4} of intact",
            linear.0, linear.1
        );
        for e in [1e-4, 1e-2, 0.1, 0.3] {
            let s = 1.0 - e;
            let reference = stress(&intact, s);
            let (o, a) = (stress(&ours, s) / reference, stress(&amor, s) / reference);
            println!("  strain {e}: ours {o:.4} Amor {a:.4} of intact");
            assert!(intact(s) - amor(s) >= 0.0, "strain {e}: W - W- negative");
            if e == 1e-4 {
                assert!(
                    (o - linear.0).abs() < 1e-3 && (a - linear.1).abs() < 1e-3,
                    "{o} {a}"
                );
            }
        }
    }
}
