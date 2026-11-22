//! Phase-field fracture's law on the corotated solid: the stored energy
//! split into the part a crack releases and the part it keeps, the
//! degradation of the first by the damage, and the crack's regularised
//! surface energy.
//!
//! Sources (read): Zhang, Qiu, Hu, Ye, Zhang and Zheng 2022 (CMAME 398
//! 115234):
//! - eq. 7, the split on principal stretches of a hyperelastic energy, its
//!   volumetric term counted as tension only when `J > 1`;
//! - eq. 9, `phi* = omega(d) phi+ + phi-`;
//! - eqs. 1-2, the crack density `gamma(d, grad d) = d^2 / (2 l0) + l0/2
//!   |grad d|^2` with the geometric function `alpha(d) = d^2`, so the crack
//!   energy is `Phi_d = int Gc gamma dV` in the reference configuration;
//! - `omega(d) = (1 - d)^2` (after eq. 9).
//!
//! The damage `d` is 0 intact and 1 broken (Zhang's convention).
//!
//! Adaptation, declared: Zhang splits the neo-Hookean energy (their eq. 6).
//! Here the same construction is applied to this engine's corotated energy
//! (`corotated::stress::corotated_elastic_energy_density`, Stomakhin et al.
//! 2013), `W = mu sum_i (s_i - 1)^2 + lambda/2 (J - 1)^2`, with `s_i` the
//! principal stretches and `J = s_1 s_2`:
//!
//! `psi+ = mu sum_{s_i > 1} (s_i - 1)^2 + [J > 1] lambda/2 (J - 1)^2`,
//! `psi- = W - psi+`.
//!
//! Each term is C1 in `C` (it and its derivative vanish where its switch
//! turns), so the split stays a function of `C` with a continuous stress.
//! Why a principal split and not a volumetric-deviatoric one: the review of
//! this design (with Choo and Sun 2018, CMAME 330, sec. 2.4, not read here)
//! found the corotated `mu` term not isochoric, so degrading it whole would
//! also soften the bulk response (13 % of the bulk modulus at nu 0.434).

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

/// The corotated energy's tension part `psi+` and compression part `psi-`
/// at `C` (module doc), per reference volume.
pub fn corotated_split_energy(c: DMat2, lambda: f64, mu: f64) -> (f64, f64) {
    let (s, _) = principal_stretches(c);
    let j = s[0] * s[1];
    let (mut tension, mut compression) = (0.0, 0.0);
    for &stretch in &s {
        let term = mu * (stretch - 1.0) * (stretch - 1.0);
        if stretch > 1.0 {
            tension += term;
        } else {
            compression += term;
        }
    }
    let volume = 0.5 * lambda * (j - 1.0) * (j - 1.0);
    if j > 1.0 {
        tension += volume;
    } else {
        compression += volume;
    }
    (tension, compression)
}

/// The second Piola-Kirchhoff stresses of `psi+` and `psi-` at `C`, `S =
/// 2 dpsi/dC`: with `ds_i/dC = n_i n_i / (2 s_i)` and `dJ/dC = J C^-1 / 2`,
/// `S+ = sum_{s_i > 1} 2 mu (s_i - 1) / s_i n_i n_i + [J > 1] lambda (J - 1)
/// J C^-1`, and `S-` the rest. Their sum is the corotated law's own stress.
pub fn corotated_split_second_pk(c: DMat2, lambda: f64, mu: f64) -> (DMat2, DMat2) {
    let (s, n) = principal_stretches(c);
    let j = s[0] * s[1];
    let (mut tension, mut compression) = (DMat2::ZERO, DMat2::ZERO);
    for (&stretch, &dir) in s.iter().zip(&n) {
        if stretch <= 0.0 {
            continue;
        }
        let outer = DMat2::from_cols(dir * dir.x, dir * dir.y);
        let term = outer * (2.0 * mu * (stretch - 1.0) / stretch);
        if stretch > 1.0 {
            tension += term;
        } else {
            compression += term;
        }
    }
    if j > 0.0 {
        let volume = c.inverse() * (lambda * (j - 1.0) * j);
        if j > 1.0 {
            tension += volume;
        } else {
            compression += volume;
        }
    }
    (tension, compression)
}

/// The tension part's change `psi+(C_1) - psi+(C_0)`, computed from the
/// increment `dC = C_1 - C_0` itself so its round-off is relative to the
/// change (`corotated_energy_increment`'s reason: the discrete gradient's
/// quotient divides the energy change by `|dC|`, and a difference of two
/// energies carries about `eps |S| |C|` whatever `dC` is). The compression
/// part's change is then `corotated_energy_increment - this`, so the two
/// parts sum to the law's own increment whatever the switch decisions.
///
/// Derived on the page, every difference from `dC`:
/// - the eigenvalues of `C = [[a, b], [b, d]]` are `m -+ r`, `m = (a + d) /
///   2`, `r = sqrt(((a - d) / 2)^2 + b^2)`; `dm = (da + dd) / 2` and `dr =
///   (r_1^2 - r_0^2) / (r_0 + r_1)`, with `r_1^2 - r_0^2 = 1/4 (da - dd)
///   ((a - d)_1 + (a - d)_0) + db (b_1 + b_0)` (`dr = 0` where `r_0 + r_1 =
///   0`, as `|dr| <= |dC|`);
/// - the stretches `s = sqrt(lambda)`: `ds = d lambda / (s_0 + s_1)`;
/// - `J = sqrt(det C)`: `dJ = d(det C) / (J_0 + J_1)`, `d(det C) = tr(adj(C_0)
///   dC) + det(dC)`;
/// - one piece `f(x) = k <x - 1>_+^2`: both ends above 1, `k dx (x_0 + x_1
///   - 2)`; both at or below, 0; crossing, `+-k (x - 1)^2` at the end above
///   1, where `|x - 1| <= |dx|` keeps its round-off relative to the change.
///   `s - 1 = (lambda - 1) / (s + 1)` and `J - 1 = (det C - 1) / (J + 1)`
///   avoid the cancellation of `s - 1` near 1.
///
/// The switch decisions are `corotated_split_energy`'s (the stretches of
/// `principal_stretches`, `J = s_1 s_2`), so this is that function's
/// difference up to the round-off it removes.
pub fn corotated_tension_energy_increment(c0: DMat2, c1: DMat2, lambda: f64, mu: f64) -> f64 {
    let entries = |c: DMat2| (c.x_axis.x, 0.5 * (c.x_axis.y + c.y_axis.x), c.y_axis.y);
    let dc = c1 - c0;
    let ((a0, b0, d0), (a1, b1, d1), (da, db, dd)) = (entries(c0), entries(c1), entries(dc));
    let radius = |a: f64, b: f64, d: f64| (0.25 * (a - d) * (a - d) + b * b).sqrt();
    let (r0, r1) = (radius(a0, b0, d0), radius(a1, b1, d1));
    let squared_change = 0.25 * (da - dd) * ((a1 - d1) + (a0 - d0)) + db * (b1 + b0);
    let dr = if r0 + r1 > 0.0 {
        squared_change / (r0 + r1)
    } else {
        0.0
    };
    let dm = 0.5 * (da + dd);
    let (s0, _) = principal_stretches(c0);
    let (s1, _) = principal_stretches(c1);
    // `lambda - 1` of the low and the high eigenvalue at each end.
    let excess = |a: f64, d: f64, r: f64| {
        let m = 0.5 * (a + d) - 1.0;
        [m - r, m + r]
    };
    let (e0, e1) = (excess(a0, d0, r0), excess(a1, d1, r1));
    let piece =
        |(x0, x1): (f64, f64), (y0, y1): (f64, f64), dx: f64, k: f64| match (x0 > 1.0, x1 > 1.0) {
            (true, true) => k * dx * (y0 + y1),
            (true, false) => -k * y0 * y0,
            (false, true) => k * y1 * y1,
            (false, false) => 0.0,
        };
    let mut change = 0.0;
    for (i, d_lambda) in [dm - dr, dm + dr].into_iter().enumerate() {
        let sum = s0[i] + s1[i];
        let ds = if sum > 0.0 { d_lambda / sum } else { 0.0 };
        let (y0, y1) = (e0[i] / (s0[i] + 1.0), e1[i] / (s1[i] + 1.0));
        change += piece((s0[i], s1[i]), (y0, y1), ds, mu);
    }
    let det_change = a0 * dd + d0 * da - 2.0 * b0 * db + (da * dd - db * db);
    let (det0, det1) = (a0 * d0 - b0 * b0, a1 * d1 - b1 * b1);
    let (root0, root1) = (det0.max(0.0).sqrt(), det1.max(0.0).sqrt());
    let dj = if root0 + root1 > 0.0 {
        det_change / (root0 + root1)
    } else {
        0.0
    };
    let (z0, z1) = ((det0 - 1.0) / (root0 + 1.0), (det1 - 1.0) / (root1 + 1.0));
    change + piece((s0[0] * s0[1], s1[0] * s1[1]), (z0, z1), dj, 0.5 * lambda)
}

/// The degradation of the tension part, `omega(d) = (1 - d)^2` (Zhang et
/// al. 2022, after eq. 9), and its derivative in `d`.
pub fn degradation(d: f64) -> (f64, f64) {
    ((1.0 - d) * (1.0 - d), -2.0 * (1.0 - d))
}

/// The crack's surface energy density per reference volume, `Gc gamma(d,
/// grad d)` with `gamma = d^2 / (2 l0) + l0/2 |grad d|^2` (Zhang et al.
/// 2022, eqs. 1-2, `alpha(d) = d^2`): `Gc` the critical energy release rate,
/// J/m^2, `l0` the crack's width parameter, m.
pub fn crack_energy_density(d: f64, grad_d: DVec2, gc: f64, l0: f64) -> f64 {
    gc * (d * d / (2.0 * l0) + 0.5 * l0 * grad_d.length_squared())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::materials::solid::corotated::stress::{
        corotated_elastic_energy_density, corotated_second_pk,
    };

    /// `F = R(theta) diag(s1, s2) R(phi)^T`: every stretch pair in every
    /// orientation the tests sweep.
    fn deformation(s1: f64, s2: f64, theta: f64, phi: f64) -> DMat2 {
        let rot =
            |a: f64| DMat2::from_cols(DVec2::new(a.cos(), a.sin()), DVec2::new(-a.sin(), a.cos()));
        rot(theta) * DMat2::from_diagonal(DVec2::new(s1, s2)) * rot(phi).transpose()
    }

    const STRETCHES: [f64; 7] = [0.6, 0.85, 0.97, 1.0, 1.03, 1.2, 1.6];

    /// The two parts sum to the corotated energy, and the two stresses to
    /// its stress, for stretches on both sides of 1 in any orientation.
    #[test]
    fn the_split_sums_to_the_corotated_law() {
        let (lambda, mu) = (6.576, 1.0);
        for &s1 in &STRETCHES {
            for &s2 in &STRETCHES {
                for (theta, phi) in [(0.0, 0.0), (0.3, -1.1), (2.0, 0.7)] {
                    let f = deformation(s1, s2, theta, phi);
                    let c = f.transpose() * f;
                    let (plus, minus) = corotated_split_energy(c, lambda, mu);
                    let whole = corotated_elastic_energy_density(f, lambda, mu);
                    assert!(
                        (plus + minus - whole).abs() <= 1e-12 * whole.max(1.0),
                        "energy {s1} {s2}"
                    );
                    let (sp, sm) = corotated_split_second_pk(c, lambda, mu);
                    let s = corotated_second_pk(c, lambda, mu);
                    let gap = sp + sm - s;
                    let size = s.x_axis.length() + s.y_axis.length();
                    assert!(
                        gap.x_axis.length() + gap.y_axis.length() <= 1e-10 * size.max(1.0),
                        "stress {s1} {s2}: {gap:?} against {s:?}"
                    );
                }
            }
        }
    }

    /// Pure compression keeps everything (`psi+ = 0`), pure tension releases
    /// everything (`psi- = 0`).
    #[test]
    fn compression_is_kept_and_tension_released() {
        let (lambda, mu) = (2.0, 1.0);
        let f = deformation(0.8, 0.9, 0.4, 0.1);
        let (plus, minus) = corotated_split_energy(f.transpose() * f, lambda, mu);
        assert_eq!(plus, 0.0);
        assert!(minus > 0.0);
        let f = deformation(1.1, 1.3, -0.2, 0.6);
        let (plus, minus) = corotated_split_energy(f.transpose() * f, lambda, mu);
        assert_eq!(minus, 0.0);
        assert!(plus > 0.0);
    }

    /// Each part's stress is twice its energy's derivative in `C`: central
    /// differences along symmetric directions, away from the switches.
    #[test]
    fn each_stress_is_its_energys_derivative() {
        let (lambda, mu) = (6.576, 1.0);
        let h = 1e-6;
        for (s1, s2) in [(0.8, 1.3), (1.2, 1.4), (0.7, 0.9), (0.9, 1.05)] {
            let f = deformation(s1, s2, 0.37, -0.81);
            let c = f.transpose() * f;
            let (sp, sm) = corotated_split_second_pk(c, lambda, mu);
            for dir in [
                DMat2::from_cols(DVec2::new(1.0, 0.0), DVec2::new(0.0, 0.0)),
                DMat2::from_cols(DVec2::new(0.0, 0.0), DVec2::new(0.0, 1.0)),
                DMat2::from_cols(DVec2::new(0.0, 0.5), DVec2::new(0.5, 0.0)),
            ] {
                let (pp, mp) = corotated_split_energy(c + dir * h, lambda, mu);
                let (pm, mm) = corotated_split_energy(c - dir * h, lambda, mu);
                let colon = |a: DMat2, b: DMat2| a.x_axis.dot(b.x_axis) + a.y_axis.dot(b.y_axis);
                let fd_plus = (pp - pm) / (2.0 * h);
                let fd_minus = (mp - mm) / (2.0 * h);
                assert!(
                    (0.5 * colon(sp, dir) - fd_plus).abs() < 1e-6,
                    "S+ at {s1} {s2}"
                );
                assert!(
                    (0.5 * colon(sm, dir) - fd_minus).abs() < 1e-6,
                    "S- at {s1} {s2}"
                );
            }
        }
    }

    /// The stress is continuous across each switch (`s_i = 1`, `J = 1`): the
    /// two sides' difference shrinks in proportion to the step across the
    /// switch (a jump would not), at most the law's stiffness times it.
    #[test]
    fn the_split_stress_is_continuous_at_its_switches() {
        let (lambda, mu) = (6.576, 1.0);
        let parts = |(s1, s2): (f64, f64)| {
            let f = deformation(s1, s2, 0.2, 0.5);
            corotated_split_second_pk(f.transpose() * f, lambda, mu)
        };
        for eps in [1e-3, 1e-4, 1e-5, 1e-6] {
            for (below, above) in [
                ((1.0 - eps, 1.2), (1.0 + eps, 1.2)),
                ((0.8, (1.0 - eps) / 0.8), (0.8, (1.0 + eps) / 0.8)),
            ] {
                let (a, b) = (parts(below), parts(above));
                for (x, y) in [(a.0, b.0), (a.1, b.1)] {
                    let gap = x - y;
                    let size = gap.x_axis.length() + gap.y_axis.length();
                    assert!(
                        size <= 10.0 * (lambda + 2.0 * mu) * eps,
                        "a jump at {below:?}: {gap:?}"
                    );
                }
            }
        }
    }

    /// The crack density integrates to `Gc` per unit crack length across
    /// the optimal 1D profile `d = exp(-|x| / l0)` (Zhang's normalisation),
    /// to the quadrature's accuracy.
    #[test]
    fn the_crack_density_gives_gc_per_unit_length() {
        let (gc, l0) = (20.0, 0.004);
        let n = 200_000;
        let half = 30.0 * l0;
        let dx = 2.0 * half / n as f64;
        let mut total = 0.0;
        for i in 0..n {
            let x = -half + (i as f64 + 0.5) * dx;
            let d = (-x.abs() / l0).exp();
            let grad = -x.signum() * d / l0;
            total += crack_energy_density(d, DVec2::new(grad, 0.0), gc, l0) * dx;
        }
        assert!((total / gc - 1.0).abs() < 1e-6, "{total} against {gc}");
    }

    /// The tension increment equals the difference of the split energies
    /// where that difference is accurate (changes of a few percent), on
    /// every side of each switch and across them.
    #[test]
    fn the_tension_increment_matches_the_split_energies() {
        let (lambda, mu) = (6.576, 1.0);
        let pairs = [
            ((1.2, 1.3), (1.25, 1.28)),
            ((0.8, 0.9), (0.85, 0.88)),
            ((0.97, 1.2), (1.04, 1.21)),
            ((1.04, 1.2), (0.96, 1.18)),
            ((0.9, 1.08), (0.93, 1.12)),
            ((0.98, 0.99), (1.01, 1.02)),
        ];
        for ((s1, s2), (t1, t2)) in pairs {
            for (theta, phi, turn) in [(0.0, 0.0, 0.0), (0.3, -1.1, 0.05), (2.0, 0.7, -0.2)] {
                let f0 = deformation(s1, s2, theta, phi);
                let f1 = deformation(t1, t2, theta + turn, phi + 0.5 * turn);
                let (c0, c1) = (f0.transpose() * f0, f1.transpose() * f1);
                let exact = corotated_split_energy(c1, lambda, mu).0
                    - corotated_split_energy(c0, lambda, mu).0;
                let increment = corotated_tension_energy_increment(c0, c1, lambda, mu);
                assert!(
                    (increment - exact).abs() <= 1e-12 * exact.abs().max(1e-3),
                    "{s1} {s2} -> {t1} {t2}: {increment} against {exact}"
                );
            }
        }
    }

    /// Under a standing tension, a change of 1e-12 and twice it: the
    /// increment is linear in a small change up to `O(|dC|^2)`, relative to
    /// the change, where the energies' difference would carry `eps |psi+|`.
    /// Dyadic entries, so `C_0 + dC` is exact (`isochoric_energy_increment`'s
    /// test, the same pattern).
    #[test]
    fn the_tension_increment_keeps_small_changes() {
        let (lambda, mu) = (2.0e6, 1.3e6);
        let c0 = DMat2::from_cols(DVec2::new(1.1875, 0.015625), DVec2::new(0.015625, 1.0625));
        let unit = 2f64.powi(-40);
        let small = DMat2::from_cols(DVec2::new(3.0 * unit, -unit), DVec2::new(-unit, 2.0 * unit));
        let once = corotated_tension_energy_increment(c0, c0 + small, lambda, mu);
        let twice = corotated_tension_energy_increment(c0, c0 + 2.0 * small, lambda, mu);
        assert!(once != 0.0);
        assert!(
            (twice - 2.0 * once).abs() <= 1e-9 * once.abs(),
            "{twice} against twice {once}"
        );
    }

    /// The tension part's discrete gradient (the quotient on `psi+` alone,
    /// `S+(C_m) + 2 (dpsi+ - 1/2 S+(C_m) : dC) / |dC|^2 dC`) moves by at
    /// most a few `eps |S|` beyond the law's own change when its end moves
    /// by 1e-15 at a nearly still particle (`|dC|` about 1e-9), the case
    /// that stalled Newton with plain differences (`elastic.rs`,
    /// `isochoric_energy_increment`).
    #[test]
    fn the_tension_quotient_is_steady_under_a_tiny_move() {
        let (lambda, mu) = (2.0e6, 1.3e6);
        let quotient = |c0: DMat2, c1: DMat2| {
            let mid = 0.5 * (c0 + c1);
            let (base, _) = corotated_split_second_pk(mid, lambda, mu);
            let dc = c1 - c0;
            let norm2 = dc.x_axis.length_squared() + dc.y_axis.length_squared();
            let contracted = base.x_axis.dot(dc.x_axis) + base.y_axis.dot(dc.y_axis);
            let gap = corotated_tension_energy_increment(c0, c1, lambda, mu) - 0.5 * contracted;
            base + (2.0 * gap / norm2) * dc
        };
        let size = |m: DMat2| (m.x_axis.length_squared() + m.y_axis.length_squared()).sqrt();
        let f0 = deformation(1.08, 0.97, 0.4, -0.3);
        let c0 = f0.transpose() * f0;
        let still = DMat2::from_cols(DVec2::new(1e-9, 3e-10), DVec2::new(3e-10, -2e-9));
        let moved = DMat2::from_cols(DVec2::new(1e-15, 0.0), DVec2::new(0.0, 1e-15));
        let (before, after) = (quotient(c0, c0 + still), quotient(c0, c0 + still + moved));
        let (stress, _) = corotated_split_second_pk(c0, lambda, mu);
        // The law's own change over the move, at most its stiffness times
        // the move, plus the round-off allowance: 1.1e-8 here, against a
        // measured 1.7e-9 with the increment and 5.6e-3 with the energies'
        // plain difference in its place.
        let own = (lambda + 2.0 * mu) * size(moved);
        assert!(
            size(after - before) <= 64.0 * f64::EPSILON * size(stress) + own,
            "moved by {} against |S+| {}",
            size(after - before),
            size(stress)
        );
    }

    /// The degradation is 1 intact, 0 broken, decreasing, with its
    /// derivative.
    #[test]
    fn the_degradation_falls_from_one_to_zero() {
        assert_eq!(degradation(0.0), (1.0, -2.0));
        assert_eq!(degradation(1.0), (0.0, 0.0));
        let (g, dg) = degradation(0.3);
        assert!((g - 0.49).abs() < 1e-15 && (dg + 1.4).abs() < 1e-15);
    }
}
