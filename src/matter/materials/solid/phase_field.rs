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
