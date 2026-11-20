//! A fluid enclosed in a body, as a constraint on the step's unknowns: a
//! closed polygon of the body's particles whose area the fluid holds
//! (`matter`'s `EnclosedFluid::Incompressible`), its pressure the
//! constraint's multiplier.
//!
//! Source: Hesch and Betsch, ECCOMAS Multibody Dynamics 2007, eq. (46): the
//! constraint imposed at the step's end, `Phi(q_{n+1}) = 0`, its force
//! through the discrete gradient of the constraint with the multiplier
//! constant over the step; eq. (47): for a function quadratic in the
//! positions, the discrete gradient is the gradient at the midpoint. A
//! polygon's area (the shoelace sum of cross products of consecutive
//! points) is quadratic in the positions, so here the midpoint gradient IS
//! the discrete gradient, without approximation: `A(x_1) - A(x_0) = grad
//! A(x_m) . (x_1 - x_0)` exactly, and with `A(x_1) = A(x_0)` the pressure
//! does no work over the step (the energy is kept). The area is unchanged
//! by a translation and by a rotation, so the pressure's forces sum to zero
//! and exert no torque about the origin (their sec. 3.1: the momenta kept).
//!
//! 3D form, for the port: the enclosed volume of a closed triangulated
//! surface is cubic in the positions; the midpoint gradient is then no
//! longer the discrete gradient, and Gonzalez's (Hesch and Betsch eq. 44,
//! after Gonzalez 1999) is needed.

use glam::DVec2;

/// The area of the closed polygon through `points` in order, `x` each
/// point's position: positive when the points run counter-clockwise.
pub(crate) fn polygon_area(points: &[usize], x: impl Fn(usize) -> DVec2) -> f64 {
    let n = points.len();
    0.5 * (0..n)
        .map(|i| x(points[i]).perp_dot(x(points[(i + 1) % n])))
        .sum::<f64>()
}

/// The area's gradient in point `i` of the polygon (its position in
/// `points`): `1/2 (x_{i+1} - x_{i-1})` turned a quarter clockwise, linear
/// in the positions, so the same formula applied to a displacement field
/// gives the gradient's change along it.
pub(crate) fn area_gradient(points: &[usize], x: impl Fn(usize) -> DVec2, i: usize) -> DVec2 {
    let n = points.len();
    let (previous, next) = (x(points[(i + n - 1) % n]), x(points[(i + 1) % n]));
    0.5 * DVec2::new(next.y - previous.y, previous.x - next.x)
}

/// An enclosed incompressible fluid on the step: its polygon (a body's
/// particles, counter-clockwise), the area it holds, and its pressure, the
/// multiplier, Pa (per metre of depth, the force on the polygon is
/// `pressure * grad A`).
#[derive(Clone, Debug, PartialEq)]
pub struct Enclosure {
    pub(crate) points: Box<[usize]>,
    pub(crate) rest_area: f64,
    pub(crate) pressure: f64,
    /// The pressure's augmented-Lagrangian penalty for one step, Pa/m^2,
    /// an iteration parameter set by the step (`enclosure_penalty`): the
    /// converged pressure does not depend on it.
    pub(crate) penalty: f64,
}

impl Enclosure {
    /// The fluid inside `points` at the positions `x`, holding the area it
    /// has there, at zero pressure.
    pub(crate) fn new(points: Box<[usize]>, x: &[DVec2]) -> Self {
        assert!(
            points.len() >= 3,
            "an enclosure needs at least three points"
        );
        let rest_area = polygon_area(&points, |p| x[p]);
        assert!(
            rest_area > 0.0,
            "an enclosure's points run counter-clockwise around a positive area, got {rest_area}"
        );
        Self {
            points,
            rest_area,
            pressure: 0.0,
            penalty: 0.0,
        }
    }

    /// The constraint's value at the positions `x`: the area's excess over
    /// the one the fluid holds, m^2 per metre of depth.
    pub(crate) fn gap(&self, x: impl Fn(usize) -> DVec2) -> f64 {
        polygon_area(&self.points, x) - self.rest_area
    }

    /// The polygon's perimeter at the positions `x`.
    pub(crate) fn perimeter(&self, x: impl Fn(usize) -> DVec2) -> f64 {
        let n = self.points.len();
        (0..n)
            .map(|i| (x(self.points[(i + 1) % n]) - x(self.points[i])).length())
            .sum()
    }
}

/// The pressure the solve applies at the end positions `end`: the
/// multiplier less the penalty's answer to the area's excess,
/// `lambda - k (A(x_1) - A_0)` (unclamped: a fluid pushes and pulls).
pub(crate) fn enclosure_pressure(e: &Enclosure, end: impl Fn(usize) -> DVec2) -> f64 {
    e.pressure - e.penalty * e.gap(end)
}

/// The round-off of the area as computed at the positions `x`, `8 eps
/// sum |x_i x x_{i+1}| / 2`: the noise its gap carries.
pub(crate) fn area_round_off(e: &Enclosure, x: impl Fn(usize) -> DVec2) -> f64 {
    let n = e.points.len();
    8.0 * f64::EPSILON
        * 0.5
        * (0..n)
            .map(|i| x(e.points[i]).perp_dot(x(e.points[(i + 1) % n])).abs())
            .sum::<f64>()
}

/// An enclosure's tolerance on the area it leaves at the step's end, the
/// contact's own rule (`contact_allowance`) read on the area: a fraction
/// `contact_tolerance` of the area's motion over the step at the start
/// velocities `v` (each point's term `|grad_i A . v_i|`, as a contact's
/// relative speed), never below the area's round-off nor below what the
/// solve resolves, `residual / (k |grad A|)` (a residual along the
/// gradient moves the area by at most that, `gap_resolution`'s argument).
pub(crate) fn enclosure_allowance(
    e: &Enclosure,
    (x, v): (&[DVec2], &[DVec2]),
    end: impl Fn(usize) -> DVec2,
    (contact_tolerance, dt, residual): (f64, f64, f64),
) -> f64 {
    let n = e.points.len();
    let rate: f64 = (0..n)
        .map(|i| {
            area_gradient(&e.points, |q| x[q], i)
                .dot(v[e.points[i]])
                .abs()
        })
        .sum();
    let widest = (0..n)
        .map(|i| area_gradient(&e.points, &end, i).length())
        .fold(0.0f64, f64::max);
    let resolution = if e.penalty > 0.0 && widest > 0.0 {
        residual / (e.penalty * widest)
    } else {
        0.0
    };
    (contact_tolerance * rate * dt)
        .max(area_round_off(e, &end))
        .max(resolution)
        .max(f64::MIN_POSITIVE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }

    /// A star-shaped polygon about the origin, counter-clockwise.
    fn star(n: usize, seed: &mut u64) -> Vec<DVec2> {
        (0..n)
            .map(|i| {
                let angle = std::f64::consts::TAU * i as f64 / n as f64;
                (1.0 + 0.3 * pseudo(seed)) * DVec2::new(angle.cos(), angle.sin())
            })
            .collect()
    }

    #[test]
    fn the_unit_square_has_unit_area_counter_clockwise() {
        let x = [
            DVec2::new(0.0, 0.0),
            DVec2::new(1.0, 0.0),
            DVec2::new(1.0, 1.0),
            DVec2::new(0.0, 1.0),
        ];
        assert_eq!(polygon_area(&[0, 1, 2, 3], |p| x[p]), 1.0);
        assert_eq!(polygon_area(&[3, 2, 1, 0], |p| x[p]), -1.0);
    }

    /// Hesch and Betsch eq. (47): the midpoint gradient is the discrete
    /// gradient of a quadratic function, `A(b) - A(a) = grad A((a + b) / 2)
    /// . (b - a)`, to round-off, for any two configurations.
    #[test]
    fn the_midpoint_gradient_is_the_areas_discrete_gradient() {
        let mut seed = 7;
        for n in [3, 5, 12, 40] {
            let points: Vec<usize> = (0..n).collect();
            let a = star(n, &mut seed);
            let b: Vec<DVec2> = a
                .iter()
                .map(|p| *p + 0.4 * DVec2::new(pseudo(&mut seed), pseudo(&mut seed)))
                .collect();
            let mid: Vec<DVec2> = a.iter().zip(&b).map(|(p, q)| 0.5 * (*p + *q)).collect();
            let change = polygon_area(&points, |p| b[p]) - polygon_area(&points, |p| a[p]);
            let predicted: f64 = (0..n)
                .map(|i| area_gradient(&points, |p| mid[p], i).dot(b[i] - a[i]))
                .sum();
            assert!(
                (change - predicted).abs() <= 1e-14,
                "n {n}: change {change:e}, midpoint gradient {predicted:e}"
            );
        }
    }

    /// The pressure's forces `p grad A` sum to zero and exert no torque:
    /// the area is unchanged by a translation and by a rotation.
    #[test]
    fn the_pressures_forces_keep_both_momenta() {
        let mut seed = 11;
        let x = star(17, &mut seed);
        let points: Vec<usize> = (0..x.len()).collect();
        let (mut force, mut torque) = (DVec2::ZERO, 0.0);
        for (i, p) in x.iter().enumerate() {
            let g = area_gradient(&points, |q| x[q], i);
            force += g;
            torque += p.perp_dot(g);
        }
        assert!(force.length() <= 1e-15, "net force {force}");
        assert!(torque.abs() <= 1e-15, "net torque {torque:e}");
    }
}
