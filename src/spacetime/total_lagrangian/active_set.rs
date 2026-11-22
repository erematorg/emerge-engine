//! The primal active-set method for a strictly convex quadratic program
//! with inequality constraints: Nocedal and Wright, Numerical Optimization,
//! 2nd ed. (2006), sec. 16.5, Algorithm 16.3 (read). The phase-field
//! damage problem's solver (`matter::materials::solid::phase_field`).
//!
//! The problem: minimise `q(x) = 1/2 x^T G x + c^T x` subject to `a_i^T x
//! >= b_i`, with `G` symmetric positive definite (dense, row-major) and
//! each `a_i` sparse.
//!
//! Each iteration solves the equality-constrained subproblem (16.39) on the
//! working set `W`, `min 1/2 p^T G p + g^T p` with `a_i^T p = 0` for `i` in
//! `W`, `g = G x + c`, by the Schur-complement method (sec. 16.2, eqs.
//! 16.13-16.14 with `h = 0`): `(A G^-1 A^T) lambda = A G^-1 g`, then `G p =
//! A^T lambda - g`. The same `lambda` are the multipliers of (16.42) when
//! `p = 0`.
//!
//! Adaptations, declared:
//! - the row dropped (a negative multiplier) and the blocking row added are
//!   each the smallest index among the candidates, a fixed rule against
//!   cycling, where the book drops the most negative multiplier (it allows
//!   any negative one, sec. 16.5) and adds "one of the blocking
//!   constraints";
//! - `p = 0` is known without a test after a full step (`alpha = 1`, no
//!   blocking row): the iterate is then the working set's minimiser (the
//!   book's remark after (16.41) and in the finite-termination argument),
//!   so the next iteration goes to the multipliers. Otherwise it is tested
//!   as `max |p_i| <= step_tolerance`, the caller's tolerance in the
//!   unknowns' units (the book's exact zero does not exist in floating
//!   point; the recomputed step after a full one sits at the round-off of
//!   the Schur complement, measured at 1.3e-13 on a damage problem, so a
//!   test alone would not see it);
//! - a step length the round-off makes negative (a row slightly violated
//!   at `x`) is taken as zero, and every zero-length step is counted (the
//!   book's finite termination assumes none);
//! - the Schur complement is formed afresh each iteration (dense Cholesky);
//!   the book's factor updates (sec. 16.5, "Updating factorizations") are
//!   the cost lever, not built.

use crate::tensor_algebra::dense::{cholesky, cholesky_solve};

/// One inequality row `a^T x >= b`, `a` sparse: `(index, coefficient)`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Row {
    pub(crate) a: Vec<(usize, f64)>,
    pub(crate) b: f64,
}

impl Row {
    fn dot(&self, x: &[f64]) -> f64 {
        self.a.iter().map(|&(i, v)| v * x[i]).sum()
    }
}

/// What the method returns: the solution, its working set (ascending) with
/// their multipliers, and its counts.
#[derive(Clone, Debug)]
pub(crate) struct Solved {
    pub(crate) x: Vec<f64>,
    pub(crate) working: Vec<usize>,
    pub(crate) multipliers: Vec<f64>,
    pub(crate) iterations: usize,
    /// Iterations whose step was blocked at length zero.
    pub(crate) zero_steps: usize,
}

/// Why the method stopped without a solution.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Failed {
    /// `G` or a working set's Schur complement is not numerically
    /// definite (dependent rows).
    NotDefinite,
    /// The iteration cap was reached.
    Cap(usize),
}

/// Algorithm 16.3 from the feasible `x0` with the working set `working`
/// (rows active at `x0`, independent: the caller's guarantee, sec. 16.5),
/// at most `cap` iterations.
pub(crate) fn solve(
    (g, n): (&[f64], usize),
    c: &[f64],
    rows: &[Row],
    (x0, working): (&[f64], &[usize]),
    (step_tolerance, cap): (f64, usize),
) -> Result<Solved, Failed> {
    let factor = cholesky(g, n).ok_or(Failed::NotDefinite)?;
    let mut x = x0.to_vec();
    let mut working: Vec<usize> = working.to_vec();
    working.sort_unstable();
    let mut zero_steps = 0;
    let mut at_minimum = false;
    for iteration in 0..cap {
        let gradient: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| g[i * n + j] * x[j]).sum::<f64>() + c[i])
            .collect();
        let eqp = subproblem(&factor, n, rows, &working, &gradient)?;
        let (p, multipliers) = (&eqp.p, &eqp.multipliers);
        if at_minimum || p.iter().all(|v| v.abs() <= step_tolerance) {
            at_minimum = false;
            match multipliers.iter().position(|&l| l < 0.0) {
                None => {
                    return Ok(Solved {
                        x,
                        working,
                        multipliers: eqp.multipliers,
                        iterations: iteration + 1,
                        zero_steps,
                    });
                }
                Some(k) => {
                    working.remove(k);
                }
            }
            continue;
        }
        // (16.41): the longest step in [0, 1] every row outside the working
        // set allows; the blocking row is the smallest index reaching it.
        let mut alpha = 1.0;
        let mut blocking = None;
        for (i, row) in rows.iter().enumerate() {
            if working.binary_search(&i).is_ok() {
                continue;
            }
            let slope = row.dot(p);
            if slope < 0.0 {
                let reach = ((row.b - row.dot(&x)) / slope).max(0.0);
                if reach < alpha {
                    (alpha, blocking) = (reach, Some(i));
                }
            }
        }
        if alpha == 0.0 {
            zero_steps += 1;
        }
        for (xi, pi) in x.iter_mut().zip(p) {
            *xi += alpha * pi;
        }
        at_minimum = blocking.is_none();
        if let Some(i) = blocking {
            let at = working.binary_search(&i).unwrap_err();
            working.insert(at, i);
        }
    }
    Err(Failed::Cap(cap))
}

/// The subproblem (16.39)'s answer: the step and the multipliers.
struct Eqp {
    p: Vec<f64>,
    multipliers: Vec<f64>,
}

/// The subproblem (16.39) on `working` at the gradient `gradient`, by
/// (16.13)-(16.14) with `h = 0`.
fn subproblem(
    factor: &[f64],
    n: usize,
    rows: &[Row],
    working: &[usize],
    gradient: &[f64],
) -> Result<Eqp, Failed> {
    let unconstrained = cholesky_solve(factor, gradient, n);
    let m = working.len();
    if m == 0 {
        return Ok(Eqp {
            p: unconstrained.iter().map(|v| -v).collect(),
            multipliers: Vec::new(),
        });
    }
    let columns: Vec<Vec<f64>> = working
        .iter()
        .map(|&i| inverse_times(factor, n, &rows[i]))
        .collect();
    let schur: Vec<f64> = (0..m * m)
        .map(|kl| rows[working[kl / m]].dot(&columns[kl % m]))
        .collect();
    let rhs: Vec<f64> = working
        .iter()
        .map(|&i| rows[i].dot(&unconstrained))
        .collect();
    let schur_factor = cholesky(&schur, m).ok_or(Failed::NotDefinite)?;
    let multipliers = cholesky_solve(&schur_factor, &rhs, m);
    let p = (0..n)
        .map(|j| (0..m).map(|k| columns[k][j] * multipliers[k]).sum::<f64>() - unconstrained[j])
        .collect();
    Ok(Eqp { p, multipliers })
}

/// `G^-1 a` for a row `a`.
fn inverse_times(factor: &[f64], n: usize, row: &Row) -> Vec<f64> {
    let mut a = vec![0.0; n];
    for &(j, v) in &row.a {
        a[j] += v;
    }
    cholesky_solve(factor, &a, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(a: &[(usize, f64)], b: f64) -> Row {
        Row { a: a.to_vec(), b }
    }

    /// Example 16.4 of the book: `q = (x1 - 1)^2 + (x2 - 2.5)^2` under five
    /// rows, from `x0 = (2, 0)`. From `W0 = {3, 5}` the book's iterates end
    /// at `x* = (1.4, 1.7)` with the one multiplier `0.8` after six
    /// iterations; from `W0` empty, after three (its "Further remarks").
    #[test]
    fn the_books_example_ends_where_the_book_does() {
        let g = [2.0, 0.0, 0.0, 2.0];
        let c = [-2.0, -5.0];
        let rows = [
            row(&[(0, 1.0), (1, -2.0)], -2.0),
            row(&[(0, -1.0), (1, -2.0)], -6.0),
            row(&[(0, -1.0), (1, 2.0)], -2.0),
            row(&[(0, 1.0)], 0.0),
            row(&[(1, 1.0)], 0.0),
        ];
        for (start, iterations) in [(vec![2, 4], 6), (vec![], 3)] {
            let solved = solve((&g, 2), &c, &rows, (&[2.0, 0.0], &start), (1e-14, 20)).unwrap();
            assert!((solved.x[0] - 1.4).abs() < 1e-14 && (solved.x[1] - 1.7).abs() < 1e-14);
            assert_eq!(solved.working, vec![0]);
            assert!((solved.multipliers[0] - 0.8).abs() < 1e-14);
            assert_eq!(solved.iterations, iterations, "from {start:?}");
            assert_eq!(solved.zero_steps, 0);
        }
    }

    /// A larger strictly convex problem, a chain of bounded unknowns (a
    /// discrete Laplacian plus a mass, pulled by a load of both signs, every
    /// unknown held above a floor and the pairs' mean below a ceiling): the
    /// answer satisfies the Kuhn-Tucker conditions (16.37) to round-off,
    /// the certificate of the global minimum for a convex program
    /// (Theorem 16.4).
    #[test]
    fn a_chain_ends_at_a_kuhn_tucker_point() {
        let n = 40;
        let mut g = vec![0.0; n * n];
        for i in 0..n {
            g[i * n + i] = 2.0 + 0.1;
            if i > 0 {
                g[i * n + i - 1] = -1.0;
                g[(i - 1) * n + i] = -1.0;
            }
        }
        let c: Vec<f64> = (0..n).map(|i| -((i as f64) * 0.37).sin() * 0.8).collect();
        let mut rows: Vec<Row> = (0..n).map(|i| row(&[(i, 1.0)], 0.0)).collect();
        rows.extend((0..n - 1).map(|i| row(&[(i, -0.5), (i + 1, -0.5)], -0.3)));
        let start = vec![0.0; n];
        let solved = solve((&g, n), &c, &rows, (&start, &[]), (1e-13, 10 * n)).unwrap();
        let x = &solved.x;
        // Feasible, multipliers nonnegative, stationarity G x + c = sum
        // lambda_i a_i, complementarity on the working set.
        for r in &rows {
            assert!(r.dot(x) >= r.b - 1e-12);
        }
        let mut stationarity: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| g[i * n + j] * x[j]).sum::<f64>() + c[i])
            .collect();
        for (&i, &l) in solved.working.iter().zip(&solved.multipliers) {
            assert!(l >= 0.0, "row {i}: {l}");
            assert!(
                (rows[i].dot(x) - rows[i].b).abs() <= 1e-12,
                "row {i} not active"
            );
            for &(j, v) in &rows[i].a {
                stationarity[j] -= l * v;
            }
        }
        assert!(
            stationarity.iter().all(|s| s.abs() <= 1e-12),
            "{stationarity:?}"
        );
        // Both families of rows bind somewhere, so the test sees each.
        assert!(solved.working.iter().any(|&i| i < n));
        assert!(solved.working.iter().any(|&i| i >= n));
    }
}
