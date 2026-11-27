//! The primal active-set method for a convex quadratic program with bound
//! constraints only: Nocedal and Wright, Numerical Optimization, 2nd ed.
//! (2006), sec. 16.5, Algorithm 16.3 (read), its equality-constrained
//! subproblems solved by the null-space method (sec. 16.2) with the free
//! coordinates as the null space's basis. The phase-field damage problem's
//! subproblem solver (`damage`).
//!
//! The problem: minimise `q(x) = 1/2 x^T G x + c^T x` subject to `l_i <= x_i
//! <= u_i`, `l_i < u_i`, with `G` symmetric positive semidefinite (dense,
//! row-major) and positive definite on the free coordinates of every
//! working set the method visits (the caller's guarantee; a failed
//! factorisation is reported, never regularised).
//!
//! The working set holds bounds. With `F` the free coordinates and `W` the
//! bound ones, the subproblem (16.39) is `p_W = 0`, `G_FF p_F = -g_F`, `g = G
//! x + c`: the null-space method with `Z` the identity's free columns, so
//! only `G_FF` is factorised. At `p = 0` the multipliers of (16.42), `G x + c
//! = sum lambda_i a_i`, are `g_i` on a lower bound (`a_i = e_i`) and `-g_i` on
//! an upper one (`a_i = -e_i`).
//!
//! Adaptations, declared:
//! - the bound dropped (a negative multiplier) and the blocking bound added
//!   are each the smallest index among the candidates, a fixed rule against
//!   cycling, where the book drops the most negative multiplier (it allows
//!   any negative one, sec. 16.5) and adds "one of the blocking
//!   constraints";
//! - `p = 0` is known without a test after a full step (`alpha = 1`, no
//!   blocking bound): the iterate is then the working set's minimiser (the
//!   book's remark after (16.41)), so the next iteration goes to the
//!   multipliers. Otherwise it is tested as `max |p_i| <= step_tolerance`,
//!   the caller's round-off threshold in the unknowns' units (the book's
//!   exact zero does not exist in floating point);
//! - a multiplier counts as negative only below minus its gradient entry's
//!   round-off, the linear term's (given by the caller, as `c` is computed)
//!   plus the product's, `(m - 1) eps` times its `m` terms' sizes (the book's
//!   exact sign does not exist in floating
//!   point: measured, a bar at its nucleation threshold dropped a bound on a
//!   multiplier of -1.3e-15, the noise of its computed `c`, and the step,
//!   of round-off size and the wrong sign, re-added it at zero length, to
//!   the iteration cap);
//! - a step blocked at length zero by the bound dropped just before (Theorem
//!   16.5 says it moves away from that bound in exact arithmetic) means that
//!   multiplier is not resolved: the bound goes back, unresolved (not
//!   droppable until a step of nonzero length), the method goes to the other
//!   multipliers, and the event is counted (`Solved::unresolved`);
//! - a blocked coordinate is set exactly on its bound, and a step length the
//!   round-off makes negative is taken as zero; every zero-length step is
//!   counted (the book's finite termination assumes none);
//! - `G_FF` is factorised afresh each iteration (dense Cholesky); the book's
//!   factor updates are the cost lever, not built.

use crate::tensor_algebra::dense::{cholesky, cholesky_solve};

/// Where a coordinate sits in the working set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bound {
    Free,
    Lower,
    Upper,
}

/// What the method returns: the solution, each coordinate's place in the
/// final working set, and its counts (the multipliers' signs are read by
/// the caller from its own gradient, with its own round-off).
#[derive(Clone, Debug)]
pub(crate) struct Solved {
    pub(crate) x: Vec<f64>,
    pub(crate) working: Vec<Bound>,
    pub(crate) iterations: usize,
    /// Iterations whose step was blocked at length zero.
    pub(crate) zero_steps: usize,
    /// Zero-length steps blocked by the bound just dropped (the dropped
    /// multiplier not resolved by the iterate's accuracy; module doc). Away
    /// from a degenerate point (a nucleation threshold), a conditioning
    /// alarm.
    pub(crate) unresolved: usize,
}

/// Why the method stopped without a solution.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Failed {
    /// `G_FF` is not numerically definite on a working set.
    NotDefinite,
    /// The iteration cap was reached.
    Cap(usize),
    /// The caller's structural test of a singular `G_FF` fired before the
    /// solve (`damage`'s guard); the method never ran.
    Singular,
}

/// Algorithm 16.3 from the feasible `x0` with the working set `working`
/// (each `Lower`/`Upper` coordinate exactly on that bound), bounds `lower`
/// and `upper`, at most `cap` iterations.
pub(crate) fn solve(
    (g, n): (&[f64], usize),
    (c, c_noise): (&[f64], &[f64]),
    (lower, upper): (&[f64], &[f64]),
    (x0, working): (&[f64], &[Bound]),
    (step_tolerance, cap): (f64, usize),
) -> Result<Solved, Failed> {
    let mut x = x0.to_vec();
    let mut working = working.to_vec();
    let (mut zero_steps, mut unresolved) = (0, 0);
    let mut at_minimum = false;
    // The bound dropped last (and its side), until a step of nonzero length
    // is taken; and the bounds re-added as unresolved, none droppable until
    // then (one at a time would let two of them cycle).
    let mut dropped = None;
    let mut frozen = vec![false; n];
    // Each row's terms in `G x + c`: its nonzeros and `c`.
    let terms: Vec<f64> = (0..n)
        .map(|i| ((0..n).filter(|&j| g[i * n + j] != 0.0).count() + 1) as f64)
        .collect();
    for iteration in 0..cap {
        let gradient: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| g[i * n + j] * x[j]).sum::<f64>() + c[i])
            .collect();
        // Each gradient entry's round-off: the linear term's own (`c_noise`,
        // the caller's: `c` is itself computed) and this sum's, `(m - 1) eps`
        // times its `m` terms' sizes (recursive summation's bound).
        let noise: Vec<f64> = (0..n)
            .map(|i| {
                c_noise[i]
                    + (terms[i] - 1.0)
                        * f64::EPSILON
                        * ((0..n).map(|j| (g[i * n + j] * x[j]).abs()).sum::<f64>() + c[i].abs())
            })
            .collect();
        let free: Vec<usize> = (0..n).filter(|&i| working[i] == Bound::Free).collect();
        let p = if at_minimum || free.is_empty() {
            vec![0.0; n]
        } else {
            step(g, n, &free, &gradient)?
        };
        if at_minimum || p.iter().all(|v| v.abs() <= step_tolerance) {
            at_minimum = false;
            let multiplier = |i: usize| match working[i] {
                Bound::Free => 0.0,
                Bound::Lower => gradient[i],
                Bound::Upper => -gradient[i],
            };
            match (0..n).find(|&i| !frozen[i] && multiplier(i) < -noise[i]) {
                None => {
                    return Ok(Solved {
                        x,
                        working,
                        iterations: iteration + 1,
                        zero_steps,
                        unresolved,
                    });
                }
                Some(i) => {
                    dropped = Some((i, working[i]));
                    working[i] = Bound::Free;
                }
            }
            continue;
        }
        // (16.41): the longest step in [0, 1] every free bound allows; the
        // blocking bound is the smallest index reaching it.
        let mut alpha = 1.0;
        let mut blocking = None;
        for &i in &free {
            let reach = if p[i] < 0.0 {
                Some(((lower[i] - x[i]) / p[i], Bound::Lower))
            } else if p[i] > 0.0 {
                Some(((upper[i] - x[i]) / p[i], Bound::Upper))
            } else {
                None
            };
            if let Some((length, side)) = reach {
                let length = length.max(0.0);
                if length < alpha {
                    (alpha, blocking) = (length, Some((i, side)));
                }
            }
        }
        if alpha == 0.0 {
            zero_steps += 1;
            // Theorem 16.5: after a bound with a negative multiplier is
            // dropped, the next step moves away from it (`p_j = |lambda_j|
            // (G_FF^-1)_jj`). Blocked by that same bound at length zero, the
            // computed step has the wrong sign: the iterate is the working
            // set's minimiser only to the step test, and that residual beats
            // `lambda_j`, so the multiplier is not resolved. The bound goes back
            // into the working set, unresolved (not droppable until a step of
            // nonzero length), and the method goes to the other multipliers.
            if let (Some((i, _)), Some((j, side))) = (blocking, dropped)
                && i == j
            {
                working[j] = side;
                frozen[j] = true;
                unresolved += 1;
                at_minimum = true;
                continue;
            }
        } else {
            dropped = None;
            frozen.iter_mut().for_each(|f| *f = false);
        }
        for &i in &free {
            x[i] += alpha * p[i];
        }
        at_minimum = blocking.is_none();
        if let Some((i, side)) = blocking {
            working[i] = side;
            x[i] = if side == Bound::Lower {
                lower[i]
            } else {
                upper[i]
            };
        }
    }
    Err(Failed::Cap(cap))
}

/// The subproblem's step on the free coordinates, `G_FF p_F = -g_F`, zero
/// on the bound ones.
fn step(g: &[f64], n: usize, free: &[usize], gradient: &[f64]) -> Result<Vec<f64>, Failed> {
    let m = free.len();
    let block: Vec<f64> = (0..m * m)
        .map(|kl| g[free[kl / m] * n + free[kl % m]])
        .collect();
    let factor = cholesky(&block, m).ok_or(Failed::NotDefinite)?;
    let rhs: Vec<f64> = free.iter().map(|&i| -gradient[i]).collect();
    let solved = cholesky_solve(&factor, &rhs, m);
    let mut p = vec![0.0; n];
    for (k, &i) in free.iter().enumerate() {
        p[i] = solved[k];
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks the Kuhn-Tucker conditions (16.37) for bounds, the certificate
    /// of the global minimum for a convex program (Theorem 16.4):
    /// feasibility, stationarity on the free coordinates, nonnegative
    /// multipliers on the bound ones.
    fn assert_kuhn_tucker(g: &[f64], c: &[f64], (lower, upper): (&[f64], &[f64]), s: &Solved) {
        let n = c.len();
        for i in 0..n {
            assert!(s.x[i] >= lower[i] && s.x[i] <= upper[i], "{i} infeasible");
            let gradient = (0..n).map(|j| g[i * n + j] * s.x[j]).sum::<f64>() + c[i];
            match s.working[i] {
                Bound::Free => assert!(gradient.abs() <= 1e-12, "{i}: {gradient}"),
                Bound::Lower => {
                    assert_eq!(s.x[i], lower[i]);
                    assert!(gradient >= 0.0, "{i}: {gradient}");
                }
                Bound::Upper => {
                    assert_eq!(s.x[i], upper[i]);
                    assert!(gradient <= 0.0, "{i}: {gradient}");
                }
            }
        }
    }

    /// A strictly convex chain (a discrete Laplacian plus a mass) under a
    /// load of both signs, every unknown boxed: both bounds bind somewhere,
    /// and the answer is a Kuhn-Tucker point.
    #[test]
    fn a_boxed_chain_ends_at_a_kuhn_tucker_point() {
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
        let (lower, upper) = (vec![-0.5; n], vec![0.6; n]);
        let start = vec![-0.5; n];
        let working = vec![Bound::Lower; n];
        let s = solve(
            (&g, n),
            (&c, &vec![0.0; n]),
            (&lower, &upper),
            (&start, &working),
            (1e-13, 10 * n),
        )
        .unwrap();
        assert_kuhn_tucker(&g, &c, (&lower, &upper), &s);
        assert!(s.working.contains(&Bound::Lower));
        assert!(s.working.contains(&Bound::Upper));
    }

    /// A semidefinite `G` (a pure Laplacian chain: the constant is its null
    /// mode), pushed down everywhere by the linear term except at one end
    /// pulled up: started with every lower bound working, the free set never
    /// holds the whole chain, so every `G_FF` met is definite, and the
    /// answer is a Kuhn-Tucker point.
    #[test]
    fn a_semidefinite_chain_solves_from_its_lower_bounds() {
        let n = 20;
        let mut g = vec![0.0; n * n];
        for i in 0..n - 1 {
            g[i * n + i] += 1.0;
            g[(i + 1) * n + i + 1] += 1.0;
            g[i * n + i + 1] -= 1.0;
            g[(i + 1) * n + i] -= 1.0;
        }
        let mut c = vec![0.05; n];
        c[0] = -0.4;
        let (lower, upper) = (vec![0.0; n], vec![1.0; n]);
        let s = solve(
            (&g, n),
            (&c, &vec![0.0; n]),
            (&lower, &upper),
            (&vec![0.0; n], &vec![Bound::Lower; n]),
            (1e-13, 10 * n),
        )
        .unwrap();
        assert_kuhn_tucker(&g, &c, (&lower, &upper), &s);
        assert!(s.x[0] > 0.0);
        assert_eq!(s.x[n - 1], 0.0);
    }
}
