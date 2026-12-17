//! The linear solvers the step uses: conjugate gradients for the mass and
//! restarted GMRES for Newton's corrections.

use super::*;

/// Jacobi-preconditioned conjugate gradient on the active entries, to a
/// relative residual of 1e-13 (the mass conditioning test's inverse
/// iteration).
#[cfg(all(test, feature = "experimental"))]
pub(crate) fn conjugate_gradient(
    apply: &dyn Fn(&[f64]) -> Vec<f64>,
    b: &[f64],
    diag: &[f64],
    active: &[bool],
) -> Vec<f64> {
    let inv: Vec<f64> = (0..b.len())
        .map(|k| {
            if active[k] && diag[k] > 0.0 {
                1.0 / diag[k]
            } else {
                0.0
            }
        })
        .collect();
    let jacobi = |r: &[f64]| r.iter().zip(&inv).map(|(a, b)| a * b).collect();
    preconditioned_cg(apply, b, &jacobi, active)
}

/// Conjugate gradient on the active entries with the preconditioner
/// `precondition`, to a relative residual of 1e-13.
pub(crate) fn preconditioned_cg(
    apply: Operator<'_>,
    b: &[f64],
    precondition: Operator<'_>,
    active: &[bool],
) -> Vec<f64> {
    let n = b.len();
    let masked = |y: Vec<f64>| -> Vec<f64> {
        y.into_iter()
            .zip(active)
            .map(|(e, &on)| if on { e } else { 0.0 })
            .collect()
    };
    let mut x = masked(precondition(b));
    let ax = apply(&x);
    let mut r: Vec<f64> = (0..n).map(|k| b[k] - ax[k]).collect();
    let mut z = masked(precondition(&r));
    let mut p = z.clone();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let norm_b = dot(b, b).sqrt().max(f64::MIN_POSITIVE);
    let mut rz = dot(&r, &z);
    for _ in 0..10 * n.max(1) {
        // KNOWN-LIMIT[DISCRETIZATION/OPEN-GAP]: the relative residual 1e-13
        // is not sourced. Removal criterion: a sourced or derived stopping
        // rule (the mass's conditioning times eps) with the counts identical
        // or explained.
        if dot(&r, &r).sqrt() <= 1e-13 * norm_b {
            break;
        }
        let ap = apply(&p);
        let pap = dot(&p, &ap);
        if pap <= 0.0 {
            break;
        }
        let alpha = rz / pap;
        for k in 0..n {
            x[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
        }
        z = masked(precondition(&r));
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        rz = rz_new;
        for k in 0..n {
            p[k] = z[k] + beta * p[k];
        }
    }
    x
}

/// Whether GMRES ends a cycle with one more preconditioner solve, `M^-1 V
/// y` (`gmres_reporting`): off; on in test builds with
/// `EMERGE_PROBE_GMRES_END_SOLVE`, for comparison.
#[cfg(all(test, feature = "experimental"))]
fn end_by_solve() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("EMERGE_PROBE_GMRES_END_SOLVE").is_some())
}

#[cfg(not(all(test, feature = "experimental")))]
fn end_by_solve() -> bool {
    false
}

/// A linear map on the unknowns.
pub(crate) type Operator<'a> = &'a dyn Fn(&[f64]) -> Vec<f64>;

/// Restarted GMRES with right preconditioning on the active entries, from
/// the iterate `start` (zero for `None`); returns the step and the
/// iterations spent. The stopping test is
/// absolute in `b`, `|b - A x| <= tolerance |b|`, so the answer meets the
/// same tolerance from any start: a start near the solution only saves
/// iterations. Its inactive entries are dropped, and a start whose
/// residual is no smaller than zero's (`|b|`) is dropped for zero: a stale
/// start would cost iterations (measured: a bounce's responses, started
/// from those of its previous impact, took 5 times the products).
pub(crate) fn gmres_from(
    apply: Operator<'_>,
    b: &[f64],
    start: Option<&[f64]>,
    (precondition, active): (Operator<'_>, &[bool]),
    tolerance: f64,
    settings: &ConservingSettings,
) -> (Vec<f64>, u32) {
    let (x, iterations, _) =
        gmres_reporting(apply, b, start, (precondition, active), tolerance, settings);
    (x, iterations)
}

/// `gmres_from`, also returning the residual norm `|b - A x|` it stopped on
/// when it met the tolerance (the explicit residual at a restart's start, or
/// the Givens recurrence's `|g|` at a cycle's end), `None` when it ran out of
/// iterations. The same iterates and the same answer as `gmres_from`.
pub(crate) fn gmres_reporting(
    apply: Operator<'_>,
    b: &[f64],
    start: Option<&[f64]>,
    (precondition, active): (Operator<'_>, &[bool]),
    tolerance: f64,
    settings: &ConservingSettings,
) -> (Vec<f64>, u32, Option<f64>) {
    let n = b.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let norm_b = dot(b, b).sqrt();
    let mut x = match start {
        Some(s) => s
            .iter()
            .zip(active)
            .map(|(&e, &on)| if on { e } else { 0.0 })
            .collect(),
        None => vec![0.0; n],
    };
    let mut iterations = 0u32;
    if norm_b == 0.0 {
        return (vec![0.0; n], 0, Some(0.0));
    }
    let m = settings.gmres_restart;
    let mut first = start.is_some();
    while iterations < settings.max_gmres {
        let ax = apply(&x);
        let mut r: Vec<f64> = (0..n)
            .map(|k| if active[k] { b[k] - ax[k] } else { 0.0 })
            .collect();
        let mut beta = dot(&r, &r).sqrt();
        if std::mem::take(&mut first) && beta >= norm_b {
            x.iter_mut().for_each(|e| *e = 0.0);
            r = (0..n).map(|k| if active[k] { b[k] } else { 0.0 }).collect();
            beta = dot(&r, &r).sqrt();
        }
        if beta <= tolerance * norm_b {
            return (x, iterations, Some(beta));
        }
        let mut basis: Vec<Vec<f64>> = vec![r.iter().map(|e| e / beta).collect()];
        // The Hessenberg matrix by columns, each grown as it is formed
        // (column `col` holds rows `0..=col + 1`): only the columns a cycle
        // uses are allocated.
        let mut hess: Vec<Vec<f64>> = Vec::with_capacity(m);
        let (mut cs, mut sn) = (vec![0.0; m], vec![0.0; m]);
        let mut g = vec![0.0; m + 1];
        g[0] = beta;
        let mut used = 0;
        // Each preconditioned basis vector `M^-1 v_col`, kept for the end.
        let mut preconditioned: Vec<Vec<f64>> = Vec::with_capacity(m);
        for col in 0..m {
            iterations += 1;
            let z = precondition(&basis[col]);
            let mut w = apply(&z);
            preconditioned.push(z);
            for (k, value) in w.iter_mut().enumerate() {
                if !active[k] {
                    *value = 0.0;
                }
            }
            let mut h = Vec::with_capacity(col + 2);
            for q in &basis {
                let hval = dot(&w, q);
                h.push(hval);
                for k in 0..n {
                    w[k] -= hval * q[k];
                }
            }
            let wn = dot(&w, &w).sqrt();
            h.push(wn);
            for row in 0..col {
                let temp = cs[row] * h[row] + sn[row] * h[row + 1];
                h[row + 1] = -sn[row] * h[row] + cs[row] * h[row + 1];
                h[row] = temp;
            }
            let denom = (h[col].powi(2) + h[col + 1].powi(2)).sqrt();
            if denom == 0.0 {
                hess.push(h);
                used = col;
                break;
            }
            cs[col] = h[col] / denom;
            sn[col] = h[col + 1] / denom;
            h[col] = denom;
            h[col + 1] = 0.0;
            hess.push(h);
            g[col + 1] = -sn[col] * g[col];
            g[col] *= cs[col];
            used = col + 1;
            if g[col + 1].abs() <= tolerance * norm_b || wn == 0.0 {
                break;
            }
            basis.push(w.iter().map(|e| e / wn).collect());
        }
        // Back substitution for the coefficients, then `x += Z y` from the
        // kept `z_c = M^-1 v_c`: Saad, Iterative Methods for Sparse Linear
        // Systems, 2nd ed., 2003, sec. 9.4.1. His right-preconditioned GMRES
        // (Alg. 9.5, line 11) forms `x0 + M^-1 V y`, one more preconditioner
        // solve; FGMRES (Alg. 9.6, line 12) keeps the `z_j` and forms `x0 + Z
        // y`, equivalent in exact arithmetic when `M` is the same at every
        // step, as here. The last digits move. In test builds
        // `EMERGE_PROBE_GMRES_END_SOLVE` forms `M^-1 V y`, for comparison.
        let mut y = vec![0.0; used];
        for row in (0..used).rev() {
            let mut sum = g[row];
            for c in row + 1..used {
                sum -= hess[c][row] * y[c];
            }
            y[row] = sum / hess[row][row];
        }
        if end_by_solve() {
            let mut combination = vec![0.0; n];
            for (c, coef) in y.iter().enumerate() {
                for k in 0..n {
                    combination[k] += coef * basis[c][k];
                }
            }
            for (xk, zk) in x.iter_mut().zip(precondition(&combination)) {
                *xk += zk;
            }
        } else {
            for (coef, z) in y.iter().zip(&preconditioned) {
                for (xk, zk) in x.iter_mut().zip(z) {
                    *xk += coef * zk;
                }
            }
        }
        if g[used].abs() <= tolerance * norm_b {
            return (x, iterations, Some(g[used].abs()));
        }
    }
    (x, iterations, None)
}
