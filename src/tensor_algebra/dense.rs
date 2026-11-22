//! Small dense real matrices, row-major: what the modal solves and the
//! matrix exponential share.

use rayon::prelude::*;

/// The size from which a product's entries are formed in parallel: a
/// scheduling choice only, each entry being the same sum in the same order
/// either way.
pub(crate) const PARALLEL_FROM: usize = 64;

/// `a b` for row-major `n` by `n` matrices. Each entry is `sum_e a_ie
/// b_ej`, `e` ascending; `b` is read through its transpose (contiguous), and
/// from `PARALLEL_FROM` on the entries are formed in parallel: the same bits.
pub(crate) fn product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    if n < PARALLEL_FROM {
        return (0..n * n)
            .map(|ij| (0..n).map(|e| a[ij / n * n + e] * b[e * n + ij % n]).sum())
            .collect();
    }
    let bt: Vec<f64> = (0..n * n).map(|je| b[je % n * n + je / n]).collect();
    (0..n * n)
        .into_par_iter()
        .map(|ij| {
            let (row, column) = (
                &a[ij / n * n..ij / n * n + n],
                &bt[ij % n * n..ij % n * n + n],
            );
            row.iter().zip(column).map(|(x, y)| x * y).sum()
        })
        .collect()
}

/// The lower Cholesky factor of a row-major `n x n` symmetric matrix, or
/// `None` at a pivot that is not positive (the matrix not numerically
/// definite). Test builds only until the step's damage problem uses it
/// (`spacetime::total_lagrangian::active_set`).
#[cfg(test)]
pub(crate) fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = a[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            l[i * n + j] = if i == j {
                if s <= 0.0 {
                    return None;
                }
                s.sqrt()
            } else {
                s / l[j * n + j]
            };
        }
    }
    Some(l)
}

/// `A^-1 b` from `cholesky(A)`: forward, then back substitution.
#[cfg(test)]
pub(crate) fn cholesky_solve(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut y = b.to_vec();
    for i in 0..n {
        y[i] = (y[i] - (0..i).map(|k| l[i * n + k] * y[k]).sum::<f64>()) / l[i * n + i];
    }
    for i in (0..n).rev() {
        y[i] = (y[i] - (i + 1..n).map(|k| l[k * n + i] * y[k]).sum::<f64>()) / l[i * n + i];
    }
    y
}
