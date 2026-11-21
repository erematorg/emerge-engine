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
