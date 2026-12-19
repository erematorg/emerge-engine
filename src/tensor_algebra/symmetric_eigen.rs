//! Eigenvalues of a real symmetric matrix, and the nearest symmetric
//! positive semidefinite matrix. The 4x4 forms are test-only, the oracles
//! of `spacetime::solver::implicit_corotated`'s dense direct solve; the
//! definite `n` by `n` form gives a body's modes (`total_lagrangian::
//! modes`).

/// Nearest symmetric positive semidefinite matrix in the Frobenius norm:
/// eigendecompose, clamp every negative eigenvalue to zero, rebuild.
/// Unlike a diagonal shift, it never changes an eigenvalue that was already
/// non-negative.
///
/// Source: Higham 1988, the nearest symmetric positive semidefinite matrix;
/// the same clamping principle as Teran, Sifakis, Irving & Fedkiw 2005.
#[cfg(test)]
pub(crate) fn spd_project_symmetric_4x4(sym: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let (eigenvalues, v) = jacobi_eigen_symmetric_4x4(sym);
    let clamped = eigenvalues.map(|lambda| lambda.max(0.0));
    let mut out = [[0.0f32; 4]; 4];
    for (i, out_row) in out.iter_mut().enumerate() {
        for (j, out_ij) in out_row.iter_mut().enumerate() {
            *out_ij = (0..4).map(|k| v[i][k] * clamped[k] * v[j][k]).sum();
        }
    }
    out
}

/// Cyclic Jacobi eigenvalue algorithm for a real symmetric 4×4 matrix.
/// Returns the eigenvalues and the eigenvector matrix (columns), so that
/// `sym == v * diag(eigenvalues) * v^T`.
///
/// Source: Golub & Van Loan, *Matrix Computations*, 4th ed., section 8.4.3.
#[cfg(test)]
pub(crate) fn jacobi_eigen_symmetric_4x4(mut a: [[f32; 4]; 4]) -> ([f32; 4], [[f32; 4]; 4]) {
    let mut v = [[0.0f32; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _sweep in 0..50 {
        let off: f32 = (0..4)
            .flat_map(|p| ((p + 1)..4).map(move |q| (p, q)))
            .map(|(p, q)| a[p][q] * a[p][q])
            .sum();
        if off < 1.0e-20 {
            break;
        }
        for p in 0..4 {
            for q in (p + 1)..4 {
                let a_pq = a[p][q];
                if a_pq.abs() < 1.0e-12 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a_pq);
                let t = if theta == 0.0 {
                    1.0
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                let tau = s / (1.0 + c);
                let a_pp = a[p][p];
                let a_qq = a[q][q];
                a[p][p] = a_pp - t * a_pq;
                a[q][q] = a_qq + t * a_pq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                let mut updated_p = [0.0f32; 4];
                let mut updated_q = [0.0f32; 4];
                for (i, row) in a.iter().enumerate() {
                    if i != p && i != q {
                        let a_ip = row[p];
                        let a_iq = row[q];
                        updated_p[i] = a_ip - s * (a_iq + tau * a_ip);
                        updated_q[i] = a_iq + s * (a_ip - tau * a_iq);
                    }
                }
                // `a` stays symmetric: each updated off-diagonal entry
                // writes into both its row and its mirrored column.
                for (i, (&up, &uq)) in updated_p.iter().zip(&updated_q).enumerate() {
                    if i != p && i != q {
                        a[i][p] = up;
                        a[p][i] = up;
                        a[i][q] = uq;
                        a[q][i] = uq;
                    }
                }
                for row in v.iter_mut() {
                    let v_ip = row[p];
                    let v_iq = row[q];
                    row[p] = v_ip - s * (v_iq + tau * v_ip);
                    row[q] = v_iq + s * (v_ip - tau * v_iq);
                }
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2], a[3][3]], v)
}

/// Two-sided Jacobi for a real symmetric positive definite `n` by `n`
/// matrix `h` (row-major). Returns the eigenvalues and the eigenvector
/// matrix `v` (row-major, its columns the eigenvectors), `h = v
/// diag(lambda) v^T`.
///
/// Source: Demmel and Veselic, *Jacobi's method is more accurate than QR*,
/// LAPACK Working Note 15 (SIAM J. Matrix Anal. Appl. 13, 1992), Algorithm
/// 3.1: its rotation and its stopping criterion, every pair `|h_ij| /
/// (h_ii h_jj)^(1/2) <= tol`. Read: sections 1 and 3's algorithm; its error
/// analyses are not used here. Rutishauser's rotation, the one of
/// `jacobi_eigen_symmetric_4x4`, in `f64` for any size.
pub(crate) fn jacobi_eigen_symmetric_definite(
    mut h: Vec<f64>,
    n: usize,
    tol: f64,
) -> (Vec<f64>, Vec<f64>) {
    // The eigenvectors are kept as rows (`vt = v^T`), so a rotation updates
    // two contiguous rows instead of two strided columns: the same
    // operations on the same values, transposed back at the end.
    let mut vt = vec![0.0; n * n];
    for i in 0..n {
        vt[i * n + i] = 1.0;
    }
    for _sweep in 0..100 {
        let mut rotated = false;
        for i in 0..n {
            for j in (i + 1)..n {
                let (a, b, c) = (h[i * n + i], h[j * n + j], h[i * n + j]);
                if c.abs() <= tol * (a * b).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (b - a) / (2.0 * c);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let cs = 1.0 / (1.0 + t * t).sqrt();
                let sn = cs * t;
                h[i * n + i] = a - c * t;
                h[j * n + j] = b + c * t;
                h[i * n + j] = 0.0;
                h[j * n + i] = 0.0;
                for k in (0..n).filter(|&k| k != i && k != j) {
                    let tmp = h[i * n + k];
                    h[i * n + k] = cs * tmp - sn * h[j * n + k];
                    h[j * n + k] = sn * tmp + cs * h[j * n + k];
                    h[k * n + i] = h[i * n + k];
                    h[k * n + j] = h[j * n + k];
                }
                let (head, tail) = vt.split_at_mut(j * n);
                let (row_i, row_j) = (&mut head[i * n..(i + 1) * n], &mut tail[..n]);
                for (vi, vj) in row_i.iter_mut().zip(row_j.iter_mut()) {
                    let tmp = *vi;
                    *vi = cs * tmp - sn * *vj;
                    *vj = sn * tmp + cs * *vj;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut v = vec![0.0; n * n];
    for e in 0..n {
        for k in 0..n {
            v[k * n + e] = vt[e * n + k];
        }
    }
    ((0..n).map(|i| h[i * n + i]).collect(), v)
}

/// The paper's `macheps`: the smallest number with `1 + macheps > 1` in
/// `f64` (round to nearest even: `1 + 2^-53` rounds back to 1, one unit
/// more does not).
const MACHEPS: f64 = f64::EPSILON / 2.0 * (1.0 + f64::EPSILON);

/// All eigenvalues and eigenvectors of a real symmetric `n` by `n` matrix
/// `a` (row-major, its lower triangle read): `(lambda, v)`, `lambda`
/// ascending, `v` row-major with the eigenvectors as its columns, `a = v
/// diag(lambda) v^T`; `None` when an eigenvalue needs more than 30
/// iterations (the paper's `fail` exit).
///
/// Householder's reduction to tridiagonal form with the transformation
/// accumulated (`tred2`, Martin, Reinsch and Wilkinson, Numer. Math. 11,
/// 181-195, 1968, sec. 4), then the QL algorithm with shifts on it
/// (`tql2`, Bowdler, Martin, Reinsch and Wilkinson, Numer. Math. 11,
/// 293-306, 1968, sec. 4): the ALGOL procedures transcribed, indices from
/// 0. Adaptations: `tol = eta / macheps` with `eta` the smallest positive
/// normal `f64` (tred2 sec. 3.1); tql2 keeps the vectors as rows, so each
/// rotation updates two contiguous rows (the same operations on the same
/// values, transposed back at the end). About `n^3` operations against
/// Jacobi's several sweeps of `n^3`; eigenvalue errors below `2^-t k s
/// ||T||_2` (`s` the iterations, tql2 sec. 6), the vectors orthonormal to
/// working accuracy.
pub(crate) fn householder_ql_eigen_symmetric(a: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let (mut d, mut e, z) = tred2(a, n);
    let mut zt = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            zt[j * n + i] = z[i * n + j];
        }
    }
    tql2(&mut d, &mut e, &mut zt, n)?;
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            v[i * n + j] = zt[j * n + i];
        }
    }
    Some((d, v))
}

/// `tred2`: `z^T a z` tridiagonal, its diagonal `d`, its sub-diagonal in
/// `e[1..n]` (`e[0] = 0`), `z` the accumulated orthogonal transformation.
fn tred2(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let tol = f64::MIN_POSITIVE / MACHEPS;
    let (mut d, mut e) = (vec![0.0; n], vec![0.0; n]);
    let mut z = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            z[i * n + j] = a[i * n + j];
        }
    }
    for i in (1..n).rev() {
        // The paper's `l = i - 2` (1-based): the row's entries before the
        // sub-diagonal one are `0..i - 1`.
        let mut l = i - 1;
        let mut f = z[i * n + i - 1];
        let mut g: f64 = (0..l).map(|k| z[i * n + k] * z[i * n + k]).sum();
        let mut h = g + f * f;
        if g <= tol {
            e[i] = f;
            h = 0.0;
        } else {
            l += 1;
            g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
            e[i] = g;
            h -= f * g;
            z[i * n + i - 1] = f - g;
            f = 0.0;
            for j in 0..l {
                z[j * n + i] = z[i * n + j] / h;
                // An element of `A u`.
                g = 0.0;
                for k in 0..=j {
                    g += z[j * n + k] * z[i * n + k];
                }
                for k in j + 1..l {
                    g += z[k * n + j] * z[i * n + k];
                }
                // An element of `p`.
                e[j] = g / h;
                f += g * z[j * n + i];
            }
            // `K`, then the reduced `A`.
            let hh = f / (h + h);
            for j in 0..l {
                f = z[i * n + j];
                g = e[j] - hh * f;
                e[j] = g;
                for k in 0..=j {
                    z[j * n + k] -= f * e[k] + g * z[i * n + k];
                }
            }
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    // The transformation matrices accumulated.
    for i in 0..n {
        let l = i;
        if d[i] != 0.0 {
            for j in 0..l {
                let g: f64 = (0..l).map(|k| z[i * n + k] * z[k * n + j]).sum();
                for k in 0..l {
                    z[k * n + j] -= g * z[k * n + i];
                }
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for j in 0..l {
            z[i * n + j] = 0.0;
            z[j * n + i] = 0.0;
        }
    }
    (d, e, z)
}

/// `tql2` on `d` and the sub-diagonal `e[1..n]`, the eigenvectors
/// accumulated on the rows of `zt` (`zt` = the paper's `z` transposed):
/// eigenvalues ascending in `d`, their vectors the rows of `zt`.
fn tql2(d: &mut [f64], e: &mut [f64], zt: &mut [f64], n: usize) -> Option<()> {
    if n == 0 {
        return Some(());
    }
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let (mut b, mut f) = (0.0f64, 0.0f64);
    for l in 0..n {
        let mut j = 0;
        let h = MACHEPS * (d[l].abs() + e[l].abs());
        if b < h {
            b = h;
        }
        // A small sub-diagonal element (`e[n - 1] = 0` ends the search).
        let m = (l..n).find(|&m| e[m].abs() <= b).unwrap_or(n - 1);
        if m != l {
            loop {
                if j == 30 {
                    return None;
                }
                j += 1;
                // The shift.
                let mut p = (d[l + 1] - d[l]) / (2.0 * e[l]);
                let mut r = (p * p + 1.0).sqrt();
                let h = d[l] - e[l] / if p < 0.0 { p - r } else { p + r };
                for di in d.iter_mut().take(n).skip(l) {
                    *di -= h;
                }
                f += h;
                // The QL transformation.
                p = d[m];
                let (mut c, mut s) = (1.0f64, 0.0f64);
                for i in (l..m).rev() {
                    let g = c * e[i];
                    let h = c * p;
                    if p.abs() >= e[i].abs() {
                        c = e[i] / p;
                        r = (c * c + 1.0).sqrt();
                        e[i + 1] = s * p * r;
                        s = c / r;
                        c = 1.0 / r;
                    } else {
                        c = p / e[i];
                        r = (c * c + 1.0).sqrt();
                        e[i + 1] = s * e[i] * r;
                        s = 1.0 / r;
                        c /= r;
                    }
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    // The vectors: rows `i` and `i + 1` of `zt`.
                    let (head, tail) = zt.split_at_mut((i + 1) * n);
                    let (row_i, row_next) = (&mut head[i * n..], &mut tail[..n]);
                    for (zi, zn) in row_i.iter_mut().zip(row_next.iter_mut()) {
                        let h = *zn;
                        *zn = s * *zi + c * h;
                        *zi = c * *zi - s * h;
                    }
                }
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= b {
                    break;
                }
            }
        }
        d[l] += f;
    }
    // Ascending order, vectors with them.
    for i in 0..n {
        let mut k = i;
        let mut p = d[i];
        for (j, &dj) in d.iter().enumerate().skip(i + 1) {
            if dj < p {
                k = j;
                p = dj;
            }
        }
        if k != i {
            d[k] = d[i];
            d[i] = p;
            for c in 0..n {
                zt.swap(i * n + c, k * n + c);
            }
        }
    }
    Some(())
}

#[cfg(all(test, feature = "experimental"))]
mod definite_tests {
    use super::*;

    /// A 3 x 3 definite matrix's eigenpairs: `h v = lambda v`, `v`
    /// orthonormal.
    #[test]
    fn the_jacobi_eigenpairs_satisfy_the_definition() {
        let n = 3;
        let h = vec![4.0, 1.0, 0.5, 1.0, 3.0, 0.25, 0.5, 0.25, 2.0];
        let (lambda, v) = jacobi_eigen_symmetric_definite(h.clone(), n, 1e-15);
        for e in 0..n {
            for i in 0..n {
                let hv: f64 = (0..n).map(|k| h[i * n + k] * v[k * n + e]).sum();
                assert!((hv - lambda[e] * v[i * n + e]).abs() < 1e-13, "pair {e}");
            }
            for f in 0..n {
                let dot: f64 = (0..n).map(|k| v[k * n + e] * v[k * n + f]).sum();
                let expected = if e == f { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-13, "columns {e}, {f}");
            }
        }
    }

    /// The papers' test matrix `A` (tred2 sec. 7, tql2 sec. 7): its
    /// eigenvalues as tql2's Table 1 prints them (KDF 9, 39-bit mantissa,
    /// 12 digits), and `a v = v diag(lambda)` with `v` orthonormal.
    #[test]
    fn the_householder_ql_eigenpairs_match_the_papers_test_matrix() {
        let n = 5;
        let a = vec![
            10.0, 1.0, 2.0, 3.0, 4.0, 1.0, 9.0, -1.0, 2.0, -3.0, 2.0, -1.0, 7.0, 3.0, -5.0, 3.0,
            2.0, 3.0, 12.0, -1.0, 4.0, -3.0, -5.0, -1.0, 15.0,
        ];
        let (lambda, v) = householder_ql_eigen_symmetric(&a, n).expect("converges");
        let table = [
            1.655_266_207_92,
            6.994_837_830_61,
            9.365_554_920_14,
            15.808_920_764_4,
            19.175_420_277_3,
        ];
        for (l, t) in lambda.iter().zip(table) {
            assert!((l - t).abs() < 1e-9 * t, "{l} against {t}");
        }
        for e in 0..n {
            for i in 0..n {
                let av: f64 = (0..n).map(|k| a[i * n + k] * v[k * n + e]).sum();
                assert!((av - lambda[e] * v[i * n + e]).abs() < 1e-13, "pair {e}");
            }
            for f in 0..n {
                let dot: f64 = (0..n).map(|k| v[k * n + e] * v[k * n + f]).sum();
                let expected = if e == f { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-14, "columns {e}, {f}");
            }
        }
    }
}
