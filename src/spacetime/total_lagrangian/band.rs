//! A banded matrix and its Cholesky factor: the preconditioner the step's
//! linear solves lean on; and a general banded matrix with its pivoted LU
//! factor, for the exact Jacobian.

/// A symmetric positive definite matrix in band form, factored `L L^T`
/// in place (Cholesky), its unknowns renumbered by `order` to keep the
/// band narrow. A non-positive pivot is lifted to a small positive one, so
/// the factor stays usable as a preconditioner.
#[derive(Clone)]
pub(crate) struct Band {
    pub(crate) n: usize,
    pub(crate) width: usize,
    /// `L(i, j)` for `i - width <= j <= i`, row by row.
    pub(crate) data: Vec<f64>,
    /// The band's position of each unknown.
    pub(crate) order: Vec<usize>,
    /// `L(k, i)` for `i < k <= i + width`, row `i` by row: the factor's
    /// columns copied contiguous by `factor`, so the backward sweep reads
    /// memory in order. The same values, products and sums as reading `L`
    /// down its columns.
    pub(crate) upper: Vec<f64>,
}

impl Band {
    /// Whether two factors are the same numbers, bit for bit.
    pub(crate) fn same_bits(&self, other: &Band) -> bool {
        let bits = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        self.n == other.n
            && self.width == other.width
            && self.order == other.order
            && bits(&self.data, &other.data)
            && bits(&self.upper, &other.upper)
    }

    /// Adds `value` at the unknowns `(k, m)`, kept on the lower triangle.
    pub(crate) fn add(&mut self, k: usize, m: usize, value: f64) {
        let (i, j) = (self.order[k], self.order[m]);
        if i >= j {
            let slot = self.at(i, j);
            self.data[slot] += value;
        }
    }

    /// Whether `add` keeps the entry of the unknowns `(k, m)`: the lower
    /// triangle in the band's order, the upper one being its mirror.
    pub(crate) fn keeps(&self, k: usize, m: usize) -> bool {
        self.order[k] >= self.order[m]
    }

    /// Whether the band holds the entry of the unknowns `(k, m)`.
    pub(crate) fn holds(&self, k: usize, m: usize) -> bool {
        self.order[k].abs_diff(self.order[m]) <= self.width
    }

    pub(crate) fn at(&self, i: usize, j: usize) -> usize {
        i * (self.width + 1) + (j + self.width - i)
    }

    pub(crate) fn factor(&mut self) {
        let w = self.width;
        for i in 0..self.n {
            let lo = i.saturating_sub(w);
            for j in lo..=i {
                let mut sum = self.data[self.at(i, j)];
                // `L(i, k)` and `L(j, k)` for `k` from `first` to `j - 1`:
                // contiguous in both rows, subtracted in increasing `k`.
                let first = lo.max(j.saturating_sub(w));
                let len = j - first;
                let (a, b) = (self.at(i, first), self.at(j, first));
                for (x, y) in self.data[a..a + len].iter().zip(&self.data[b..b + len]) {
                    sum -= x * y;
                }
                let slot = self.at(i, j);
                if i == j {
                    let floor = 1e-12 * self.data[slot].abs().max(f64::MIN_POSITIVE);
                    #[cfg(all(test, feature = "experimental"))]
                    if sum < floor {
                        super::hooks::add_lifted_pivot();
                    }
                    self.data[slot] = sum.max(floor).sqrt();
                } else {
                    self.data[slot] = sum / self.data[self.at(j, j)];
                }
            }
        }
        let mut upper = vec![0.0; self.n * w];
        for i in 0..self.n {
            let hi = (i + w + 1).min(self.n);
            for k in i + 1..hi {
                upper[i * w + (k - i - 1)] = self.data[self.at(k, i)];
            }
        }
        self.upper = upper;
    }

    pub(crate) fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let (n, w) = (self.n, self.width);
        let mut y = vec![0.0; n];
        for (k, &value) in rhs.iter().enumerate() {
            y[self.order[k]] = value;
        }
        for i in 0..n {
            let lo = i.saturating_sub(w);
            let start = self.at(i, lo);
            let row = &self.data[start..start + (i - lo)];
            let sum: f64 = row.iter().zip(&y[lo..i]).map(|(l, e)| l * e).sum();
            y[i] = (y[i] - sum) / self.data[self.at(i, i)];
        }
        for i in (0..n).rev() {
            let hi = (i + w + 1).min(n);
            let column = &self.upper[i * w..i * w + (hi - i - 1)];
            let sum: f64 = column.iter().zip(&y[i + 1..hi]).map(|(l, e)| l * e).sum();
            y[i] = (y[i] - sum) / self.data[self.at(i, i)];
        }
        (0..n).map(|k| y[self.order[k]]).collect()
    }
}

/// A general (not symmetric) banded matrix and its LU factor with partial
/// pivoting: the exact Jacobian the step's linear solves can lean on (the
/// midpoint Jacobian is not symmetric: the discrete gradient's quotient,
/// the dashpot and the relaxation branches; and it need not be dominated by
/// its diagonal, the quadratic B-splines' mass row keeping 0.55^2 = 0.30 of
/// its sum there).
///
/// Source: LAPACK 3.2, `DGBTF2` (the factor) and `DGBTRS` (the solve), read
/// in full: Gaussian elimination with partial pivoting by row interchanges,
/// in their band storage. Column `j` of `A` is held at `AB[kv + i - j, j]`
/// for `j - ku <= i <= j + kl`, `kv = kl + ku` superdiagonals in `U` to
/// allow the interchanges' fill; at step `j` the pivot is the largest
/// entry of the column's `kl + 1` candidates (`IDAMAX`, the first largest),
/// the rows are swapped over columns `j ..= ju`, the multipliers scaled
/// and the trailing band updated. The solve applies the interchanges and
/// multipliers forward, then `U` backward (`DTBSV`, `kl + ku`
/// superdiagonals). Here `kl = ku = width`, indices from 0, unknowns
/// renumbered by `order`.
///
/// Adaptation, declared: an exactly zero pivot stops the factorisation
/// (`factor` returns false), where `DGBTF2` records it and goes on; the
/// caller then keeps its other preconditioner.
///
/// The solve skips each column's stored entries that the factor left
/// exactly zero beyond its last nonzero one (`lower`, `upper`): the
/// interchanges' fill rows are zero where no interchange reached them, so a
/// column without one uses `width` superdiagonals instead of `2 width`. A
/// skipped term is `b_i - l * 0`, which leaves `b_i` as it is (all but a
/// negative zero `b_i`, which the state hash would show).
#[derive(Clone)]
pub(crate) struct BandLu {
    pub(crate) n: usize,
    pub(crate) width: usize,
    /// `AB`, column-major, `3 width + 1` entries a column.
    data: Vec<f64>,
    /// `IPIV`: at step `j`, row `j` was interchanged with row `pivots[j]`.
    pivots: Vec<usize>,
    /// The band's position of each unknown.
    order: Vec<usize>,
    /// Per column, how many multipliers below the diagonal reach a nonzero
    /// one (the rest are exactly zero), set by `factor`.
    lower: Vec<usize>,
    /// Per column, how many superdiagonals of `U` reach a nonzero entry
    /// (the ones above are exactly zero), set by `factor`.
    upper: Vec<usize>,
}

impl BandLu {
    /// The zero matrix on `n` unknowns in the band positions `order`.
    pub(crate) fn new(n: usize, width: usize, order: Vec<usize>) -> Self {
        Self {
            n,
            width,
            data: vec![0.0; n * (3 * width + 1)],
            pivots: (0..n).collect(),
            order,
            lower: vec![width; n],
            upper: vec![2 * width; n],
        }
    }

    /// The storage of `A(i, j)` in band positions (`AB[kv + i - j, j]`).
    fn at(&self, i: usize, j: usize) -> usize {
        let (kv, rows) = (2 * self.width, 3 * self.width + 1);
        (kv + i - j) + j * rows
    }

    /// Adds `value` at the unknowns `(k, m)` (row `k`, column `m`), which
    /// the band must hold.
    pub(crate) fn add(&mut self, k: usize, m: usize, value: f64) {
        let (i, j) = (self.order[k], self.order[m]);
        debug_assert!(i.abs_diff(j) <= self.width, "outside the band");
        let s = self.at(i, j);
        self.data[s] += value;
    }

    /// `P A = L U` in place (`DGBTF2`); false at an exactly zero pivot.
    pub(crate) fn factor(&mut self) -> bool {
        let (n, kl, ku) = (self.n, self.width, self.width);
        let mut ju = 0;
        for j in 0..n {
            let km = kl.min(n - 1 - j);
            // The first largest of the column's candidates (`IDAMAX`).
            let mut jp = 0;
            for t in 1..=km {
                if self.data[self.at(j + t, j)].abs() > self.data[self.at(j + jp, j)].abs() {
                    jp = t;
                }
            }
            self.pivots[j] = j + jp;
            if self.data[self.at(j + jp, j)] == 0.0 {
                return false;
            }
            ju = ju.max((j + ku + jp).min(n - 1));
            if jp != 0 {
                for c in j..=ju {
                    let (a, b) = (self.at(j + jp, c), self.at(j, c));
                    self.data.swap(a, b);
                }
            }
            if km > 0 {
                let pivot = self.data[self.at(j, j)];
                // `A(j + t, j)` for `t` from 1 to `km`, contiguous (`at`).
                let first = self.at(j + 1, j);
                for value in &mut self.data[first..first + km] {
                    *value /= pivot;
                }
                // Column `j`'s multipliers `L(j + t, j)` and each later
                // column's `A(j + t, c)` are contiguous in `t` in this storage
                // (`at`): zipped slices, the same product and difference on
                // each entry as indexed one by one.
                let rows = 3 * kl + 1;
                for c in j + 1..=ju {
                    let top = self.data[self.at(j, c)];
                    if top == 0.0 {
                        continue;
                    }
                    let target = self.at(j + 1, c);
                    let (head, tail) = self.data.split_at_mut(c * rows);
                    let multipliers = &head[first..first + km];
                    let column = &mut tail[target - c * rows..target - c * rows + km];
                    for (value, &multiplier) in column.iter_mut().zip(multipliers) {
                        *value -= multiplier * top;
                    }
                }
            }
        }
        let (kv, rows) = (2 * kl, 3 * kl + 1);
        for j in 0..n {
            let column = &self.data[j * rows..(j + 1) * rows];
            let below = &column[kv + 1..kv + 1 + kl.min(n - 1 - j)];
            self.lower[j] = below.iter().rposition(|&e| e != 0.0).map_or(0, |t| t + 1);
            let above = &column[kv - kv.min(j)..kv];
            self.upper[j] = above
                .iter()
                .position(|&e| e != 0.0)
                .map_or(0, |t| above.len() - t);
        }
        true
    }

    /// `A^-1 rhs` from the factor (`DGBTRS`, no transpose).
    pub(crate) fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let (n, kl, kv) = (self.n, self.width, 2 * self.width);
        let mut b = vec![0.0; n];
        for (k, &value) in rhs.iter().enumerate() {
            b[self.order[k]] = value;
        }
        let rows = 3 * self.width + 1;
        for j in 0..n.saturating_sub(1) {
            let lm = kl.min(n - 1 - j).min(self.lower[j]);
            b.swap(j, self.pivots[j]);
            let top = b[j];
            // The column's multipliers `L(j + t, j)`, contiguous from slot
            // `kv + 1` (`self.at(j + t, j)`).
            let multipliers = &self.data[j * rows + kv + 1..j * rows + kv + 1 + lm];
            for (value, &l) in b[j + 1..=j + lm].iter_mut().zip(multipliers) {
                *value -= l * top;
            }
        }
        // `U x = b` by columns (`DTBSV`, upper, no transpose, unit stride:
        // `X(J) = X(J) / A(KPLUS1, J)`, then `X(I) -= TEMP A(L + I, J)` for
        // `I` from `J - 1` down to `J - K`), each column read contiguously
        // in this storage; by rows, every entry was `3 w + 1` slots from the
        // last (measured: a solve 13 times the approximate band's).
        for j in (0..n).rev() {
            let column = &self.data[j * rows..(j + 1) * rows];
            b[j] /= column[kv];
            let temp = b[j];
            // Each `X(I)` takes one product per column: the order over `I`
            // changes no sum, so slices zipped (no bounds checks) give the
            // same numbers as `DTBSV`'s descending loop.
            let lo = j.saturating_sub(kv.min(self.upper[j]));
            for (value, &u) in b[lo..j].iter_mut().zip(&column[kv + lo - j..kv]) {
                *value -= temp * u;
            }
        }
        (0..rhs.len()).map(|k| b[self.order[k]]).collect()
    }
}

#[cfg(test)]
mod band_lu_tests {
    use super::*;

    /// `x` from `A x` on banded matrices that need the interchanges: one
    /// nonsymmetric with a weak diagonal (smaller than its row's other
    /// entries, so no row is dominated by it), and one whose first pivot
    /// is zero, on unknowns numbered apart from their band positions.
    #[test]
    fn the_pivoted_band_lu_solves_what_needs_interchanges() {
        let (n, w) = (40, 5);
        let order: Vec<usize> = (0..n).map(|k| (k * 7) % n).collect();
        let mut position = vec![0; n];
        for (k, &i) in order.iter().enumerate() {
            position[i] = k;
        }
        let weak = |i: usize, j: usize| -> f64 {
            if i.abs_diff(j) > w {
                0.0
            } else if i == j {
                0.3 + 0.1 * (i as f64 * 0.3).sin()
            } else {
                ((i * 13 + j * 5) as f64 * 0.71).cos() * if j > i { 1.3 } else { 0.7 }
            }
        };
        let zero_first =
            |i: usize, j: usize| -> f64 { if i == 0 && j == 0 { 0.0 } else { weak(i, j) } };
        for entry in [&weak as &dyn Fn(usize, usize) -> f64, &zero_first] {
            let mut band = BandLu::new(n, w, order.clone());
            for i in 0..n {
                for j in 0..n {
                    let value = entry(i, j);
                    if value != 0.0 {
                        band.add(position[i], position[j], value);
                    }
                }
            }
            let x: Vec<f64> = (0..n).map(|k| (k as f64 * 0.37).sin() + 0.5).collect();
            let b: Vec<f64> = (0..n)
                .map(|k| (0..n).map(|m| entry(order[k], order[m]) * x[m]).sum())
                .collect();
            assert!(band.factor());
            let solved = band.solve(&b);
            let gap = solved
                .iter()
                .zip(&x)
                .fold(0.0f64, |a, (s, t)| a.max((s - t).abs()));
            assert!(gap <= 1e-11, "gap {gap:e}");
        }
    }

    /// A singular matrix (a zero column) refuses the factor.
    #[test]
    fn a_zero_column_refuses_the_factor() {
        let mut band = BandLu::new(2, 1, vec![0, 1]);
        band.add(0, 1, 1.0);
        band.add(1, 1, 1.0);
        assert!(!band.factor());
    }
}
