//! The phase-field damage's step on the total Lagrangian grid: the crack
//! law (`matter::materials::solid::phase_field`) discretised on the first
//! lattice, its problem posed at the step's midpoint and solved by the
//! active-set method (`active_set`).
//!
//! The damage is a nodal field on the first lattice's faces, with the plain
//! quadratic B-splines (no extension: `Grid::visit_stacked`), on every face
//! a particle with volume reaches: `d_p = sum_I N_I(X_p) d_I` with its
//! reference gradient. Walls hold velocities, not damage: every such face
//! is free here. The plain basis is nonnegative and sums to 1, so a bound
//! on the nodes holds at every point of the body, which the extended
//! basis's extrapolation weights (some negative) would not give.
//!
//! The problem of one step, at fixed end strain (each particle's driving
//! energy `Psi_p`, the tension part's trapezoid mean with the branches'
//! released part, given by the caller): minimise over the midpoint damage
//! `d_bar`
//!
//! `F(d_bar) = sum_p V_p [omega(d_bar_p) Psi_p + Gc gamma(d_bar_p, grad
//! d_bar_p)]`, `omega(d) = (1 - d)^2`, `gamma = d^2 / (2 l0) + l0/2 |grad
//! d|^2`,
//!
//! subject to `d0_I <= d_bar_I <= (1 + d0_I) / 2` on every node, then `d1 =
//! 2 d_bar - d0`. With the nonnegative partition of unity these bounds give
//! `d_h(X, t1) >= d_h(X, t0)` (irreversibility) and `d_h(X, t1) <= 1` at
//! every point `X`, not only at the particles (the convex hull: `d_h(X)` is
//! a convex combination of the coefficients). Particle rows, `N_p^T d_bar`
//! at least `d0_p` (more rows than nodes), were tried first on the extended
//! basis and made the active set numerically dependent (measured: a working
//! set of 45 rows on 117 nodes, its Schur complement indefinite).
//!
//! Adaptation, declared: the bounds act on the coefficients, which is
//! stricter than the continuum's irreversibility (a field can rise at every
//! point while one coefficient falls), an inner approximation of its
//! admissible set. It binds wrongly only where the increment's profile is
//! sharper than the splines resolve (a crack's centre, a tip's front), so
//! its bias is a resolution effect: in a 1D check (quadratic B-splines, a
//! drive moving along a bar over 40 steps) the crack energy fell short of
//! the particle rows' by 2.5e-3 at `h = l0/2`, 6.9e-4 at `l0/4` and -6e-5
//! at `l0/8`, below the field's own cell error over that range (0.65 %).
//!
//! Derivation (reviewed before code): `omega` and `gamma` are quadratic, so
//! `F`'s gradient at the midpoint is the discrete gradient of the step, and
//! at the Kuhn-Tucker point the crack energy's change equals the energy the
//! degradation releases, `E_f(d1) - E_f(d0) = sum_p V_p [omega(d0_p) -
//! omega(d1_p)] Psi_p`, exactly: a lower bound's multiplier vanishes where
//! `d_bar_I > d0_I`, and where it does not, `d1_I - d0_I = 2 (d_bar_I -
//! d0_I) = 0`. Stationarity at the end damage instead (backward Euler in
//! `d`) leaves a defect first order in the change. A node already broken
//! (`d0_I = 1`, both bounds equal) is fixed and leaves the unknowns.
//!
//! An active upper bound is reported (`Damaged::bound_active`): its
//! multiplier is energy the step would lose, so the caller refuses the try
//! and cuts the step, which removes the overshoot as the step shrinks.
//!
//! The quadrature: the value terms (`omega Psi` and `Gc d^2 / (2 l0)`) at
//! the particles, where the step reads them, and the gradient term `Gc
//! l0/2 |grad d|^2` integrated over each particle's reference domain, the
//! square of area `V_p` centred on it, by a 3 x 3 Gauss rule on each piece
//! the knot lines cut it into (on one knot span `d` is biquadratic, so
//! `|grad d|^2` has degree at most 4 per axis and the rule, exact to degree
//! 5, is exact). The one-point rule at the particles left the Hessian
//! singular at a sparse edge (measured: a lone corner particle seeing three
//! nodes of a row gives two conditions on them), a mode with real gradient
//! energy that the point missed. With the gradient term exact, `H` is
//! definite with no threshold: zero gradient energy makes the field
//! constant on each connected part of the body, zero values at its
//! particles make it zero there, and the B-splines' local linear
//! independence on each knot cell makes every coefficient zero. The crack
//! energy `E_f` uses the same quadrature, so the identity below holds.
//!
//! `F` is `1/2 d^T H d + c^T d + const` with `H = sum_p V_p (2 Psi_p + Gc /
//! l0) N_p N_p^T + Gc l0 L`, `L = sum_q w_q grad N(X_q) grad N(X_q)^T` over
//! the domains' points (assembled once per body: it depends on neither the
//! drive nor the damage), and `c = -sum_p V_p 2 Psi_p N_p`, the fixed
//! nodes' couplings moved into `c`.

use super::active_set::{self, Failed, Row, Solved};
use super::*;
use crate::tensor_algebra::quadrature::gauss_legendre;

/// The crack's measured constants: the critical energy release rate `Gc`,
/// J/m^2, and the width parameter `l0`, m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Crack {
    pub(crate) gc: f64,
    pub(crate) l0: f64,
}

/// The damage a body carries across steps: its nodal field at the last
/// kept step's end, the nodes it lives on (built once from the reference
/// grid, shared between tries) and the crack's constants. Carried in the
/// step's cache, so a try copies it and a kept step commits it.
#[derive(Clone)]
pub(crate) struct DamageField {
    pub(crate) d0: Vec<f64>,
    pub(crate) nodes: std::sync::Arc<Nodes>,
    pub(crate) crack: Crack,
}

impl DamageField {
    /// An intact body's field (`d = 0`) on the nodes of particles at
    /// reference positions `x` with reference volumes `volume`.
    pub(crate) fn intact(grid: &Grid, x: &[DVec2], volume: &[f64], crack: Crack) -> Self {
        let nodes = Nodes::of(grid, x, volume);
        Self {
            d0: vec![0.0; nodes.len()],
            nodes: std::sync::Arc::new(nodes),
            crack,
        }
    }
}

/// The damage field's nodes: the first lattice's faces some particle with
/// volume, or a point of its domain, reaches, numbered compactly; each
/// particle's domain points; and the gradient term's matrix `L`.
pub(crate) struct Nodes {
    /// The stacked face of each node.
    pub(crate) face: Vec<usize>,
    /// The node of each face of the first lattice, `usize::MAX` for none.
    local: Vec<usize>,
    /// Per particle, its domain's quadrature points and weights (areas).
    points: Vec<Vec<(DVec2, f64)>>,
    /// `L`, row-major over the nodes.
    pub(crate) laplacian: Vec<f64>,
    /// How many domains a knot line cuts (each piece integrated alone).
    pub(crate) straddling: usize,
    /// Per node, whether some particle's centre reaches it (`N_I(X_p) >
    /// 0`); a node only domain points reach is seen by no particle's value.
    pub(crate) centred: Vec<bool>,
}

/// The first lattice's faces a point `q` reaches with its weight and
/// weight gradient (`Grid::visit_stacked`'s plain B-splines at any point).
fn point_weights(grid: &Grid, q: DVec2) -> Vec<(usize, f64, DVec2)> {
    let l = grid.lattices[0];
    let (bx, wx, dx) = axis(q.x, l.offset.x, grid.cell);
    let (by, wy, dy) = axis(q.y, l.offset.y, grid.cell);
    let mut out = Vec::with_capacity(9);
    for (ia, (&wxa, &dxa)) in wx.iter().zip(&dx).enumerate() {
        let i = bx + ia as i64;
        if i < 0 || i as usize >= l.ni {
            continue;
        }
        for (jb, (&wyb, &dyb)) in wy.iter().zip(&dy).enumerate() {
            let j = by + jb as i64;
            if j < 0 || j as usize >= l.nj {
                continue;
            }
            let k = l.start + i as usize + l.ni * j as usize;
            out.push((k, wxa * wyb, DVec2::new(dxa * wyb, wxa * dyb)));
        }
    }
    out
}

/// The 3-point Gauss rule on a particle's domain along one axis, centre
/// `centre` and half side `half` (metres), cut at the knot lines inside it,
/// as `(coordinate, weight)` in metres, and whether a line cut it. The cut
/// is found in the knots' own coordinates, cell units on the lattice (`s =
/// x / h - offset`, the grid's own `h`), where the knots are the exact
/// half-integers `k + 1/2` (the quadratic B-splines' knots sit midway
/// between nodes): a domain whose edge lies on a knot line in exact
/// geometry (the centred spawn lattice's quarter cells) is then not cut by
/// it. Its edges carry only the rounding of forming them, `s = x / h -+
/// half / h`, at most about `2 eps (|s| + 1)` (a division, a subtraction
/// and the half side's own); a line within twice that of an edge is that
/// edge. Every other cut is kept, however thin, so the rule stays exact.
fn cut_rule(centre: f64, half: f64, h: f64, offset: f64) -> (Vec<(f64, f64)>, bool) {
    let (nodes, weights) = gauss_legendre(3);
    let (middle, reach) = (centre / h - offset, half / h);
    let (lo, hi) = (middle - reach, middle + reach);
    let touch = 4.0 * f64::EPSILON * (middle.abs() + 1.0);
    let mut breaks = vec![lo];
    let mut k = (lo - 0.5).floor() as i64;
    while k as f64 + 0.5 < hi - touch {
        let knot = k as f64 + 0.5;
        if knot > lo + touch {
            breaks.push(knot);
        }
        k += 1;
    }
    breaks.push(hi);
    let cut = breaks.len() > 2;
    let mut rule = Vec::new();
    for pair in breaks.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        for (t, w) in nodes.iter().zip(&weights) {
            rule.push(((a + t * (b - a) + offset) * h, w * (b - a) * h));
        }
    }
    (rule, cut)
}

impl Nodes {
    /// The nodes and domains of particles at reference positions `x` with
    /// reference volumes `volume`.
    pub(crate) fn of(grid: &Grid, x: &[DVec2], volume: &[f64]) -> Self {
        let faces = grid.lattices[0].ni * grid.lattices[0].nj;
        let offset = grid.lattices[0].offset;
        let mut local = vec![usize::MAX; faces];
        let mut face = Vec::new();
        let mut add = |k: usize, w: f64| {
            if w > 0.0 && local[k] == usize::MAX {
                local[k] = face.len();
                face.push(k);
            }
        };
        let mut points = vec![Vec::new(); volume.len()];
        let mut straddling = 0;
        for p in (0..volume.len()).filter(|&p| volume[p] > 0.0) {
            grid.visit_stacked(p, 0, |k, w, _| add(k, w));
            let half = 0.5 * volume[p].sqrt();
            let (along_x, cut_x) = cut_rule(x[p].x, half, grid.cell, offset.x);
            let (along_y, cut_y) = cut_rule(x[p].y, half, grid.cell, offset.y);
            straddling += usize::from(cut_x || cut_y);
            for &(qx, wx) in &along_x {
                for &(qy, wy) in &along_y {
                    let q = DVec2::new(qx, qy);
                    for (k, w, _) in point_weights(grid, q) {
                        add(k, w);
                    }
                    points[p].push((q, wx * wy));
                }
            }
        }
        let n = face.len();
        let mut centred = vec![false; n];
        for p in (0..volume.len()).filter(|&p| volume[p] > 0.0) {
            grid.visit_stacked(p, 0, |k, w, _| {
                if w > 0.0 {
                    centred[local[k]] = true;
                }
            });
        }
        let mut laplacian = vec![0.0; n * n];
        for (q, w) in points.iter().flatten() {
            let reach: Vec<(usize, DVec2)> = point_weights(grid, *q)
                .into_iter()
                .filter(|&(k, _, _)| local[k] != usize::MAX)
                .map(|(k, _, g)| (local[k], g))
                .collect();
            for &(i, gi) in &reach {
                for &(j, gj) in &reach {
                    laplacian[i * n + j] += w * gi.dot(gj);
                }
            }
        }
        Self {
            face,
            local,
            points,
            laplacian,
            straddling,
            centred,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.face.len()
    }

    /// Particle `p`'s weights on the nodes: `(node, N, grad N)`.
    fn weights(&self, grid: &Grid, p: usize) -> Vec<(usize, f64, DVec2)> {
        let mut out = Vec::new();
        grid.visit_stacked(p, 0, |k, w, g| {
            if self.local[k] != usize::MAX {
                out.push((self.local[k], w, g));
            }
        });
        out
    }

    /// The field `d`'s value and gradient at particle `p`.
    pub(crate) fn read(&self, grid: &Grid, d: &[f64], p: usize) -> (f64, DVec2) {
        let (mut value, mut grad) = (0.0, DVec2::ZERO);
        for (k, w, g) in self.weights(grid, p) {
            value += w * d[k];
            grad += g * d[k];
        }
        (value, grad)
    }

    /// `integral of |grad d|^2` over particle `p`'s domain, by its points.
    pub(crate) fn gradient_energy(&self, grid: &Grid, d: &[f64], p: usize) -> f64 {
        self.points[p]
            .iter()
            .map(|&(q, w)| {
                let grad: DVec2 = point_weights(grid, q)
                    .into_iter()
                    .filter(|&(k, _, _)| self.local[k] != usize::MAX)
                    .map(|(k, _, g)| g * d[self.local[k]])
                    .sum();
                w * grad.length_squared()
            })
            .sum()
    }
}

/// One step's damage: the end field, the midpoint field and the solver's
/// answer.
pub(crate) struct Damaged {
    pub(crate) end: Vec<f64>,
    #[cfg(test)]
    pub(crate) mid: Vec<f64>,
    pub(crate) solved: Solved,
    /// Whether an upper bound (`d1_I <= 1`) carries a positive multiplier.
    pub(crate) bound_active: bool,
}

/// The crack energy of the nodal field `d`, with the problem's own
/// quadrature: `sum_p [V_p Gc d_p^2 / (2 l0) + Gc l0/2 int_p |grad d|^2]`.
pub(crate) fn crack_energy(
    grid: &Grid,
    nodes: &Nodes,
    volume: &[f64],
    d: &[f64],
    crack: Crack,
) -> f64 {
    (0..volume.len())
        .filter(|&p| volume[p] > 0.0)
        .map(|p| {
            let (value, _) = nodes.read(grid, d, p);
            volume[p] * crack.gc * value * value / (2.0 * crack.l0)
                + 0.5 * crack.gc * crack.l0 * nodes.gradient_energy(grid, d, p)
        })
        .sum()
}

/// The damage problem of one step, Jacobi-scaled: the free nodes (a broken
/// node keeps `d = 1`), and with `s_k = sqrt(H_kk)` the unknowns `y_k =
/// s_k d_bar_k`, the scaled Hessian `H_kl / (s_k s_l)` and linear term `c_k
/// / s_k`. A diagonal scaling keeps a box a box, and the Cholesky
/// factorisation of the scaled block is backward stable; a sliver face (a
/// sliver of support) keeps its node, held by the gradient term's coupling
/// to its inner neighbours (dropping it would break the partition of unity
/// at the edge, so that the damage there could not reach 1).
pub(crate) struct Problem {
    pub(crate) free: Vec<usize>,
    pub(crate) scale: Vec<f64>,
    pub(crate) h: Vec<f64>,
    pub(crate) c: Vec<f64>,
}

impl Problem {
    pub(crate) fn assemble(
        (grid, nodes): (&Grid, &Nodes),
        (volume, drive): (&[f64], &[f64]),
        d0: &[f64],
        crack: Crack,
    ) -> Self {
        let free: Vec<usize> = (0..nodes.len()).filter(|&i| d0[i] < 1.0).collect();
        let mut unknown = vec![usize::MAX; nodes.len()];
        for (k, &i) in free.iter().enumerate() {
            unknown[i] = k;
        }
        let n = free.len();
        let mut h = vec![0.0; n * n];
        let mut c = vec![0.0; n];
        let couple = |h: &mut [f64], c: &mut [f64], (i, j): (usize, usize), coupling: f64| {
            let row = unknown[i];
            if row == usize::MAX {
                return;
            }
            match unknown[j] {
                usize::MAX => c[row] += coupling * d0[j],
                column => h[row * n + column] += coupling,
            }
        };
        for p in (0..volume.len()).filter(|&p| volume[p] > 0.0) {
            let weights = nodes.weights(grid, p);
            let (v, psi) = (volume[p], drive[p]);
            let point = v * (2.0 * psi + crack.gc / crack.l0);
            for &(i, wi, _) in &weights {
                if unknown[i] != usize::MAX {
                    c[unknown[i]] -= v * 2.0 * psi * wi;
                }
                for &(j, wj, _) in &weights {
                    couple(&mut h, &mut c, (i, j), point * wi * wj);
                }
            }
        }
        let all = nodes.len();
        let spread = crack.gc * crack.l0;
        for i in 0..all {
            for j in 0..all {
                let entry = nodes.laplacian[i * all + j];
                if entry != 0.0 {
                    couple(&mut h, &mut c, (i, j), spread * entry);
                }
            }
        }
        let scale: Vec<f64> = (0..n).map(|k| h[k * n + k].sqrt()).collect();
        for k in 0..n {
            c[k] /= scale[k];
            for l in 0..n {
                h[k * n + l] /= scale[k] * scale[l];
            }
        }
        Self { free, scale, h, c }
    }

    /// The box in the scaled unknowns: row `2k` node `k`'s lower bound
    /// `y_k >= s_k d0`, `2k + 1` its upper one `-y_k >= -s_k (1 + d0) / 2`;
    /// without `lower`, the upper ones alone (numbered `k`).
    pub(crate) fn rows(&self, d0: &[f64], lower: bool) -> Vec<Row> {
        self.free
            .iter()
            .enumerate()
            .flat_map(|(k, &i)| {
                let s = self.scale[k];
                let upper = Row {
                    a: vec![(k, -1.0)],
                    b: -s * 0.5 * (1.0 + d0[i]),
                };
                let low = Row {
                    a: vec![(k, 1.0)],
                    b: s * d0[i],
                };
                if lower { vec![low, upper] } else { vec![upper] }
            })
            .collect()
    }

    /// The nodal field of the scaled unknowns `y`, the fixed nodes at `d0`.
    pub(crate) fn field(&self, y: &[f64], d0: &[f64]) -> Vec<f64> {
        let mut d = d0.to_vec();
        for (k, &i) in self.free.iter().enumerate() {
            d[i] = y[k] / self.scale[k];
        }
        d
    }
}

/// The step's damage from the start field `d0` (nodal) under the driving
/// energies `drive` (`Psi_p >= 0`, per reference volume), by Algorithm 16.3
/// from `d_bar = d0` with an empty working set (a valid start, sec. 16.5),
/// `p = 0` tested at `step_tolerance` in the scaled unknowns, at most `cap`
/// iterations.
pub(crate) fn step_damage(
    (grid, nodes): (&Grid, &Nodes),
    (volume, drive): (&[f64], &[f64]),
    d0: &[f64],
    crack: Crack,
    (step_tolerance, cap): (f64, usize),
) -> Result<Damaged, Failed> {
    let problem = Problem::assemble((grid, nodes), (volume, drive), d0, crack);
    let rows = problem.rows(d0, true);
    let n = problem.free.len();
    let start: Vec<f64> = rows.iter().step_by(2).map(|r| r.b).collect();
    let solved = active_set::solve(
        (&problem.h, n),
        &problem.c,
        &rows,
        (&start, &[]),
        (step_tolerance, cap),
    )?;
    let bound_active = solved
        .working
        .iter()
        .zip(&solved.multipliers)
        .any(|(i, &l)| i % 2 == 1 && l > 0.0);
    let mut mid = problem.field(&solved.x, d0);
    // A node in the working set sits on its bound: the subproblem's step
    // vanishes along a working row only to round-off (moves of 4e-15
    // measured), which would let a node heal or pass 1 by that much. The
    // identity needs `d1_I = d0_I` exactly on a lower-active node, so this
    // is the working set's own statement, not a correction.
    for &r in &solved.working {
        let i = problem.free[r / 2];
        mid[i] = if r % 2 == 0 {
            d0[i]
        } else {
            0.5 * (1.0 + d0[i])
        };
    }
    let end = mid.iter().zip(d0).map(|(m, s)| 2.0 * m - s).collect();
    Ok(Damaged {
        end,
        #[cfg(test)]
        mid,
        solved,
        bound_active,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::materials::solid::phase_field::degradation;

    /// The particles at quarter cells (four a cell, the centred spawn
    /// lattice's) over an 8 x 4 cm block of cells of `h` metres, those
    /// `keep` keeps, plus `extra` ones, inside a grid 2 cm wider on every
    /// side, no wall (the damage is free at every face).
    fn body_at(
        h: f64,
        keep: fn(DVec2) -> bool,
        extra: &[DVec2],
    ) -> (Grid, Nodes, Vec<DVec2>, Vec<f64>) {
        let (nx, ny) = ((0.08 / h).round() as usize, (0.04 / h).round() as usize);
        // The grid keeps its cell width in `f32`: the positions are laid
        // out in that same width, as the solver's reference positions are
        // (grid coordinates times the layout's cell).
        let h = f64::from(h as f32);
        let mut x = Vec::new();
        for j in 0..2 * ny {
            for i in 0..2 * nx {
                let q = DVec2::new(
                    (2.0 + (i as f64 + 0.5) * 0.5) * h,
                    (2.0 + (j as f64 + 0.5) * 0.5) * h,
                );
                if keep(q) {
                    x.push(q);
                }
            }
        }
        x.extend_from_slice(extra);
        let volume = vec![0.25 * h * h; x.len()];
        let mass: Vec<f64> = volume.iter().map(|v| 1500.0 * v).collect();
        let layout = GridLayout::new(nx + 4, ny + 4, h as f32);
        let open = |_: usize, _: usize, _: usize| None;
        let grid = Grid::new(&layout, &x, (&mass, &volume), &open, Some(0.75));
        let nodes = Nodes::of(&grid, &x, &volume);
        (grid, nodes, x, volume)
    }

    fn body(keep: fn(DVec2) -> bool) -> (Grid, Nodes, Vec<DVec2>, Vec<f64>) {
        body_at(0.01, keep, &[])
    }

    /// The whole 8 x 4 cell block.
    fn block() -> (Grid, Nodes, Vec<DVec2>, Vec<f64>) {
        body(|_| true)
    }

    /// The block under a slanted top edge, from 4 cm high at the left to 1
    /// cm at the right: an edge crossing the cells at every fraction.
    fn slanted() -> (Grid, Nodes, Vec<DVec2>, Vec<f64>) {
        body(|q| q.y - 0.02 < 0.04 - 0.375 * (q.x - 0.02))
    }

    const CRACK: Crack = Crack { gc: 20.0, l0: 0.01 };

    fn damage(
        (grid, nodes): (&Grid, &Nodes),
        (volume, drive): (&[f64], &[f64]),
        d0: &[f64],
    ) -> Damaged {
        step_damage((grid, nodes), (volume, drive), d0, CRACK, (1e-14, 10_000)).unwrap()
    }

    /// A uniform driving energy gives the homogeneous solution at every
    /// particle, `d_bar = 2 Psi / (2 Psi + Gc / l0)` (the pointwise
    /// minimiser, a constant the basis reproduces), and `d1 = 2 d_bar`.
    #[test]
    fn a_uniform_drive_gives_the_homogeneous_damage() {
        let (grid, nodes, _, volume) = block();
        let psi = 150.0;
        let drive = vec![psi; volume.len()];
        let d0 = vec![0.0; nodes.len()];
        let out = damage((&grid, &nodes), (&volume, &drive), &d0);
        let expected = 2.0 * psi / (2.0 * psi + CRACK.gc / CRACK.l0);
        for p in 0..volume.len() {
            let (mid, _) = nodes.read(&grid, &out.mid, p);
            let (end, _) = nodes.read(&grid, &out.end, p);
            assert!(
                (mid - expected).abs() <= 1e-12,
                "particle {p}: {mid} against {expected}"
            );
            assert!((end - 2.0 * expected).abs() <= 2e-12);
        }
        assert!(!out.bound_active);
        // The unconstrained step reaches it, and the next finds `p = 0`.
        assert_eq!(out.solved.iterations, 2);
    }

    /// Two steps, a drive peaked along the block's middle then a weaker one
    /// shifted: the crack energy's change equals the released energy,
    /// `sum_p V_p [omega(d0_p) - omega(d1_p)] Psi_p`, to the round-off of
    /// the energies it is formed from at each step (the midpoint form's
    /// identity); no node and no particle heals, and none passes 1.
    #[test]
    fn the_crack_energy_gained_is_the_energy_released() {
        let (grid, nodes, x, volume) = block();
        let mut d0 = vec![0.0; nodes.len()];
        for (step, (centre, peak)) in [(0.06, 400.0), (0.065, 120.0)].into_iter().enumerate() {
            let drive: Vec<f64> = x
                .iter()
                .map(|q| peak * (-((q.x - centre) / 0.01).powi(2)).exp())
                .collect();
            let out = damage((&grid, &nodes), (&volume, &drive), &d0);
            assert!(!out.bound_active);
            for (i, (&a, &b)) in d0.iter().zip(&out.end).enumerate() {
                assert!(b >= a && b <= 1.0, "step {step}, node {i}: {a} -> {b}");
            }
            let (before, after) = (
                crack_energy(&grid, &nodes, &volume, &d0, CRACK),
                crack_energy(&grid, &nodes, &volume, &out.end, CRACK),
            );
            let gained = after - before;
            // The sums' own round-off scale: the energies the identity's
            // two sides are formed from.
            let scale = before + after + volume.iter().zip(&drive).map(|(v, d)| v * d).sum::<f64>();
            let mut released = 0.0;
            for p in 0..volume.len() {
                let (start, _) = nodes.read(&grid, &d0, p);
                let (end, _) = nodes.read(&grid, &out.end, p);
                assert!(
                    end >= start,
                    "step {step}, particle {p} healed: {start} -> {end}"
                );
                released += volume[p] * (degradation(start).0 - degradation(end).0) * drive[p];
            }
            assert!(gained > 0.0);
            assert!(
                (gained - released).abs() <= 1e-13 * scale,
                "step {step}: gained {gained:e}, released {released:e}, scale {scale:e}"
            );
            d0 = out.end;
        }
    }

    /// A drive past `Gc / (2 l0)` in one step would carry `d1` past 1: the
    /// upper bounds bind and the step reports it, for the caller to refuse
    /// (the step's refusal comes with the damage's wiring into the step).
    #[test]
    fn a_brutal_drive_reports_its_bound() {
        let (grid, nodes, _, volume) = block();
        let drive = vec![3.0 * CRACK.gc / CRACK.l0; volume.len()];
        let d0 = vec![0.0; nodes.len()];
        let out = damage((&grid, &nodes), (&volume, &drive), &d0);
        assert!(out.bound_active);
        assert!(out.end.iter().all(|&d| d <= 1.0));
        // Count N3: it terminates within about the free nodes' count of
        // iterations (78 for 77, measured). Its zero-length steps (35) are
        // ties: on a box a row blocks at length zero only if it is already
        // active, here the uniform drive bringing nodes to the bound
        // together.
        println!(
            "N3: {} iterations, {} zero-length steps, {} free nodes",
            out.solved.iterations,
            out.solved.zero_steps,
            nodes.len()
        );
        assert!(out.solved.iterations <= nodes.len() + 2);
        assert!(out.solved.zero_steps < out.solved.iterations);
    }

    /// `F` at the midpoint field `d`, per particle.
    fn objective(
        (grid, nodes): (&Grid, &Nodes),
        (volume, drive): (&[f64], &[f64]),
        d: &[f64],
    ) -> Vec<f64> {
        (0..volume.len())
            .map(|p| {
                let (value, _) = nodes.read(grid, d, p);
                volume[p]
                    * (degradation(value).0 * drive[p]
                        + CRACK.gc * value * value / (2.0 * CRACK.l0))
                    + 0.5 * CRACK.gc * CRACK.l0 * nodes.gradient_energy(grid, d, p)
            })
            .collect()
    }

    /// Count N1, the box's over-restriction: a drive moving along the
    /// block like a crack's front over four steps. Each step is re-solved
    /// without the lower bounds; a node counts where its lower bound binds
    /// (positive multiplier) while every particle in its support still
    /// rises in that relaxed answer. The over-restriction's energy is
    /// `F(box) - F(relaxed)` on the counted nodes' particles (the 1D
    /// expectation: 1e-4 to 1e-3 of `F` at `h = l0`); the whole body's gap
    /// is mostly irreversibility itself (the relaxed field heals behind the
    /// front), printed beside it. Measured: no node counted at any of the
    /// four steps. Diagnostic: it prints, and asserts only the sign.
    #[test]
    fn count_the_box_over_restriction() {
        let (grid, nodes, x, volume) = block();
        let mut d0 = vec![0.0; nodes.len()];
        for (step, centre) in [0.04, 0.05, 0.06, 0.07].into_iter().enumerate() {
            let drive: Vec<f64> = x
                .iter()
                .map(|q| 300.0 * (-((q.x - centre) / 0.01).powi(2)).exp())
                .collect();
            let boxed = damage((&grid, &nodes), (&volume, &drive), &d0);
            let problem = Problem::assemble((&grid, &nodes), (&volume, &drive), &d0, CRACK);
            let rows = problem.rows(&d0, false);
            // `d0` itself, feasible for the upper bounds alone.
            let start: Vec<f64> = problem
                .free
                .iter()
                .enumerate()
                .map(|(k, &i)| problem.scale[k] * d0[i])
                .collect();
            let n = problem.free.len();
            let relaxed = active_set::solve(
                (&problem.h, n),
                &problem.c,
                &rows,
                (&start, &[]),
                (1e-14, 10_000),
            )
            .unwrap();
            let relaxed_mid = problem.field(&relaxed.x, &d0);
            let relaxed_end: Vec<f64> = relaxed_mid
                .iter()
                .zip(&d0)
                .map(|(m, s)| 2.0 * m - s)
                .collect();
            let rises =
                |p: usize| nodes.read(&grid, &relaxed_end, p).0 >= nodes.read(&grid, &d0, p).0;
            let mut counted = Vec::new();
            for (&r, &l) in boxed.solved.working.iter().zip(&boxed.solved.multipliers) {
                if r % 2 != 0 || l <= 0.0 {
                    continue;
                }
                let node = problem.free[r / 2];
                let support: Vec<usize> = (0..volume.len())
                    .filter(|&p| {
                        nodes
                            .weights(&grid, p)
                            .iter()
                            .any(|&(k, w, _)| k == node && w > 0.0)
                    })
                    .collect();
                if support.iter().all(|&p| rises(p)) {
                    counted.push(support);
                }
            }
            let (f_box, f_relaxed) = (
                objective((&grid, &nodes), (&volume, &drive), &boxed.mid),
                objective((&grid, &nodes), (&volume, &drive), &relaxed_mid),
            );
            let total: f64 = f_box.iter().sum();
            let gap: f64 = f_box.iter().sum::<f64>() - f_relaxed.iter().sum::<f64>();
            let mut near: Vec<usize> = counted.iter().flatten().copied().collect();
            near.sort_unstable();
            near.dedup();
            let near_gap: f64 = near.iter().map(|&p| f_box[p] - f_relaxed[p]).sum();
            let binding = boxed
                .solved
                .working
                .iter()
                .zip(&boxed.solved.multipliers)
                .filter(|&(&r, &l)| r % 2 == 0 && l > 0.0)
                .count();
            println!(
                "N1 step {step}: {} of {binding} binding nodes over-restrict, gap {:.3e} of F on their particles; irreversibility's whole gap {:.3e}",
                counted.len(),
                near_gap / total.abs(),
                gap / total.abs()
            );
            assert!(
                gap >= -1e-12 * total.abs(),
                "the box beat the relaxed problem: {gap:e}"
            );
            // The nodes no particle's centre reaches: how large their
            // damage gets, and whether their bounds enter the working set.
            let uncentred: Vec<usize> = (0..nodes.len()).filter(|&i| !nodes.centred[i]).collect();
            let largest = uncentred
                .iter()
                .map(|&i| boxed.end[i].abs())
                .fold(0.0f64, f64::max);
            let working = boxed
                .solved
                .working
                .iter()
                .filter(|&&r| !nodes.centred[problem.free[r / 2]])
                .count();
            println!(
                "N1 step {step}: {} nodes no centre reaches, largest |d1| {largest:.3e}, {working} of their bounds in W",
                uncentred.len()
            );
            d0 = boxed.end;
        }
    }

    /// Counts N2 and E1, conditioning: the smallest pivot of the scaled
    /// Hessian's Cholesky factor (scaled diagonal 1), and the eigenvalue
    /// ratio before and after scaling, with no drive (the smallest point
    /// term), on the block, on a slanted top edge and on the block with one
    /// lone particle above its corner. With the gradient term at the
    /// particles alone, the slanted body's Hessian was singular (pivot
    /// 4e-16: three nodes of the top row seen by one particle, two
    /// conditions on three coefficients). Measured with the domains'
    /// quadrature: block pivot 0.33 and condition 26 scaled (4.4e4
    /// unscaled), slanted 0.19 and 50 (7.6e4), lone corner 0.12 and 82
    /// (1.1e5). Count E3 beside it, the domains a
    /// knot line cuts and the nodes no particle's centre reaches: the
    /// quarter cells of the centred spawn lattice end on knot lines, so
    /// both must be zero. They were not while the positions were laid out
    /// in an `f64` cell against the grid's `f32` one (0.01 m is
    /// 0.0099999998): the lines fell about 6e-8 cells inside, 96 of the
    /// block's 128 domains were cut by slivers, and the slanted body gained
    /// nodes seen by no particle, `H_II` about 1e-57 of the scale.
    #[test]
    fn count_the_scaled_conditioning() {
        use crate::tensor_algebra::dense::cholesky;
        use crate::tensor_algebra::symmetric_eigen::jacobi_eigen_symmetric_definite;
        // One particle above the top-left corner, in the grid's own cell,
        // alone on a row of three nodes (the top row its own: 6.75 cells).
        let lone = [DVec2::new(2.25, 6.75) * f64::from(0.01f32)];
        let bodies = [
            ("block", block()),
            ("slanted", slanted()),
            ("lone corner", body_at(0.01, |_| true, &lone)),
        ];
        for (name, (grid, nodes, _, volume)) in bodies {
            let drive = vec![0.0; volume.len()];
            let d0 = vec![0.0; nodes.len()];
            let problem = Problem::assemble((&grid, &nodes), (&volume, &drive), &d0, CRACK);
            let n = problem.free.len();
            let factor = cholesky(&problem.h, n).expect("the scaled Hessian is not definite");
            let pivot = (0..n)
                .map(|k| factor[k * n + k].powi(2))
                .fold(f64::INFINITY, f64::min);
            let unscaled: Vec<f64> = (0..n * n)
                .map(|kl| problem.h[kl] * problem.scale[kl / n] * problem.scale[kl % n])
                .collect();
            let ratio = |m: Vec<f64>| {
                let (values, _) = jacobi_eigen_symmetric_definite(m, n, 1e-15);
                let (low, high) = values
                    .iter()
                    .fold((f64::INFINITY, 0.0f64), |(a, b), &v| (a.min(v), b.max(v)));
                high / low
            };
            let (before, after) = (ratio(unscaled), ratio(problem.h.clone()));
            println!(
                "N2/E1 {name}: {n} nodes, smallest scaled pivot {pivot:.3e}, condition {before:.3e} unscaled, {after:.3e} scaled; E3: {} domains cut, {} nodes no centre reaches",
                nodes.straddling,
                nodes.centred.iter().filter(|&&c| !c).count()
            );
            assert_eq!(nodes.straddling, 0, "{name}");
            assert!(nodes.centred.iter().all(|&c| c), "{name}");
            assert!(pivot > 1e-2, "{name}: scaled pivot {pivot:e}");
            assert!(after < 1e3, "{name}: scaled condition {after:e}");
        }
    }

    /// Count E2: the gradient term's two quadratures on the same solved
    /// field, the domains' exact rule against the one-point rule at the
    /// particles, at cells of 1 and 0.5 cm under the same drive (a band
    /// across the block, `l0` 1 cm). The one-point rule's error on a smooth
    /// field is `O(h^2)`, so the gap should fall about fourfold. Diagnostic:
    /// it prints, and asserts only that the gap falls.
    #[test]
    fn count_the_quadratures_gap_with_the_cell() {
        use crate::matter::materials::solid::phase_field::crack_energy_density;
        let mut gaps = Vec::new();
        for h in [0.01, 0.005] {
            let (grid, nodes, x, volume) = body_at(h, |_| true, &[]);
            let drive: Vec<f64> = x
                .iter()
                .map(|q| 300.0 * (-((q.x - 0.06) / 0.01).powi(2)).exp())
                .collect();
            let d0 = vec![0.0; nodes.len()];
            let out = damage((&grid, &nodes), (&volume, &drive), &d0);
            let exact = crack_energy(&grid, &nodes, &volume, &out.end, CRACK);
            let one_point: f64 = (0..volume.len())
                .map(|p| {
                    let (value, grad) = nodes.read(&grid, &out.end, p);
                    volume[p] * crack_energy_density(value, grad, CRACK.gc, CRACK.l0)
                })
                .sum();
            let gap = (one_point - exact).abs() / exact;
            println!("E2 h {h}: E_f {exact:.6e} exact, {one_point:.6e} one point, gap {gap:.3e}");
            gaps.push(gap);
        }
        println!("E2 ratio {:.2}", gaps[0] / gaps[1]);
        assert!(gaps[1] < gaps[0]);
    }
}
