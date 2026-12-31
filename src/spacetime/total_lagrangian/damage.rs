//! The phase-field damage's step on the total Lagrangian grid: the
//! strength-based crack law (`matter::materials::solid::phase_field`;
//! Kamarei, Kumar and Lopez-Pamies 2024; Larsen, Dolbow and Lopez-Pamies
//! 2024) discretised on the first lattice, its fracture functional
//! minimised at the step's end deformation under the bounds of
//! irreversibility, by sequential quadratic programming on a convex model
//! with the bound-constrained active-set method (`active_set`) as its
//! subproblem.
//!
//! The damage is a nodal field on the first lattice's faces, with the plain
//! quadratic B-splines (no extension: `Grid::visit_stacked`), on every face
//! a particle with volume reaches: `d_p = sum_I N_I(X_p) d_I` with its
//! reference gradient. Walls hold velocities, not damage: every such face
//! is free here. The plain basis is nonnegative and sums to 1, so a bound
//! on the nodes holds at every point of the body.
//!
//! The problem of one step, at the step's end deformation (Kamarei eq. 9 at
//! `t_k`; Liu, Lopez-Pamies and Dolbow 2024, eqs. 8-9: inertia enters the
//! momentum balance only, so the dynamic step solves the same damage
//! problem): minimise over the end coefficients `d1`
//!
//! `E_f(d) = sum_p V_p [(1 - d_p)^2 a_p - (1 - d_p)^3 c_p / 3 + b d_p] + b
//! eps^2 d^T L d`,
//!
//! subject to `d0_I <= d1_I <= 1`, with `a_p = W_p H(I1_p) >= 0` and `c_p`
//! the undamaged Drucker-Prager drive (`phase_field`), `b = 3 delta Gc / (8
//! eps)`, and `L = sum_q w_q grad N(X_q) grad N(X_q)^T` over the particle
//! domains' points, so `d^T L d = int |grad d|^2` exactly (the surface term
//! `(3/8) delta Gc (d / eps + eps |grad d|^2)` of Larsen eq. 14 /
//! Kamarei eq. 20, its gradient coefficient `(3/8) delta Gc eps = b
//! eps^2`). The value terms are taken at the particles, where the step
//! reads them; the gradient term by a 3 x 3 Gauss rule on each piece the
//! knot lines cut a particle's domain into, exact for the biquadratic field.
//! With the nonnegative partition of unity the bounds give irreversibility
//! and `d <= 1` at every point (the convex hull), an inner approximation of
//! the continuum's admissible set whose bias is a resolution effect
//! (measured: 2.5e-3 of the crack energy at `h =
//! l0/2`, 6.9e-4 at `l0/4`, -6e-5 at `l0/8`). A node already broken (`d0_I =
//! 1`) is fixed.
//!
//! The solver: from `d0`, each iteration
//! builds the convex model `m(s) = g^T s + 1/2 s^T G s` with `g` the exact
//! gradient and `G = sum_p V_p G_p N_p N_p^T + 2 b eps^2 L`, `G_p` the
//! particle's exact curvature `h_p'' = 2 a_p - 2 (1 - x_p) c_p` where it is
//! positive (Newton's model where the function is locally convex), else `2
//! a_p` (the concave cubic replaced by its tangent). With the tangent alone
//! wherever `c_p > 0`, the iteration contracted only linearly there and
//! stopped on its round-off rule a million noise units from the Kuhn-Tucker
//! point (measured on the stretched bar). The model's
//! bound-constrained minimiser (`active_set::solve`, Jacobi-scaled) gives
//! the step; it is accepted by backtracking on the exact `E_f` (Nocedal and
//! Wright, Algorithm 3.1 with condition 3.4; `c1 = 1e-4`, `rho = 1/2`, the
//! book's iteration parameters, and the floor `t = 1e-12` the Newton
//! search's in `solve.rs`), and the iteration ends when the model's step is
//! zero to the active set's round-off test, or predicts a decrease below
//! the round-off of evaluating `E_f`: the model's gradient is `E_f`'s, so
//! its Kuhn-Tucker point is `E_f`'s.
//!
//! `G` is only semidefinite (the surface term has no `d^2` part). `G_FF` is
//! singular exactly when the free set holds every node of a connected
//! component of the particle-node graph and every particle there has `G_p
//! = 0`; there `a_p = 0` and `c_p >= 0`, so `h_p' >= b > 0` and the model
//! falls along that component's constant mode toward the lower bounds. From
//! `d0` with every lower bound working, a node is freed only by a negative
//! multiplier, which needs some particle of its component with `a_p > 0`
//! (fixed during the solve), so such a component never becomes wholly free.
//! A structural test of that case runs before each subproblem anyway
//! (`Failed::Singular`, counted): the guard, never a regularisation.

use super::active_set::{self, Bound, Failed};
use super::*;
use crate::matter::materials::solid::phase_field::{DruckerPragerDrive, biot_invariants};
use crate::tensor_algebra::quadrature::gauss_legendre;

/// The crack's constants: the critical energy release rate `Gc`, J/m^2,
/// the regularisation length `eps`, m, and the coefficient `delta`
/// (dimensionless; Kamarei sec. 3.4, calibrated per `eps`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Crack {
    pub(crate) gc: f64,
    pub(crate) eps: f64,
    pub(crate) delta: f64,
}

impl Crack {
    /// `b = 3 delta Gc / (8 eps)`, the surface term's value coefficient,
    /// Pa; its gradient coefficient is `b eps^2`.
    pub(crate) fn b(&self) -> f64 {
        3.0 * self.delta * self.gc / (8.0 * self.eps)
    }
}

/// The damage a body carries across steps: its nodal field at the last
/// kept step's end, the nodes it lives on (built once from the reference
/// grid, shared between tries), the crack's constants and each particle's
/// Drucker-Prager drive (its law's `W_ts`, `W_hs` folded in). Carried in the
/// step's cache, so a try copies it and a kept step commits it.
#[derive(Clone)]
pub(crate) struct DamageField {
    pub(crate) d0: Vec<f64>,
    pub(crate) nodes: std::sync::Arc<Nodes>,
    pub(crate) crack: Crack,
    pub(crate) drives: std::sync::Arc<Vec<DruckerPragerDrive>>,
}

impl DamageField {
    /// An intact body's field (`d = 0`) on the nodes of particles at
    /// reference positions `x` with reference volumes `volume`.
    pub(crate) fn intact(
        grid: &Grid,
        (x, volume): (&[DVec2], &[f64]),
        crack: Crack,
        drives: Vec<DruckerPragerDrive>,
    ) -> Self {
        let nodes = Nodes::of(grid, x, volume);
        Self {
            d0: vec![0.0; nodes.len()],
            nodes: std::sync::Arc::new(nodes),
            crack,
            drives: std::sync::Arc::new(drives),
        }
    }
}

#[cfg(all(test, feature = "experimental"))]
impl DamageField {
    /// Breaks matter for a test: every node a particle of `particles` reaches
    /// set to `d = 1` (a pre-broken band, as a crack already there).
    pub(crate) fn break_particles(&mut self, grid: &Grid, particles: &[usize]) {
        for &p in particles {
            for (k, _, _) in self.nodes.weights(grid, p) {
                self.d0[k] = 1.0;
            }
        }
    }
}

/// One particle's inputs to the fracture functional from its law's stored
/// energy `w` and undamaged principal Biot stresses `t` at the step's end:
/// `(a, c) = (W H(I1), c_0)` (`phase_field` module doc; `H(0) = 0`).
/// Each particle's drives at the step's end: `a`, `c` (`particle_drive`)
/// and the size of `c`'s own terms (`drive_size`).
#[derive(Default)]
pub(crate) struct Drives {
    pub(crate) a: Vec<f64>,
    pub(crate) c: Vec<f64>,
    pub(crate) c_size: Vec<f64>,
}

/// The size of `c_0`'s terms at the Biot stresses `t`, `|A| R + |B| sum |t_i|`
/// (`DruckerPragerDrive::undamaged`, `A R + B I1`): its round-off is relative
/// to this, not to `c_0`, which cancels near the strength surface.
pub(crate) fn drive_size(t: [f64; 3], drive: &DruckerPragerDrive) -> f64 {
    let (_, r) = biot_invariants(t);
    drive.a.abs() * r + drive.b.abs() * t.iter().map(|v| v.abs()).sum::<f64>()
}

pub(crate) fn particle_drive(w: f64, t: [f64; 3], drive: &DruckerPragerDrive) -> (f64, f64) {
    let (i1, _) = biot_invariants(t);
    (if i1 > 0.0 { w } else { 0.0 }, drive.undamaged(t))
}

/// The damage field's nodes: the first lattice's faces some particle with
/// volume, or a point of its domain, reaches, numbered compactly; each
/// particle's domain points; the gradient term's matrix `L`; and the
/// connected components of the particle-node graph.
pub(crate) struct Nodes {
    /// The stacked face of each node.
    pub(crate) face: Vec<usize>,
    /// The node of each face of the first lattice, `usize::MAX` for none.
    local: Vec<usize>,
    /// `L` by rows, its stored entries only (compressed sparse rows): row
    /// `i` is `laplacian[row_start[i]..row_start[i + 1]]`, each `(j, L_ij)`
    /// in increasing `j`. An entry is stored where some point's reach joins
    /// `i` and `j`, so its value may still be zero by cancellation.
    row_start: Vec<usize>,
    laplacian: Vec<(usize, f64)>,
    /// How many domains a knot line cuts (each piece integrated alone).
    pub(crate) straddling: usize,
    /// Per node, whether some particle's centre reaches it (`N_I(X_p) >
    /// 0`); a node only domain points reach is seen by no particle's value.
    pub(crate) centred: Vec<bool>,
    /// Per node, its component of the particle-node graph (particles joined
    /// to every node their centre or domain reaches); per particle with
    /// volume, its component (`usize::MAX` without volume).
    pub(crate) component: Vec<usize>,
    pub(crate) particle_component: Vec<usize>,
}

impl Nodes {
    /// Row `i` of `L`: its stored `(j, L_ij)`, in increasing `j`.
    pub(crate) fn laplacian_row(&self, i: usize) -> &[(usize, f64)] {
        &self.laplacian[self.row_start[i]..self.row_start[i + 1]]
    }
}

/// Each particle's nodes with its weight and weight gradient there
/// (`Nodes::weights`), formed once for a damage solve, during which the
/// grid does not change, and read by every evaluation in it: the same
/// values as forming them again.
pub(crate) struct Reach(Vec<Vec<(usize, f64, DVec2)>>);

impl Reach {
    pub(crate) fn of(grid: &Grid, nodes: &Nodes, particles: usize) -> Self {
        Self((0..particles).map(|p| nodes.weights(grid, p)).collect())
    }

    fn at(&self, p: usize) -> &[(usize, f64, DVec2)] {
        &self.0[p]
    }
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

/// The Gauss points of each particle's domain with their weights (m^2), none
/// for a particle without volume, and how many domains a knot line cuts.
fn quadrature_points(grid: &Grid, x: &[DVec2], volume: &[f64]) -> (Vec<Vec<(DVec2, f64)>>, usize) {
    let offset = grid.lattices[0].offset;
    let mut points = vec![Vec::new(); volume.len()];
    let mut straddling = 0;
    for p in (0..volume.len()).filter(|&p| volume[p] > 0.0) {
        let half = 0.5 * volume[p].sqrt();
        let (along_x, cut_x) = cut_rule(x[p].x, half, grid.cell, offset.x);
        let (along_y, cut_y) = cut_rule(x[p].y, half, grid.cell, offset.y);
        straddling += usize::from(cut_x || cut_y);
        for &(qx, wx) in &along_x {
            for &(qy, wy) in &along_y {
                points[p].push((DVec2::new(qx, qy), wx * wy));
            }
        }
    }
    (points, straddling)
}

/// The nodes numbered in the order the particles reach their faces, each by
/// its centre then its domain points: the node of each face (`usize::MAX`
/// for none) and the face of each node.
fn number_nodes(
    grid: &Grid,
    volume: &[f64],
    points: &[Vec<(DVec2, f64)>],
) -> (Vec<usize>, Vec<usize>) {
    let mut local = vec![usize::MAX; grid.lattices[0].ni * grid.lattices[0].nj];
    let mut face = Vec::new();
    let mut add = |k: usize, w: f64| {
        if w > 0.0 && local[k] == usize::MAX {
            local[k] = face.len();
            face.push(k);
        }
    };
    for p in (0..volume.len()).filter(|&p| volume[p] > 0.0) {
        grid.visit_stacked(p, 0, |k, w, _| add(k, w));
        for &(q, _) in &points[p] {
            for (k, w, _) in point_weights(grid, q) {
                add(k, w);
            }
        }
    }
    (local, face)
}

/// Per node, whether some particle's centre reaches it (`Nodes::centred`).
fn centred_nodes(grid: &Grid, volume: &[f64], local: &[usize], n: usize) -> Vec<bool> {
    let mut centred = vec![false; n];
    for p in (0..volume.len()).filter(|&p| volume[p] > 0.0) {
        grid.visit_stacked(p, 0, |k, w, _| {
            if w > 0.0 {
                centred[local[k]] = true;
            }
        });
    }
    centred
}

/// `L` on the `n` nodes as compressed sparse rows (`Nodes::laplacian`), from
/// every particle's domain points.
fn assemble_laplacian(
    grid: &Grid,
    points: &[Vec<(DVec2, f64)>],
    local: &[usize],
    n: usize,
) -> (Vec<usize>, Vec<(usize, f64)>) {
    // Each entry summed in the points' order, as a dense matrix's would be:
    // the same values.
    let mut rows: Vec<std::collections::BTreeMap<usize, f64>> =
        vec![std::collections::BTreeMap::new(); n];
    for (q, w) in points.iter().flatten() {
        let reach: Vec<(usize, DVec2)> = point_weights(grid, *q)
            .into_iter()
            .filter(|&(k, _, _)| local[k] != usize::MAX)
            .map(|(k, _, g)| (local[k], g))
            .collect();
        for &(i, gi) in &reach {
            for &(j, gj) in &reach {
                *rows[i].entry(j).or_insert(0.0) += w * gi.dot(gj);
            }
        }
    }
    let mut row_start = Vec::with_capacity(n + 1);
    let mut laplacian = Vec::new();
    row_start.push(0);
    for row in rows {
        laplacian.extend(row);
        row_start.push(laplacian.len());
    }
    (row_start, laplacian)
}

/// Union-find's find: the root of `i`'s tree, its path halved on the way.
fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// The connected components of the particle-node graph, each particle joined
/// to every node its centre or a domain point reaches: each node's component,
/// and each particle's (`usize::MAX` without volume).
fn connected_components(
    grid: &Grid,
    volume: &[f64],
    points: &[Vec<(DVec2, f64)>],
    local: &[usize],
    n: usize,
) -> (Vec<usize>, Vec<usize>) {
    let mut parent: Vec<usize> = (0..n).collect();
    let mut first = vec![usize::MAX; volume.len()];
    for p in (0..volume.len()).filter(|&p| volume[p] > 0.0) {
        let mut reached = Vec::new();
        grid.visit_stacked(p, 0, |k, w, _| {
            if w > 0.0 {
                reached.push(local[k]);
            }
        });
        for (q, _) in &points[p] {
            for (k, w, _) in point_weights(grid, *q) {
                if w > 0.0 && local[k] != usize::MAX {
                    reached.push(local[k]);
                }
            }
        }
        first[p] = reached[0];
        for &i in &reached[1..] {
            let (a, b) = (root(&mut parent, reached[0]), root(&mut parent, i));
            parent[a] = b;
        }
    }
    let (mut component, mut label, mut count) = (vec![0; n], vec![usize::MAX; n], 0);
    for (i, slot) in component.iter_mut().enumerate() {
        let r = root(&mut parent, i);
        if label[r] == usize::MAX {
            label[r] = count;
            count += 1;
        }
        *slot = label[r];
    }
    let particle_component = first
        .iter()
        .map(|&i| {
            if i == usize::MAX {
                usize::MAX
            } else {
                component[i]
            }
        })
        .collect();
    (component, particle_component)
}

impl Nodes {
    /// The nodes and domains of particles at reference positions `x` with
    /// reference volumes `volume`.
    pub(crate) fn of(grid: &Grid, x: &[DVec2], volume: &[f64]) -> Self {
        let (points, straddling) = quadrature_points(grid, x, volume);
        let (local, face) = number_nodes(grid, volume, &points);
        let n = face.len();
        let centred = centred_nodes(grid, volume, &local, n);
        let (row_start, laplacian) = assemble_laplacian(grid, &points, &local, n);
        let (component, particle_component) =
            connected_components(grid, volume, &points, &local, n);
        Self {
            face,
            local,
            row_start,
            laplacian,
            straddling,
            centred,
            component,
            particle_component,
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
}

/// The particles' values `d_p` of the nodal field `d` (zero without
/// volume).
fn values(grid: &Grid, nodes: &Nodes, volume: &[f64], d: &[f64]) -> Vec<f64> {
    (0..volume.len())
        .map(|p| {
            if volume[p] > 0.0 {
                nodes.read(grid, d, p).0
            } else {
                0.0
            }
        })
        .collect()
}

/// The change of `E_f` from `d` along the step `s`, `E_f(d + t s) - E_f(d)`,
/// exact: the drives are fixed during a solve, so each
/// particle's `h_p(x) = (1 - x)^2 a - (1 - x)^3 c / 3 + b x` is a cubic, its
/// change `h' delta + h'' delta^2 / 2 + h''' delta^3 / 6` with `delta = t N_p .
/// s`, `h'' = 2a - 2(1 - x)c`, `h''' = 2c`; and the gradient term is quadratic,
/// `b eps^2 (2t s^T L d + t^2 s^T L s)`. Formed from its own terms, its
/// round-off scales with the change, not with `E_f` (evaluating `E_f` twice
/// and subtracting carries `E_f`'s whole round-off).
struct Change {
    /// Per particle with volume: `V_p (h', h'', h''')` at `d` and `N_p . s`.
    parts: Vec<(f64, f64, f64, f64)>,
    /// `s^T L d`, `s^T L s`, their terms' sizes, and `b eps^2`.
    forms: (f64, f64, f64, f64),
    weight: f64,
    /// The terms the change is summed from at full step (`(m - 1) eps`).
    terms: f64,
}

impl Change {
    fn new(
        (reach, nodes): (&Reach, &Nodes),
        (volume, (a, c)): (&[f64], (&[f64], &[f64])),
        (d, s): (&[f64], &[f64]),
        crack: Crack,
    ) -> Self {
        let b = crack.b();
        let parts: Vec<(f64, f64, f64, f64)> = (0..volume.len())
            .filter(|&p| volume[p] > 0.0)
            .map(|p| {
                let weights = reach.at(p);
                let x: f64 = weights.iter().map(|&(k, w, _)| w * d[k]).sum();
                let along: f64 = weights.iter().map(|&(k, w, _)| w * s[k]).sum();
                let z = 1.0 - x;
                let v = volume[p];
                (
                    v * (-2.0 * z * a[p] + z * z * c[p] + b),
                    v * (2.0 * a[p] - 2.0 * z * c[p]),
                    v * 2.0 * c[p],
                    along,
                )
            })
            .collect();
        let n = nodes.len();
        let (mut sld, mut sls, mut size_sld, mut size_sls) = (0.0, 0.0, 0.0, 0.0);
        let mut nonzero = 0usize;
        for i in 0..n {
            for &(j, l) in nodes.laplacian_row(i) {
                if l != 0.0 {
                    nonzero += 1;
                    sld += l * s[i] * d[j];
                    sls += l * s[i] * s[j];
                    size_sld += (l * s[i] * d[j]).abs();
                    size_sls += (l * s[i] * s[j]).abs();
                }
            }
        }
        Self {
            terms: (3 * parts.len() + 2 * nonzero) as f64,
            parts,
            forms: (sld, sls, size_sld, size_sls),
            weight: b * crack.eps * crack.eps,
        }
    }

    /// The change at step length `t`, and the sizes of its terms.
    fn at(&self, t: f64) -> (f64, f64) {
        let (mut change, mut size) = (0.0, 0.0);
        for &(h1, h2, h3, along) in &self.parts {
            let delta = t * along;
            for term in [
                h1 * delta,
                0.5 * h2 * delta * delta,
                h3 * delta * delta * delta / 6.0,
            ] {
                change += term;
                size += term.abs();
            }
        }
        let (sld, sls, size_sld, size_sls) = self.forms;
        change += self.weight * (2.0 * t * sld + t * t * sls);
        size += self.weight * (2.0 * t * size_sld + t * t * size_sls);
        (change, size)
    }

    /// The change's round-off at step length `t`: `(m - 1) eps` times its
    /// terms' sizes (recursive summation's bound).
    fn round_off(&self, t: f64) -> f64 {
        (self.terms - 1.0) * f64::EPSILON * self.at(t).1
    }
}

/// `L d`, from the stored entries in increasing `j`: each row the dense
/// sum's value (the entries left out add `+0`, which changes no sum).
fn laplacian_times(nodes: &Nodes, d: &[f64]) -> Vec<f64> {
    (0..nodes.len())
        .map(|i| {
            nodes
                .laplacian_row(i)
                .iter()
                .fold(0.0, |sum, &(j, l)| sum + l * d[j])
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The fracture functional `E_f` (module doc) of the nodal field `d`
/// under the particles' drives `(a, c)`.
#[cfg(test)]
pub(crate) fn fracture_functional(
    (grid, nodes): (&Grid, &Nodes),
    (volume, (a, c)): (&[f64], (&[f64], &[f64])),
    d: &[f64],
    crack: Crack,
) -> f64 {
    let b = crack.b();
    let x = values(grid, nodes, volume, d);
    let bulk: f64 = (0..volume.len())
        .filter(|&p| volume[p] > 0.0)
        .map(|p| {
            let z = 1.0 - x[p];
            volume[p] * (z * z * a[p] - z * z * z * c[p] / 3.0 + b * x[p])
        })
        .sum();
    bulk + b * crack.eps * crack.eps * dot(d, &laplacian_times(nodes, d))
}

/// The surface functional `(3/8) delta Gc int (d / eps + eps |grad d|^2)`
/// of the nodal field `d`, with the problem's quadrature: reported beside
/// the fracture work, never booked (the theory has no energy identity for
/// it: Larsen, Dolbow and Lopez-Pamies 2024, sec. 2.3).
pub(crate) fn surface_functional(
    (grid, nodes): (&Grid, &Nodes),
    volume: &[f64],
    d: &[f64],
    crack: Crack,
) -> f64 {
    let b = crack.b();
    let x = values(grid, nodes, volume, d);
    let value: f64 = (0..volume.len()).map(|p| volume[p] * b * x[p]).sum();
    value + b * crack.eps * crack.eps * dot(d, &laplacian_times(nodes, d))
}

/// `E_f`'s gradient in the nodal coefficients, `g_I = sum_p V_p h_p'(d_p)
/// N_pI + 2 b eps^2 (L d)_I`, `h_p'(x) = -2 (1 - x) a_p + (1 - x)^2 c_p + b`.
pub(crate) fn fracture_gradient(
    (reach, nodes): (&Reach, &Nodes),
    (volume, (a, c)): (&[f64], (&[f64], &[f64])),
    d: &[f64],
    crack: Crack,
) -> Vec<f64> {
    let b = crack.b();
    let spread = 2.0 * b * crack.eps * crack.eps;
    let mut g: Vec<f64> = laplacian_times(nodes, d)
        .into_iter()
        .map(|v| spread * v)
        .collect();
    for p in (0..volume.len()).filter(|&p| volume[p] > 0.0) {
        let weights = reach.at(p);
        let x: f64 = weights.iter().map(|&(k, w, _)| w * d[k]).sum();
        let z = 1.0 - x;
        let slope = volume[p] * (-2.0 * z * a[p] + z * z * c[p] + b);
        for &(k, w, _) in weights {
            g[k] += slope * w;
        }
    }
    g
}

/// Each node's gradient round-off: the sizes of `fracture_gradient`'s terms,
/// `sum_p V_p (2 (1 - x) |a_p| + (1 - x)^2 |c|_p + b) N_pI + 2 b eps^2 sum_J
/// |L_IJ d_J|`, and their counts (three per particle reaching the node, its
/// slope's three terms, and each nonzero of the row of `L`): the round-off
/// of a sum of `m` terms is at most `(m - 1) eps` times their sizes (near a
/// nucleation threshold the terms cancel to far below them). `|c|_p` is the
/// size of `c_p`'s own terms (`drive_size`: `c` is itself a cancellation
/// near the strength surface). Plus the round-off the slope carries in from
/// `x_p = sum_k N_k d_k` (`(n - 1) eps sum_k |N_k d_k|` for `n` nodes, and
/// `eps` for `1 - x`), through `h'' = 2a - 2(1 - x)c`: `V_p |h''| dx N_pI`
/// (derived: `dh' = h'' dx`). Returned per node: the sizes, the counts and
/// the carried part (`Noise::at`).
fn gradient_noise(
    (reach, nodes): (&Reach, &Nodes),
    (volume, (a, c)): (&[f64], (&[f64], &[f64])),
    (d, c_size): (&[f64], &[f64]),
    crack: Crack,
) -> Noise {
    let b = crack.b();
    let spread = 2.0 * b * crack.eps * crack.eps;
    let n = nodes.len();
    let mut size: Vec<f64> = (0..n)
        .map(|i| {
            spread
                * nodes
                    .laplacian_row(i)
                    .iter()
                    .fold(0.0, |sum, &(j, l)| sum + (l * d[j]).abs())
        })
        .collect();
    let mut count: Vec<f64> = (0..n)
        .map(|i| {
            nodes
                .laplacian_row(i)
                .iter()
                .filter(|&&(_, l)| l != 0.0)
                .count() as f64
        })
        .collect();
    let mut carried = vec![0.0; n];
    for p in (0..volume.len()).filter(|&p| volume[p] > 0.0) {
        let weights = reach.at(p);
        let x: f64 = weights.iter().map(|&(k, w, _)| w * d[k]).sum();
        let x_size: f64 = weights.iter().map(|&(k, w, _)| (w * d[k]).abs()).sum();
        let dx = ((weights.len() as f64 - 1.0).max(0.0) * x_size + 1.0) * f64::EPSILON;
        let z = 1.0 - x;
        let term = volume[p] * (2.0 * z * a[p].abs() + z * z * c_size[p] + b);
        let through = volume[p] * (2.0 * a[p] - 2.0 * z * c[p]).abs() * dx;
        for &(k, w, _) in weights {
            size[k] += term * w;
            count[k] += 3.0;
            carried[k] += through * w;
        }
    }
    Noise {
        size,
        count,
        carried,
    }
}

/// A gradient's round-off parts per node (`gradient_noise`).
struct Noise {
    size: Vec<f64>,
    count: Vec<f64>,
    carried: Vec<f64>,
}

impl Noise {
    /// Node `i`'s round-off with `extra` more terms of sizes `extra_size`
    /// summed into it: `(m - 1) eps` times the sizes, plus the carried part.
    fn at(&self, i: usize, (extra, extra_size): (f64, f64)) -> f64 {
        (self.count[i] + extra - 1.0).max(0.0) * f64::EPSILON * (self.size[i] + extra_size)
            + self.carried[i]
    }
}

/// Why the damage step stopped without an answer: the subproblem's
/// failure (the guard's structural test included), no decrease of `E_f`
/// down to the search's floor, or the iteration cap. Each refuses the try.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Refused {
    /// A particle's drive is not finite (its law's energy or Biot stress at
    /// a degenerate deformation): the problem is not defined, never solved
    /// on NaN.
    NonFiniteDrive,
    Subproblem(Failed),
    NoDecrease,
    Cap(usize),
}

/// One step's damage: the end field, the last subproblem's answer and the
/// counts.
pub(crate) struct Damaged {
    pub(crate) end: Vec<f64>,
    /// Whether an upper bound (`d1_I <= 1`) carries a positive multiplier.
    pub(crate) bound_active: bool,
    /// The exact Kuhn-Tucker residual of `E_f` at `end`, each node's over its
    /// gradient's round-off (`(m - 1) eps` times its terms' sizes; at most 1
    /// is a Kuhn-Tucker point to round-off), and the subproblems' unresolved
    /// multipliers (`active_set::Solved::unresolved`).
    pub(crate) kkt: f64,
    pub(crate) unresolved: usize,
    /// The iterations (models built), and the subproblems' iterations and
    /// zero-length steps summed.
    pub(crate) iterations: usize,
    pub(crate) subproblem_iterations: usize,
    pub(crate) zero_steps: usize,
}

/// One step's damage problem (module doc): what stays fixed while it is
/// solved.
struct Problem<'a> {
    nodes: &'a Nodes,
    reach: Reach,
    volume: &'a [f64],
    drives: &'a Drives,
    /// The start field, each node's lower bound.
    d0: &'a [f64],
    crack: Crack,
    /// The nodes not yet broken (`d0_I < 1`), the problem's unknowns, and
    /// each node's place among them (`usize::MAX` for a broken one).
    free: Vec<usize>,
    unknown: Vec<usize>,
    /// How many connected components the particle-node graph has.
    components: usize,
}

/// The subproblems' counts summed over a solve (`Damaged`'s fields of the
/// same names).
#[derive(Default)]
struct Counts {
    subproblem_iterations: usize,
    zero_steps: usize,
    unresolved: usize,
}

impl<'a> Problem<'a> {
    /// Refuses a drive that is not finite before anything is formed from it.
    fn new(
        (grid, nodes): (&Grid, &'a Nodes),
        (volume, drives): (&'a [f64], &'a Drives),
        d0: &'a [f64],
        crack: Crack,
    ) -> Result<Self, Refused> {
        let (a, c) = (&drives.a, &drives.c);
        if (0..volume.len()).any(|p| volume[p] > 0.0 && !(a[p].is_finite() && c[p].is_finite())) {
            return Err(Refused::NonFiniteDrive);
        }
        let reach = Reach::of(grid, nodes, volume.len());
        let all = nodes.len();
        let free: Vec<usize> = (0..all).filter(|&i| d0[i] < 1.0).collect();
        let mut unknown = vec![usize::MAX; all];
        for (k, &i) in free.iter().enumerate() {
            unknown[i] = k;
        }
        Ok(Self {
            nodes,
            reach,
            volume,
            drives,
            d0,
            crack,
            free,
            unknown,
            components: nodes.component.iter().max().map_or(0, |&q| q + 1),
        })
    }

    /// `E_f`'s gradient at `d` and its round-off parts.
    fn gradient(&self, d: &[f64]) -> (Vec<f64>, Noise) {
        let space = (&self.reach, self.nodes);
        let drive = (self.drives.a.as_slice(), self.drives.c.as_slice());
        let g = fracture_gradient(space, (self.volume, drive), d, self.crack);
        let at = (d, self.drives.c_size.as_slice());
        let noise = gradient_noise(space, (self.volume, drive), at, self.crack);
        (g, noise)
    }

    /// Node `i`'s Kuhn-Tucker residual at `d` with gradient `g`: the gradient
    /// of a free node, the wrong-signed one of a node on a bound.
    fn kkt_residual(&self, d: &[f64], g: &[f64], i: usize) -> f64 {
        if d[i] == self.d0[i] {
            (-g[i]).max(0.0)
        } else if d[i] == 1.0 {
            g[i].max(0.0)
        } else {
            g[i].abs()
        }
    }

    /// Whether every node meets its Kuhn-Tucker condition to its gradient's
    /// round-off, `(m - 1) eps` times its terms' sizes: a first-order test, so
    /// the field is resolved to round-off, not to its square root as an energy
    /// test would give.
    fn is_kkt_point(&self, d: &[f64], (g, noise): (&[f64], &Noise)) -> bool {
        self.free
            .iter()
            .all(|&i| self.kkt_residual(d, g, i) <= noise.at(i, (0.0, 0.0)))
    }

    /// The model's Hessian on the unknowns at `d` (dense, row-major), and
    /// which components hold a particle with curvature (`G_p > 0`).
    fn hessian(&self, d: &[f64]) -> (Vec<f64>, Vec<bool>) {
        let (a, c) = (&self.drives.a, &self.drives.c);
        let (volume, unknown) = (self.volume, &self.unknown);
        let m = self.free.len();
        let mut h = vec![0.0; m * m];
        let mut curved = vec![false; self.components];
        for p in (0..volume.len()).filter(|&p| volume[p] > 0.0) {
            let weights = self.reach.at(p);
            let x: f64 = weights.iter().map(|&(k, w, _)| w * d[k]).sum();
            let exact = 2.0 * a[p] - 2.0 * (1.0 - x) * c[p];
            let curvature = if exact > 0.0 { exact } else { 2.0 * a[p] };
            if curvature == 0.0 {
                continue;
            }
            curved[self.nodes.particle_component[p]] = true;
            let point = volume[p] * curvature;
            for &(i, wi, _) in weights {
                if unknown[i] == usize::MAX {
                    continue;
                }
                for &(j, wj, _) in weights {
                    if unknown[j] != usize::MAX {
                        h[unknown[i] * m + unknown[j]] += point * wi * wj;
                    }
                }
            }
        }
        let spread = 2.0 * self.crack.b() * self.crack.eps * self.crack.eps;
        for (k, &i) in self.free.iter().enumerate() {
            for &(j, l) in self.nodes.laplacian_row(i) {
                if unknown[j] != usize::MAX {
                    h[k * m + unknown[j]] += spread * l;
                }
            }
        }
        (h, curved)
    }

    /// Where each unknown of `d` sits against its bounds.
    fn working_set(&self, d: &[f64]) -> Vec<Bound> {
        self.free
            .iter()
            .map(|&i| {
                if d[i] == self.d0[i] {
                    Bound::Lower
                } else if d[i] == 1.0 {
                    Bound::Upper
                } else {
                    Bound::Free
                }
            })
            .collect()
    }

    /// The structural test of a singular `G_FF` (module doc): a component
    /// wholly free with no curved particle.
    fn is_singular(&self, working: &[Bound], curved: &[bool]) -> bool {
        let mut wholly_free = vec![true; self.components];
        for (i, &k) in self.unknown.iter().enumerate() {
            if k == usize::MAX || working[k] != Bound::Free {
                wholly_free[self.nodes.component[i]] = false;
            }
        }
        (0..self.components).any(|q| wholly_free[q] && !curved[q])
    }

    /// The quadratic subproblem: the minimiser of the model (Hessian `h`,
    /// gradient `g` at `d`) within the bounds, from `d` with the working set
    /// `working`, and the largest move it makes in the scaled unknowns. Solved
    /// with Jacobi scaling (the gradient term makes every diagonal entry
    /// positive): `y_k = s_k d_k`, a box stays a box.
    fn solve_subproblem(
        &self,
        (h, working): (&[f64], &[Bound]),
        (d, g, g_noise): (&[f64], &[f64], &Noise),
        (step_tolerance, cap): (f64, usize),
        counts: &mut Counts,
    ) -> Result<(Vec<f64>, f64), Failed> {
        let (free, d0) = (&self.free, self.d0);
        let m = free.len();
        let scale: Vec<f64> = (0..m).map(|k| h[k * m + k].sqrt()).collect();
        let mut hs = vec![0.0; m * m];
        let mut cs = vec![0.0; m];
        let mut cs_noise = vec![0.0; m];
        for k in 0..m {
            let mut linear = g[free[k]];
            let (mut size, mut count) = (0.0, 0.0);
            for l in 0..m {
                linear -= h[k * m + l] * d[free[l]];
                if h[k * m + l] != 0.0 {
                    size += (h[k * m + l] * d[free[l]]).abs();
                    count += 1.0;
                }
                hs[k * m + l] = h[k * m + l] / (scale[k] * scale[l]);
            }
            cs[k] = linear / scale[k];
            cs_noise[k] = g_noise.at(free[k], (count, size)) / scale[k];
        }
        let lower: Vec<f64> = (0..m).map(|k| scale[k] * d0[free[k]]).collect();
        let upper = scale.clone();
        let start: Vec<f64> = (0..m)
            .map(|k| match working[k] {
                Bound::Lower => lower[k],
                Bound::Upper => upper[k],
                Bound::Free => scale[k] * d[free[k]],
            })
            .collect();
        let solved = active_set::solve(
            (&hs, m),
            (&cs, &cs_noise),
            (&lower, &upper),
            (&start, working),
            (step_tolerance, cap),
        )?;
        counts.subproblem_iterations += solved.iterations;
        counts.zero_steps += solved.zero_steps;
        counts.unresolved += solved.unresolved;
        // The nodes on a bound are set exactly on it.
        let mut target = d.to_vec();
        for (k, &i) in free.iter().enumerate() {
            target[i] = match solved.working[k] {
                Bound::Lower => d0[i],
                Bound::Upper => 1.0,
                Bound::Free => solved.x[k] / scale[k],
            };
        }
        let moved = (0..m).fold(0.0f64, |w, k| {
            w.max((scale[k] * (target[free[k]] - d[free[k]])).abs())
        });
        Ok((target, moved))
    }

    /// The solve's result at `end`: its exact Kuhn-Tucker residual over each
    /// node's gradient round-off (`gradient_noise`; at most 1 is a Kuhn-Tucker
    /// point to round-off), and whether an upper bound holds with a multiplier
    /// (`-g`) beyond that round-off.
    fn solution(&self, end: Vec<f64>, iterations: usize, counts: &Counts) -> Damaged {
        let (g_end, noise) = self.gradient(&end);
        let kkt = self
            .free
            .iter()
            .map(|&i| {
                self.kkt_residual(&end, &g_end, i) / noise.at(i, (0.0, 0.0)).max(f64::MIN_POSITIVE)
            })
            .fold(0.0f64, f64::max);
        let bound_active = self
            .free
            .iter()
            .any(|&i| end[i] == 1.0 && -g_end[i] > noise.at(i, (0.0, 0.0)));
        Damaged {
            end,
            bound_active,
            kkt,
            unresolved: counts.unresolved,
            iterations,
            subproblem_iterations: counts.subproblem_iterations,
            zero_steps: counts.zero_steps,
        }
    }
}

/// The backtracking line search on the exact change of `E_f` from `d` towards
/// `target`, of slope `slope` there (Nocedal and Wright, Algorithm 3.1 with
/// condition 3.4): the first trial that meets Armijo's condition.
fn backtracking_line_search(
    d: &[f64],
    target: Vec<f64>,
    change: &Change,
    slope: f64,
) -> Result<Vec<f64>, Refused> {
    // The book's iteration parameters, and the floor of the Newton search in
    // `solve.rs`.
    const ARMIJO_C1: f64 = 1e-4;
    const CONTRACTION: f64 = 0.5;
    const SHORTEST_STEP: f64 = 1e-12;
    let mut t = 1.0;
    loop {
        // Armijo's condition on the exact change (`Change`), not on two
        // evaluations of `E_f`. A change that is not a number never meets it.
        if change.at(t).0 <= ARMIJO_C1 * t * slope {
            break;
        }
        t *= CONTRACTION;
        if t < SHORTEST_STEP {
            return Err(Refused::NoDecrease);
        }
    }
    if t == 1.0 {
        return Ok(target);
    }
    Ok(d.iter()
        .zip(&target)
        .map(|(&x, &y)| x + t * (y - x))
        .collect())
}

/// The step's damage from the start field `d0` (nodal) under the
/// particles' drives `(a, c)` at the step's end (`particle_drive`), by the
/// module doc's iteration from `d1 = d0`; the subproblems' zero-step test
/// `step_tolerance` in the scaled unknowns, at most `cap` iterations of
/// either.
pub(crate) fn step_damage(
    (grid, nodes): (&Grid, &Nodes),
    (volume, drives): (&[f64], &Drives),
    d0: &[f64],
    crack: Crack,
    (step_tolerance, cap): (f64, usize),
) -> Result<Damaged, Refused> {
    let problem = Problem::new((grid, nodes), (volume, drives), d0, crack)?;
    let volume_drive = (volume, (drives.a.as_slice(), drives.c.as_slice()));
    let mut counts = Counts::default();
    let mut d = d0.to_vec();
    for iteration in 0..cap {
        let (g, g_noise) = problem.gradient(&d);
        if problem.is_kkt_point(&d, (&g, &g_noise)) {
            #[cfg(all(test, feature = "experimental"))]
            hooks::add_damage_stop(0);
            return Ok(problem.solution(d, iteration, &counts));
        }
        let (h, curved) = problem.hessian(&d);
        let working = problem.working_set(&d);
        // The guard, never a regularisation.
        if problem.is_singular(&working, &curved) {
            return Err(Refused::Subproblem(Failed::Singular));
        }
        let (target, moved) = problem
            .solve_subproblem(
                (&h, &working),
                (&d, &g, &g_noise),
                (step_tolerance, cap),
                &mut counts,
            )
            .map_err(Refused::Subproblem)?;
        // Stop when the model's step is zero to the active set's test, or its
        // predicted decrease (at most `|g . s|`) is below the round-off of the
        // exact change along the step (`Change::round_off`): a first-order
        // test alone runs to the cap on steps of round-off size, and the
        // round-off of two evaluations of `E_f` would stop it while the model
        // still moves. The model's minimiser is then the answer: its working
        // set is the model's exact Kuhn-Tucker point at `d`, so the start of a
        // crack is not lost to a step below round-off. Its exact Kuhn-Tucker
        // residual is reported (`Damaged::kkt`).
        let slope: f64 = problem
            .free
            .iter()
            .map(|&i| g[i] * (target[i] - d[i]))
            .sum();
        let step: Vec<f64> = target.iter().zip(&d).map(|(y, x)| y - x).collect();
        let change = Change::new((&problem.reach, nodes), volume_drive, (&d, &step), crack);
        if moved <= step_tolerance || -slope <= change.round_off(1.0) {
            #[cfg(all(test, feature = "experimental"))]
            hooks::add_damage_stop(if moved <= step_tolerance { 1 } else { 2 });
            return Ok(problem.solution(target, iteration + 1, &counts));
        }
        d = backtracking_line_search(&d, target, &change, slope)?;
    }
    Err(Refused::Cap(cap))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::materials::solid::phase_field::{
        Strength, corotated_hydrostatic_energy, corotated_uniaxial_energy, kamarei_fitted_delta,
        plane_strain_biot_principal,
    };

    /// The particles at quarter cells (four a cell, the centred spawn
    /// lattice's) over a block of `width` by `height` metres in cells of `h`
    /// metres, inside a grid 2 cells wider on every side, no wall.
    fn body_at(width: f64, height: f64, h: f64) -> (Grid, Nodes, Vec<DVec2>, Vec<f64>) {
        let (nx, ny) = ((width / h).round() as usize, (height / h).round() as usize);
        // The grid keeps its cell width in `f32`: the positions are laid
        // out in that same width, as the solver's reference positions are.
        let h = f64::from(h as f32);
        let mut x = Vec::new();
        for j in 0..2 * ny {
            for i in 0..2 * nx {
                x.push(DVec2::new(
                    (2.0 + (i as f64 + 0.5) * 0.5) * h,
                    (2.0 + (j as f64 + 0.5) * 0.5) * h,
                ));
            }
        }
        let volume = vec![0.25 * h * h; x.len()];
        let mass: Vec<f64> = volume.iter().map(|v| 1500.0 * v).collect();
        let layout = GridLayout::new(nx + 4, ny + 4, h as f32);
        let open = |_: usize, _: usize, _: usize| None;
        let grid = Grid::new(&layout, &x, (&mass, &volume), &open, Some(0.75));
        let nodes = Nodes::of(&grid, &x, &volume);
        (grid, nodes, x, volume)
    }

    fn solve(
        (grid, nodes): (&Grid, &Nodes),
        (volume, (a, c)): (&[f64], (&[f64], &[f64])),
        d0: &[f64],
        crack: Crack,
    ) -> Damaged {
        let drives = Drives {
            a: a.to_vec(),
            c: c.to_vec(),
            c_size: c.iter().map(|v| v.abs()).collect(),
        };
        step_damage((grid, nodes), (volume, &drives), d0, crack, (1e-14, 10_000))
            .unwrap_or_else(|refused| panic!("damage step refused: {refused:?}"))
    }

    /// Test constants of the bar tests: Kamarei's PDMS strengths and one of
    /// their toughnesses (their Table 1), on a corotated law of test moduli
    /// (not PDMS's law: the strength's stretch is about 10 %).
    const STRENGTH: Strength = Strength {
        tensile: 0.24e6,
        hydrostatic: 0.36e6,
    };
    const GC: f64 = 75.0;
    const MU: f64 = 1.3e6;

    /// A uniform drive gives the homogeneous damage, the root of `h'(x) =
    /// 0`: with `c = 0`, `1 - x = b / (2 a)`; with `c < 0`, `c z^2 - 2 a z + b
    /// = 0`, `z = (a - sqrt(a^2 - b c)) / c`.
    #[test]
    fn a_uniform_drive_gives_the_homogeneous_damage() {
        let (grid, nodes, _, volume) = body_at(0.04, 0.02, 0.005);
        let crack = Crack {
            gc: 20.0,
            eps: 0.01,
            delta: 1.0,
        };
        let b = crack.b();
        for c_value in [0.0, -0.8 * b] {
            let a = vec![2.5 * b; volume.len()];
            let c = vec![c_value; volume.len()];
            let d0 = vec![0.0; nodes.len()];
            let out = solve((&grid, &nodes), (&volume, (&a, &c)), &d0, crack);
            let z = if c_value == 0.0 {
                b / (2.0 * a[0])
            } else {
                (a[0] - (a[0] * a[0] - b * c_value).sqrt()) / c_value
            };
            for p in 0..volume.len() {
                let (x, _) = nodes.read(&grid, &out.end, p);
                assert!(
                    (x - (1.0 - z)).abs() <= 1e-10,
                    "c {c_value}: particle {p}: {x} against {}",
                    1.0 - z
                );
            }
            assert!(!out.bound_active);
            println!(
                "uniform drive, c {c_value:.3e}: {} models, {} subproblem iterations, KKT residual {:.2e}, unresolved {}",
                out.iterations, out.subproblem_iterations, out.kkt, out.unresolved
            );
            // At most a few times the gradient's round-off.
            assert!(
                out.kkt <= 16.0,
                "KKT residual over its round-off {:e}",
                out.kkt
            );
        }
    }

    /// The exact change along a step (`Change`) against the difference of two
    /// evaluations of `E_f`, for steps where that difference is accurate.
    #[test]
    fn the_exact_change_is_the_functionals_difference() {
        let (grid, nodes, x, volume) = body_at(0.04, 0.02, 0.005);
        let crack = Crack {
            gc: 20.0,
            eps: 0.008,
            delta: 1.7,
        };
        let b = crack.b();
        let a: Vec<f64> = x.iter().map(|q| b * (1.0 + (40.0 * q.x).sin())).collect();
        let c: Vec<f64> = x.iter().map(|q| b * (60.0 * q.y).cos()).collect();
        let d: Vec<f64> = (0..nodes.len())
            .map(|i| 0.3 + 0.2 * (i as f64 * 0.7).sin())
            .collect();
        let s: Vec<f64> = (0..nodes.len())
            .map(|i| 0.1 * (i as f64 * 1.3).cos())
            .collect();
        let f = |d: &[f64]| fracture_functional((&grid, &nodes), (&volume, (&a, &c)), d, crack);
        let reach = Reach::of(&grid, &nodes, volume.len());
        let change = Change::new((&reach, &nodes), (&volume, (&a, &c)), (&d, &s), crack);
        for t in [1.0, 0.5, 0.125] {
            let moved: Vec<f64> = d.iter().zip(&s).map(|(x, y)| x + t * y).collect();
            let difference = f(&moved) - f(&d);
            let (exact, size) = change.at(t);
            assert!(
                (exact - difference).abs() <= 1e-10 * size,
                "t {t}: {exact:e} against {difference:e}"
            );
        }
    }

    /// `E_f`'s gradient against central differences, at a field
    /// inside the box under drives of both signs.
    #[test]
    fn the_gradient_is_the_functionals_derivative() {
        let (grid, nodes, x, volume) = body_at(0.04, 0.02, 0.005);
        let crack = Crack {
            gc: 20.0,
            eps: 0.008,
            delta: 1.7,
        };
        let b = crack.b();
        let a: Vec<f64> = x.iter().map(|q| b * (1.0 + (40.0 * q.x).sin())).collect();
        let c: Vec<f64> = x.iter().map(|q| b * (60.0 * q.y).cos()).collect();
        let d: Vec<f64> = (0..nodes.len())
            .map(|i| 0.3 + 0.2 * (i as f64 * 0.7).sin())
            .collect();
        let reach = Reach::of(&grid, &nodes, volume.len());
        let g = fracture_gradient((&reach, &nodes), (&volume, (&a, &c)), &d, crack);
        let f = |d: &[f64]| fracture_functional((&grid, &nodes), (&volume, (&a, &c)), d, crack);
        let step = 1e-6;
        let size = g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for i in (0..nodes.len()).step_by(7) {
            let (mut up, mut down) = (d.clone(), d.clone());
            up[i] += step;
            down[i] -= step;
            let differenced = (f(&up) - f(&down)) / (2.0 * step);
            assert!(
                (differenced - g[i]).abs() <= 1e-6 * size,
                "node {i}: {} against {differenced}",
                g[i]
            );
        }
    }

    /// The surface term's normalisation: with no drive and `d = 1`
    /// held on a knot line across a strip (two adjacent node columns fixed
    /// at 1: on the knot line between them only their two splines are
    /// nonzero, each 1/2), the minimiser approaches the optimal AT1 profile
    /// `(1 - |x| / (2 eps))^2` on `|x| <= 2 eps`, whose surface functional is
    /// exactly `delta Gc` per unit crack length. With a gradient
    /// coefficient off by `3/4` it would tend to `sqrt(3/4) delta Gc`. The
    /// relative gap must fall as `h / eps` falls.
    #[test]
    fn a_held_line_gives_delta_gc_per_length() {
        let crack = Crack {
            gc: 1.0,
            eps: 0.004,
            delta: 1.0,
        };
        let mut gaps = Vec::new();
        for refine in [2.0, 4.0, 8.0, 16.0] {
            // A strip four cells high (the profile does not vary along the
            // line), six `eps` wide (the support is `2 eps` on each side).
            let h = crack.eps / refine;
            let height = 4.0 * h;
            let (grid, nodes, x, volume) = body_at(6.0 * crack.eps, height, h);
            let lattice = grid.lattices[0];
            let column = |i: usize| (nodes.face[i] - lattice.start) % lattice.ni;
            let middle = lattice.ni / 2;
            let mut d0 = vec![0.0; nodes.len()];
            for (i, value) in d0.iter_mut().enumerate() {
                if column(i) == middle - 1 || column(i) == middle {
                    *value = 1.0;
                }
            }
            let zero = vec![0.0; volume.len()];
            let out = solve((&grid, &nodes), (&volume, (&zero, &zero)), &d0, crack);
            let surface = surface_functional((&grid, &nodes), &volume, &out.end, crack);
            let expected = crack.delta * crack.gc * 4.0 * f64::from(h as f32);
            let gap = surface / expected - 1.0;
            // The support's half width: the particles the damage reaches,
            // their span along the strip (to the particles' spacing, h / 2).
            let reached: Vec<f64> = (0..x.len())
                .filter(|&p| nodes.read(&grid, &out.end, p).0 > 0.0)
                .map(|p| x[p].x)
                .collect();
            let (low, high) = reached
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, u), &v| {
                    (l.min(v), u.max(v))
                });
            println!(
                "held line, h = eps/{refine}: surface / (delta Gc H) - 1 = {gap:+.3e}, support half width / (2 eps) = {:.4}, KKT {:.2e}",
                0.5 * (high - low) / (2.0 * crack.eps),
                out.kkt
            );
            gaps.push(gap);
        }
        for pair in gaps.windows(2) {
            assert!(pair[1].abs() < pair[0].abs(), "{gaps:?}");
        }
        assert!(gaps[3].abs() < 0.05, "{gaps:?}");
    }

    /// The uniform drive `(a, c)` of a plane-strain state with principal
    /// stretches `(s1, s2)` (`s_3 = 1`) on the corotated law.
    fn state_drive(s: [f64; 2], lambda: f64, drive: &DruckerPragerDrive) -> (f64, f64, [f64; 3]) {
        let c = DMat2::from_diagonal(DVec2::new(s[0] * s[0], s[1] * s[1]));
        let t = plane_strain_biot_principal(c, lambda, MU);
        let j = s[0] * s[1];
        let w =
            MU * ((s[0] - 1.0).powi(2) + (s[1] - 1.0).powi(2)) + 0.5 * lambda * (j - 1.0).powi(2);
        let (a, c) = particle_drive(w, t, drive);
        (a, c, t)
    }

    /// The lateral stretch of a plane-strain bar with free sides at axial
    /// stretch `s1`: `t_2 = 2 mu (l - 1) + lambda (J - 1) J / l = 0`, `J = s1
    /// l`, by Newton from 1 until the residual stops decreasing.
    fn free_side_stretch(s1: f64, lambda: f64) -> f64 {
        let residual = |l: f64| 2.0 * MU * (l - 1.0) + lambda * (s1 * l - 1.0) * s1;
        let slope = 2.0 * MU + lambda * s1 * s1;
        let mut l = 1.0;
        for _ in 0..100 {
            let next = l - residual(l) / slope;
            if residual(next).abs() >= residual(l).abs() {
                break;
            }
            l = next;
        }
        l
    }

    /// Whether the damage step nucleates (any node leaves 0) on a block
    /// uniformly at the axial stretch `s1` with free sides.
    fn nucleates(s1: f64, lambda: f64, crack: Crack, drive: &DruckerPragerDrive) -> bool {
        let (grid, nodes, _, volume) = body_at(0.02, 0.01, 0.005);
        let (a, c, _) = state_drive([s1, free_side_stretch(s1, lambda)], lambda, drive);
        let (a, c) = (vec![a; volume.len()], vec![c; volume.len()]);
        let d0 = vec![0.0; nodes.len()];
        let out = solve((&grid, &nodes), (&volume, (&a, &c)), &d0, crack);
        out.end.iter().any(|&v| v > 0.0)
    }

    /// The axial stretch at which the damage step first nucleates, by
    /// bisection on `nucleates` to adjacent floats, and the Biot stress
    /// there.
    fn nucleation(lambda: f64, crack: Crack, drive: &DruckerPragerDrive) -> (f64, [f64; 3]) {
        let (mut low, mut high) = (1.0, 1.5);
        assert!(!nucleates(low, lambda, crack, drive) && nucleates(high, lambda, crack, drive));
        for _ in 0..200 {
            let mid = 0.5 * (low + high);
            if mid <= low || mid >= high {
                break;
            }
            if nucleates(mid, lambda, crack, drive) {
                high = mid;
            } else {
                low = mid;
            }
        }
        let (_, _, t) = state_drive([high, free_side_stretch(high, lambda)], lambda, drive);
        (high, t)
    }

    fn drive_for(lambda: f64, crack: Crack) -> DruckerPragerDrive {
        let w_ts = corotated_uniaxial_energy(STRENGTH.tensile, lambda, MU).unwrap();
        let w_hs = corotated_hydrostatic_energy(STRENGTH.hydrostatic, lambda, MU).unwrap();
        DruckerPragerDrive::new(STRENGTH, (w_ts, w_hs), (crack.delta, crack.gc, crack.eps))
    }

    /// With `lambda = 0` the free-sided plane-strain bar is in 3D
    /// uniaxial tension (`t_2 = t_3 = 0`), so the damage step nucleates at
    /// `t_1 = s_ts` exactly, for every `eps` and every `delta` (Kamarei
    /// condition 14_1), to the drive's round-off.
    #[test]
    fn the_bar_nucleates_at_its_tensile_strength_for_every_eps() {
        let w_ts = corotated_uniaxial_energy(STRENGTH.tensile, 0.0, MU).unwrap();
        for eps in [2e-3, 1e-3, 5e-4] {
            for delta in [1.0, kamarei_fitted_delta(STRENGTH, w_ts, GC, eps)] {
                let crack = Crack { gc: GC, eps, delta };
                let drive = drive_for(0.0, crack);
                let (s1, t) = nucleation(0.0, crack, &drive);
                let (axial, lateral) = (t[0].max(t[1]), t[0].min(t[1]));
                let gap = axial / STRENGTH.tensile - 1.0;
                println!(
                    "uniaxial nucleation, eps {eps:e}, delta {delta:.3}: stretch {s1:.12}, t {t:?}, t1 / s_ts - 1 = {gap:+.3e}, b / W_ts {:.2}",
                    crack.b() / w_ts
                );
                // The lateral stress at the eigen-decomposition's round-off.
                assert!(
                    lateral.abs() <= 1e-12 * STRENGTH.tensile && t[2] == 0.0,
                    "{t:?}"
                );
                assert!(gap.abs() <= 1e-10, "eps {eps}, delta {delta}: {gap:e}");
            }
        }
    }

    /// With `lambda > 0` the bar's out-of-plane stress is not zero,
    /// so nucleation sits on `F(S) = 0` only as `eps -> 0` (Kamarei eq. 12).
    /// `delta` is Kamarei's fitted eq. 25, a declared start until this
    /// engine's pure-shear calibration. Measured: `F(S*) / s_ts` at `eps`,
    /// `eps/2`, `eps/4`, `eps/8`, and its order; it must fall.
    #[test]
    fn the_bar_nucleation_approaches_the_strength_surface() {
        let lambda = 2.0e6;
        let w_ts = corotated_uniaxial_energy(STRENGTH.tensile, lambda, MU).unwrap();
        let mut gaps = Vec::new();
        for eps in [4e-3, 2e-3, 1e-3, 5e-4] {
            let crack = Crack {
                gc: GC,
                eps,
                delta: kamarei_fitted_delta(STRENGTH, w_ts, GC, eps),
            };
            let drive = drive_for(lambda, crack);
            let (s1, t) = nucleation(lambda, crack, &drive);
            // The uniform state's scalar root of `2 W H - c_0 - b = 0`, by
            // bisection on its sign to adjacent floats: the solver must
            // match it to round-off.
            let release = |s: f64| {
                let (a, c, _) = state_drive([s, free_side_stretch(s, lambda)], lambda, &drive);
                2.0 * a - c - crack.b()
            };
            let (mut low, mut high) = (1.0, 1.5);
            for _ in 0..200 {
                let mid = 0.5 * (low + high);
                if mid <= low || mid >= high {
                    break;
                }
                if release(mid) > 0.0 {
                    high = mid;
                } else {
                    low = mid;
                }
            }
            assert!(
                (s1 - high).abs() <= 1e-12 * s1,
                "eps {eps}: solver {s1}, scalar root {high}"
            );
            let gap = STRENGTH.surface(t) / STRENGTH.tensile;
            gaps.push(gap);
            println!(
                "surface approach, eps {eps:e}, delta {:.3}: stretch {s1:.10}, t {t:?}, F(S*) / s_ts = {gap:+.4e}",
                crack.delta
            );
        }
        // With `delta` from eq. 25 (`delta ~ 1/eps`) the gap is `O(eps^2)`
        // asymptotically: the observed order climbs toward 2.
        for pair in gaps.windows(2) {
            println!(
                "surface approach, order {:.3}",
                (pair[0] / pair[1]).abs().log2()
            );
            assert!(pair[1].abs() < pair[0].abs(), "{gaps:?}");
        }
    }
}
