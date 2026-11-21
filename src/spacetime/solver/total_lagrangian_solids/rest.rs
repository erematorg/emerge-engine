//! A lone body resting on the walls carried by its constrained modes: the
//! exact solution of the linearised elastic problem with its held contacts
//! as bilateral constraints, valid while Signorini's conditions hold as
//! equalities (every held multiplier compressive) and no other point
//! reaches a wall. Every change of the held set, every release and every
//! impact stays with the step.
//!
//! The held conditions are the step's own weighted gaps (`weighted_gap`),
//! `G u + g = 0`. Their Lagrangian, `L = T - U + lambda^T (G u + g)`, gives
//! `M u'' + K u = f + G^T lambda` (Kerstens, *A review of methods for
//! constrained eigenvalue problems*, HERON 50(2), 2005, sec. 2, Dowell's
//! method, eqs. 4-10). On the null space of `G`, `u = u_0 + Z w`, the
//! multipliers drop out: `Z^T M Z w'' + Z^T K Z w = Z^T (f - K u_0)`, a
//! standard symmetric problem, solved for its modes as the free body's are
//! (`total_lagrangian::eigen_pairs`); each mode is a forced undamped
//! oscillator, exact. The multipliers follow from the constraint's second
//! derivative, `G M^-1 G^T lambda = G M^-1 (K u - f)`, linear in the modal
//! state; their least value over the rest is bounded from the modes'
//! amplitudes, so a rest frame is flown only while every held multiplier
//! provably stays compressive and every other contact point provably stays
//! clear.
//!
//! On Coulomb walls a held contact sticks: its tangential motion is zero and
//! its friction lies inside the cone, `|lambda_T| < mu lambda_N`, doing no
//! work (Chawla and Laursen, IJNME 42 (1998), eqs. 35-36; Love and Laursen,
//! CMAME 192 (2003), eq. 70). Each held condition then holds its tangential
//! gap too, a second row on the wall's other axis with the same weights, and
//! the rest is flown only while both cone faces, `mu lambda_N +- lambda_T`,
//! provably stay positive, bounded as the normal multiplier is. Outside the
//! cone the body goes to the step, where slip is decided.
//!
//! The material energy of the rebuilt state differs from the modes'
//! quadratic one by the linear basis's residual, reported per frame
//! (`TotalLagrangianFrame::modal_energy_change`). Entering, the held
//! points' normal velocity (the step holds it on its mean velocity, its end
//! velocity flips) is left out of the constrained modes: its energy is
//! reported on its own (`TotalLagrangianFrame::rest_entry_loss`).
//! A rest frame whose energy, that loss included, changes by more than the
//! step's bound is stepped instead (`modal_energy_kept`).
//!
//! A body with relaxation branches the modes carry (one proportional
//! spectrum, `total_lagrangian::damped_system`) rests the same way, each
//! constrained mode a generalised Zener oscillator about its static offset:
//! mechanism `l`'s force is `f_l(t) = K Z Phi s_l(t) + e^(-theta_l t) r_l`,
//! `s_il' + theta_l s_il = kappa_l q_i'`, with `r_l` the part of the start's
//! branch force no constrained mode carries (it only meets the walls, and
//! decays). The static solution is `q_i = b_i / omega_i^2` with no memory;
//! the motion about it goes by the flight's propagator
//! (`damped_propagator`), its energy never growing, which bounds the
//! multipliers and the free points' gaps as the undamped amplitudes do,
//! and the strain against the record's linear limit. The branches are
//! rebuilt at each frame's end as in flight (`Relaxation::carried`), the
//! heat split the same way (declared there).

use crate::spacetime::total_lagrangian::{
    Band, CarriedMemory, ContactKey, Elastic, ElasticLaw, Grid, JACOBI_TOLERANCE, Plane, System,
    damped_propagator, damped_system, eigen_pairs, field_at, symmetrise,
};
use crate::tensor_algebra::symmetric_eigen::jacobi_eigen_symmetric_definite;
use glam::{DMat2, DMat3, DVec2, DVec3};
use rayon::prelude::*;

use super::TotalLagrangianState;

mod damped;
#[cfg(all(test, feature = "experimental"))]
pub(crate) use damped::DampedModes;
use damped::{Damped, squared};

/// `a b` for row-major `a` (`rows` by `inner`) and `b` (`inner` by `cols`).
fn times(a: &[f64], (rows, inner): (usize, usize), b: &[f64], cols: usize) -> Vec<f64> {
    let entry = |ij: usize| -> f64 {
        let (i, j) = (ij / cols, ij % cols);
        (0..inner).map(|e| a[i * inner + e] * b[e * cols + j]).sum()
    };
    // From `PARALLEL_FROM` rows on, the entries in parallel: each is the
    // same sum in the same order.
    if rows < crate::tensor_algebra::dense::PARALLEL_FROM {
        (0..rows * cols).map(entry).collect()
    } else {
        (0..rows * cols).into_par_iter().map(entry).collect()
    }
}

/// `a^T` for row-major `a` (`rows` by `cols`).
fn transpose(a: &[f64], (rows, cols): (usize, usize)) -> Vec<f64> {
    (0..rows * cols)
        .map(|ij| a[(ij % rows) * cols + ij / rows])
        .collect()
}

/// What a rest needs of its held set alone, built once per set and kept
/// (`TotalLagrangianState`): the constrained modes and the multipliers'
/// response to them.
#[derive(Clone)]
pub(crate) struct Basis {
    pub(crate) keys: Vec<ContactKey>,
    unknowns: Vec<usize>,
    n: usize,
    m: Vec<f64>,
    k: Vec<f64>,
    band: Band,
    /// The constrained modes, ascending, `0` for a zero mode (a slide the
    /// frictionless walls let free): their columns on the unknowns, their
    /// values at every point and their material gradients at the particles.
    omega: Vec<f64>,
    columns: Vec<Vec<f64>>,
    at: Vec<Vec<DVec2>>,
    gradients: Vec<Vec<DMat2>>,
    /// `M^-1 G^T` by held condition, and `S = G M^-1 G^T` decomposed.
    minv_gt: Vec<Vec<f64>>,
    schur: (Vec<f64>, Vec<f64>),
    /// Per mode, `K c_i`, its stiffness force per unit of its coordinate,
    /// formed once with the basis (a damped rest's start reuses it, the
    /// same products), and the multipliers per unit of its coordinate.
    k_columns: Vec<Vec<f64>>,
    coupling: Vec<Vec<f64>>,
    /// The (point, wall) pairs the held conditions hold.
    held_pairs: Vec<(usize, usize)>,
    /// The held conditions' count, and the walls' friction coefficient: with
    /// friction the rows are the normal ones, then the tangential ones.
    conditions: usize,
    friction: f64,
    /// `G`, kept for the tests' check of the modes against it.
    #[cfg(all(test, feature = "experimental"))]
    g: Vec<f64>,
    /// The body's relaxation mechanisms as `(theta, kappa)` (empty without)
    /// and its record's strain limit (reported, not a gate: `rest_frame`).
    memory: Vec<(f64, f64)>,
    strain_limit: f64,
    /// Per particle, the linear model's force error per unit of strain
    /// (`linearisation_constant`), and the tolerance that error is held to:
    /// the step controller's, infinite (no gate) until `rest_frame` sets it.
    linearisation: Vec<f64>,
    pub(crate) tolerance: f64,
    /// With `TotalLagrangianConfig::rest_dissipation`, the time the held
    /// set has been stable, s (`Rest::start`); `None` without.
    pub(crate) stable_time: Option<f64>,
}

/// The largest of `x^T A x` over the simplex `x >= 0`, `x_0 + x_1 + x_2 =
/// 1`, `A` symmetric: at a vertex, at a stationary point inside an edge, or
/// at the face's stationary point (`A x = nu 1`), the largest of those on
/// the simplex.
fn simplex_max(a: [[f64; 3]; 3]) -> f64 {
    let f = |x: [f64; 3]| -> f64 {
        (0..3)
            .map(|i| (0..3).map(|j| a[i][j] * x[i] * x[j]).sum::<f64>())
            .sum()
    };
    let mut best = (0..3).map(|i| a[i][i]).fold(f64::NEG_INFINITY, f64::max);
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        // `g(s) = A_ii s^2 + 2 A_ij s (1 - s) + A_jj (1 - s)^2`, stationary
        // where `g'(s) = 0`.
        let curvature = a[i][i] - 2.0 * a[i][j] + a[j][j];
        if curvature != 0.0 {
            let s = (a[j][j] - a[i][j]) / curvature;
            if s > 0.0 && s < 1.0 {
                let mut x = [0.0; 3];
                x[i] = s;
                x[j] = 1.0 - s;
                best = best.max(f(x));
            }
        }
    }
    let m = DMat3::from_cols_array_2d(&a);
    if m.determinant() != 0.0 {
        let y = m.inverse() * DVec3::ONE;
        let total = y.x + y.y + y.z;
        if total != 0.0 {
            let x = y / total;
            if x.min_element() >= 0.0 {
                best = best.max(f(x.to_array()));
            }
        }
    }
    best
}

/// The corotated law's second-order constant `C2 = max |P2(H)| / |H|^2`
/// over unit `H` (plane strain, `lambda = bulk - mu`), derived on the page.
/// With `F = I + H`, `H = eps + w J`, `t = tr eps`, `eps = t/2 I + d` (`d`
/// traceless), the expansion of `P = 2 mu (F - R) + lambda (J - 1) J F^-T`
/// to second order is `P2 = (lambda + mu) w^2 I + (lambda + mu) w t J +
/// lambda (t^2 + det eps) I - lambda t eps`. `I`, `J` and `d` are
/// orthogonal, so with `x = t^2 / 2`, `y = |d|^2`, `z = 2 w^2` (`x + y + z =
/// |H|^2`) and `a = lambda + mu`, `|P2|^2 = 1/2 [a z + lambda (3x - y)]^2 +
/// 2 a^2 x z + 2 lambda^2 x y`, a quadratic form on the simplex
/// (`simplex_max`): `3 lambda / sqrt 2` at pure dilatation for `lambda >= 2
/// mu`, a dilatation with a rotation below.
fn corotated_second_order(mu: f64, lambda: f64) -> f64 {
    let a = lambda + mu;
    let form = [
        [
            4.5 * lambda * lambda,
            -0.5 * lambda * lambda,
            a * (2.5 * lambda + mu),
        ],
        [
            -0.5 * lambda * lambda,
            0.5 * lambda * lambda,
            -0.5 * a * lambda,
        ],
        [a * (2.5 * lambda + mu), -0.5 * a * lambda, 0.5 * a * a],
    ];
    simplex_max(form).max(0.0).sqrt()
}

/// A particle's linearisation constant `c`: while `|H| <= b` over the rest,
/// the linear modes' force error, relative to the elastic dynamic stress
/// `(lambda + 2 mu) |dH|`, is at most `c b` to first order in `b` (derived on
/// the page). The modes are expanded about the reference, so the change of
/// stress about the static state errs by `|P2(H) - P2(H_s)| <= C2 |H - H_s|
/// |H + H_s| <= 2 C2 b |dH|` (polarisation), which also keeps the static
/// offset's own error, `C2 |H_s|`, under half of it. Relaxation branches
/// `(theta_l, kappa_l)` add, per branch, an instantaneous part (the
/// deformation's effect on the branch force, at most `2 kappa_l |H| |Q|` in
/// shear and `kappa_l |H| |Q| / sqrt 2` in volume) and a history part (`D =
/// Q - Q_lin` obeys `D' + theta D = d/dt N(H)`, so `|D| <= 2 sup |N(H) -
/// N(H_0)|`, with `N`'s polarisation constants `2 mu` in shear and `sqrt 2
/// lambda` in volume): together `sum_l kappa_l (16 mu + 6 sqrt 2 lambda) /
/// (lambda + 2 mu)`, and at least 2, the entry state's instantaneous part.
/// Infinite for a law with no constant derived (the rest then refuses).
fn linearisation_constant(solid: &Elastic, memory: &[(f64, f64)]) -> f64 {
    if !matches!(solid.law, ElasticLaw::Corotated) {
        return f64::INFINITY;
    }
    let (mu, lambda) = (solid.mu, solid.bulk - solid.mu);
    let stiffness = lambda + 2.0 * mu;
    let elastic = 2.0 * corotated_second_order(mu, lambda) / stiffness;
    if memory.is_empty() {
        return elastic;
    }
    let kappa: f64 = memory.iter().map(|&(_, kappa)| kappa).sum();
    let branches = kappa * (16.0 * mu + 6.0 * std::f64::consts::SQRT_2 * lambda) / stiffness;
    (elastic + branches).max(2.0)
}

/// `|m|`, Frobenius.
fn frobenius(m: DMat2) -> f64 {
    (m.x_axis.length_squared() + m.y_axis.length_squared()).sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Basis {
    /// The basis of the held set the last step ended on, or `None` when the
    /// body cannot rest by its modes: a law without modes, friction, a held
    /// condition not a wall's.
    pub(crate) fn build(
        state: &TotalLagrangianState,
        (grid, planes, friction): (&Grid, &[Plane], f64),
    ) -> Option<Self> {
        let cache = state.cache.as_ref()?;
        if cache.contacts.is_empty() || state.outlines.len() != 1 {
            return None;
        }
        let trace = cache.traces.first()?;
        let mut held = Vec::new();
        for contact in &cache.contacts {
            let (kind, function, plane) = contact.key;
            if kind != 3 {
                return None;
            }
            let members = trace.functions.get(function)?;
            let total: f64 = members.iter().map(|&(_, w)| w).sum();
            if total <= 0.0 {
                return None;
            }
            let points: Vec<(usize, f64)> = members
                .iter()
                .map(|&(r, w)| (state.outlines[0][r], w / total))
                .collect();
            held.push((contact.key, points, *planes.get(plane)?));
        }
        held.sort_by_key(|h| h.0);
        let particles = state.particles;
        let points = state.x.len();
        let (System { unknowns, n, m, k }, memory, strain_limit) =
            damped_system(grid, (&state.mass, &state.v0, &state.solids), particles)?;
        let mut slot = vec![usize::MAX; grid.len];
        for (i, &u) in unknowns.iter().enumerate() {
            slot[u] = i;
        }
        // `G`: one row per held condition, `dg/du`; with friction, then one
        // per held condition along the wall, its tangential gap.
        let conditions = held.len();
        let rows = if friction > 0.0 {
            2 * conditions
        } else {
            conditions
        };
        let mut g = vec![0.0; rows * n];
        for (h, (_, members, plane)) in held.iter().enumerate() {
            for &(q, w) in members {
                grid.visit(q, plane.axis, |kk, nn, _| {
                    if slot[kk] != usize::MAX {
                        g[h * n + slot[kk]] += w * plane.inward * nn;
                    }
                });
                if friction > 0.0 {
                    grid.visit(q, 1 - plane.axis, |kk, nn, _| {
                        if slot[kk] != usize::MAX {
                            g[(conditions + h) * n + slot[kk]] += w * nn;
                        }
                    });
                }
            }
        }
        // The null space of `G`: the eigenvectors of `G^T G + I` at 1, the
        // `n - rows` least (the weighted gaps' rows are independent by
        // construction, `weighted_gap`, so `G` has rank `rows`).
        let mut normal = times(&transpose(&g, (rows, n)), (n, rows), &g, n);
        for i in 0..n {
            normal[i * n + i] += 1.0;
        }
        symmetrise(&mut normal, n);
        let (values, vectors) = jacobi_eigen_symmetric_definite(normal, n, JACOBI_TOLERANCE);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
        let r = n.checked_sub(rows).filter(|&r| r > 0)?;
        let z: Vec<f64> = (0..n * r)
            .map(|ij| vectors[(ij / r) * n + order[ij % r]])
            .collect();
        let zt = transpose(&z, (n, r));
        let (mz, kz) = (
            times(&zt, (r, n), &times(&m, (n, n), &z, r), r),
            times(&zt, (r, n), &times(&k, (n, n), &z, r), r),
        );
        let (squared, psi, shift) = eigen_pairs(mz, &kz, r)?;
        // A zero mode: `omega^2` within the eigen-solve's own round-off of
        // its scale (Demmel and Veselic's relative accuracy).
        let floor = 64.0 * r as f64 * f64::EPSILON * shift.abs();
        let omega: Vec<f64> = squared
            .iter()
            .map(|&w2| if w2 <= floor { 0.0 } else { w2.sqrt() })
            .collect();
        let phi = times(&z, (n, r), &psi, r);
        let columns: Vec<Vec<f64>> = (0..r)
            .map(|e| (0..n).map(|i| phi[i * r + e]).collect())
            .collect();
        let band = grid.mass_band(&state.mass, 0.0);
        let inverse = |y: &[f64]| -> Vec<f64> {
            let mut full = vec![0.0; grid.len];
            for (&u, &value) in unknowns.iter().zip(y) {
                full[u] = value;
            }
            let solved = band.solve(&full);
            unknowns.iter().map(|&u| solved[u]).collect()
        };
        let minv_gt: Vec<Vec<f64>> = (0..rows).map(|h| inverse(&g[h * n..(h + 1) * n])).collect();
        let mut s = vec![0.0; rows * rows];
        for a in 0..rows {
            for b in 0..rows {
                s[a * rows + b] = dot(&g[a * n..(a + 1) * n], &minv_gt[b]);
            }
        }
        symmetrise(&mut s, rows);
        let schur = jacobi_eigen_symmetric_definite(s, rows, JACOBI_TOLERANCE);
        if schur.0.iter().any(|&e| e <= 0.0) {
            return None;
        }
        let (at, gradients) = columns
            .iter()
            .map(|c| field_at(grid, (&unknowns, c), (particles, points)))
            .unzip();
        let held_pairs = held
            .iter()
            .flat_map(|(key, members, _)| members.iter().map(move |&(q, _)| (q, key.2)))
            .collect();
        let mut basis = Self {
            keys: held.iter().map(|(key, _, _)| *key).collect(),
            unknowns,
            n,
            m,
            k,
            band,
            omega,
            columns,
            at,
            gradients,
            minv_gt,
            schur,
            k_columns: Vec::new(),
            coupling: Vec::new(),
            held_pairs,
            conditions,
            friction,
            #[cfg(all(test, feature = "experimental"))]
            g: g.clone(),
            linearisation: Vec::new(),
            tolerance: f64::INFINITY,
            stable_time: None,
            memory,
            strain_limit,
        };
        basis.linearisation = state.solids[..particles]
            .iter()
            .map(|s| linearisation_constant(s, &basis.memory))
            .collect();
        basis.k_columns = (0..r)
            .map(|e| times(&basis.k, (n, n), &basis.columns[e], 1))
            .collect();
        basis.coupling = basis
            .k_columns
            .iter()
            .map(|kc| basis.multipliers(kc))
            .collect();
        Some(basis)
    }

    /// The largest `|G_a . phi_e|` over the held rows and the modes, each
    /// over `|G_a| |phi_e|`: zero to round-off when every mode keeps every
    /// held gap, normal and tangential, at its start value.
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn held_rows_residual(&self) -> f64 {
        let rows = self.g.len() / self.n;
        let mut worst = 0.0f64;
        for column in &self.columns {
            for a in 0..rows {
                let row = &self.g[a * self.n..(a + 1) * self.n];
                let size = dot(row, row).sqrt() * dot(column, column).sqrt();
                if size > 0.0 {
                    worst = worst.max(dot(row, column).abs() / size);
                }
            }
        }
        worst
    }

    /// What must stay positive for the rest to hold, from multipliers
    /// `lambda` (or their change per unit of a mode, being linear): each held
    /// condition's normal multiplier and, with friction, its cone faces `mu
    /// lambda_N + lambda_T` and `mu lambda_N - lambda_T`.
    pub(super) fn faces(&self, lambda: &[f64]) -> Vec<f64> {
        if self.friction == 0.0 {
            return lambda.to_vec();
        }
        let (normal, tangential) = lambda.split_at(self.conditions);
        let mut faces = normal.to_vec();
        for (&n, &t) in normal.iter().zip(tangential) {
            faces.push(self.friction * n + t);
            faces.push(self.friction * n - t);
        }
        faces
    }

    /// The multipliers a force `x` on the unknowns calls for, `S^-1 G M^-1
    /// x`.
    fn multipliers(&self, x: &[f64]) -> Vec<f64> {
        let y: Vec<f64> = self.minv_gt.iter().map(|c| dot(c, x)).collect();
        let (sd, sq) = &self.schur;
        let rows = y.len();
        (0..rows)
            .map(|a| {
                (0..rows)
                    .map(|e| {
                        let along: f64 = (0..rows).map(|b| sq[b * rows + e] * y[b]).sum();
                        sq[a * rows + e] * along / sd[e]
                    })
                    .sum()
            })
            .collect()
    }
}

/// One rest: its start time, its basis, and its modal state.
#[derive(Clone)]
pub(crate) struct Rest {
    t: f64,
    pub(crate) basis: Basis,
    /// The kinetic energy the start leaves out, J/m, until the first kept
    /// rest frame books it (`rest_frame`): the velocity's part outside the
    /// constrained span, `1/2 v^T M v - 1/2 sum_i q_i'(0)^2`, the
    /// zero-restitution projection onto the held set (the modes are
    /// M-orthonormal). In the exact flow a held gap is constant, so that
    /// part is zero: it is what the step left at the held points (the hold
    /// is on the step's mean velocity, its end velocity flips).
    entry_loss: f64,
    /// The displacement at the start: at every point, and its material
    /// gradient at every particle.
    start_at: Vec<DVec2>,
    start_gradients: Vec<DMat2>,
    /// Per mode, the constant forcing `b = Phi^T (f - K u_0)` and the start
    /// rate `q'(0) = Phi^T M v_0`.
    forcing: Vec<f64>,
    rate: Vec<f64>,
    /// Per mode, the load's forcing from the unstrained body, `Phi^T f`:
    /// its static deflection `Phi^T f / omega^2` sizes the probes' kick
    /// (`settle`), whatever state the rest starts from.
    #[cfg(all(test, feature = "experimental"))]
    load: Vec<f64>,
    /// Per held condition, its multiplier at the start.
    multiplier: Vec<f64>,
    /// The other contact points against each wall: (point, plane index,
    /// gap at the start).
    free: Vec<(usize, usize, f64)>,
    /// The memory of a body with relaxation branches.
    damped: Option<Damped>,
    /// What the last rest frame made: each particle's heat, J/m, and the
    /// largest Green strain size at its end.
    pub(crate) heat: Vec<f64>,
    pub(crate) strain: f64,
}

/// Why a rest did not start, with its basis back (boxed, it is large).
pub(crate) struct Refused {
    pub(crate) basis: Box<Basis>,
    /// Whether the linear model's error could pass the tolerance
    /// (`Rest::linearisation_error`; counted, a multiplier not compressive
    /// is not).
    pub(crate) beyond_linearisation: bool,
    /// Whether the entry waits for the modes to decay
    /// (`Basis::stable_time`; counted).
    pub(crate) waiting: bool,
}

impl Rest {
    /// The rest from the state at time `t` on `basis`, its frames `length`
    /// long, or the basis back when a held multiplier is not compressive or
    /// a damped body's strain could pass its record's limit.
    pub(crate) fn start(
        basis: Basis,
        state: &TotalLagrangianState,
        (grid, planes): (&Grid, &[Plane]),
        (gravity, t, length): (DVec2, f64, f64),
    ) -> Result<Self, Refused> {
        let (particles, points, n) = (state.particles, state.x.len(), basis.n);
        // The state's displacement and velocity as grid coefficients: the
        // consistent-mass projections, exact (the grid stays on the
        // reference, so both lie in the basis).
        let project = |f: &dyn Fn(usize) -> DVec2| -> Vec<f64> {
            let mut b = vec![0.0; grid.len];
            for (p, &mass) in state.mass.iter().enumerate().take(particles) {
                let value = mass * f(p);
                for a in 0..2 {
                    grid.visit(p, a, |kk, nn, _| b[kk] += nn * value[a]);
                }
            }
            let full = basis.band.solve(&b);
            basis.unknowns.iter().map(|&u| full[u]).collect()
        };
        let u0 = project(&|p| state.x[p] - state.reference[p]);
        let v0 = project(&|p| state.v[p]);
        let mut slot = vec![usize::MAX; grid.len];
        for (i, &u) in basis.unknowns.iter().enumerate() {
            slot[u] = i;
        }
        let mut load = vec![0.0; n];
        for (p, &mass) in state.mass.iter().enumerate().take(particles) {
            for a in 0..2 {
                let s = mass * gravity[a];
                grid.visit(p, a, |kk, nn, _| {
                    if slot[kk] != usize::MAX {
                        load[slot[kk]] += nn * s;
                    }
                });
            }
        }
        let ku0 = times(&basis.k, (n, n), &u0, 1);
        let mv0 = times(&basis.m, (n, n), &v0, 1);
        let residual: Vec<f64> = load.iter().zip(&ku0).map(|(f, ku)| f - ku).collect();
        let forcing: Vec<f64> = basis.columns.iter().map(|c| dot(c, &residual)).collect();
        #[cfg(all(test, feature = "experimental"))]
        let load_forcing: Vec<f64> = basis.columns.iter().map(|c| dot(c, &load)).collect();
        let rate: Vec<f64> = basis.columns.iter().map(|c| dot(c, &mv0)).collect();
        let mut start_force: Vec<f64> = ku0.iter().zip(&load).map(|(ku, f)| ku - f).collect();
        // The branches' linearised force per mechanism on the unknowns,
        // `sum_p V0_p sigma_lp : grad N` (the stiffness's own assembly).
        let memory_force: Vec<Vec<f64>> = (0..basis.memory.len())
            .map(|l| {
                let mut out = vec![0.0; n];
                for p in 0..particles {
                    let solid = &state.solids[p];
                    let sigma = solid
                        .relaxation
                        .linear_stress(state.f[p].transpose() * state.f[p], solid.lame())[l];
                    for a in 0..2 {
                        let row = DVec2::new(sigma.x_axis[a], sigma.y_axis[a]);
                        grid.visit(p, a, |kk, _, grad| {
                            if slot[kk] != usize::MAX {
                                out[slot[kk]] += state.v0[p] * row.dot(grad);
                            }
                        });
                    }
                }
                out
            })
            .collect();
        for f in &memory_force {
            for (s, e) in start_force.iter_mut().zip(f) {
                *s += e;
            }
        }
        let multiplier = basis.multipliers(&start_force);
        // The multipliers split by term against
        // the step's own, and the vertical resultants (the unit vertical
        // translation `t_y` against each force), at every start.
        #[cfg(all(test, feature = "experimental"))]
        super::handoff::trace(|| {
            let t_y = project(&|_| DVec2::Y);
            let unload: Vec<f64> = load.iter().map(|f| -f).collect();
            let mut branches = vec![0.0; n];
            for f in &memory_force {
                for (s, e) in branches.iter_mut().zip(f) {
                    *s += e;
                }
            }
            let list = |v: &[f64]| -> String {
                v.iter()
                    .map(|l| format!("{l:+.4e}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let step: Vec<f64> = state
                .cache
                .as_ref()
                .map(|c| c.contacts.iter().map(|k| k.multiplier).collect())
                .unwrap_or_default();
            // The state's actual internal forces, the step's own stress at
            // `C`: the law's (`corotated_second_pk`, relaxed moduli) and the
            // branches' (`Relaxation::stress`), each `sum_p V0_p (F S) : grad N`.
            let (mut law_force, mut branch_force) = (vec![0.0; n], vec![0.0; n]);
            for p in 0..particles {
                let solid = &state.solids[p];
                let (f, (lambda, mu)) = (state.f[p], solid.lame());
                let c = f.transpose() * f;
                let law = f
                    * crate::matter::materials::solid::corotated::stress::corotated_second_pk(
                        c, lambda, mu,
                    );
                let branch = f * solid.relaxation.stress(c, (lambda, mu));
                for a in 0..2 {
                    let (rl, rb) = (
                        DVec2::new(law.x_axis[a], law.y_axis[a]),
                        DVec2::new(branch.x_axis[a], branch.y_axis[a]),
                    );
                    grid.visit(p, a, |kk, _, grad| {
                        if slot[kk] != usize::MAX {
                            law_force[slot[kk]] += state.v0[p] * rl.dot(grad);
                            branch_force[slot[kk]] += state.v0[p] * rb.dot(grad);
                        }
                    });
                }
            }
            let actual: Vec<f64> = law_force
                .iter()
                .zip(&branch_force)
                .zip(&load)
                .map(|((l, b), f)| l + b - f)
                .collect();
            let mt = times(&basis.m, (n, n), &t_y, 1);
            let rigid = dot(&mt, &u0) / dot(&mt, &t_y);
            let elastic: f64 = u0
                .iter()
                .zip(&t_y)
                .map(|(u, t)| (u - rigid * t).powi(2))
                .sum::<f64>()
                .sqrt();
            format!(
                "rest: start multipliers [{}] = K u0 [{}] + gravity [{}] + branches [{}]; the step's [{}]; from the actual forces [{}] = law [{}] + gravity + branches [{}]; vertical resultants: K u0 {:+.4e}, branches {:+.4e}, gravity (the weight) {:+.4e} N/m; u0's vertical translation {:+.4e} m, its remainder {:.4e} m",
                list(&multiplier),
                list(&basis.multipliers(&ku0)),
                list(&basis.multipliers(&unload)),
                list(&basis.multipliers(&branches)),
                list(&step),
                list(&basis.multipliers(&actual)),
                list(&basis.multipliers(&law_force)),
                list(&basis.multipliers(&branch_force)),
                dot(&t_y, &ku0),
                dot(&t_y, &branches),
                dot(&t_y, &unload),
                rigid,
                elastic
            )
        });
        if basis.faces(&multiplier).iter().any(|&l| l <= 0.0) {
            return Err(Refused {
                basis: Box::new(basis),
                beyond_linearisation: false,
                waiting: false,
            });
        }
        let (start_at, start_gradients) =
            field_at(grid, (&basis.unknowns, &u0), (particles, points));
        let mut damped = (!basis.memory.is_empty()).then(|| {
            Damped::start(
                &basis,
                (forcing.as_slice(), rate.as_slice()),
                &memory_force,
                (t, length),
            )
        });
        let mut entry_loss = 0.5 * dot(&v0, &mv0) - 0.5 * rate.iter().map(|r| r * r).sum::<f64>();
        // The decayed modes' content turned into heat (`Basis::stable_time`):
        // over the time `t_s` the held set has been stable, the material's
        // exact flow keeps of each mode's state at most `|P_i(t_s)|`
        // (Frobenius, at least its 2-norm; the propagator never grows), so
        // when that is within the tolerance for every mode, the stepped
        // content is the step's error to within the tolerance of its
        // excitation: each mode is set at its static offset with its memory
        // relaxed, the exact flow's long-time state, and its energy `|y|^2 /
        // 2` and the velocity outside the constrained span (`entry_loss`)
        // are the material's heat. The heat comes at the entry, up to `t_s`
        // after the step made it (declared). Until every mode qualifies the
        // entry waits: the step keeps that content meanwhile.
        if let (Some(stable), Some(damped)) = (basis.stable_time, damped.as_mut()) {
            let decayed = (0..basis.omega.len()).all(|i| {
                let w = basis.omega[i];
                w == 0.0
                    || squared(&damped_propagator(w, &basis.memory, stable)).sqrt()
                        <= basis.tolerance
            });
            if !decayed {
                return Err(Refused {
                    basis: Box::new(basis),
                    beyond_linearisation: false,
                    waiting: true,
                });
            }
            let mut heat = std::mem::take(&mut entry_loss);
            damped.entry_memory = Some(damped.y.clone());
            for y in damped.y.iter_mut().filter(|y| !y.is_empty()) {
                heat += 0.5 * squared(y);
                y.iter_mut().for_each(|e| *e = 0.0);
            }
            damped.previous.clone_from(&damped.y);
            damped.entry_heat = heat;
        }
        let free = state.outlines[0]
            .iter()
            .flat_map(|&q| (0..planes.len()).map(move |i| (q, i)))
            .filter(|pair| !basis.held_pairs.contains(pair))
            .map(|(q, i)| {
                let plane = planes[i];
                (q, i, plane.inward * (state.x[q][plane.axis] - plane.at))
            })
            .collect();
        let rest = Self {
            t,
            basis,
            entry_loss,
            start_at,
            start_gradients,
            forcing,
            #[cfg(all(test, feature = "experimental"))]
            load: load_forcing,
            rate,
            multiplier,
            free,
            damped,
            heat: Vec::new(),
            strain: 0.0,
        };
        if rest.linearisation_error(0.0) > rest.basis.tolerance {
            return Err(Refused {
                basis: Box::new(rest.basis),
                beyond_linearisation: true,
                waiting: false,
            });
        }
        Ok(rest)
    }

    /// The linear model's relative force error over the rest to `tau1`:
    /// `max_p c_p b_p`, `c_p` the particle's `linearisation_constant` and
    /// `b_p` a bound on its `|H|` (Frobenius, rotation included) over the
    /// rest: the gradient with every mode at its centre plus every mode's
    /// gradient times its reach about it (`reach`; with memory, each mode's
    /// `|y_i| / omega_i` about its static offset, its energy never growing).
    pub(crate) fn linearisation_error(&self, tau1: f64) -> f64 {
        let modes: Vec<(f64, f64)> = (0..self.basis.omega.len())
            .map(|i| match &self.damped {
                Some(damped) if self.basis.omega[i] > 0.0 => (
                    damped.offset[i],
                    squared(&damped.y[i]).sqrt() / self.basis.omega[i],
                ),
                Some(_) => (0.0, self.reach(i, tau1).1),
                None => self.reach(i, tau1),
            })
            .collect();
        // Per particle, in parallel: each is independent, and the largest
        // of them is the same in any order.
        (0..self.start_gradients.len())
            .into_par_iter()
            .map(|p| {
                let fixed = self
                    .basis
                    .gradients
                    .iter()
                    .zip(&modes)
                    .fold(self.start_gradients[p], |g, (grad, &(centre, _))| {
                        g + grad[p] * centre
                    });
                let b = frobenius(fixed)
                    + self
                        .basis
                        .gradients
                        .iter()
                        .zip(&modes)
                        .map(|(grad, &(_, reach))| frobenius(grad[p]) * reach)
                        .sum::<f64>();
                self.basis.linearisation[p] * b
            })
            .reduce(|| 0.0, f64::max)
    }

    /// Mode `i`'s coordinate and rate at `tau` after the start: a forced
    /// undamped oscillator from rest at zero displacement, or for a zero
    /// mode a uniformly accelerated slide; with memory, the damped state at
    /// the last frame's end about the static offset.
    fn coordinate(&self, i: usize, tau: f64) -> (f64, f64) {
        let (w, b, q0) = (self.basis.omega[i], self.forcing[i], self.rate[i]);
        if w == 0.0 {
            return (q0 * tau + 0.5 * b * tau * tau, q0 + b * tau);
        }
        if let Some(damped) = &self.damped {
            let y = &damped.y[i];
            return (damped.offset[i] + y[0] / w, y[1]);
        }
        let (s, c) = (w * tau).sin_cos();
        (b / (w * w) * (1.0 - c) + q0 / w * s, b / w * s + q0 * c)
    }

    /// The most a mode's coordinate leaves its centre over `[0, tau1]`: for
    /// an oscillator its amplitude about `b / omega^2`, at any time; for a
    /// zero mode its largest excursion over the interval.
    fn reach(&self, i: usize, tau1: f64) -> (f64, f64) {
        let (w, b, q0) = (self.basis.omega[i], self.forcing[i], self.rate[i]);
        if w == 0.0 {
            let end = (q0 * tau1 + 0.5 * b * tau1 * tau1).abs();
            let vertex = if b != 0.0 { -q0 / b } else { -1.0 };
            let inside = if vertex > 0.0 && vertex < tau1 {
                (q0 * vertex + 0.5 * b * vertex * vertex).abs()
            } else {
                0.0
            };
            return (0.0, end.max(inside));
        }
        let centre = b / (w * w);
        (centre, (centre * centre + (q0 / w) * (q0 / w)).sqrt())
    }

    /// Per held condition at the start, `|lambda_T| / (mu lambda_N)`: below
    /// one inside the cone (empty without friction).
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn cone_ratios(&self) -> Vec<f64> {
        if self.basis.friction == 0.0 {
            return Vec::new();
        }
        let (normal, tangential) = self.multiplier.split_at(self.basis.conditions);
        normal
            .iter()
            .zip(tangential)
            .map(|(&n, &t)| t.abs() / (self.basis.friction * n))
            .collect()
    }

    /// Whether the rest holds to `t1`: every held multiplier stays
    /// compressive and every other contact point clear of every wall, by
    /// bounds from the modes' amplitudes.
    pub(crate) fn holds(&self, planes: &[Plane], t1: f64) -> bool {
        let tau1 = t1 - self.t;
        if let Some(damped) = &self.damped {
            return self.damped_holds(damped, planes, tau1);
        }
        let reaches: Vec<(f64, f64)> = (0..self.basis.omega.len())
            .map(|i| self.reach(i, tau1))
            .collect();
        let coupling: Vec<Vec<f64>> = self
            .basis
            .coupling
            .iter()
            .map(|c| self.basis.faces(c))
            .collect();
        let compressive = self
            .basis
            .faces(&self.multiplier)
            .iter()
            .enumerate()
            .all(|(h, &l0)| {
                let low = reaches
                    .iter()
                    .zip(&coupling)
                    .fold(l0, |low, (&(centre, amplitude), c)| {
                        low + c[h] * centre - c[h].abs() * amplitude
                    });
                low > 0.0
            });
        compressive
            && self.free.iter().all(|&(q, i, gap)| {
                let plane = planes[i];
                let moved: f64 = reaches
                    .iter()
                    .zip(&self.basis.at)
                    .map(|(&(centre, amplitude), at)| {
                        at[q][plane.axis].abs() * (centre.abs() + amplitude)
                    })
                    .sum();
                gap - moved > 0.0
            })
            && self.linearisation_error(tau1) <= self.basis.tolerance
    }

    /// The resting state, written into the step's state, for the probes: each
    /// mode at its static offset `b / omega^2` and at rest, but for the mode
    /// the load offsets most, given the rate whose amplitude is `kick` of
    /// that offset. A body placed at its resting compression.
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn settle(&self, kick: f64, state: &mut TotalLagrangianState) {
        let offset = |i: usize| {
            let w = self.basis.omega[i];
            if w == 0.0 {
                0.0
            } else {
                self.forcing[i] / (w * w)
            }
        };
        // The kick is sized on each mode's static deflection from the
        // unstrained body, `Phi^T f / omega^2`, not on the offset left from
        // the start (which is zero for a start already at rest).
        let deflection = |i: usize| {
            let w = self.basis.omega[i];
            if w == 0.0 {
                0.0
            } else {
                self.load[i] / (w * w)
            }
        };
        let loaded = (0..self.basis.omega.len())
            .max_by(|&i, &j| deflection(i).abs().total_cmp(&deflection(j).abs()))
            .unwrap_or(0);
        let coordinates: Vec<(f64, f64)> = (0..self.basis.omega.len())
            .map(|i| {
                let rate = if i == loaded {
                    kick * deflection(i).abs() * self.basis.omega[i]
                } else {
                    0.0
                };
                (offset(i), rate)
            })
            .collect();
        for p in 0..state.x.len() {
            let (mut u, mut v) = (self.start_at[p], DVec2::ZERO);
            for (at, &(q, rate)) in self.basis.at.iter().zip(&coordinates) {
                u += at[p] * q;
                v += at[p] * rate;
            }
            state.x[p] = state.reference[p] + u;
            state.v[p] = v;
            if p < state.particles {
                let g = self
                    .basis
                    .gradients
                    .iter()
                    .zip(&coordinates)
                    .fold(self.start_gradients[p], |g, (grad, &(q, _))| {
                        g + grad[p] * q
                    });
                state.f[p] = DMat2::IDENTITY + g;
            }
        }
    }

    /// The rest's state at `t`, written into the step's state; with memory,
    /// `t` is one frame after the last, and false (the state untouched) when
    /// a computed propagator lengthened a mode's state (`flight`'s check).
    pub(crate) fn rebuild(&mut self, t: f64, state: &mut TotalLagrangianState) -> bool {
        if let Some(damped) = &mut self.damped {
            assert!(
                (t - damped.t - damped.length).abs()
                    <= 4.0 * f64::EPSILON * t.abs().max(damped.length),
                "a damped rest advances one frame at a time"
            );
            let next: Vec<Vec<f64>> = damped
                .y
                .iter()
                .zip(&damped.propagators)
                .map(|(y, p)| {
                    let k = y.len();
                    (0..k)
                        .map(|r| (0..k).map(|c| p[r * k + c] * y[c]).sum())
                        .collect()
                })
                .collect();
            if next
                .iter()
                .zip(&damped.y)
                .any(|(a, b)| squared(a) > squared(b))
            {
                return false;
            }
            damped.previous = std::mem::replace(&mut damped.y, next);
            damped.t = t;
        }
        let tau = t - self.t;
        let coordinates: Vec<(f64, f64)> = (0..self.basis.omega.len())
            .map(|i| self.coordinate(i, tau))
            .collect();
        // Each point and each particle on its own, in parallel (the same
        // sums, each in its own order).
        let reference = &state.reference;
        state
            .x
            .par_iter_mut()
            .zip(state.v.par_iter_mut())
            .enumerate()
            .for_each(|(p, (x, v))| {
                let (mut u, mut rate_sum) = (self.start_at[p], DVec2::ZERO);
                for (at, &(q, rate)) in self.basis.at.iter().zip(&coordinates) {
                    u += at[p] * q;
                    rate_sum += at[p] * rate;
                }
                *x = reference[p] + u;
                *v = rate_sum;
            });
        let particles = state.particles;
        state.f[..particles]
            .par_iter_mut()
            .enumerate()
            .for_each(|(p, f)| {
                let g = self
                    .basis
                    .gradients
                    .iter()
                    .zip(&coordinates)
                    .fold(self.start_gradients[p], |g, (grad, &(q, _))| {
                        g + grad[p] * q
                    });
                *f = DMat2::IDENTITY + g;
            });
        true
    }
}

/// The keys of the contacts the last step held, sorted.
pub(crate) fn held_keys(state: &TotalLagrangianState) -> Vec<ContactKey> {
    let mut keys: Vec<ContactKey> = state
        .cache
        .as_ref()
        .map(|c| c.contacts.iter().map(|contact| contact.key).collect())
        .unwrap_or_default();
    keys.sort_unstable();
    keys
}

/// One frame of a lone body's rest carried by its constrained modes, when
/// it may rest (`Rest`): the last two stepped frames ended on the same held
/// set, and the bounds hold to the frame's end. False hands the frame to
/// the step, the rest (if any) ended there.
pub(crate) fn rest_frame(
    state: &mut TotalLagrangianState,
    (planes, friction, gravity): (&[Plane], f64, DVec2),
    (t0, length, tolerance): (f64, f64, f64),
    dissipation: bool,
) -> bool {
    let t1 = t0 + length;
    if state.rest.is_none() {
        let keys = held_keys(state);
        if keys.is_empty() || keys != state.last_held || state.flight.is_some() {
            #[cfg(all(test, feature = "experimental"))]
            super::handoff::trace(|| {
                format!(
                    "rest: not attempted (held {}, same set as the last stepped frame {}, a flight under way {})",
                    keys.len(),
                    keys == state.last_held,
                    state.flight.is_some()
                )
            });
            return false;
        }
        let Some(cache) = state.cache.as_ref() else {
            return false;
        };
        // The held set's basis, kept from the last attempt on the same set.
        let kept = state.rest_basis.take();
        let basis = match kept {
            Some(basis) if basis.keys == keys => Some(basis),
            _ => Basis::build(state, (&cache.grid, planes, friction)),
        }
        .map(|mut basis| {
            basis.tolerance = tolerance;
            // The last stepped frame ended on the set it started from
            // (checked above), so the set has held over the frames counted
            // before it and that one.
            basis.stable_time = dissipation.then(|| (state.held_stable_frames + 1) as f64 * length);
            basis
        });
        let Some(basis) = basis else {
            // A body whose branches the constrained modes do not carry (two
            // spectra, a non-proportional record) is counted; friction and
            // a condition not a wall's are not (as before).
            let relaxing = state.solids[..state.particles]
                .iter()
                .any(|s| s.is_relaxing());
            state.modal_rest_refused += u64::from(relaxing && friction == 0.0);
            #[cfg(all(test, feature = "experimental"))]
            super::handoff::trace(|| format!("rest: refused, no basis (friction {friction})"));
            return false;
        };
        let cache = state.cache.as_ref().expect("checked above");
        match Rest::start(basis, state, (&cache.grid, planes), (gravity, t0, length)) {
            Ok(rest) => {
                #[cfg(all(test, feature = "experimental"))]
                super::handoff::trace(|| format!("rest: started at {t0:.6}"));
                state.rest = Some(rest);
            }
            Err(refused) => {
                #[cfg(all(test, feature = "experimental"))]
                super::handoff::trace(|| {
                    format!(
                        "rest: refused at the start, {}",
                        if refused.beyond_linearisation {
                            "the linear model's error bound beyond the tolerance"
                        } else {
                            "a held multiplier not compressive"
                        }
                    )
                });
                state.modal_rest_refused += u64::from(refused.beyond_linearisation);
                state.rest_waiting += u64::from(refused.waiting);
                state.rest_basis = Some(*refused.basis);
                return false;
            }
        }
    }
    let Some(mut rest) = state.rest.take() else {
        return false;
    };
    if !rest.holds(planes, t1) {
        #[cfg(all(test, feature = "experimental"))]
        super::handoff::trace(|| {
            format!("rest: handed back at {t0:.6}, the bounds do not hold to {t1:.6}")
        });
        state.rest_hand_backs += 1;
        state.rest_basis = Some(rest.basis);
        return false;
    }
    let before = (
        super::solids_energy(state, gravity),
        super::kinetic_and_stored(state),
    );
    let solids = state.solids.clone();
    let (x, v) = (state.x.clone(), state.v.clone());
    let start = state.f.clone();
    if !rest.rebuild(t1, state) {
        state.modal_check_failed += 1;
        state.rest_hand_backs += 1;
        state.rest_basis = Some(rest.basis);
        return false;
    }
    rest.carry_branches(state, &start);
    state.rest_entry_loss += std::mem::take(&mut rest.entry_loss);
    // The record's measured linear range is a report, not a gate: the step
    // applies the same record past it (`StepReport::relaxation_beyond`).
    if rest.damped.is_some() && rest.strain_bound(t1 - rest.t) > rest.basis.strain_limit {
        state.rest_beyond_record += 1;
    }
    let made: f64 = rest.heat.iter().sum();
    if !super::modal_energy_kept(state, gravity, before, made) {
        (state.x, state.v, state.f) = (x, v, start);
        state.solids = solids;
        state.rest_hand_backs += 1;
        state.rest_basis = Some(rest.basis);
        return false;
    }
    state.rest = Some(rest);
    state.modal_rest_frames += 1;
    true
}

#[cfg(all(test, feature = "experimental"))]
mod linearisation_tests {
    use super::*;

    /// Plane-strain Lame moduli from Young's modulus and Poisson's ratio.
    fn lame(young: f64, nu: f64) -> (f64, f64) {
        (
            young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
            young / (2.0 * (1.0 + nu)),
        )
    }

    /// The constant over the P-wave modulus at a few Poisson ratios: pure
    /// dilatation's `3 lambda / sqrt 2` from `nu = 1/3` up, below it the
    /// dilatation-rotation edge (smaller than `3 lambda / sqrt 2` would say
    /// only above `nu = 1/3`).
    #[test]
    fn the_corotated_constant_follows_its_closed_form() {
        for (nu, expected) in [
            (0.0, 0.408),
            (0.2, 0.659),
            (0.3, 0.922),
            (1.0 / 3.0, 1.061),
            (0.4, 1.414),
            (0.434, 1.627),
            (0.49, 2.038),
        ] {
            let (lambda, mu) = lame(2.0e7, nu);
            let c = corotated_second_order(mu, lambda) / (lambda + 2.0 * mu);
            assert!(
                (c - expected).abs() < 1.5e-3,
                "nu {nu}: {c} against {expected}"
            );
            if nu >= 1.0 / 3.0 {
                let dilatation = 3.0 * lambda / std::f64::consts::SQRT_2 / (lambda + 2.0 * mu);
                assert!((c - dilatation).abs() <= 1e-12 * dilatation, "nu {nu}");
            }
        }
    }

    /// The law's own second-order term, `(P(I + sH) + P(I - sH) - 2 P(I)) /
    /// (2 s^2)` (the odd orders cancel, the fourth is `O(s^2)`), never
    /// exceeds the constant over unit `H`, and some direction comes close to
    /// it: the bound is the law's, not a loose one.
    #[test]
    fn the_corotated_constant_bounds_the_law_itself() {
        let s = 1e-4;
        for nu in [0.0, 0.2, 0.3, 0.434, 0.49] {
            let (lambda, mu) = lame(2.0e7, nu);
            let law = Elastic::corotated(lambda, mu);
            let bound = corotated_second_order(mu, lambda);
            let mut largest = 0.0f64;
            let steps = 24;
            for a in 0..steps {
                for b in 0..steps {
                    for c in 0..2 * steps {
                        // A unit `H` in spherical coordinates over the four
                        // components.
                        let (t1, t2, t3) = (
                            std::f64::consts::PI * f64::from(a) / f64::from(steps),
                            std::f64::consts::PI * f64::from(b) / f64::from(steps),
                            std::f64::consts::PI * f64::from(c) / f64::from(steps),
                        );
                        let h = DMat2::from_cols(
                            DVec2::new(t1.cos(), t1.sin() * t2.cos()),
                            DVec2::new(
                                t1.sin() * t2.sin() * t3.cos(),
                                t1.sin() * t2.sin() * t3.sin(),
                            ),
                        );
                        let p = |sign: f64| law.first_pk(DMat2::IDENTITY + h * (sign * s));
                        let second = (p(1.0) + p(-1.0) - p(0.0) * 2.0) * (0.5 / (s * s));
                        largest = largest.max(frobenius(second));
                    }
                }
            }
            assert!(
                largest <= bound * (1.0 + 1e-4),
                "nu {nu}: {largest} above {bound}"
            );
            assert!(
                largest >= 0.98 * bound,
                "nu {nu}: {largest} far under {bound}"
            );
        }
    }
}
