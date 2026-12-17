//! The grid the step moves: where each velocity value lives (the lattices),
//! how a particle reads and writes it (quadratic B-splines on the reference
//! configuration) and which grid values are kept or folded into others
//! (the extended B-splines).

use super::*;

/// Quadratic B-spline weights of one particle on one lattice: the first
/// face, three weights and their derivatives per axis.
#[derive(Clone, Copy)]
pub(crate) struct Stencil {
    pub(crate) base: (i64, i64),
    pub(crate) wx: [f64; 3],
    pub(crate) wy: [f64; 3],
    pub(crate) dx: [f64; 3],
    pub(crate) dy: [f64; 3],
}

pub(crate) fn axis(coord: f64, offset: f64, h: f64) -> (i64, [f64; 3], [f64; 3]) {
    let s = coord / h - offset;
    let base = (s - 0.5).floor();
    let f = s - base;
    (
        base as i64,
        [
            0.5 * (1.5 - f).powi(2),
            0.75 - (f - 1.0).powi(2),
            0.5 * (f - 0.5).powi(2),
        ],
        [-(1.5 - f) / h, -2.0 * (f - 1.0) / h, (f - 0.5) / h],
    )
}

/// A lattice: its size, offset in cells and where its faces start in the
/// stacked vector of unknowns.
#[derive(Clone, Copy)]
pub(crate) struct Lattice {
    pub(crate) ni: usize,
    pub(crate) nj: usize,
    pub(crate) offset: DVec2,
    pub(crate) start: usize,
}

/// The two velocity components' lattices on an `nx` by `ny` cell domain:
/// both on the cells' corners, each node carrying both components (a
/// collocated grid). The midpoint step keeps the angular momentum only
/// there: it needs each particle's midpoint position in the span of the
/// basis that carries the velocity component it multiplies, which a
/// staggered grid breaks (measured, `gates::probe_disc_impact`: about
/// `6e-3 x strain` of `M v0 R` per impact on the MAC grid, round-off
/// collocated; the proofs of Love and Sulsky and of Jiang, Schroeder and
/// Teran, JCP 338 (2017), sec. 5, are all collocated). A probe may restore
/// the MAC grid's lattices (`hooks::staggered`) to compare.
pub(crate) fn lattices(nx: usize, ny: usize) -> [Lattice; 2] {
    #[cfg(all(test, feature = "experimental"))]
    if hooks::staggered() {
        return [
            Lattice {
                ni: nx + 1,
                nj: ny,
                offset: DVec2::new(0.0, 0.5),
                start: 0,
            },
            Lattice {
                ni: nx,
                nj: ny + 1,
                offset: DVec2::new(0.5, 0.0),
                start: (nx + 1) * ny,
            },
        ];
    }
    let u = Lattice {
        ni: nx + 1,
        nj: ny + 1,
        offset: DVec2::ZERO,
        start: 0,
    };
    [
        u,
        Lattice {
            start: u.ni * u.nj,
            ..u
        },
    ]
}

/// Lattice `a`'s offset in cells (`lattices`): its node `(i, j)` sits at
/// `(i, j) + offset`, for the walls' `Held` closures.
#[cfg(all(test, feature = "experimental"))]
pub(crate) fn lattice_offset(a: usize) -> DVec2 {
    lattices(1, 1)[a].offset
}

/// The unknowns are the faces with some mass that no wall holds, numbered
/// compactly: every vector below has one entry per unknown, the faces
/// outside them being zero.
#[derive(Clone)]
pub(crate) struct Grid {
    /// The cell's width, in the step's length unit: the length scale
    /// of its finite differences.
    pub(crate) cell: f64,
    pub(crate) lattices: [Lattice; 2],
    /// How many unknowns.
    pub(crate) len: usize,
    /// Per particle, per lattice.
    pub(crate) stencils: Vec<[Stencil; 2]>,
    /// The unknowns the solvers move; a wall face holding its material is
    /// not (its value stays zero).
    pub(crate) active: Vec<bool>,
    /// A wall face's inward normal sign along its own component, per
    /// unknown.
    pub(crate) wall: Vec<Option<f64>>,
    /// Each unknown's face in the stacked lattices, and whether it is
    /// stable (`Grid::new`): a wall face that is not, once its wall lets it
    /// go, is extrapolated like any degenerate face rather than left a
    /// free unknown with a sliver of support.
    pub(crate) stacked_of: Vec<usize>,
    pub(crate) stable_unknown: Vec<bool>,
    /// The unknown of each face of the stacked lattices, `usize::MAX` for
    /// none.
    pub(crate) slot: Vec<usize>,
    /// The lattice (velocity component) of each unknown.
    pub(crate) axis_of: Vec<usize>,
    /// For a degenerate face of the extended B-splines, the unknowns its
    /// coefficient is extrapolated from and their weights (`Grid::new`).
    pub(crate) extension: Vec<Option<Extension>>,
    pub(crate) lumped: Vec<f64>,
    /// The consistent mass `M_c`, assembled at its first product and kept
    /// with the masses it was built from (`Grid::consistent_mass_times`):
    /// the grid stays on the reference configuration, so the matrix does
    /// not change while the masses do not. Shared by the grid's clones (the
    /// controller's tries), which are the same grid.
    pub(crate) mass_matrix: std::sync::Arc<std::sync::Mutex<Option<std::sync::Arc<MassMatrix>>>>,
    /// The band's empty forms, each with the point count and the body-body
    /// couplings' unknowns it was built for (`Grid::empty_band`), the most
    /// recent first, shared by the grid's clones.
    pub(crate) band_template: std::sync::Arc<std::sync::Mutex<BandTemplates>>,
    /// Each point's reach per component, merged by unknown (`Grid::relump`
    /// builds it; `visit` reads it): the expanded reach repeats an unknown
    /// once per degenerate face folded into it (62.6 entries against 21.4
    /// distinct at a block's first touch).
    pub(crate) reach: Option<std::sync::Arc<Vec<[Reach; 2]>>>,
    /// Per particle, per lattice, the weight function of the web-splines
    /// and its gradient at the particle's reference position, when the
    /// basis is weighted (`LagrangianCache::weighted`).
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) weights: Option<Vec<[(f64, DVec2); 2]>>,
    /// Per unknown, whether it carries no inertia (`hooks::set_massless`).
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) massless: Option<Vec<bool>>,
    /// The hoop's data on the axisymmetric path (`axisymmetric::hoop_of`),
    /// shared by the grid's clones (the controller's tries).
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) hoop: Option<std::sync::Arc<super::axisymmetric::Hoop>>,
}

/// The unknowns a degenerate face's coefficient is extrapolated from, with
/// their weights.
pub(crate) type Extension = Box<[(usize, f64)]>;

/// One point's reach on one lattice, merged by unknown: each unknown once,
/// with its weight and weight gradient (`Grid::reach`).
pub(crate) type Reach = Box<[(usize, f64, DVec2)]>;

/// The band's empty form with the point count and the body-body couplings'
/// unknowns it was built for (`Grid::empty_band`).
pub(crate) type BandTemplate = (usize, Vec<Vec<usize>>, Band);

/// What the band's empty forms are built from and kept as, with the grid
/// (`Grid::empty_band`).
#[derive(Default)]
pub(crate) struct BandTemplates {
    /// The forms, the most recent first.
    forms: Vec<BandTemplate>,
    /// For a point count, the unknowns adjacent through the points'
    /// supports, each list sorted: the part of every form's graph the
    /// couplings do not change (`build_empty_band`).
    adjacency: Option<(usize, Vec<Vec<usize>>)>,
}

/// The consistent mass in compressed rows, `M_c[k][m] = sum_p m_p N_k(X_p)
/// N_m(X_p)` over each lattice (the two components do not couple), and the
/// particle masses it was assembled from.
#[derive(Debug, Default)]
pub(crate) struct MassMatrix {
    mass: Vec<f64>,
    start: Vec<usize>,
    column: Vec<usize>,
    value: Vec<f64>,
}

impl Grid {
    /// The grid of one step. With `occupation` the basis is the extended
    /// B-splines of Kakouris, Chatzis and Triantafyllou, *A high-fidelity
    /// material point method for frictional contact problems*, arXiv
    /// 2403.13534 (2024), section 3.3.1, who take them from Yamaguchi,
    /// Moriguchi and Terada 2021 (not read):
    /// - each knot span's volume fraction is the particles' volume in it
    ///   over its own (their eq. 19), interior above `C_c`, boundary
    ///   between 0 and `C_c` (eq. 20);
    /// - a face whose support holds an interior span is stable, one whose
    ///   support holds only boundary spans degenerate;
    /// - a degenerate face's coefficient is the Lagrange extrapolation of
    ///   the nearest 3 x 3 block of stable ones (eqs. 22, 23), so its
    ///   B-spline is folded into theirs (eq. 25).
    ///
    /// The extrapolation reproduces quadratics, so the basis keeps the
    /// partition of unity and reproduces linear fields (both momenta), and
    /// the step's mass stays the consistent one in this basis, `E^T M E`,
    /// with no term added, so it costs no energy (a ghost penalty added to
    /// the mass took 26 to 46 percent of a drop's energy through its
    /// impacts, measured, and was removed).
    /// The block nearest the face (by its centre) is this engine's reading
    /// of their "adjacent" stable nodes; a held face counts as known (zero);
    /// a degenerate face with no such block keeps its own B-spline.
    pub(crate) fn new(
        layout: &GridLayout,
        x: &[DVec2],
        (mass, volume): (&[f64], &[f64]),
        held: Held<'_>,
        occupation: Option<f64>,
    ) -> Self {
        let (nx, ny) = (layout.nx, layout.ny);
        let [u, v] = lattices(nx, ny);
        let len = v.start + v.ni * v.nj;
        let h = f64::from(layout.dx);
        let stencils: Vec<[Stencil; 2]> = x
            .iter()
            .map(|&q| {
                [u, v].map(|l| {
                    let (bx, wx, dx) = axis(q.x, l.offset.x, h);
                    let (by, wy, dy) = axis(q.y, l.offset.y, h);
                    Stencil {
                        base: (bx, by),
                        wx,
                        wy,
                        dx,
                        dy,
                    }
                })
            })
            .collect();
        let mut grid = Self {
            cell: h,
            lattices: [u, v],
            len: 0,
            stencils,
            active: Vec::new(),
            wall: Vec::new(),
            stacked_of: Vec::new(),
            stable_unknown: Vec::new(),
            slot: vec![usize::MAX; len],
            axis_of: Vec::new(),
            extension: vec![None; len],
            lumped: Vec::new(),
            mass_matrix: Default::default(),
            band_template: Default::default(),
            reach: None,
            #[cfg(all(test, feature = "experimental"))]
            weights: None,
            #[cfg(all(test, feature = "experimental"))]
            massless: None,
            #[cfg(all(test, feature = "experimental"))]
            hoop: super::axisymmetric::hoop_of(layout, x),
        };
        let mut reached = vec![0.0; len];
        // The faces any point's support meets, the massless outline points'
        // included: Kakouris et al. (sec. 3.4) carry the boundary as
        // material points, counted in the cells' classification like the
        // bulk's, so a boundary point's B-splines are never exterior.
        // Adaptation, declared: the outline points here stay massless (the
        // paper gives them 0.1 percent of the mass and volume); a face only
        // they reach is degenerate, extrapolated, never an unknown of its
        // own. Dropped instead, an outline point's weights summed to 0.875
        // and a contact between two blocks made momentum (measured: +12
        // percent in the impact's step).
        let mut touched = vec![false; len];
        for (p, &m) in mass.iter().enumerate() {
            for a in 0..2 {
                grid.visit_stacked(p, a, |k, w, _| {
                    reached[k] += w * m;
                    touched[k] |= w > 0.0;
                });
            }
        }
        // Stable faces: every reached one without the extension.
        let mut stable = vec![false; len];
        for (a, l) in grid.lattices.iter().enumerate() {
            let (ni, nj) = (l.ni as i64, l.nj as i64);
            let mut fraction = vec![0.0; l.ni * l.nj];
            if occupation.is_some() {
                // On a body of revolution the volumes are per radian, and a
                // cell's fraction is of its area.
                #[cfg(all(test, feature = "experimental"))]
                let area = |p: usize, vol: f64| {
                    grid.hoop.as_ref().map_or(vol, |hoop| {
                        if vol > 0.0 { vol / hoop.radii[p] } else { 0.0 }
                    })
                };
                #[cfg(not(all(test, feature = "experimental")))]
                let area = |_: usize, vol: f64| vol;
                for (p, (q, &vol)) in x.iter().zip(volume).enumerate() {
                    let s = *q / h - l.offset;
                    let (m, n) = ((s.x + 0.5).floor() as i64, (s.y + 0.5).floor() as i64);
                    if m >= 0 && n >= 0 && m < ni && n < nj {
                        fraction[(m + ni * n) as usize] += area(p, vol) / (h * h);
                    }
                }
            }
            for j in 0..l.nj {
                for i in 0..l.ni {
                    let k = l.start + i + l.ni * j;
                    stable[k] = match occupation {
                        None => reached[k] > 0.0,
                        Some(cc) => (-1..=1).any(|dj| {
                            (-1..=1).any(|di| {
                                let (m, n) = (i as i64 + di, j as i64 + dj);
                                m >= 0
                                    && n >= 0
                                    && m < ni
                                    && n < nj
                                    && fraction[(m + ni * n) as usize] > cc
                            })
                        }),
                    };
                    // The axisymmetric
                    // path's mirrored columns are no unknowns of their own.
                    #[cfg(all(test, feature = "experimental"))]
                    if super::axisymmetric::excluded(layout, a, i, j) {
                        stable[k] = false;
                        continue;
                    }
                    let wall = held(a, i, j);
                    if stable[k] || (wall.is_some() && reached[k] > 0.0) {
                        grid.slot[k] = grid.len;
                        grid.len += 1;
                        grid.axis_of.push(a);
                        grid.wall.push(wall);
                        grid.stacked_of.push(k);
                        grid.stable_unknown.push(stable[k]);
                    }
                }
            }
        }
        // Degenerate faces: extrapolated from the nearest stable block.
        let lagrange = |k: i64, t: i64| -> f64 {
            (0..3)
                .filter(|&b| b != k)
                .map(|b| (t - b) as f64 / (k - b) as f64)
                .product()
        };
        for (a, l) in grid.lattices.iter().enumerate() {
            let (ni, nj) = (l.ni as i64, l.nj as i64);
            let known = |i: i64, j: i64| {
                i >= 0 && j >= 0 && i < ni && j < nj && stable[l.start + (i + ni * j) as usize]
            };
            for j in 0..nj {
                for i in 0..ni {
                    let k = l.start + (i + ni * j) as usize;
                    // A mirrored face takes its coefficients from `mirror`.
                    #[cfg(all(test, feature = "experimental"))]
                    if super::axisymmetric::excluded(layout, a, i as usize, j as usize) {
                        continue;
                    }
                    let wall_only = grid.slot[k] != usize::MAX && !stable[k];
                    if (grid.slot[k] != usize::MAX && !wall_only) || !touched[k] {
                        continue;
                    }
                    // The nearest stable blocks, every one at the least
                    // distance: their extrapolations averaged, each
                    // reproducing quadratics, so the mean does too. One
                    // block kept by a first-found rule preferred the lower
                    // indices, the left and the bottom: a body's two ends
                    // took differently built bases, mirror images of each
                    // other or not.
                    let mut nearest: Vec<(i64, i64)> = Vec::new();
                    let mut least = i64::MAX;
                    for aj in j - 4..=j + 2 {
                        for ai in i - 4..=i + 2 {
                            let block = (0..3).all(|c| (0..3).all(|b| known(ai + b, aj + c)));
                            if !block {
                                continue;
                            }
                            let d = (i - ai - 1).pow(2) + (j - aj - 1).pow(2);
                            if d < least {
                                least = d;
                                nearest.clear();
                            }
                            if d == least {
                                nearest.push((ai, aj));
                            }
                        }
                    }
                    let share = 1.0 / nearest.len().max(1) as f64;
                    if !nearest.is_empty() {
                        let mut list: Vec<(usize, f64)> = Vec::with_capacity(9);
                        for &(ai, aj) in &nearest {
                            for c in 0..3 {
                                for b in 0..3 {
                                    let unknown =
                                        grid.slot[l.start + (ai + b + ni * (aj + c)) as usize];
                                    if unknown == usize::MAX {
                                        continue;
                                    }
                                    let e = share * lagrange(b, i - ai) * lagrange(c, j - aj);
                                    match list.iter_mut().find(|(u, _)| *u == unknown) {
                                        Some(entry) => entry.1 += e,
                                        None => list.push((unknown, e)),
                                    }
                                }
                            }
                        }
                        grid.extension[k] = Some(list.into_boxed_slice());
                    } else if !wall_only && reached[k] > 0.0 {
                        grid.slot[k] = grid.len;
                        grid.len += 1;
                        grid.axis_of.push(a);
                        grid.wall.push(None);
                        grid.stacked_of.push(k);
                        grid.stable_unknown.push(false);
                    }
                }
            }
        }
        #[cfg(all(test, feature = "experimental"))]
        super::axisymmetric::mirror(layout, &mut grid);
        grid.active = grid.wall.iter().map(|w| w.is_none()).collect();
        grid.relump(mass);
        #[cfg(all(test, feature = "experimental"))]
        if let Some(faces) = hooks::massless() {
            let mut inert = vec![false; grid.len];
            for &(a, i, j) in faces.iter() {
                let l = grid.lattices[a];
                if i < l.ni && j < l.nj {
                    let unknown = grid.slot[l.start + i + l.ni * j];
                    if unknown != usize::MAX {
                        inert[unknown] = true;
                    }
                }
            }
            grid.massless = Some(inert);
        }
        grid
    }

    /// `M_c y`, the consistent mass's product: the same sums as a pass over
    /// the particles (`sum_p m_p N_k(X_p) sum_m N_m(X_p) y_m`), from the
    /// matrix assembled once for these masses; a different `mass` assembles
    /// it again. Only the summation order differs from the pass: its
    /// round-off, not its value.
    pub(crate) fn consistent_mass_times(&self, y: &[f64], mass: &[f64]) -> Vec<f64> {
        // The kept matrix taken under the lock and read outside it: the
        // products of tries and responses solved side by side run at once
        // (the lock held through the product made them run one at a time).
        let kept = self
            .mass_matrix
            .lock()
            .expect("the mass matrix's lock")
            .clone()
            .filter(|m| m.mass == mass);
        let matrix = kept.unwrap_or_else(|| {
            let mut entries: Vec<(usize, usize, f64)> = Vec::new();
            for (p, &mp) in mass.iter().enumerate() {
                for a in 0..2 {
                    let mut reach: Vec<(usize, f64)> = Vec::with_capacity(9);
                    self.visit(p, a, |k, w, _| reach.push((k, w)));
                    for &(k, wk) in &reach {
                        for &(m, wm) in &reach {
                            entries.push((k, m, mp * wk * wm));
                        }
                    }
                }
            }
            entries.sort_unstable_by_key(|&(k, m, _)| (k, m));
            // Compressed rows: each row's entries in column order, a
            // repeated column summed.
            let mut matrix = MassMatrix {
                mass: mass.to_vec(),
                start: Vec::with_capacity(self.len + 1),
                ..MassMatrix::default()
            };
            let mut next = entries.iter().peekable();
            for k in 0..self.len {
                let row = matrix.value.len();
                matrix.start.push(row);
                while let Some(&(_, m, value)) = next.next_if(|e| e.0 == k) {
                    if matrix.value.len() > row && matrix.column.last() == Some(&m) {
                        *matrix.value.last_mut().expect("a row entry") += value;
                    } else {
                        matrix.column.push(m);
                        matrix.value.push(value);
                    }
                }
            }
            matrix.start.push(matrix.value.len());
            let matrix = std::sync::Arc::new(matrix);
            *self.mass_matrix.lock().expect("the mass matrix's lock") = Some(matrix.clone());
            matrix
        });
        (0..self.len)
            .map(|k| {
                let (a, b) = (matrix.start[k], matrix.start[k + 1]);
                matrix.value[a..b]
                    .iter()
                    .zip(&matrix.column[a..b])
                    .map(|(value, &column)| value * y[column])
                    .sum()
            })
            .collect()
    }

    /// Each unknown's lumped mass, through the current basis.
    pub(crate) fn relump(&mut self, mass: &[f64]) {
        // The merged reach, from the expanded one (the basis as it now is).
        self.reach = None;
        let reach: Vec<[Reach; 2]> = (0..self.stencils.len())
            .map(|p| {
                [0, 1].map(|a| {
                    let mut list: Vec<(usize, f64, DVec2)> = Vec::with_capacity(32);
                    self.visit(p, a, |k, w, g| list.push((k, w, g)));
                    list.sort_by_key(|e| e.0);
                    let mut merged: Vec<(usize, f64, DVec2)> = Vec::with_capacity(list.len());
                    for (k, w, g) in list {
                        match merged.last_mut() {
                            Some(last) if last.0 == k => {
                                last.1 += w;
                                last.2 += g;
                            }
                            _ => merged.push((k, w, g)),
                        }
                    }
                    merged.into_boxed_slice()
                })
            })
            .collect();
        self.reach = Some(std::sync::Arc::new(reach));
        let mut lumped = vec![0.0; self.len];
        for (p, &m) in mass.iter().enumerate() {
            for a in 0..2 {
                self.visit(p, a, |k, w, _| lumped[k] += w * m);
            }
        }
        self.lumped = lumped;
    }

    /// Calls `f(unknown, weight, weight gradient)` for every unknown of
    /// lattice `a` particle `p` reaches.
    pub(crate) fn visit(&self, p: usize, a: usize, mut f: impl FnMut(usize, f64, DVec2)) {
        if let Some(reach) = &self.reach {
            for &(k, w, g) in reach[p][a].iter() {
                f(k, w, g);
            }
            return;
        }
        self.visit_stacked(p, a, |k, w, g| {
            let unknown = self.slot[k];
            if unknown != usize::MAX {
                f(unknown, w, g);
            } else if let Some(list) = &self.extension[k] {
                for &(unknown, e) in list.iter() {
                    f(unknown, w * e, g * e);
                }
            }
        });
    }

    /// Calls `f(face, weight, weight gradient)` for every face of lattice
    /// `a` particle `p` reaches, by its stacked index.
    pub(crate) fn visit_stacked(&self, p: usize, a: usize, mut f: impl FnMut(usize, f64, DVec2)) {
        let s = self.stencils[p][a];
        let l = self.lattices[a];
        for (ia, (&wx, &dx)) in s.wx.iter().zip(&s.dx).enumerate() {
            let i = s.base.0 + ia as i64;
            if i < 0 || i as usize >= l.ni {
                continue;
            }
            for (jb, (&wy, &dy)) in s.wy.iter().zip(&s.dy).enumerate() {
                let j = s.base.1 + jb as i64;
                if j < 0 || j as usize >= l.nj {
                    continue;
                }
                let k = l.start + i as usize + l.ni * j as usize;
                let (n, gn) = (wx * wy, DVec2::new(dx * wy, wx * dy));
                // The web-spline's weight: `w N` and its gradient.
                #[cfg(all(test, feature = "experimental"))]
                let (n, gn) = match &self.weights {
                    Some(weights) => {
                        let (w, gw) = weights[p][a];
                        (w * n, w * gn + n * gw)
                    }
                    None => (n, gn),
                };
                f(k, n, gn);
            }
        }
    }

    /// Gradient alone of lattice `a`'s field `y` at particle `p`: `read`'s
    /// gradient, the same sum in the same order.
    pub(crate) fn gradient(&self, y: &[f64], p: usize, a: usize) -> DVec2 {
        let mut grad = DVec2::ZERO;
        self.visit(p, a, |k, _, g| grad += g * y[k]);
        grad
    }

    /// Value and gradient of lattice `a`'s field `y` at particle `p`.
    pub(crate) fn read(&self, y: &[f64], p: usize, a: usize) -> (f64, DVec2) {
        let (mut value, mut grad) = (0.0, DVec2::ZERO);
        self.visit(p, a, |k, w, g| {
            value += w * y[k];
            grad += g * y[k];
        });
        (value, grad)
    }

    /// `M_eps y` on the active faces.
    pub(crate) fn mass_times(&self, y: &[f64], mass: &[f64], eps: f64) -> Vec<f64> {
        let mut out = self.mass_times_unmasked(y, mass, eps);
        for (value, &on) in out.iter_mut().zip(&self.active) {
            if !on {
                *value = 0.0;
            }
        }
        out
    }

    /// `M_eps y` on every unknown.
    pub(crate) fn mass_times_unmasked(&self, y: &[f64], mass: &[f64], eps: f64) -> Vec<f64> {
        // A massless unknown's row and column of the mass are zero.
        let masked: Vec<f64>;
        let y = match self.massless() {
            Some(inert) => {
                masked = y
                    .iter()
                    .zip(inert)
                    .map(|(&e, &none)| if none { 0.0 } else { e })
                    .collect();
                &masked[..]
            }
            None => y,
        };
        let mut out = if eps < 1.0 {
            let mut product = self.consistent_mass_times(y, mass);
            product.iter_mut().for_each(|e| *e *= 1.0 - eps);
            product
        } else {
            vec![0.0; self.len]
        };
        for (value, (lumped, e)) in out.iter_mut().zip(self.lumped.iter().zip(y)) {
            *value += eps * lumped * e;
        }
        if let Some(inert) = self.massless() {
            for (value, &none) in out.iter_mut().zip(inert) {
                if none {
                    *value = 0.0;
                }
            }
        }
        out
    }

    /// The approximate band's empty form for `particles` points and held
    /// `springs`: its ordering and width, without its values (`empty_band`).
    /// The exact Jacobian's factor takes the same ordering and width, and
    /// reads them here without assembling the approximate values.
    pub(crate) fn band_structure(&self, particles: usize, springs: &[Spring]) -> Band {
        self.empty_band(particles, &self.band_links(springs))
    }

    /// The unknowns each body-body coupling of `springs` reaches: the
    /// band's ordering keeps each group together (`build_empty_band`).
    fn band_links(&self, springs: &[Spring]) -> Vec<Vec<usize>> {
        springs
            .iter()
            .filter_map(|spring| match spring {
                Spring::Couple(members, ..) => {
                    let mut reached = Vec::with_capacity(54);
                    for &(r, c) in members {
                        for a in 0..2 {
                            if c[a] != 0.0 {
                                self.visit(r, a, |k, _, _| reached.push(k));
                            }
                        }
                    }
                    reached.sort_unstable();
                    reached.dedup();
                    Some(reached)
                }
                Spring::Link(members) => {
                    let mut reached = Vec::with_capacity(9 * 2 * members.len());
                    for &r in members {
                        for a in 0..2 {
                            self.visit(r, a, |k, _, _| reached.push(k));
                        }
                    }
                    reached.sort_unstable();
                    reached.dedup();
                    Some(reached)
                }
                Spring::Ground(..) => None,
            })
            .collect()
    }

    /// `inertia M_eps + K` plus the held particles' penalties (`springs`:
    /// particle, lattice, stiffness; `inertia` is the midpoint's `2 /
    /// dt^2`), `K` the stiffness of the solid's linear elasticity (`sigma =
    /// 2 mu eps + (K - mu) tr(eps) I`, the linearisation of its energy at `F
    /// = I`), in band form, factored.
    /// The unknowns are renumbered body by body, row by row of the face
    /// positions, except where bodies are coupled by a held contact: there
    /// the coupled bodies are numbered together in reverse Cuthill-McKee
    /// order (`build_empty_band`), so the band holds the couplings.
    pub(crate) fn approximate_jacobian(
        &self,
        (mass, v0, solids): (&[f64], &[f64], &[Elastic]),
        eps: f64,
        inertia: f64,
        springs: &[Spring],
    ) -> Band {
        #[cfg(all(test, feature = "experimental"))]
        let clock = std::time::Instant::now();
        let mut band = self.band_structure(mass.len(), springs);
        #[cfg(all(test, feature = "experimental"))]
        let ordered = clock.elapsed().as_secs_f64();
        let inert = |k: usize| self.massless().is_some_and(|none| none[k]);
        // Each particle's unknowns with their weights and gradients.
        let reach = |p: usize| self.merged_reach(p);
        for (p, (&mp, &vol)) in mass.iter().zip(v0).enumerate() {
            let list = reach(p);
            for &(k, a, wk, gk) in &list {
                for &(m, b, wm, gm) in &list {
                    // The upper triangle's entries are dropped by `add`:
                    // not computed (the kept ones are the same sums).
                    if !band.keeps(k, m) {
                        continue;
                    }
                    let mut value = 0.0;
                    if a == b {
                        if !inert(k) && !inert(m) {
                            value += inertia * (1.0 - eps) * mp * wk * wm;
                        }
                        value += vol * solids[p].mu * gk.dot(gm);
                    }
                    let (mu, lame) = (solids[p].mu, solids[p].bulk - solids[p].mu);
                    value += vol * (lame * gk[a] * gm[b] + mu * gk[b] * gm[a]);
                    #[cfg(all(test, feature = "experimental"))]
                    if let Some(hoop) = &self.hoop {
                        value += super::axisymmetric::hoop_stiffness(
                            (vol, hoop.radii[p]),
                            (mu, lame),
                            (a, wk, gk),
                            (b, wm, gm),
                        );
                    }
                    band.add(k, m, value);
                }
            }
        }
        for (k, &lumped) in self.lumped.iter().enumerate().take(self.len) {
            band.add(k, k, inertia * eps * lumped);
        }
        // A held particle's penalty along its plane's normal (`step`), and a
        // body-body condition's penalty on the relative displacement, kept
        // whole when the band holds every one of its entries, otherwise
        // replaced by its ground springs (the springs of before). A coupling
        // cut in part is a matrix that is no longer the tangent's
        // approximation (measured: 21 % of Newton
        // iterations at GMRES's cap); whole or absent keeps it consistent.
        let ground = |band: &mut Band, p: usize, a: usize, stiffness: f64| {
            let mut list = Vec::with_capacity(9);
            self.visit(p, a, |k, w, _| list.push((k, w)));
            for &(k, wk) in &list {
                for &(m, wm) in &list {
                    band.add(k, m, stiffness * wk * wm);
                }
            }
        };
        for spring in springs {
            match spring {
                &Spring::Ground(p, a, stiffness) => ground(&mut band, p, a, stiffness),
                // Ordering only (`band_links`): no value.
                Spring::Link(_) => {}
                Spring::Couple(members, stiffness, fallback) => {
                    let mut list = Vec::with_capacity(54);
                    for &(r, c) in members {
                        for a in 0..2 {
                            if c[a] != 0.0 {
                                self.visit(r, a, |k, w, _| list.push((k, c[a] * w)));
                            }
                        }
                    }
                    let whole = list
                        .iter()
                        .all(|&(k, _)| list.iter().all(|&(m, _)| band.holds(k, m)));
                    if whole {
                        for &(k, wk) in &list {
                            for &(m, wm) in &list {
                                band.add(k, m, stiffness * wk * wm);
                            }
                        }
                    } else {
                        for &(p, a, s) in fallback {
                            ground(&mut band, p, a, s);
                        }
                    }
                }
            }
        }
        #[cfg(all(test, feature = "experimental"))]
        let assembled = clock.elapsed().as_secs_f64();
        band.factor();
        // The build's micro-count.
        #[cfg(all(test, feature = "experimental"))]
        hooks::add_band_build(
            (band.n, band.width),
            (
                ordered,
                assembled - ordered,
                clock.elapsed().as_secs_f64() - assembled,
            ),
        );
        band
    }

    /// `M_eps` on the active unknowns and the identity on the others, in
    /// band form, factored: the projection's exact preconditioner, the
    /// inverse of the masked system itself (`solve`).
    pub(crate) fn mass_band(&self, mass: &[f64], eps: f64) -> Band {
        let links: [Vec<usize>; 0] = [];
        let mut band = self.empty_band(mass.len(), &links);
        let massive = self.massive();
        for (p, &mp) in mass.iter().enumerate() {
            for a in 0..2 {
                let mut list = Vec::with_capacity(9);
                self.visit(p, a, |k, w, _| list.push((k, w)));
                for &(k, wk) in &list {
                    for &(m, wm) in &list {
                        if massive[k] && massive[m] {
                            band.add(k, m, (1.0 - eps) * mp * wk * wm);
                        }
                    }
                }
            }
        }
        for (k, &on) in massive.iter().enumerate() {
            let diagonal = if on { eps * self.lumped[k] } else { 1.0 };
            band.add(k, k, diagonal);
        }
        band.factor();
        band
    }

    /// The active unknowns with some mass: all of them, unless some are
    /// massless (`Grid::massless`), which the grid velocity's projection
    /// leaves at zero, having no inertia and so no velocity of their own.
    pub(crate) fn massive(&self) -> Vec<bool> {
        match self.massless() {
            Some(inert) => self
                .active
                .iter()
                .zip(inert)
                .map(|(&on, &none)| on && !none)
                .collect(),
            None => self.active.clone(),
        }
    }

    /// The unknowns that carry no inertia, a probe's massless contact
    /// boundary (`hooks::set_massless`); `None`: every unknown has its mass.
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn massless(&self) -> Option<&[bool]> {
        self.massless.as_deref()
    }

    #[cfg(not(all(test, feature = "experimental")))]
    pub(crate) fn massless(&self) -> Option<&[bool]> {
        None
    }

    /// An empty band over the unknowns, renumbered body by body and within
    /// each row by row of the face positions, as wide as the particles'
    /// reach (`approximate_jacobian`).
    /// Each unknown point `p`'s supports reach, once, with its weight and
    /// gradient summed over the faces that fold into it (`visit` expands a
    /// degenerate face of the extended B-splines into its extrapolation's
    /// unknowns, so the same unknown comes back once per face folded into
    /// it): sorted by unknown. The band's entries are bilinear in `(w, g)`,
    /// so a pairwise loop over this list gives the same matrix as over the
    /// expanded one, in a list of distinct unknowns (the expanded list made the assembly quadratic in its length,
    /// 83 % of a build, measured).
    fn merged_reach(&self, p: usize) -> Vec<(usize, usize, f64, DVec2)> {
        let mut list: Vec<(usize, usize, f64, DVec2)> = Vec::with_capacity(18);
        for a in 0..2 {
            self.visit(p, a, |k, w, g| list.push((k, a, w, g)));
        }
        #[cfg(all(test, feature = "experimental"))]
        let expanded = list.len();
        list.sort_by_key(|e| e.0);
        let mut merged: Vec<(usize, usize, f64, DVec2)> = Vec::with_capacity(list.len());
        for (k, a, w, g) in list {
            match merged.last_mut() {
                Some(last) if last.0 == k => {
                    last.2 += w;
                    last.3 += g;
                }
                _ => merged.push((k, a, w, g)),
            }
        }
        #[cfg(all(test, feature = "experimental"))]
        hooks::add_reach_lengths(expanded, merged.len());
        merged
    }

    /// The band's empty form for `particles` points and the held body-body
    /// couplings' unknowns `links` (each group must sit inside the band
    /// together): its ordering depends on the grid and on which bodies are
    /// coupled, so it is built when either changes and kept with the grid,
    /// shared by its clones (`band_template`); each build starts from a copy.
    /// One form is kept per Jacobian factor `Factors` keeps: the controller's
    /// tries and their held sets alternate between couplings within a step
    /// (measured: with one form kept, a landing rebuilt the ordering at each
    /// of its 323 exact factors, 1.36 s of a 10.3 s frame).
    pub(crate) fn empty_band(&self, particles: usize, links: &[Vec<usize>]) -> Band {
        let mut kept = self.band_template.lock().expect("band template lock");
        let forms = &mut kept.forms;
        if let Some(found) = forms
            .iter()
            .position(|(count, built_for, _)| *count == particles && built_for.as_slice() == links)
        {
            let entry = forms.remove(found);
            let band = entry.2.clone();
            forms.insert(0, entry);
            return band;
        }
        if kept
            .adjacency
            .as_ref()
            .is_none_or(|(count, _)| *count != particles)
        {
            kept.adjacency = Some((particles, self.point_adjacency(particles)));
        }
        let (_, adjacency) = kept.adjacency.as_ref().expect("formed above");
        let band = self.build_empty_band(adjacency, links);
        kept.forms
            .insert(0, (particles, links.to_vec(), band.clone()));
        kept.forms.truncate(super::solve::JACOBIAN_FACTORS);
        band
    }

    /// The unknowns adjacent through the first `particles` points' supports
    /// (one point's support reaches both), each list sorted.
    fn point_adjacency(&self, particles: usize) -> Vec<Vec<usize>> {
        let mut adjacent: Vec<Vec<usize>> = vec![Vec::new(); self.len];
        for p in 0..particles {
            let list = self.merged_reach(p);
            for &(k, ..) in &list {
                adjacent[k].extend(list.iter().map(|e| e.0).filter(|&m| m != k));
            }
        }
        for list in adjacent.iter_mut() {
            list.sort_unstable();
            list.dedup();
        }
        adjacent
    }

    fn build_empty_band(&self, points: &[Vec<usize>], links: &[Vec<usize>]) -> Band {
        let n = self.len;
        // Position of each unknown, in half cells, for the ordering.
        let mut key = vec![(0i64, 0i64); n];
        for (a, l) in self.lattices.iter().enumerate() {
            for j in 0..l.nj {
                for i in 0..l.ni {
                    let unknown = self.slot[l.start + i + l.ni * j];
                    if unknown != usize::MAX {
                        let q = (DVec2::new(i as f64, j as f64) + l.offset) * 2.0;
                        key[unknown] = (q.y.round() as i64, q.x.round() as i64 * 2 + a as i64);
                    }
                }
            }
        }
        // The union graph: two unknowns are adjacent when one point's support
        // reaches both (`points`, `point_adjacency`), or when one held
        // body-body coupling reaches both (`links`). Bodies that share no
        // unknown and no coupling share no entry of the system: they fall in
        // separate components, each numbered as a block of its own, as
        // before.
        let mut adjacent = points.to_vec();
        for group in links {
            for &k in group {
                adjacent[k].extend(group.iter().copied().filter(|&m| m != k));
                adjacent[k].sort_unstable();
                adjacent[k].dedup();
            }
        }
        // Each component in reverse Cuthill-McKee order: level sets from a
        // start node, each node's unvisited neighbours taken from lowest to
        // highest degree, the whole sequence reversed (Saad, Iterative
        // Methods for Sparse Linear Systems, 2nd ed., 2003, sec. 3.3.3, Alg.
        // 3.3 and George's reversal). The level sets are separators, so the
        // matrix is block tridiagonal with blocks of the level sets' sizes:
        // across two bodies in contact the levels sweep through both, and
        // the coupling between them lies inside the band. Adaptation,
        // declared: the start node is the component's first unknown along
        // its longer extent (Saad asks for a peripheral node; his
        // pseudo-peripheral search is not in that section), ties broken by
        // position for a deterministic order.
        let mut by_position: Vec<usize> = (0..n).collect();
        by_position.sort_by_key(|&k| key[k]);
        let mut linked = vec![false; n];
        for group in links {
            for &k in group {
                linked[k] = true;
            }
        }
        let (mut found, mut placed) = (vec![false; n], vec![false; n]);
        let mut sequence: Vec<usize> = Vec::with_capacity(n);
        for &first in &by_position {
            if found[first] {
                continue;
            }
            let mut component = vec![first];
            found[first] = true;
            let mut head = 0;
            while head < component.len() {
                let v = component[head];
                head += 1;
                for &w in &adjacent[v] {
                    if !found[w] {
                        found[w] = true;
                        component.push(w);
                    }
                }
            }
            // A component without a body-body coupling (a lone body) keeps
            // the ordering of before, by row then column: its band and its
            // preconditioner are unchanged. RCM over a lone body moved its
            // heavy frames (measured: a bouncing
            // block's 95th-percentile frame +4.6 %), so it is used only where
            // it brings the couplings into the band.
            if !component.iter().any(|&k| linked[k]) {
                // A lone body wider than tall numbered column by column (then
                // row, then axis), so its band spans its short side: the band
                // factor's width is the long side's otherwise (a 40 x 4 block
                // 333 against 45), and its solve and factorisation scale with
                // it. Measured at four sizes: identical step, Newton, GMRES
                // and factorization counts, no pivot lifted to the floor in
                // either order (`column_first`).
                let span = |pick: &dyn Fn(&(i64, i64)) -> i64| {
                    let values = component.iter().map(|&k| pick(&key[k]));
                    values.clone().max().unwrap_or(0) - values.min().unwrap_or(0)
                };
                let column = |q: &(i64, i64)| q.1.div_euclid(2);
                if column_first() && span(&column) > span(&|q| q.0) {
                    component.sort_by_key(|&k| {
                        (key[k].1.div_euclid(2), key[k].0, key[k].1.rem_euclid(2))
                    });
                    sequence.extend(component);
                    continue;
                }
                component.sort_by_key(|&k| key[k]);
                sequence.extend(component);
                continue;
            }
            let extent = |pick: fn(&(i64, i64)) -> i64| {
                let values = component.iter().map(|&k| pick(&key[k]));
                values.clone().max().unwrap_or(0) - values.min().unwrap_or(0)
            };
            // `key` holds rows in half cells and columns in quarter cells.
            let along_columns = extent(|q| q.1) >= 2 * extent(|q| q.0);
            let start = *component
                .iter()
                .min_by_key(|&&k| {
                    if along_columns {
                        (key[k].1, key[k].0)
                    } else {
                        key[k]
                    }
                })
                .expect("a component has an unknown");
            let mut queue = vec![start];
            placed[start] = true;
            let mut head = 0;
            while head < queue.len() {
                let h = queue[head];
                head += 1;
                let mut next: Vec<usize> = adjacent[h]
                    .iter()
                    .copied()
                    .filter(|&w| !placed[w])
                    .collect();
                next.sort_by_key(|&w| (adjacent[w].len(), key[w]));
                for w in next {
                    placed[w] = true;
                    queue.push(w);
                }
            }
            queue.reverse();
            sequence.extend(queue);
        }
        let mut order = vec![0; n];
        for (position, &k) in sequence.iter().enumerate() {
            order[k] = position;
        }
        // The widest pair one point's support or one coupling reaches: the
        // graph's edges.
        let mut width = 0;
        for (k, list) in adjacent.iter().enumerate() {
            for &m in list {
                width = width.max(order[k].abs_diff(order[m]));
            }
        }
        #[cfg(all(test, feature = "experimental"))]
        super::hooks::record_band(n, width);
        Band {
            n,
            width,
            data: vec![0.0; n * (width + 1)],
            order,
            upper: Vec::new(),
        }
    }

    /// The diagonal of `M_eps`, for the tests' Jacobi preconditioner.
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn mass_diagonal(&self, mass: &[f64], eps: f64) -> Vec<f64> {
        let mut diag = vec![0.0; self.len];
        for (p, &m) in mass.iter().enumerate() {
            for a in 0..2 {
                self.visit(p, a, |k, w, _| diag[k] += (1.0 - eps) * m * w * w);
            }
        }
        for (d, &l) in diag.iter_mut().zip(&self.lumped) {
            *d += eps * l;
        }
        diag
    }
}

/// `sum_p body(p)` over the particles in parallel, each adding into a
/// vector of `len` entries. The particles are cut into chunks that depend
/// on their number alone and the chunks' sums are added in order, so the
/// result is the same bits whatever the threads (measured: rayon's own
/// fold and reduce, which split by the threads' schedule, made two runs of
/// one drop part by 2 mm once a wall's release went the other way).
pub(crate) fn parallel_scatter(
    len: usize,
    n: usize,
    body: impl Fn(usize, &mut [f64]) + Sync,
) -> Vec<f64> {
    let chunk = n.div_ceil(64).max(64);
    let parts: Vec<Vec<f64>> = (0..n.div_ceil(chunk))
        .into_par_iter()
        .map(|c| {
            let mut acc = vec![0.0; len];
            for p in c * chunk..((c + 1) * chunk).min(n) {
                body(p, &mut acc);
            }
            acc
        })
        .collect();
    let mut total = vec![0.0; len];
    for part in &parts {
        total.iter_mut().zip(part).for_each(|(x, y)| *x += y);
    }
    total
}

/// Whether a lone body wider than tall is numbered column by column
/// (`build_empty_band`): on; in test builds `EMERGE_PROBE_ROW_ORDER` keeps
/// the row order, for comparison.
#[cfg(all(test, feature = "experimental"))]
fn column_first() -> bool {
    std::env::var_os("EMERGE_PROBE_ROW_ORDER").is_none()
}

#[cfg(not(all(test, feature = "experimental")))]
fn column_first() -> bool {
    true
}
