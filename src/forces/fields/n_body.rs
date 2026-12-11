//! N-body gravity via Barnes-Hut quadtree.
//!
//! For discrete macro-scale sources (stars, planets) use `GravityWellField` -- it's O(sources)
//! per particle and simpler. Use `NBodyGravityField` when MPM particles themselves gravitate
//! each other (planetary terrain, accretion disks) -- Barnes-Hut reduces this from O(N²) to
//! O(N log N) per substep at the cost of one tree rebuild.
//!
//! # Physics
//! Plummer-softened gravity: **a = G·M·r̂ / (|r|² + ε²)^(3/2)**
//!
//! Barnes-Hut approximation: treat a cluster of bodies as a single body at their
//! center of mass when the cluster is "far enough" away -- width/distance < θ (theta).
//! θ = 0.5 sits in the middle of the 0.3 to 0.8 range Springel 2005 (MNRAS
//! 364:1105, section 3.1.1) compares for this criterion; GADGET-2 itself
//! usually uses a relative opening criterion instead. Lower is more
//! accurate, higher is faster.
//!
//! # Reference
//! Barnes & Hut 1986 (Nature). Ported from `crates/forces/src/core/gravity_math.rs`,
//! adapted to 2D (Vec2) and emerge's coordinate system (grid units).

use glam::Vec2;

use crate::fields::Field;
use crate::particle::Particles;

// ── Quadtree defaults ───────────────────────────────────────────────────────
// These control tree quality vs. build cost. Both are configurable via the
// builder methods on NBodyGravityField.

/// Default maximum tree depth. 8 levels → 4^8 = 65536 leaf nodes -- fine for up to ~100k bodies.
const DEFAULT_MAX_DEPTH: usize = 8;

/// Default maximum bodies per leaf node before the node is subdivided.
const DEFAULT_MAX_BODIES_PER_NODE: usize = 4;

/// Fallback AABB half-size used when no bodies are present (empty tree sentinel).
/// Arbitrary but non-zero so tree traversal never divides by zero.
const EMPTY_TREE_HALF_SIZE: f32 = 1000.0;

/// Fractional padding added around the tightest-fitting AABB before building the tree.
/// Ensures bodies near the boundary are never just outside the root node.
const AABB_PADDING_RATIO: f32 = 0.1;

/// Absolute minimum padding (grid cells). Prevents degenerate zero-size AABB
/// when all bodies are at the same position.
const AABB_PADDING_MIN: f32 = 1.0;

/// Bundled gravity parameters threaded through the quadtree traversal.
/// Groups theta, eps2, softening, and G to stay under the argument-count limit.
#[derive(Clone, Copy)]
struct GravParams {
    theta: f32,
    /// Plummer softening squared: ε² = softening².
    eps2: f32,
    softening: f32,
    g: f32,
}

// ---------------------------------------------------------------------------
// Quadtree data structures
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Aabb2 {
    center: Vec2,
    half_size: Vec2,
}

impl Aabb2 {
    const fn new(center: Vec2, half_size: Vec2) -> Self {
        Self { center, half_size }
    }

    /// Returns quadrant index 0-3 for a point.
    /// Bit 0: right(1)/left(0). Bit 1: bottom(1)/top(0).
    fn quadrant_of(&self, point: Vec2) -> usize {
        ((point.x >= self.center.x) as usize) | (((point.y < self.center.y) as usize) << 1)
    }

    fn quadrant_aabb(&self, quadrant: usize) -> Aabb2 {
        let quarter = self.half_size * 0.5;
        let x_sign = if (quadrant & 1) == 0 { -1.0 } else { 1.0 };
        let y_sign = if (quadrant & 2) == 0 { 1.0 } else { -1.0 };
        Aabb2::new(
            self.center + Vec2::new(x_sign * quarter.x, y_sign * quarter.y),
            quarter,
        )
    }
}

#[derive(Clone, Debug, Default)]
struct MassProps {
    total_mass: f32,
    center_of_mass: Vec2,
}

impl MassProps {
    fn add(&mut self, position: Vec2, mass: f32) {
        let new_total = self.total_mass + mass;
        if new_total > 0.0 {
            self.center_of_mass =
                (self.center_of_mass * self.total_mass + position * mass) / new_total;
            self.total_mass = new_total;
        }
    }
}

/// Quadrupole moment tensor (Hernquist 1987; Binney & Tremaine, *Galactic Dynamics*
/// §2.5) -- a real second-order correction on top of monopole-only Barnes-Hut, not a
/// heuristic. All bodies/field points live in this engine's z=0 plane, so the true 3D
/// trace-free quadrupole tensor Q_ij = Σ m_k(3·x_k,i·x_k,j − δ_ij·|x_k|²) reduces to a
/// symmetric 2×2 (Q_zx=Q_zy=0 exactly when every x_k,z=0, so it exerts zero out-of-plane
/// force on an in-plane field point -- Q_zz is never needed and isn't stored).
#[derive(Clone, Debug, Default)]
struct QuadProps {
    qxx: f32,
    qxy: f32,
    qyy: f32,
}

impl QuadProps {
    /// Parallel-axis shift: fold `child` (a node's quadrupole tensor about ITS OWN
    /// center of mass, or a point mass's trivially-zero self-quadrupole) into `self`
    /// (about a different origin, `offset` away). Real theorem, not an approximation:
    /// Q_ij(new origin) = Q_ij(child's own COM) + mass·(3·offset_i·offset_j −
    /// δ_ij·|offset|²) -- the cross term Σm_k(x_k−child_com) vanishes exactly because
    /// child_com IS that child's own center of mass (derived directly from the
    /// definition, not copied from a table -- verified against the parallel-axis
    /// theorem for moment of inertia, which this specializes to for a spherically
    /// symmetric child).
    fn add_shifted(&mut self, child: &QuadProps, mass: f32, offset: Vec2) {
        self.qxx += child.qxx + mass * (2.0 * offset.x * offset.x - offset.y * offset.y);
        self.qxy += child.qxy + mass * 3.0 * offset.x * offset.y;
        self.qyy += child.qyy + mass * (2.0 * offset.y * offset.y - offset.x * offset.x);
    }
}

struct Node {
    aabb: Aabb2,
    depth: usize,
    mass: MassProps,
    quad: QuadProps,
    /// Bodies: (particle_index, position, mass).
    bodies: Vec<(usize, Vec2, f32)>,
    children: [Option<Box<Node>>; 4],
    max_depth: usize,
    max_bodies_per_node: usize,
}

impl Node {
    fn new(aabb: Aabb2, depth: usize, max_depth: usize, max_bodies_per_node: usize) -> Self {
        Self {
            aabb,
            depth,
            mass: MassProps::default(),
            quad: QuadProps::default(),
            bodies: Vec::new(),
            children: [None, None, None, None],
            max_depth,
            max_bodies_per_node,
        }
    }

    /// Post-order pass computing each node's quadrupole tensor about its OWN final
    /// center of mass -- must run only after every `insert()` for the tree is done
    /// (unlike `mass`, which is correct incrementally, `center_of_mass` shifts with
    /// every insert, so a tensor computed relative to it can't be updated online the
    /// same way; real Barnes-Hut tree codes compute multipole moments bottom-up in a
    /// separate pass for exactly this reason).
    fn compute_quad(&mut self) {
        let com = self.mass.center_of_mass;
        let mut q = QuadProps::default();
        if self.children.iter().all(|c| c.is_none()) {
            // Leaf: each body is a point mass, zero self-quadrupole about itself.
            for &(_, pos, mass) in &self.bodies {
                q.add_shifted(&QuadProps::default(), mass, pos - com);
            }
        } else {
            for child in self.children.iter_mut().flatten() {
                child.compute_quad();
                if child.mass.total_mass > 0.0 {
                    let offset = child.mass.center_of_mass - com;
                    q.add_shifted(&child.quad, child.mass.total_mass, offset);
                }
            }
        }
        self.quad = q;
    }

    fn is_far_enough(&self, pos: Vec2, theta: f32, softening: f32) -> bool {
        let dist = (pos - self.aabb.center).length();
        // Skip Barnes-Hut approximation if we're inside or touching the softening radius --
        // at these distances the multipole expansion is inaccurate.
        if dist < softening || self.mass.total_mass <= 0.0 {
            return false;
        }
        let width = self.aabb.half_size.x * 2.0;
        width / dist < theta
    }

    fn insert(&mut self, idx: usize, pos: Vec2, mass: f32) {
        self.mass.add(pos, mass);

        if self.depth >= self.max_depth
            || (self.bodies.len() < self.max_bodies_per_node && self.children[0].is_none())
        {
            self.bodies.push((idx, pos, mass));
            return;
        }

        if self.children[0].is_none() {
            for i in 0..4 {
                self.children[i] = Some(Box::new(Node::new(
                    self.aabb.quadrant_aabb(i),
                    self.depth + 1,
                    self.max_depth,
                    self.max_bodies_per_node,
                )));
            }
            let existing = std::mem::take(&mut self.bodies);
            for (e, p, m) in existing {
                let q = self.aabb.quadrant_of(p);
                if let Some(child) = &mut self.children[q] {
                    child.insert(e, p, m);
                }
            }
        }

        let q = self.aabb.quadrant_of(pos);
        if let Some(child) = &mut self.children[q] {
            child.insert(idx, pos, mass);
        }
    }

    fn acceleration_on(&self, idx: usize, pos: Vec2, gp: GravParams) -> Vec2 {
        if self.is_far_enough(pos, gp.theta, gp.softening) {
            let com = self.mass.center_of_mass;
            let r_vec = com - pos;
            let r2 = r_vec.length_squared();
            let norm_s = r2 + gp.eps2;
            let inv_r3 = 1.0 / (norm_s * norm_s.sqrt());
            let scale = gp.g * self.mass.total_mass * inv_r3;
            let mut accel = if scale.is_finite() {
                r_vec * scale
            } else {
                Vec2::ZERO
            };

            // Quadrupole correction (Hernquist 1987 multipole expansion of the
            // gravitational potential, truncated at 2nd order) -- rho = pos - com is
            // the field point relative to the cluster's own COM, the natural frame
            // the expansion is derived in (rho = -r_vec; see `QuadProps`'s doc
            // for the tensor itself). a_quad = G(Q*rho)/r^5 - (5G/2)(rho.Q.rho)*rho/r^7,
            // using the SAME softened `norm_s` as the monopole term above so the
            // correction never diverges as r->0 either.
            let rho = pos - com;
            let q_rho = Vec2::new(
                self.quad.qxx * rho.x + self.quad.qxy * rho.y,
                self.quad.qxy * rho.x + self.quad.qyy * rho.y,
            );
            let s = rho.dot(q_rho);
            let inv_r5 = inv_r3 / norm_s;
            let inv_r7 = inv_r5 / norm_s;
            let quad_accel = gp.g * q_rho * inv_r5 - (2.5 * gp.g * s) * rho * inv_r7;
            if quad_accel.x.is_finite() && quad_accel.y.is_finite() {
                accel += quad_accel;
            }
            return accel;
        }

        if self.children.iter().all(|c| c.is_none()) {
            let mut total = Vec2::ZERO;
            for &(bidx, bpos, bmass) in &self.bodies {
                if bidx == idx {
                    continue;
                }
                let r_vec = bpos - pos;
                // Self-interaction is excluded by index above; every other pair, however
                // close, takes the softened law (finite at r -> 0, continuous at r = eps).
                let norm_s = r_vec.length_squared() + gp.eps2;
                let scale = gp.g * bmass / (norm_s * norm_s.sqrt());
                if scale.is_finite() {
                    total += r_vec * scale;
                }
            }
            return total;
        }

        let mut total = Vec2::ZERO;
        for child in self.children.iter().flatten() {
            total += child.acceleration_on(idx, pos, gp);
        }
        total
    }
}

struct Quadtree {
    root: Node,
}

impl Quadtree {
    fn build(bodies: &[(usize, Vec2, f32)], max_depth: usize, max_bodies_per_node: usize) -> Self {
        if bodies.is_empty() {
            return Self {
                root: Node::new(
                    Aabb2::new(Vec2::ZERO, Vec2::splat(EMPTY_TREE_HALF_SIZE)),
                    0,
                    max_depth,
                    max_bodies_per_node,
                ),
            };
        }

        let (mut min_x, mut min_y) = (f32::MAX, f32::MAX);
        let (mut max_x, mut max_y) = (f32::MIN, f32::MIN);
        for &(_, pos, _) in bodies {
            min_x = min_x.min(pos.x);
            min_y = min_y.min(pos.y);
            max_x = max_x.max(pos.x);
            max_y = max_y.max(pos.y);
        }
        let pad = ((max_x - min_x) + (max_y - min_y)) * AABB_PADDING_RATIO + AABB_PADDING_MIN;
        min_x -= pad;
        min_y -= pad;
        max_x += pad;
        max_y += pad;

        let center = Vec2::new((min_x + max_x) * 0.5, (min_y + max_y) * 0.5);
        let half_size = Vec2::splat(((max_x - min_x).max(max_y - min_y)) * 0.5);

        let mut tree = Self {
            root: Node::new(
                Aabb2::new(center, half_size),
                0,
                max_depth,
                max_bodies_per_node,
            ),
        };
        for &(idx, pos, mass) in bodies {
            tree.root.insert(idx, pos, mass);
        }
        tree.root.compute_quad();
        tree
    }

    fn acceleration_on(&self, idx: usize, pos: Vec2, gp: GravParams) -> Vec2 {
        self.root.acceleration_on(idx, pos, gp)
    }
}

// ---------------------------------------------------------------------------
// Field implementation
// ---------------------------------------------------------------------------

/// N-body gravitational acceleration via Barnes-Hut quadtree (O(N log N)).
///
/// On each substep `prepare()` builds a quadtree from the current particle snapshot,
/// then `acceleration()` queries it per particle.
///
/// # When to use
/// - Particles gravitate each other (accretion, planetary terrain at planetary scale).
/// - Use `GravityWellField` instead for fixed point-mass sources -- much cheaper.
///
/// # Parameters
/// - `gravitational_constant`: G in grid units, converted from SI as
///   `GravityWellField::gravitational_constant` describes.
/// - `softening`: Plummer ε (grid cells), a regularization of the r → 0
///   singularity whose value the caller chooses (see `GravityWellField::softening`).
/// - `theta`: Barnes-Hut geometric opening angle, in (0, 1]: a cell of width `l`
///   at distance `r` acts as one mass when `l / r < theta`. Smaller is more
///   accurate and slower. Springel 2005 (GADGET-2, arXiv:astro-ph/0505010,
///   sec. 3.1.1 and Fig. 1) measures the force error of theta = 0.3-0.8 against
///   a relative criterion, `G M / r^2 (l / r)^2 <= alpha |a|` (eq. 18), that
///   bounds the error per interaction directly; that criterion is not
///   implemented here.
pub struct NBodyGravityField {
    pub gravitational_constant: f32,
    pub softening: f32,
    /// Barnes-Hut opening angle θ ∈ (0, 1]. Controls accuracy vs. speed trade-off.
    pub theta: f32,

    /// Maximum quadtree depth. Deeper trees handle dense clusters better at higher build cost.
    /// Default: `DEFAULT_MAX_DEPTH` (8).
    pub max_depth: usize,

    /// Maximum bodies stored in a leaf node before it is subdivided.
    /// Smaller = finer tree (more accuracy, slower build). Default: `DEFAULT_MAX_BODIES_PER_NODE` (4).
    pub max_bodies_per_node: usize,

    // Internal -- rebuilt each substep by prepare().
    tree: Option<Quadtree>,
    /// Snapshot of (particle_index, position, mass) used to build the tree.
    /// Filtered to particles with positive mass only.
    snapshot: Vec<(usize, Vec2, f32)>,
}

impl NBodyGravityField {
    pub fn new(gravitational_constant: f32, softening: f32, theta: f32) -> Self {
        assert!(
            theta > 0.0 && theta <= 1.0,
            "theta must be in (0, 1]; got {theta}"
        );
        Self {
            gravitational_constant,
            softening,
            theta,
            max_depth: DEFAULT_MAX_DEPTH,
            max_bodies_per_node: DEFAULT_MAX_BODIES_PER_NODE,
            tree: None,
            snapshot: Vec::new(),
        }
    }
}

impl Field for NBodyGravityField {
    fn prepare(&mut self, particles: &crate::particle::Particles) {
        self.snapshot.clear();
        self.snapshot.extend(
            particles
                .indices()
                .filter(|&i| particles.mass[i] > 0.0)
                .map(|i| (i, particles.x[i], particles.mass[i])),
        );
        self.tree = Some(Quadtree::build(
            &self.snapshot,
            self.max_depth,
            self.max_bodies_per_node,
        ));
    }

    fn acceleration(&self, particles: &Particles, i: usize) -> Vec2 {
        let Some(tree) = &self.tree else {
            return Vec2::ZERO;
        };
        let gp = GravParams {
            theta: self.theta,
            eps2: self.softening * self.softening,
            softening: self.softening,
            g: self.gravitational_constant,
        };
        tree.acceleration_on(i, particles.x[i], gp)
    }
}

/// Orbital-mechanics helpers for placing bodies in stable orbits under
/// [`NBodyGravityField`]. All take `g` explicitly -- pass the same `gravitational_constant`
/// you gave the field. Units are simulation units (grid cells, cells/s).
///
/// Use these to seed initial velocities so spawned bodies orbit rather than fall in.
pub mod orbit {
    /// Circular orbital speed for pure Newtonian gravity: `v = √(G·M / r)`.
    ///
    /// Valid when softening ε ≪ r. For softened gravity at small r use
    /// [`circular_velocity_softened`].
    pub fn circular_velocity(g: f32, central_mass: f32, orbit_radius: f32) -> f32 {
        if orbit_radius <= f32::EPSILON {
            return 0.0;
        }
        (g * central_mass / orbit_radius).sqrt()
    }

    /// Circular orbital speed for Plummer-softened gravity.
    ///
    /// Matches the force law used by [`super::NBodyGravityField`]:
    /// `m·v²/r = G·M·m·r / (r²+ε²)^{3/2}` → `v = r·√(G·M / (r²+ε²)^{3/2})`.
    pub fn circular_velocity_softened(
        g: f32,
        central_mass: f32,
        orbit_radius: f32,
        softening: f32,
    ) -> f32 {
        let norm_s = orbit_radius * orbit_radius + softening * softening;
        if norm_s <= f32::EPSILON {
            return 0.0;
        }
        orbit_radius * (g * central_mass / (norm_s * norm_s.sqrt())).sqrt()
    }

    /// Escape speed: `v = √(2·G·M / r)`. Below this a body stays bound.
    pub fn escape_velocity(g: f32, central_mass: f32, distance: f32) -> f32 {
        if distance <= f32::EPSILON {
            return 0.0;
        }
        (2.0 * g * central_mass / distance).sqrt()
    }

    /// Vis-viva speed at `distance` on an elliptical orbit of given `eccentricity`.
    ///
    /// `at_periapsis = true` evaluates at closest approach, `false` at apoapsis.
    /// `v = √(μ·(2/r − 1/a))` with `μ = G·M` and `a` the semi-major axis.
    pub fn elliptical_velocity(
        g: f32,
        central_mass: f32,
        distance: f32,
        eccentricity: f32,
        at_periapsis: bool,
    ) -> f32 {
        if distance <= f32::EPSILON {
            return 0.0;
        }
        let mu = g * central_mass;
        let sign = if at_periapsis { 1.0 } else { -1.0 };
        let semimajor = distance / (1.0 - eccentricity * sign);
        (mu * (2.0 / distance - 1.0 / semimajor)).max(0.0).sqrt()
    }
}

#[cfg(test)]
mod orbit_tests {
    use super::orbit::*;

    #[test]
    fn escape_is_sqrt2_times_circular() {
        // v_escape = √2 · v_circular for the same G, M, r (unsoftened).
        let (g, m, r) = (1.0, 100.0, 10.0);
        let vc = circular_velocity(g, m, r);
        let ve = escape_velocity(g, m, r);
        assert!(
            (ve / vc - 2.0_f32.sqrt()).abs() < 1e-5,
            "ve/vc = {}",
            ve / vc
        );
    }

    #[test]
    fn circular_orbit_is_zero_eccentricity_ellipse() {
        // A circular orbit is an ellipse with e=0: vis-viva must match circular_velocity.
        let (g, m, r) = (0.5, 200.0, 25.0);
        let vc = circular_velocity(g, m, r);
        let ve = elliptical_velocity(g, m, r, 0.0, true);
        assert!((vc - ve).abs() < 1e-4, "vc={vc} ve={ve}");
    }

    #[test]
    fn zero_radius_is_safe() {
        assert_eq!(circular_velocity(1.0, 1.0, 0.0), 0.0);
        assert_eq!(escape_velocity(1.0, 1.0, 0.0), 0.0);
    }
}

#[cfg(test)]
mod quadrupole_tests {
    use super::*;
    use crate::particle::Particle;

    fn particle_at(x: Vec2, mass: f32) -> Particle {
        Particle {
            x,
            v: Vec2::ZERO,
            velocity_gradient: glam::Mat2::ZERO,
            deformation_gradient: glam::Mat2::IDENTITY,
            mass,
            initial_volume: 1.0,
            volume: 1.0,
            density: 1.0,
            material_id: 0,
            plastic_volume_ratio: 1.0,
            hardening_scale: 1.0,
            friction_hardening: 0.0,
            log_volume_strain: 0.0,
            temperature: 0.0,
            scalar_field: 0.0,
            user_tag: 0,
            activation: 0.0,
            activation_dir: Vec2::ZERO,
            muscle_group_id: 0,
            contact_group: 0,
            sleeping: 0,
            pinned: 0,
            internal_pressure: 0.0,
        }
    }

    /// Hand-derived reference check (Hernquist 1987 quadrupole expansion of the
    /// gravitational potential). Two equal masses at (±1,0) have a nonzero
    /// quadrupole about their centre of mass (a dipole about the COM is zero by
    /// definition, Σm(x−com)=0), the simplest configuration with a nonzero
    /// next-order moment. A massless probe far away on the same axis queries the
    /// pair through Barnes-Hut (theta=1.0 so the pair node counts as far; mass=0
    /// keeps the probe out of the tree through `prepare()`'s mass>0 filter,
    /// avoiding self-interaction).
    ///
    /// Monopole+quadrupole lands within ~1e-6 of the exact two-body direct sum,
    /// and more than 100x closer than the monopole-only prediction (same total
    /// mass at the exact COM).
    #[test]
    fn quadrupole_correction_beats_monopole_only_against_exact_two_body_sum() {
        let d = 1.0_f32;
        let mass = 1.0_f32;
        let r_query = 20.0_f32;
        let g = 1.0_f32;

        let mut particles = Particles::default();
        particles.push(particle_at(Vec2::new(d, 0.0), mass));
        particles.push(particle_at(Vec2::new(-d, 0.0), mass));
        let query_idx = particles.len();
        particles.push(particle_at(Vec2::new(r_query, 0.0), 0.0)); // massless probe

        let mut field = NBodyGravityField::new(g, 0.0, 1.0);
        field.max_bodies_per_node = 2;
        field.prepare(&particles);
        let a_actual = field.acceleration(&particles, query_idx);

        // Exact direct pairwise sum (unsoftened, matches softening=0.0 above).
        let probe_pos = Vec2::new(r_query, 0.0);
        let mut a_exact = Vec2::ZERO;
        for &(bx, bmass) in &[(d, mass), (-d, mass)] {
            let r_vec = Vec2::new(bx, 0.0) - probe_pos;
            let r2 = r_vec.length_squared();
            a_exact += r_vec * (g * bmass / (r2 * r2.sqrt()));
        }

        // Monopole-only reference: same total mass, at the exact COM (origin).
        let total_mass = 2.0 * mass;
        let r_vec_mono = Vec2::ZERO - probe_pos;
        let r2_mono = r_vec_mono.length_squared();
        let a_mono = r_vec_mono * (g * total_mass / (r2_mono * r2_mono.sqrt()));

        let err_actual = (a_actual - a_exact).length();
        let err_mono = (a_mono - a_exact).length();

        assert!(
            err_actual < 1e-6,
            "monopole+quadrupole should match the exact two-body sum to ~1e-7: \
             a_actual={a_actual:?} a_exact={a_exact:?} err={err_actual:e}"
        );
        assert!(
            err_actual < err_mono / 100.0,
            "adding quadrupole moments should cut the error by >100x, not just help a \
             little: err_actual={err_actual:e} err_mono={err_mono:e} ratio={:.1}",
            err_mono / err_actual
        );
    }

    /// Acceleration of every body in `bodies` (position, mass) under the field.
    fn accelerations(bodies: &[(Vec2, f32)], g: f32, eps: f32, theta: f32) -> Vec<Vec2> {
        let mut particles = Particles::default();
        for &(x, m) in bodies {
            particles.push(particle_at(x, m));
        }
        let mut field = NBodyGravityField::new(g, eps, theta);
        field.max_bodies_per_node = 2;
        field.prepare(&particles);
        (0..bodies.len())
            .map(|i| field.acceleration(&particles, i))
            .collect()
    }

    /// Plummer magnitude `G m r / (r^2 + eps^2)^(3/2)` in f64, the file header's law.
    fn plummer(g: f32, m: f32, r: f32, eps: f32) -> f64 {
        let (g, m, r, eps) = (g as f64, m as f64, r as f64, eps as f64);
        g * m * r / (r * r + eps * eps).powf(1.5)
    }

    /// Two bodies closer than the softening length still attract, each with the
    /// Plummer value toward the other and opposite forces (Newton's third law).
    #[test]
    fn pair_closer_than_softening_attracts_with_the_plummer_value() {
        let (g, eps, r) = (2.0_f32, 1.0_f32, 0.3_f32);
        let (m0, m1) = (3.0_f32, 5.0_f32);
        let bodies = [(Vec2::new(10.0, 10.0), m0), (Vec2::new(10.0 + r, 10.0), m1)];
        let a = accelerations(&bodies, g, eps, 0.5);

        let a0 = a[0].x as f64;
        let a1 = a[1].x as f64;
        let want0 = plummer(g, m1, r, eps);
        let want1 = -plummer(g, m0, r, eps);
        assert!(
            want0 > 0.0 && (a0 - want0).abs() <= 1e-6 * want0,
            "a0={a0} want={want0}"
        );
        assert!((a1 - want1).abs() <= 1e-6 * want0, "a1={a1} want={want1}");
        assert_eq!(a[0].y, 0.0);
        assert_eq!(a[1].y, 0.0);

        let f0 = m0 as f64 * a0;
        let f1 = m1 as f64 * a1;
        assert!((f0 + f1).abs() <= 1e-6 * f0.abs(), "f0={f0} f1={f1}");
    }

    /// The pair force has no jump at r = eps: values just inside and just outside
    /// agree with each other and with the Plummer law.
    #[test]
    fn pair_force_is_continuous_across_the_softening_length() {
        let (g, eps, m) = (1.0_f32, 1.0_f32, 4.0_f32);
        let at = |r: f32| {
            let bodies = [(Vec2::new(10.0, 10.0), m), (Vec2::new(10.0 + r, 10.0), m)];
            accelerations(&bodies, g, eps, 0.5)[0].x as f64
        };
        let inside = at(eps * (1.0 - 1e-3));
        let outside = at(eps * (1.0 + 1e-3));
        let exact = plummer(g, m, eps, eps);
        assert!(
            (inside - outside).abs() <= 1e-2 * exact,
            "jump across eps: inside={inside} outside={outside}"
        );
        assert!(
            (inside - exact).abs() <= 1e-2 * exact,
            "inside={inside} exact={exact}"
        );
        assert!(
            (outside - exact).abs() <= 1e-2 * exact,
            "outside={outside} exact={exact}"
        );
    }

    /// A close cluster (every separation below eps) conserves total momentum:
    /// sum m_i a_i = 0 to round-off, since each pair acts with equal and opposite force.
    #[test]
    fn close_cluster_conserves_total_momentum() {
        let eps = 1.0_f32;
        let bodies = [
            (Vec2::new(20.00, 20.00), 2.0_f32),
            (Vec2::new(20.30, 20.10), 5.0),
            (Vec2::new(19.80, 20.35), 1.0),
            (Vec2::new(20.15, 19.70), 3.0),
            (Vec2::new(20.45, 20.40), 4.0),
            (Vec2::new(19.70, 19.85), 0.5),
        ];
        // theta = 0.05 keeps every body-to-body interaction a direct leaf sum.
        let a = accelerations(&bodies, 1.5, eps, 0.05);

        let mut net = Vec2::ZERO;
        let mut scale = 0.0_f32;
        for (&(_, m), &acc) in bodies.iter().zip(&a) {
            net += m * acc;
            scale += m * acc.length();
        }
        assert!(scale > 0.0, "cluster must feel mutual gravity");
        assert!(
            net.length() <= 1e-6 * scale,
            "net force {net:?} vs sum of |forces| {scale}"
        );
    }
}
