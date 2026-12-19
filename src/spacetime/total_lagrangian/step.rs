//! The total-Lagrangian step: the grid stays on the reference configuration,
//! with contact against walls and between bodies (`ContactSet`).

use super::*;

/// A body's grid and band factors on its reference configuration, built
/// at its first total Lagrangian step and kept (`step_total_lagrangian`).
#[derive(Clone)]
pub struct LagrangianCache {
    pub(crate) grid: Grid,
    pub(crate) factors: Factors,
    /// The walls' contacts of the last step, the next one's start
    /// (`step_total_lagrangian_contact`).
    pub(crate) contacts: Vec<Contact>,
    /// Per particle, the plane it last touched and the energy the contact
    /// has taken from it since (`ContactMode::Recovered`).
    pub(crate) kept: Vec<(Option<usize>, f64)>,
    /// Per particle, the heat friction has made in it since the caller
    /// last emptied it (`take_heat`), in the step's energy units.
    pub(crate) heat: Vec<f64>,
    /// Per outline, its multiplier functions (`weighted_gap`), from the
    /// reference positions: built once.
    pub(crate) traces: Vec<OutlineTrace>,
    /// The particles' masses and reference volumes the grid and its factors
    /// were built from (`refresh_matter`).
    pub(crate) matter: (Vec<f64>, Vec<f64>),
    /// The planes the last step's contacts index (`ContactPoint::plane`):
    /// the walls, or in velocity mode each condition's own copy.
    pub(crate) planes: Vec<Plane>,
    /// Each enclosed fluid's pressure at the last step's end
    /// (`ContactSet::enclosures`), the next step's start.
    pub(crate) enclosure_pressures: Vec<f64>,
    /// The phase-field damage's nodal field and its nodes
    /// (`damage::DamageField`); none, no damage.
    pub(crate) damage: Option<super::damage::DamageField>,
}

/// Whether two slices hold the same values bit for bit.
fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The cache's grid and band factors rebuilt when the particles' masses or
/// reference volumes are no longer the ones they were built from: the
/// grid's lumped masses, its extended basis (volume fractions), the mass
/// band and every factor depend on them, so a mass change (fracture,
/// digging) must not reuse them. The held contacts and their multipliers
/// are kept (the conditions are the bodies', not the grid's). Bit-identical
/// while the matter does not change: one comparison per step.
fn refresh_matter(
    cache: &mut Option<LagrangianCache>,
    (mass, v0): (&[f64], &[f64]),
    grid: impl FnOnce() -> Grid,
) {
    if let Some(c) = cache.as_mut()
        && !c.holds_matter(mass, v0)
    {
        c.grid = grid();
        c.factors = Factors::default();
        c.matter = (mass.to_vec(), v0.to_vec());
    }
}

impl LagrangianCache {
    /// Whether the grid and its factors were built from these masses and
    /// reference volumes, bit for bit (`refresh_matter`).
    pub(crate) fn holds_matter(&self, mass: &[f64], v0: &[f64]) -> bool {
        same_bits(&self.matter.0, mass) && same_bits(&self.matter.1, v0)
    }
    /// Gives the body phase-field damage, intact (`d = 0`), on this cache's
    /// grid: the crack's measured critical energy release rate `gc`
    /// (J/m^2), the material's measured `strength`, the regularisation
    /// length `eps` (m) and its coefficient `delta` (Kamarei, Kumar and
    /// Lopez-Pamies 2024, sec. 3.4: calibrated per `eps`); `x` the
    /// particles' reference positions, `volume` their reference volumes,
    /// `solids` their laws (each particle's drive reads its law's `W_ts`,
    /// `W_hs`). The solids must carry `Damage` (`Elastic::with_damage`) for
    /// the step to degrade them. Returns the particle domains a knot line
    /// cuts and the nodes no particle's centre reaches (both expected 0 on a
    /// body spawned on the grid's own lattice), or why a particle's law has
    /// no strength energies (a strength past its peak stress).
    pub fn enable_damage(
        &mut self,
        (x, volume, solids): (&[DVec2], &[f64], &[Elastic]),
        (gc, strength): (f64, crate::matter::materials::solid::phase_field::Strength),
        (eps, delta): (f64, f64),
    ) -> Result<(usize, usize), &'static str> {
        use crate::matter::materials::solid::phase_field::{
            DruckerPragerDrive, corotated_hydrostatic_energy, corotated_uniaxial_energy,
        };
        let mut drives = Vec::with_capacity(solids.len());
        for solid in solids {
            let (lambda, mu) = solid.lame();
            let w_ts = corotated_uniaxial_energy(strength.tensile, lambda, mu)
                .ok_or("the tensile strength is past the law's peak stress")?;
            let w_hs = corotated_hydrostatic_energy(strength.hydrostatic, lambda, mu)
                .ok_or("the hydrostatic strength is past the law's peak stress")?;
            drives.push(DruckerPragerDrive::new(
                strength,
                (w_ts, w_hs),
                (delta, gc, eps),
            ));
        }
        let field = super::damage::DamageField::intact(
            &self.grid,
            (x, volume),
            super::damage::Crack { gc, eps, delta },
            drives,
        );
        let counts = (
            field.nodes.straddling,
            field.nodes.centred.iter().filter(|&&seen| !seen).count(),
        );
        self.damage = Some(field);
        Ok(counts)
    }

    /// The heat friction made in each particle since the last call, and
    /// starts counting again.
    pub fn take_heat(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.heat)
    }
}

#[cfg(all(test, feature = "experimental"))]
impl LagrangianCache {
    /// The cache of a basis weighted for held walls, the web-splines of
    /// Hollig and Reif, *Nonuniform web-splines*, CAGD 20(5) (2003),
    /// Definition 2: every basis function of lattice `a` is multiplied by
    /// `weight(a, X)` (value and gradient at the reference position), which
    /// vanishes on the walls that hold that component, so the homogeneous
    /// Dirichlet condition holds exactly there (their p.12). No face is
    /// held. Adapted: one weight per displacement component (a roller
    /// holds only the normal one), the extension is this engine's
    /// (`Grid::new`), and the source's normalization `w / w(x_i)` is left
    /// out (it rescales the unknowns, not the space).
    pub(crate) fn weighted(
        layout: &GridLayout,
        reference: &[DVec2],
        (mass, v0): (&[f64], &[f64]),
        occupation: Option<f64>,
        weight: &dyn Fn(usize, DVec2) -> (f64, DVec2),
    ) -> Self {
        let mut grid = Grid::new(layout, reference, (mass, v0), &|_, _, _| None, occupation);
        grid.weights = Some(
            reference
                .iter()
                .map(|&q| [weight(0, q), weight(1, q)])
                .collect(),
        );
        grid.relump(mass);
        // The weights change the basis: no mass matrix assembled before them.
        *grid.mass_matrix.lock().expect("the mass matrix's lock") = None;
        Self {
            grid,
            factors: Factors::default(),
            contacts: Vec::new(),
            kept: Vec::new(),
            heat: Vec::new(),
            traces: Vec::new(),
            matter: (mass.to_vec(), v0.to_vec()),
            planes: Vec::new(),
            enclosure_pressures: Vec::new(),
            damage: None,
        }
    }
}

/// The conserving step with the grid kept on the body's reference
/// configuration instead of rebuilt at every step's start, an experiment
/// for the probes, without walls. The source's own algorithm allows it:
/// Love and Sulsky's step 4, returning the mesh to its start, is optional,
/// and "if step 4 is omitted ... the MPM algorithm essentially collapses to
/// a standard (updated) Lagrangian finite element analysis" (TR 2004-002,
/// section 3.2); the total Lagrangian MPM of de Vaucorbeil, Nguyen, Sinaie
/// and Wu (review, Adv. Appl. Mech. 53, 2020, section 2.6) computes the
/// weights and gradients once on the reference positions, and `F` from the
/// displacement's material gradient. Adapted, this engine's: their step is
/// explicit with a lumped mass; here the same midpoint with the discrete
/// gradient stress and the consistent mass, `F_{n+1} = F_n + grad_X u`,
/// whose energy keeping is a derivation to measure, not a source's result.
/// `reference` holds the particles' reference positions; the body's
/// volumes there are `v0`. `held` faces of the reference grid stay at
/// zero, both ways (a Dirichlet condition, not a wall's contact).
#[cfg(all(test, feature = "experimental"))]
pub(crate) fn step_total_lagrangian(
    layout: &GridLayout,
    particles: Particles<'_>,
    reference: &[DVec2],
    solids: &[Elastic],
    (gravity, body, dt): (DVec2, Option<&[DVec2]>, f64),
    (held, settings): (Held<'_>, &ConservingSettings),
    cache: &mut Option<LagrangianCache>,
) -> StepReport {
    let Particles { x, v, f, mass, v0 } = particles;
    let n = x.len();
    let clock = std::time::Instant::now();
    refresh_matter(cache, (mass, v0), || {
        Grid::new(layout, reference, (mass, v0), held, settings.occupation)
    });
    let LagrangianCache { grid, factors, .. } = cache.get_or_insert_with(|| LagrangianCache {
        grid: Grid::new(layout, reference, (mass, v0), held, settings.occupation),
        factors: Factors::default(),
        contacts: Vec::new(),
        kept: Vec::new(),
        heat: Vec::new(),
        traces: Vec::new(),
        matter: (mass.to_vec(), v0.to_vec()),
        planes: Vec::new(),
        enclosure_pressures: Vec::new(),
        damage: None,
    });
    let grid = &*grid;
    let mut phases = [clock.elapsed().as_secs_f64(), 0.0, 0.0, 0.0, 0.0];
    let inputs = Inputs {
        x,
        v,
        f,
        mass,
        v0,
        solids,
        gravity,
        dt,
        settings,
        planes: &[],
        penalty: &[],
        lagrangian: true,
        body,
        friction: Friction::Uniform(0.0),
        enclosures: &[],
        responses: false,
        bounded_friction: false,
        statics: false,
        gauge: None,
    };
    let Solution {
        u, v_n, mut report, ..
    } = solve(grid, &inputs, &[], factors);
    for (total, part) in phases.iter_mut().zip(report.phases).skip(1) {
        *total += part;
    }
    report.passes = 1;
    let finishing = std::time::Instant::now();
    let eps = settings.epsilon;
    let dv: Vec<f64> = (0..grid.len)
        .map(|k| {
            if grid.active[k] {
                2.0 * (u[k] / dt - v_n[k])
            } else {
                0.0
            }
        })
        .collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    report.stabilisation_loss = 0.5
        * (dot(&dv, &grid.mass_times(&dv, mass, eps)) - dot(&dv, &grid.mass_times(&dv, mass, 0.0)));
    for p in 0..n {
        let mut step_x = DVec2::ZERO;
        let mut step_v = DVec2::ZERO;
        let (_, gu) = grid.read(&u, p, 0);
        let (_, gv) = grid.read(&u, p, 1);
        for a in 0..2 {
            step_x[a] = grid.read(&u, p, a).0;
            step_v[a] = grid.read(&dv, p, a).0;
        }
        x[p] += step_x;
        v[p] += step_v;
        f[p] += DMat2::from_cols(DVec2::new(gu.x, gv.x), DVec2::new(gu.y, gv.y));
    }
    phases[4] = finishing.elapsed().as_secs_f64();
    report.timing.grid = phases[0];
    report.timing.finishing = phases[4];
    report.phases = phases;
    report
}

/// The grid `step_total_lagrangian_contact` builds on the reference
/// configuration and keeps in its cache.
pub(crate) fn contact_grid(
    layout: &GridLayout,
    reference: &[DVec2],
    (mass, v0): (&[f64], &[f64]),
    settings: &ConservingSettings,
) -> Grid {
    // One axis held.
    #[cfg(all(test, feature = "experimental"))]
    if let Some(axis) = super::hooks::held_axis() {
        return Grid::new(
            layout,
            reference,
            (mass, v0),
            &|a, _, _| (a == axis).then_some(1.0),
            settings.occupation,
        );
    }
    Grid::new(
        layout,
        reference,
        (mass, v0),
        &|_, _, _| None,
        settings.occupation,
    )
}

/// The velocity field `step_total_lagrangian_contact` starts from, at every
/// point: the points' velocities `v` projected on its grid (`contact_grid`,
/// `grid_velocity`). A point without mass (a body's contact point) has no
/// velocity of its own: its velocity is this field's, the one its step's
/// increments then move.
pub(crate) fn start_velocity_field(
    layout: &GridLayout,
    reference: &[DVec2],
    (mass, v0, v): (&[f64], &[f64], &[DVec2]),
    settings: &ConservingSettings,
) -> Vec<DVec2> {
    let grid = contact_grid(layout, reference, (mass, v0), settings);
    let factor = grid.mass_band(mass, settings.epsilon);
    let (v_n, _) = grid_velocity(&grid, (mass, v), settings.epsilon, &factor);
    (0..reference.len())
        .map(|p| DVec2::new(grid.read(&v_n, p, 0).0, grid.read(&v_n, p, 1).0))
        .collect()
}

/// A contact between two bodies for `step_total_lagrangian_contact`: a
/// particle of one, the facing particle of the other, and the plane whose
/// axis and inward sign measure their separation (`inward (x_p - x_q) >=
/// at`).
pub type Pair = (usize, usize, Plane);

/// How `step_total_lagrangian_contact` holds the contact points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ContactMode {
    /// Signorini on the gap at the step's end (Doyen, Ern and Piperno eq.
    /// 109; with massless faces, their Discretization 7.1).
    Position,
    /// The contact condition in velocity, on the points already beyond
    /// their plane at the step's start only: `G_n (u_{n+1} - u_n) >= 0`,
    /// `r >= 0`, `r . G_n (u_{n+1} - u_n) = 0` (Doyen, Ern and Piperno,
    /// eqs. 88-92, Discretization 6.1, after Laursen and Chawla). The walls
    /// then do no work: the step keeps the energy (their eq. 93), and a
    /// point may end up to one step's travel beyond its plane.
    Velocity,
    /// `Position`, then the two velocity updates of Puso, Porter and
    /// Slavik, *Structure preserving and energy dissipative contact
    /// approaches for implicit dynamics*, LLNL (2024), sections 4 to 6
    /// (their midstep-PC): the persistency update `M (v~ - v) + G^T l = 0`,
    /// `G v~ = 0` on the points in contact or just released (their eqs.
    /// 29-30, strictly dissipative, eq. 32), each point keeping the energy
    /// the walls and this update took from it (eqs. 26-27, 35, 40); and,
    /// for the points released, that energy returned as `M (v^ - v~) =
    /// alpha f`, `f = sum_C G_C^T kappa_C`, `alpha^2 = 2 sum kappa / f . M^-1
    /// f` (eqs. 41, 51-58). Needs the mass invertible: the standard mass,
    /// no massless faces. Adapted, this engine's: their contact is mortar
    /// with weights `G_C / int phi_C`; here collocation points, `f` without
    /// that division, and the plane's gap exact (`g^ = g` on a flat rigid
    /// wall, their eq. 22).
    Recovered,
}

/// The total Lagrangian step (`step_total_lagrangian`) against rigid walls
/// in contact, for the probes: the body's contact points may touch the
/// walls' `planes`, never cross them and never pull on them, held as
/// `mode` says (`ContactMode`; by default the Signorini conditions at the
/// step's end, `g >= 0, lambda >= 0, lambda g = 0`, Doyen, Ern and Piperno,
/// *Time-integration schemes for the finite element dynamic Signorini
/// problem*, SIAM J. Sci. Comput. 33 (2011), eqs. 98 and 109). They are
/// enforced as `step` enforces them, by its augmented Lagrangian with
/// Uzawa's multiplier updates until no point ends beyond its plane by more
/// than `ConservingSettings::contact_tolerance`, the multipliers of a step being the next
/// one's start. The contact points are particles of no mass and no volume
/// on the body's boundary: they add nothing to the mass or the internal
/// force, only to the walls' push.
///
/// With massless faces (`hooks::set_massless`), the contact boundary's
/// normal unknowns carry no inertia: the massless contact boundary of
/// Khenous, Laborde and Renard, *Mass redistribution method for finite
/// element contact problems in elastodynamics*, Eur. J. Mech. A/Solids 27
/// (2008), as Doyen, Ern and Piperno's section 7 builds it, their rows and
/// columns of the mass zero and the rest the standard mass (their eq.
/// 97). Adapted, this engine's: their unknowns are nodal finite element
/// values and the contact set the boundary's nodes; here the probe names
/// the B-spline coefficients of the normal component, and the conditions
/// hold at the contact points.
///
/// `penalty` is the augmented Lagrangian's per particle, an iteration
/// parameter: the converged multipliers do not depend on it. The report's
/// `work.0` is the walls' work over the step, `lambda` times the contact
/// points' normal displacement, the contact term of Doyen, Ern and
/// Piperno's energy balance (eq. 112): `-lambda_{n+1} g_n` once the end
/// gap is closed, never positive; `work.1` the kinetic energy the velocity
/// updates of `ContactMode::Recovered` changed.
pub fn step_total_lagrangian_contact(
    layout: &GridLayout,
    particles: Particles<'_>,
    reference: &[DVec2],
    solids: &[Elastic],
    (dt, mode, gravity): (f64, ContactMode, DVec2),
    (set, penalty, settings): (ContactSet<'_>, &[f64], &ConservingSettings),
    cache: &mut Option<LagrangianCache>,
) -> StepReport {
    contact_step(
        layout,
        particles,
        (reference, solids),
        (dt, mode, gravity, false, None),
        (set, penalty, settings),
        cache,
    )
}

/// Whether a piece's contact set is made consistent at its end: a wall
/// condition the forecast left out (Acary RR-7151 eq. 18: `g + h U <= 0`,
/// the start velocity alone) that the solve leaves across its wall beyond
/// its tolerance joins the set, and the piece is solved again. Signorini's
/// conditions hold at every point of the wall at the step's end (Dabaghi,
/// Krejci, Petrov, Pousin and Renard 2016, eq. 2.3), the forecast only
/// choosing the set the passes start from. Derived: an iterate that leaves
/// a left-out condition across its wall breaks eq. 2.3 there, so it does
/// not solve the discrete problem, and the piece is solved again with that
/// condition held. The set grows only, a release still only through the
/// multipliers' complementarity. Not covered: conditions between two
/// bodies (`pairs`, the outlines' segments). Measured without
/// it: a block settling at rest, points at `U ~ 0` left out in a half step
/// fell `1/2 g (dt/2)^2` (3.4e-4 m) across the floor.
/// OFF (measured with each contact rule alone): an admitted
/// condition held at its start position leaves a stand-off, which turns a
/// flat drop on a grid offset (tilt no longer converging under refinement)
/// and lengthens a ductile slide (0.17063 m against v0^2 / (2 mu g) =
/// 0.16989 m). Removal: hold the admitted condition against its wall and
/// restore the energy by Laursen and Love's velocity update (IJNME 53
/// (2002), sec. 3, eqs. 61-68 and 75). Test builds: `EMERGE_PROBE_END_ADMIT`.
#[cfg(all(test, feature = "experimental"))]
fn end_admission() -> bool {
    std::env::var_os("EMERGE_PROBE_END_ADMIT").is_some()
}

#[cfg(not(all(test, feature = "experimental")))]
fn end_admission() -> bool {
    false
}

/// Whether a wall condition the forecast left out but the last step ended
/// holding is held from this step's start, as a persistent contact (Acary
/// RR-7151 eq. 42, index set `I(t)`; his Prop. 2 needs `I(t) = I_k` over the
/// step for `e_v = O(h^2)`). The status is read from the last step's held
/// list (a condition it ended holding, its multiplier positive); the impact
/// status, `StepReport::impacting`, reads each condition's start gap
/// against its allowance instead (Acary eq. 68), so a condition the last
/// step released inside its allowance is neither held here nor impacting.
/// Why: a point at rest on the floor starts with a
/// gap of round-off size and no approach speed, so the forecast `g + h U <=
/// 0` leaves it out; it falls `1/2 g h^2` and the end admission catches it,
/// each piece alike. Measured, a block at rest: 4 floor conditions admitted
/// at the end of every try, end depth 1.3 mm at `h` = 1/60 s, and the pair's
/// estimate 1.08 of the target, all kinetic, the same from 1/60 s down to
/// 9.6e-4 s.
/// On by default.
/// Measured: with the impact status read from a held-list (a
/// condition the last step did not hold), resting and sliding contacts after
/// an empty list read as impacting, and the impact status with the impact
/// velocity lengthened a ductile slide (0.17103 m against v0^2 / (2 mu g) =
/// 0.16989 m), doubled the steps of a block at rest and changed a rod's
/// contact time on a tied floor; read from each condition's start gap as
/// Acary's eq. 68 defines it (`report.impacting`), all three pass (slide
/// 0.16982 m). Test builds: `EMERGE_PROBE_CONTACT_RULES_OFF` turns this rule,
/// the persistent hold and the impact velocity off together, for comparison.
/// A wall condition's weighted gap against its wall at positions `x`: its
/// points' signed distances beyond the wall, weighted by their shares (the
/// one definition the end admission, the persistent hold and the impact
/// status read).
fn wall_gap(c: &Contact, planes: &[Plane], x: &[DVec2]) -> f64 {
    let wall = planes[c.key.2];
    c.points
        .iter()
        .map(|(point, w)| w * wall.inward * (x[point.particle][wall.axis] - wall.at))
        .sum()
}

/// Whether the contact responses are formed only for a pass that reads
/// them (`step`, by solving again from the pass's solution): on; in test
/// builds `EMERGE_PROBE_EAGER_RESPONSES` forms them in every pass's solve
/// that may need them, as before, for comparison.
#[cfg(all(test, feature = "experimental"))]
fn lazy_responses() -> bool {
    std::env::var_os("EMERGE_PROBE_EAGER_RESPONSES").is_none()
}

#[cfg(not(all(test, feature = "experimental")))]
fn lazy_responses() -> bool {
    true
}

/// Whether a first contact pass whose every condition the last step ended
/// holding (`step`) asks for the responses too: on. Formed only when read
/// (`lazy_responses`), so a first pass that settles, or whose set moves,
/// forms none; one that holds its set unsettled takes the multipliers'
/// Newton step at once instead of an Uzawa update first. The passes stop
/// on the same conditions' residuals either way, only their path changes.
/// The step is local (Hueber, Stadler and Wohlmuth 2008, Theorem 4.1:
/// locally superlinear for exact linear solves, ours stop at a tolerance;
/// their nested start, Tables 5.1 and 6.1, finds the sets sooner): only such
/// a pass starts every multiplier near its solution, from the last step's
/// (the warm start); a condition started from zero is not (measured: a
/// static settle, its multipliers from zero, failed to converge with the
/// step taken at its first pass). A step whose solve fails falls back to
/// Uzawa's update as at any pass. In test builds
/// `EMERGE_PROBE_NO_FIRST_RESPONSES` asks from the second pass only, as
/// before, for comparison.
#[cfg(all(test, feature = "experimental"))]
fn first_pass_responses() -> bool {
    lazy_responses() && std::env::var_os("EMERGE_PROBE_NO_FIRST_RESPONSES").is_none()
}

#[cfg(not(all(test, feature = "experimental")))]
fn first_pass_responses() -> bool {
    lazy_responses()
}

#[cfg(all(test, feature = "experimental"))]
fn persistent_hold() -> bool {
    std::env::var_os("EMERGE_PROBE_CONTACT_RULES_OFF").is_none()
}

#[cfg(not(all(test, feature = "experimental")))]
fn persistent_hold() -> bool {
    true
}

/// `step_total_lagrangian_contact`, or with `statics` one load increment of
/// the static mode (`solve`'s `Inputs::statics`; the caller,
/// `settle_total_lagrangian_at_rest`, ramps the load). The contact passes
/// are the step's own; at rest:
/// - the conditions held in velocity, each against a plane at its point's
///   start position, so a condition's gap is its normal displacement over
///   the increment and its tangential gap its slip over the increment: the
///   quasi-static incremental frictional problem of Alart and Curnier,
///   CMAME 92(3) (1991), the slip measured from each increment's start;
/// - a condition is a candidate when it touches its wall at the
///   increment's start (its weighted gap within the positions' round-off,
///   `8 eps` of their size, the margin of `contact_allowance`), there being
///   no motion to forecast; and every candidate is in the set from the
///   first pass, a body at rest having no free flight to start from;
/// - an unconverged frictional solve is not solved again with the bounded
///   friction penalty (that bound is inertial): it is reported;
/// - the velocities stay zero.
pub(crate) fn contact_step(
    layout: &GridLayout,
    particles: Particles<'_>,
    (reference, solids): (&[DVec2], &[Elastic]),
    (dt, mode, gravity, statics, gauge): (f64, ContactMode, DVec2, bool, Option<usize>),
    (set, penalty, settings): (ContactSet<'_>, &[f64], &ConservingSettings),
    cache: &mut Option<LagrangianCache>,
) -> StepReport {
    assert!(
        !statics || mode == ContactMode::Velocity,
        "the static mode holds its contacts in velocity"
    );
    let ContactSet {
        planes,
        pairs,
        outlines,
        corners,
        friction,
        enclosures: enclosed,
        applied,
    } = set;
    // A force from outside joins gravity as each particle's body force, a
    // nodal force `sum_p N_I m_p (g + a_p)` as gravity's own.
    let body: Option<Vec<DVec2>> = (!applied.is_empty()).then(|| {
        (0..particles.x.len())
            .map(|p| gravity + applied.get(p).copied().unwrap_or(DVec2::ZERO))
            .collect()
    });
    assert!(
        !friction.any() || mode == ContactMode::Velocity,
        "friction is held in velocity only"
    );
    let Particles { x, v, f, mass, v0 } = particles;
    let n = x.len();
    let clock = std::time::Instant::now();
    refresh_matter(cache, (mass, v0), || {
        contact_grid(layout, reference, (mass, v0), settings)
    });
    let LagrangianCache {
        grid,
        factors,
        contacts,
        kept,
        heat,
        traces,
        planes: cached_planes,
        enclosure_pressures,
        ..
    } = cache.get_or_insert_with(|| LagrangianCache {
        grid: contact_grid(layout, reference, (mass, v0), settings),
        factors: Factors::default(),
        contacts: Vec::new(),
        kept: Vec::new(),
        heat: Vec::new(),
        traces: Vec::new(),
        matter: (mass.to_vec(), v0.to_vec()),
        planes: Vec::new(),
        enclosure_pressures: Vec::new(),
        damage: None,
    });
    let grid = &*grid;
    // The multipliers' (Uzawa) penalty, an iteration parameter: the
    // caller's stiffness plus the step's inertia at the point, `2 m / dt^2`
    // with `m` the grid's lumped mass it reaches, so each update closes
    // most of the gap left whatever the step's length. With the stiffness
    // alone a step 1e5 times shorter than the frame (the step controller's
    // at a bar's impact) left Uzawa at its 400-pass cap and 0.9 percent of
    // the energy in the contact's work (measured). The converged contact
    // does not depend on it.
    let scaled: Vec<f64> = (0..n)
        .map(|p| {
            if penalty[p] > 0.0 {
                let mut reached = 0.0;
                grid.visit(p, 0, |k, w, _| reached += w * grid.lumped[k]);
                penalty[p] + 2.0 * reached / (dt * dt)
            } else {
                0.0
            }
        })
        .collect();
    let penalty = &scaled[..];
    if kept.len() != n {
        *kept = vec![(None, 0.0); n];
    }
    let mut phases = [clock.elapsed().as_secs_f64(), 0.0, 0.0, 0.0, 0.0];
    // In velocity, each point beyond a plane at the step's start gets a
    // plane of its own at its start position, and only it; each pair whose
    // points have crossed (`inward (x_p - x_q - at) < 0`) a plane at their
    // start separation, so the constraint holds their relative normal
    // displacement over the step. Pairs are held in velocity only.
    let velocity = mode == ContactMode::Velocity;
    assert!(
        velocity || (pairs.is_empty() && outlines.is_empty()),
        "pairs and outlines are held in velocity only"
    );
    // A point is held from the step in which it reaches the plane:
    // beyond it already or, with `forecast_activation`, closing on it
    // within the step in free flight, `g + dt g' <= 0`. Source: Acary,
    // INRIA RR-7151 (2010), eqs. 16e and 18 (the Moreau-Jean scheme's
    // forecast gap, gamma = 1) and Prop. 3 (an impact not forecast in
    // its own step leaves an error the step's length cannot reduce).
    // Held at its start position, a forecast point stands off by its
    // start gap instead of crossing by `v dt`.
    // At rest (`statics`): touching, within the positions' round-off.
    //
    //
    // A condition the last step ended holding is a candidate while its
    // augmented push is still compressive, `lambda - k g > 0`: Signorini's
    // conditions let a wall push at zero gap, so the active set is decided
    // on the multiplier and the gap together, not on penetration alone
    // (Alart and Curnier 1991; Wohlmuth, Acta Numerica 2011, eqs. (5.2) and
    // (5.10), the trial `lambda + c (-g)`). `k` is the condition's own
    // penalty (`contact_penalty`), the one its push `max(0, lambda - k g)`
    // uses, so no constant enters. Adaptation, declared: the trial is taken
    // at the step's start, from the last step's multiplier; the passes then
    // release it as any held condition. Without it a body set at rest (its
    // gaps at `+0` in round-off, or within the solve's resolution of zero)
    // lost a support at a step and sank before being caught
    // (`a_settled_layer_stays_at_rest`).
    let touching = 8.0
        * f64::EPSILON
        * x.iter()
            .map(|q| q.x.abs().max(q.y.abs()))
            .chain(planes.iter().map(|plane| plane.at.abs()))
            .fold(0.0f64, f64::max);
    // The last step's held conditions and their multipliers, to start this
    // step's same conditions from (`seeded` below), and
    // to keep held while they push (`pushes`).
    // By key (a contact's key names one condition, so each appears once;
    // looked up, never iterated, so the map's order reads nowhere).
    let mut last_held: super::contact::Keyed<ContactKey, (f64, f64, f64)> =
        super::contact::Keyed::new();
    for c in contacts.iter().filter(|c| c.multiplier > 0.0) {
        let held = (c.multiplier, c.tangential, contact_penalty(c, penalty));
        assert!(last_held.insert(c.key, held), "one held condition per key");
    }
    let pushes =
        |key: ContactKey, gap: f64| last_held.get(&key).is_some_and(|w| w.0 - w.2 * gap > 0.0);
    let reaches = |key: ContactKey, gap: f64, rate: f64| -> Option<bool> {
        if statics {
            return (gap <= touching).then_some(false);
        }
        if gap < 0.0 {
            Some(false)
        } else if pushes(key, gap) {
            Some(true)
        } else {
            (settings.forecast_activation && gap + dt * rate <= 0.0).then_some(false)
        }
    };
    // With the walls held at the step's end (`end_gap_refund`), every wall
    // condition is a candidate, against the wall itself, its tolerance the
    // resolution alone.
    #[cfg(feature = "experimental")]
    let at_wall = super::end_gap_refund::gap_on();
    #[cfg(not(feature = "experimental"))]
    let at_wall = false;
    #[cfg(feature = "experimental")]
    let frictional = super::end_gap_refund::with_friction();
    let contact_tolerance = if at_wall {
        0.0
    } else {
        settings.contact_tolerance
    };
    let mut own: Vec<Plane> = Vec::new();
    // The conditions that may join the set in velocity, each holding its
    // points' normal displacement over the step.
    let mut candidates: Vec<Contact> = Vec::new();
    // The wall conditions the forecast did not admit, each with its
    // weighted start gap against its wall (`end_admission`).
    let mut latent: Vec<(Contact, f64)> = Vec::new();
    if velocity {
        contacts.clear();
        // An outline's points are held through its weighted gaps, one per
        // independent multiplier function (`weighted_gap`): a condition per
        // contact point held more points than the grid has independent
        // displacements along a body's edge (two per cell), their gap
        // gradients dependent (measured: rank 28 of 41 rows at two blocks'
        // impact, the dependent rows all floor points), so the multipliers
        // were not unique and their semismooth Newton cycled (period 4,
        // 400 passes) where Uzawa crept.
        if traces.len() != outlines.len() {
            #[cfg(all(test, feature = "experimental"))]
            let axis_x = grid.hoop.as_ref().map(|hoop| hoop.axis_x);
            #[cfg(not(all(test, feature = "experimental")))]
            let axis_x = None;
            *traces = outlines
                .iter()
                .enumerate()
                .map(|(o, outline)| {
                    let at = corners.get(o).map_or(&[][..], |c| &c[..]);
                    outline_trace(reference, outline, at, grid.cell, axis_x)
                })
                .collect();
        }
        candidates = reaching_conditions(
            grid,
            traces,
            outlines,
            (x, v, dt),
            planes,
            &mut own,
            (&reaches, true),
        );
        let mut on_outline = vec![false; n];
        for &q in outlines.iter().flatten() {
            on_outline[q] = true;
        }
        for (index, plane) in planes.iter().enumerate() {
            for (p, q) in x.iter().enumerate() {
                // Only the contact points (a penalty of their own) are held:
                // a point without one can take no push, and held it froze
                // Uzawa at its cap with its gap open (measured: -0.09 of a
                // cell, the same 400 passes on a sliding block).
                if penalty[p] <= 0.0 || on_outline[p] {
                    continue;
                }
                let gap = plane.inward * (q[plane.axis] - plane.at);
                let reached = reaches(
                    (0, p, index),
                    gap,
                    plane.inward * (v[p][plane.axis] - plane.speed),
                );
                if at_wall || reached.is_some() {
                    own.push(if at_wall || reached == Some(true) {
                        plane.after(dt).at_most_across(gap)
                    } else {
                        Plane {
                            at: q[plane.axis] + plane.speed * dt,
                            ..*plane
                        }
                    });
                    candidates.push(Contact::at(
                        ContactPoint {
                            particle: p,
                            plane: own.len() - 1,
                            partner: None,
                            segment: None,
                            nodal: None,
                        },
                        (0, p, index),
                    ));
                }
            }
        }
        // The end's consistency (`end_admission`): every wall condition the
        // forecast left out, with the same own plane a forecast one takes.
        if end_admission() && !at_wall {
            let not_reaching = |key: ContactKey, gap: f64, rate: f64| {
                reaches(key, gap, rate).is_none().then_some(false)
            };
            let left_out = reaching_conditions(
                grid,
                traces,
                outlines,
                (x, v, dt),
                planes,
                &mut own,
                // Only the wall conditions are read (`key.0 == 3`).
                (&not_reaching, false),
            );
            // An admitted condition takes the same own plane a forecast one
            // does (held at its start position, the velocity condition), so
            // the step's ledger stays exact. Measured: held instead against
            // its wall at the step's end (`at_most_across`), the conditions
            // admitted with a start gap stopped inside the step at position
            // level, and the frame's balance left -2.4 J/m of 25 at a soft
            // block's impact (round-off, 1e-8, held at the start). The
            // stand-off this hold leaves (up to 5 cells measured) is an open
            // gap, declared: removal needs an energy-consistent velocity
            // update at the impact (Laursen and Love 2002), not yet built.
            for c in left_out.into_iter().filter(|c| c.key.0 == 3) {
                let start_gap = wall_gap(&c, planes, x);
                latent.push((c, start_gap));
            }
            for (index, plane) in planes.iter().enumerate() {
                for (p, q) in x.iter().enumerate() {
                    if penalty[p] <= 0.0 || on_outline[p] {
                        continue;
                    }
                    let gap = plane.inward * (q[plane.axis] - plane.at);
                    if reaches(
                        (0, p, index),
                        gap,
                        plane.inward * (v[p][plane.axis] - plane.speed),
                    )
                    .is_some()
                    {
                        continue;
                    }
                    own.push(Plane {
                        at: q[plane.axis] + plane.speed * dt,
                        ..*plane
                    });
                    latent.push((
                        Contact::at(
                            ContactPoint {
                                particle: p,
                                plane: own.len() - 1,
                                partner: None,
                                segment: None,
                                nodal: None,
                            },
                            (0, p, index),
                        ),
                        gap,
                    ));
                }
            }
        }
        for &(p, q, plane) in pairs {
            let separation = x[p][plane.axis] - x[q][plane.axis];
            let rate = plane.inward * (v[p][plane.axis] - v[q][plane.axis]);
            if let Some(on_wall) = reaches((1, p, q), plane.inward * (separation - plane.at), rate)
            {
                // Kept while it pushes at a gap not below zero: held at the
                // pair's own plane, not at the start separation.
                own.push(Plane {
                    at: if on_wall { plane.at } else { separation },
                    ..plane
                });
                candidates.push(Contact::at(
                    ContactPoint {
                        particle: p,
                        plane: own.len() - 1,
                        partner: Some(q),
                        segment: None,
                        nodal: None,
                    },
                    (1, p, q),
                ));
            }
        }
    }
    // The persistent contacts where the end admission is off (Acary
    // RR-7151 eq. 42, the index set I(t) his Prop. 2 needs for e_v =
    // O(h^2); an adaptation of the Moreau-Jean scheme, which activates by
    // the forecast alone, eq. 18): a wall condition the forecast left out
    // that the last step ended holding, its start gap within its contact
    // allowance, built as `end_admission` builds it (the same own plane, at
    // its start position). Without it `latent` stayed empty and the
    // persistent hold below never acted: a body resting at a gap of zero
    // with a positive multiplier (Signorini's closed contact) was let go at
    // every step's start and fell `1/2 g h^2` (measured: a settled layer's
    // 8 held conditions, 6 of them at gap >= 0, let go at the first frame).
    // A condition that ended held beyond its allowance is not held again: it
    // stands off its wall, and holding it at its start position would be a
    // wall that is not there. The allowance at the step's start is
    // `contact_allowance` at zero displacement without the solve's
    // resolution term (it needs the solve's residual), or the positions'
    // own round-off where it is larger (`touching`: the gap of a point at
    // rest, measured 1e-17 m, is below every other term at zero motion).
    if velocity
        && !statics
        && persistent_hold()
        && !end_admission()
        && !at_wall
        && !last_held.is_empty()
    {
        let zero = vec![0.0; grid.len];
        let within = |c: &Contact, own: &[Plane]| -> bool {
            let (_, shares) = contact_geometry(grid, x, own, &zero, c);
            let allowance = contact_allowance(
                grid,
                (x, v),
                own,
                &zero,
                &shares,
                (contact_tolerance, dt, 0.0),
            );
            wall_gap(c, planes, x) <= allowance.max(touching)
        };
        let not_reaching = |key: ContactKey, gap: f64, rate: f64| {
            reaches(key, gap, rate).is_none().then_some(false)
        };
        let left_out = reaching_conditions(
            grid,
            traces,
            outlines,
            (x, v, dt),
            planes,
            &mut own,
            // Only the wall conditions are read (`key.0 == 3`).
            (&not_reaching, false),
        );
        for c in left_out.into_iter().filter(|c| c.key.0 == 3) {
            if last_held.contains(&c.key) && within(&c, &own) {
                let start_gap = wall_gap(&c, planes, x);
                latent.push((c, start_gap));
            }
        }
        let mut on_outline = vec![false; n];
        for &q in outlines.iter().flatten() {
            on_outline[q] = true;
        }
        for (index, plane) in planes.iter().enumerate() {
            for (p, q) in x.iter().enumerate() {
                if penalty[p] <= 0.0 || on_outline[p] || !last_held.contains(&(0, p, index)) {
                    continue;
                }
                let gap = plane.inward * (q[plane.axis] - plane.at);
                if reaches(
                    (0, p, index),
                    gap,
                    plane.inward * (v[p][plane.axis] - plane.speed),
                )
                .is_some()
                {
                    continue;
                }
                own.push(Plane {
                    at: q[plane.axis] + plane.speed * dt,
                    ..*plane
                });
                let c = Contact::at(
                    ContactPoint {
                        particle: p,
                        plane: own.len() - 1,
                        partner: None,
                        segment: None,
                        nodal: None,
                    },
                    (0, p, index),
                );
                if within(&c, &own) {
                    latent.push((c, gap));
                }
            }
        }
    }
    assert!(
        velocity || planes.iter().all(|plane| plane.speed == 0.0),
        "a driven wall holds on the velocity condition only"
    );
    let used: &[Plane] = if velocity { &own } else { planes };
    if statics {
        contacts.extend(candidates.iter().cloned());
    }
    // A condition the last step ended holding starts this step from that
    // step's multipliers instead of zero (a warm start): the passes begin
    // nearer this step's forces. The converged step does not depend on the
    // start, since the passes stop on the conditions' own residuals; only
    // their number changes. Measured on six impacts at three tolerances
    // and a three-block scene: striker speeds unchanged to 3e-4 of the
    // impact speed (below the bench's resolution), passes -11 to -16 %,
    // the three-block scene 20 % faster at tolerance 1e-2.
    // The keys already in `contacts`, kept with every push below.
    let mut present: super::contact::Keyed<ContactKey, ()> = super::contact::Keyed::new();
    for c in contacts.iter() {
        present.insert(c.key, ());
    }
    for candidate in &candidates {
        if let Some(&(multiplier, tangential, _)) = last_held.get(&candidate.key)
            && !present.contains(&candidate.key)
        {
            let mut seeded = candidate.clone();
            seeded.multiplier = multiplier;
            seeded.tangential = tangential;
            present.insert(seeded.key, ());
            contacts.push(seeded);
        }
    }
    // A left-out condition the last step ended holding: a persistent
    // contact, held from the start on its own plane at its start position
    // like a forecast one (`persistent_hold`), from its last multipliers.
    if persistent_hold() {
        latent.retain(|(candidate, _)| match last_held.get(&candidate.key) {
            Some(&(multiplier, tangential, _)) if !present.contains(&candidate.key) => {
                let mut seeded = candidate.clone();
                seeded.multiplier = multiplier;
                seeded.tangential = tangential;
                present.insert(seeded.key, ());
                contacts.push(seeded);
                false
            }
            _ => true,
        });
    }
    // The enclosed fluids, each from the last step's pressure (a warm start:
    // the converged pressure does not depend on it), with its penalty, an
    // iteration parameter read on the area as the contacts' is on a gap:
    // each point's P-wave stiffness and inertia `bulk + mu + 2 m / dt^2`
    // (the contacts' `penalty`), so a uniform normal move `d` of the points
    // (area change `P d`, `P` the perimeter) is answered by about each
    // point's own penalty times `d`: `k_A = sum_i k_i / P^2`.
    if enclosure_pressures.len() != enclosed.len() {
        *enclosure_pressures = vec![0.0; enclosed.len()];
    }
    let mut enclosures: Vec<Enclosure> = enclosed
        .iter()
        .zip(enclosure_pressures.iter())
        .map(|(e, &pressure)| {
            let point_penalty: f64 = e
                .points
                .iter()
                .map(|&q| {
                    let mut reached = 0.0;
                    grid.visit(q, 0, |k, w, _| reached += w * grid.lumped[k]);
                    solids[q].bulk + solids[q].mu + 2.0 * reached / (dt * dt)
                })
                .sum();
            let perimeter = e.perimeter(|q| x[q]);
            Enclosure {
                pressure,
                penalty: point_penalty / (perimeter * perimeter),
                ..e.clone()
            }
        })
        .collect();
    let mut inputs = Inputs {
        x,
        v,
        f,
        mass,
        v0,
        solids,
        gravity,
        dt,
        settings,
        planes: used,
        penalty,
        lagrangian: true,
        body: body.as_deref(),
        friction,
        enclosures: &[],
        responses: first_pass_responses()
            && !contacts.is_empty()
            && contacts.iter().all(|c| last_held.contains(&c.key)),
        bounded_friction: false,
        statics,
        gauge,
    };
    let mut most = contacts.len();
    let mut passes = 0;
    let mut newton_steps = 0u32;
    let mut newton_allowed = true;
    let mut fallback: Option<Vec<(f64, f64)>> = None;
    // The passes' time by part (`Timing`): the solves' own, the
    // multipliers' Newton steps, the rest the contact passes'.
    let mut timing = Timing::default();
    let mut solve_seconds = 0.0;
    let passing = std::time::Instant::now();
    // The passes solve from one start: its parts are computed by the first
    // pass's solve and reused by the others (`Factors::start`).
    factors.start = Some(None);
    #[cfg(all(test, feature = "experimental"))]
    hooks::start_passes();
    let Solution {
        u,
        v_n,
        mut report,
        dissipated,
        ..
    } = loop {
        // The responses are formed only when the multipliers' Newton step
        // reads them: the pass's solve runs without them, and a pass that
        // reads them solves again from its own solution with the same
        // contacts and enclosures, forming them there (below).
        let asked = inputs.responses;
        let lazy = lazy_responses();
        let (contacts_solved, enclosures_solved) = (contacts.clone(), enclosures.clone());
        let solving = std::time::Instant::now();
        let mut solution = solve(
            grid,
            &Inputs {
                enclosures: &enclosures,
                responses: inputs.responses && !lazy,
                ..inputs
            },
            contacts,
            factors,
        );
        solve_seconds += solving.elapsed().as_secs_f64();
        timing.add(&solution.report.timing);
        for (total, part) in phases.iter_mut().zip(solution.report.phases).skip(1) {
            *total += part;
        }
        // A frictional solve that did not converge is solved again, once,
        // with the friction's augmentation parameter held below Alart's
        // bound (`tangential_penalty`). Alart, J. Math. Pures Appl. 76
        // (1997), Part II: with a parameter beyond it, the generalized
        // Newton cycles between the two slip regions when the solution
        // sticks (his Fig. 5), and his remedy in practice (end of II.3) is
        // to lower the parameter drastically where sliding reverses
        // through sticking. Below the bound everywhere, the outer passes
        // contract at `max |1 - k_T lambda_i|` and stalled at their cap
        // wherever contacts stuck (measured: 141 of 612 step ends on a
        // sliding block); the contacts' own penalty settles in about 5
        // passes except on the cycling solves (measured: 13, fresh
        // contacts at zero multipliers on a Coulomb floor at rest). The
        // augmented Lagrangian's converged state does not depend on the
        // parameter, only its iterations do. The failed solve's Newton
        // iterations stay counted.
        let mut bounded = false;
        if friction.any()
            && !statics
            && !contacts.is_empty()
            && !solution.report.converged
            && !solution.report.stagnated
            && !inputs.bounded_friction
        {
            let failed_newton = solution.report.newton;
            let failed_gmres = solution.report.gmres;
            inputs.bounded_friction = true;
            bounded = true;
            let solving = std::time::Instant::now();
            solution = solve(
                grid,
                &Inputs {
                    enclosures: &enclosures,
                    responses: inputs.responses && !lazy,
                    ..inputs
                },
                contacts,
                factors,
            );
            solve_seconds += solving.elapsed().as_secs_f64();
            inputs.bounded_friction = false;
            timing.add(&solution.report.timing);
            for (total, part) in phases.iter_mut().zip(solution.report.phases).skip(1) {
                *total += part;
            }
            solution.report.newton += failed_newton;
            solution.report.gmres += failed_gmres;
        }
        factors.keep_pass_solution(&solution.u);
        // Each contact's own tolerance on what it leaves
        // (`contact_allowance`).
        let allowed = |c: &Contact, shares: &[Share]| -> f64 {
            contact_allowance(
                grid,
                (x, v),
                used,
                &solution.u,
                shares,
                (
                    contact_tolerance,
                    dt,
                    gap_resolution(c, penalty, solution.report.residual_allowed),
                ),
            )
        };
        // A point joins the set only when it ends beyond its plane by more
        // than the tolerance the set is judged settled by: within it, it
        // is as settled as a held point. Joining at any `g < 0` let a free
        // point at a round-off gap (measured: -4.7e-17 of a cell) join,
        // get no push, leave at `g > 0`, and join again, the set cycling
        // to Uzawa's cap on a sliding block.
        let beyond_tolerance = |c: &Contact| -> bool {
            let (g, shares) = contact_geometry(grid, x, used, &solution.u, c);
            -g > allowed(c, &shares)
        };
        let mut moved = false;
        let mut deepest = 0.0f64;
        let before: Vec<(f64, f64)> = contacts
            .iter()
            .map(|c| (c.multiplier, c.tangential))
            .collect();
        #[cfg(all(test, feature = "experimental"))]
        let mut pass_set = Vec::new();
        contacts.retain_mut(|c| {
            let (g, shares) = contact_geometry(grid, x, used, &solution.u, c);
            let scale = allowed(c, &shares);
            deepest = deepest.max(-g / scale);
            let mu = friction.of(c, used, shares[0].normal.perp());
            let g_t = if mu.frictional() {
                contact_tangential_gap(grid, x, &solution.u, &shares)
            } else {
                0.0
            };
            let k = contact_penalty(c, penalty);
            let k_t = solution.tangential_penalty.unwrap_or(k);
            let (size, along) =
                contact_force((c.multiplier, c.tangential), (g, g_t), ((k, k_t), mu), None);
            // A sticking contact must not slide (Hueber, Stadler and
            // Wohlmuth eq. 3.5a), to the same tolerance as the gap.
            if mu.frictional() && mu.sticks(along, size) {
                deepest = deepest.max(g_t.abs() / scale);
            }
            // And the multipliers the solve used are their own projection,
            // to the same tolerance: the complementarity functions' residual
            // (Hueber, Stadler and Wohlmuth eqs. 4.1 and 7.1), `lambda -
            // proj(lambda - k g)` over `k`. Gaps within tolerance alone let a
            // step end on multipliers a Newton step had just set, a slipping
            // contact's along its slip (measured: the energy rising 1e-2 of
            // the weight scale on a sliding block).
            if k > 0.0 {
                deepest = deepest
                    .max((size - c.multiplier).abs() / (k * scale))
                    .max((along - c.tangential).abs() / (k_t * scale));
            }
            #[cfg(all(test, feature = "experimental"))]
            if size > 0.0 {
                // Near the cone's edge: the status flips within a relative
                // 1e-8 of the trial `lambda_t - k_t g_t` before its clamp
                // (round-off class); a slipping `along` sits on the edge.
                let trial = c.tangential - k_t * g_t;
                let near = mu.frictional()
                    && mu.sticks(trial * (1.0 + 1e-8), size)
                        != mu.sticks(trial * (1.0 - 1e-8), size);
                pass_set.push((c.key, mu.frictional() && mu.sticks(along, size), near));
            }
            c.multiplier = size;
            c.tangential = along;
            // A released contact (no push, gap open) stays in the set
            // until the step ends: it takes no push while released
            // (`max(0, lambda - k g)`), and dropped then joined again, one
            // point flickering in and out every pass kept the set from ever
            // standing still (measured: 16 and 17 contacts alternating on a
            // sliding block), so Uzawa never settled and the multipliers'
            // Newton step never ran.
            true
        });
        #[cfg(all(test, feature = "experimental"))]
        hooks::record_pass_set(pass_set);
        // The keys in the set, kept with every push below: membership by
        // lookup (a key names one condition).
        let mut in_set: super::contact::Keyed<ContactKey, ()> = super::contact::Keyed::new();
        for c in contacts.iter() {
            in_set.insert(c.key, ());
        }
        // In velocity, the conditions found reaching at the step's start;
        // otherwise every particle against every plane, at a point, formed
        // one at a time and only when not in the set.
        for candidate in &candidates {
            // Membership first: a contact in the set was judged at this
            // geometry by `retain_mut` already.
            if !in_set.contains(&candidate.key) && beyond_tolerance(candidate) {
                in_set.insert(candidate.key, ());
                contacts.push(candidate.clone());
                moved = true;
            }
        }
        if !velocity {
            for i in 0..used.len() {
                for p in 0..n {
                    if in_set.contains(&(0, p, i)) {
                        continue;
                    }
                    let candidate = Contact::at(
                        ContactPoint {
                            particle: p,
                            plane: i,
                            partner: None,
                            segment: None,
                            nodal: None,
                        },
                        (0, p, i),
                    );
                    if beyond_tolerance(&candidate) {
                        in_set.insert(candidate.key, ());
                        contacts.push(candidate);
                        moved = true;
                    }
                }
            }
        }
        // A condition the forecast left out that ends across its wall
        // beyond its tolerance joins the set, and the piece is solved again
        // with it (`end_admission`).
        for (candidate, start_gap) in &latent {
            if in_set.contains(&candidate.key) {
                continue;
            }
            let (g, shares) = contact_geometry(grid, x, used, &solution.u, candidate);
            if -(g + start_gap) > allowed(candidate, &shares) {
                in_set.insert(candidate.key, ());
                contacts.push(candidate.clone());
                moved = true;
                #[cfg(all(test, feature = "experimental"))]
                hooks::add_end_admission(candidate.key.2, *start_gap, -(g + start_gap));
            }
        }
        most = most.max(contacts.len());
        #[cfg(all(test, feature = "experimental"))]
        hooks::add_pass_newton(passes > 0, solution.report.newton);
        passes += 1;
        // A Newton step on the multipliers is kept only if the solve it
        // led to converged: otherwise its multipliers are replaced by those
        // Uzawa's update would have given, and the step goes on with Uzawa
        // alone. Requiring the deepest violation not to grow as well
        // disabled Newton on steps it then solved (a semismooth Newton
        // step is not monotone in the largest violation), leaving Uzawa at
        // its slow mode (measured: the collision's first frame, 4 tries
        // rejected at Uzawa's cap). Without
        // this, a Newton step taken while two bodies' segments touched sent
        // the next solve to Newton's cap (30 iterations, 61200 GMRES
        // iterations) with the deepest gap at 1e13 times its tolerance,
        // try after try (measured, a collision). A safeguard of this
        // engine's, declared: Hueber, Stadler and Wohlmuth report needing
        // none (sec. 4), on linear elasticity against flat contact.
        if let Some(uzawa) = fallback.take()
            && !solution.report.converged
            && !solution.report.stagnated
        {
            for (c, &(multiplier, tangential)) in contacts.iter_mut().zip(&uzawa) {
                c.multiplier = multiplier;
                c.tangential = tangential;
            }
            newton_allowed = false;
            inputs.responses = false;
            if passes < 400 {
                continue;
            }
        }
        // Each enclosed fluid's pressure takes its augmented-Lagrangian
        // update, `lambda <- lambda - k (A(x_1) - A_0)` (unclamped), and
        // the step settles only with every area within its tolerance.
        let mut worst_area = 0.0f64;
        for e in enclosures.iter_mut() {
            let end = |q: usize| {
                x[q] + DVec2::new(
                    grid.read(&solution.u, q, 0).0,
                    grid.read(&solution.u, q, 1).0,
                )
            };
            let tolerance = enclosure_allowance(
                e,
                (x, v),
                end,
                (contact_tolerance, dt, solution.report.residual_allowed),
            );
            worst_area = worst_area.max(e.gap(end).abs() / tolerance);
            e.pressure = enclosure_pressure(e, end);
        }
        let settled = !moved && deepest <= 1.0 && worst_area <= 1.0;
        // The set unchanged over this pass (none released, none joined),
        // the multipliers take a semismooth Newton step instead of
        // Uzawa's (`newton_on_multipliers`); the next solve then returns
        // the responses that step needs.
        let uzawa: Vec<(f64, f64)> = contacts
            .iter()
            .map(|c| (c.multiplier, c.tangential))
            .collect();
        let reads = !settled && !moved && newton_allowed && passes < 400;
        if lazy && reads && asked && solution.report.converged && !contacts_solved.is_empty() {
            // The same contacts and enclosures as the pass's solve, started
            // from its solution (`keep_pass_solution`).
            let solving = std::time::Instant::now();
            let formed = solve(
                grid,
                &Inputs {
                    enclosures: &enclosures_solved,
                    responses: true,
                    bounded_friction: bounded,
                    ..inputs
                },
                &contacts_solved,
                factors,
            );
            solve_seconds += solving.elapsed().as_secs_f64();
            timing.add(&formed.report.timing);
            #[cfg(all(test, feature = "experimental"))]
            hooks::add_response_resolve(
                formed.report.newton,
                formed
                    .u
                    .iter()
                    .zip(&solution.u)
                    .any(|(a, b)| a.to_bits() != b.to_bits()),
            );
            solution.responses = formed.responses;
        }
        if reads && {
            let stepping = std::time::Instant::now();
            let stepped =
                newton_on_multipliers(grid, (x, used, friction), &solution, contacts, &before);
            timing.multipliers += stepping.elapsed().as_secs_f64();
            stepped
        } {
            newton_steps += 1;
            fallback = Some(uzawa);
        }
        inputs.responses = !moved;
        // A solve that stagnated on its residual's noise (`StepReport::
        // stagnated`) does not end the passes: the contacts still settle on
        // it. Ending there left them unsettled and the step's energy off by
        // 1e-7 of the start's per such step (measured, a slab at rest).
        let failed = !solution.report.converged && !solution.report.stagnated;
        // A kept probe (`EMERGE_PROBE_BRANCH_CHECK`, experimental builds
        // only), the law check: at every settled step, each contact's applied
        // tractions and gaps against Signorini and Coulomb, to its own
        // tolerance; a judge of every contact change, read only.
        #[cfg(feature = "experimental")]
        if settled && std::env::var_os("EMERGE_PROBE_BRANCH_CHECK").is_some() {
            for (c, &(used_n, used_t)) in contacts.iter().zip(&before) {
                let (g, shares) = contact_geometry(grid, x, used, &solution.u, c);
                let friction = friction.of(c, used, shares[0].normal.perp());
                let g_t = if friction.frictional() {
                    contact_tangential_gap(grid, x, &solution.u, &shares)
                } else {
                    0.0
                };
                let k = contact_penalty(c, penalty);
                let k_t = solution.tangential_penalty.unwrap_or(k);
                let tol = allowed(c, &shares);
                let branch = crate::forces::boundary::signorini_coulomb::contact_branch(
                    (used_n, used_t),
                    (g, g_t),
                    ((k, k_t), friction),
                );
                let held = branch.slip;
                let applied = if friction.frictional() {
                    contact_force(
                        (used_n, used_t),
                        (g, g_t),
                        ((k, k_t), friction),
                        Some(crate::forces::boundary::signorini_coulomb::ContactBranch {
                            slip: held,
                            ..branch
                        }),
                    )
                } else {
                    contact_force((used_n, used_t), (g, g_t), ((k, k_t), friction), None)
                };
                let (n_force, t_force) = (
                    applied.0.max(0.0),
                    if applied.0 > 0.0 { applied.1 } else { 0.0 },
                );
                let ftol = k * tol;
                // The heat the step books for this contact (its updated
                // tangential multiplier times the friction motion) against the
                // work of the traction it applied over the same motion.
                let motion = contact_tangential_gap(grid, x, &solution.u, &shares);
                let booked = -c.tangential * motion;
                let applied_work = -t_force * motion;
                // The bound the applied force's sense reaches.
                let mu_n = friction.on_slip(t_force.signum()).abs() * n_force;
                println!(
                    "heat check: held {held}, booked {booked:+.6e}, applied work {applied_work:+.6e}, difference {:+.6e}, applied tangential {:+.6e}, mu N {:.6e}",
                    applied_work - booked,
                    t_force,
                    mu_n
                );
                println!(
                    "law check: friction {friction:?}, held {held}, normal {:.3e}, gap {:+.3e} of tol, pressed gap {:.3e} of tol, cone excess {:+.3e} of k tol, stick slip {:.3e} of tol, slip opposing {}",
                    n_force,
                    g / tol,
                    if n_force > 0.0 { g.abs() / tol } else { 0.0 },
                    (t_force.abs() - mu_n) / ftol,
                    if held == 0.0 && n_force > 0.0 {
                        g_t.abs() / tol
                    } else {
                        0.0
                    },
                    if held != 0.0 && n_force > 0.0 {
                        t_force * g_t <= 0.0
                    } else {
                        true
                    }
                );
            }
        }
        #[cfg(all(test, feature = "experimental"))]
        if !settled && (passes == 400 || failed) {
            hooks::add_unsettled_exit(passes == 400, deepest);
        }
        if settled || passes == 400 || failed {
            // Stopped at the cap with a contact still beyond its
            // tolerance, the step solves its contact conditions no more
            // than an unconverged Newton solves its equations: reported
            // unconverged, so the step controller rejects it. Kept, one
            // such step at a block's impact did 0.23 of the weight times a
            // cell of contact work (measured).
            let mut solution = solution;
            solution.report.converged &= settled;
            solution.report.stagnated &= settled;
            // The released contacts leave the set with the step.
            contacts.retain(|c| {
                c.multiplier > 0.0 || contact_geometry(grid, x, used, &solution.u, c).0 <= 0.0
            });
            break solution;
        }
    };
    factors.start = None;
    timing.contact = passing.elapsed().as_secs_f64() - solve_seconds - timing.multipliers;
    report.contacts = most;
    // Acary RR-7151 eq. 68: a condition's status is read from its gap at
    // the step's start, `s_k = 1` when `g(q_k) <= 0`; held at the step's end
    // (`s_k+1 = 1`) and open at its start (`s_k = 0`), it is impacting (eq.
    // 69). A wall condition's start gap is its points' weighted distance to
    // its wall; one within its own allowance at the start counts as closed
    // (the step leaves a held condition anywhere inside that allowance).
    // A condition between two bodies (key 4, a point against the other
    // body's segment) reads its start gap from the same geometry its push
    // uses: each share's normal against the point less its interpolated
    // segment point, `n . sum_r w_r x_r`, at the start positions. A pair
    // across a plane at its start separation (key 1) keeps the held-list
    // reading (the last step held it or not), declared: its start
    // separation is its plane's own reference.
    let start_open = |c: &Contact| -> bool {
        match c.key.0 {
            0 | 3 | 4 => {
                let (_, shares) = contact_geometry(grid, x, used, &u, c);
                let gap: f64 = if c.key.0 == 4 {
                    shares
                        .iter()
                        .map(|share| {
                            let point: DVec2 = share.spread.iter().map(|&(r, w)| w * x[r]).sum();
                            share.weight * share.normal.dot(point)
                        })
                        .sum()
                } else {
                    wall_gap(c, planes, x)
                };
                let allowance = contact_allowance(
                    grid,
                    (x, v),
                    used,
                    &u,
                    &shares,
                    (
                        contact_tolerance,
                        dt,
                        gap_resolution(c, penalty, report.residual_allowed),
                    ),
                );
                gap > allowance
            }
            _ => !last_held.contains(&c.key),
        }
    };
    report.impacting = contacts.iter().any(|c| c.multiplier > 0.0 && start_open(c));
    report.held_digest = contacts
        .iter()
        .filter(|c| c.multiplier > 0.0)
        .map(|c| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            c.key.hash(&mut h);
            h.finish()
        })
        .fold(0, |digest, key| digest ^ key);
    // The planes this step's contacts index, for the controller's split
    // (`step_control::held_rows_energy`).
    cached_planes.clear();
    cached_planes.extend_from_slice(used);
    report.passes = passes;
    // Which contacts end sliding, their force on the Coulomb bound (the
    // passes' own test): only their friction dissipates. A sticking one
    // held its tangential gap within the normal gap's tolerance, so its
    // work is a constraint's, bounded below.
    let sliding: Vec<bool> = contacts
        .iter()
        .map(|c| {
            let (_, shares) = contact_geometry(grid, x, used, &u, c);
            let mu = friction.of(c, used, shares[0].normal.perp());
            mu.frictional() && !mu.sticks(c.tangential, c.multiplier)
        })
        .collect();
    // Each condition ended within its tolerance, `|g_v| <= a_v` (the gap
    // past it, or the complementarity residual `k |g_v|` past `k a_v`,
    // kept the passes going), so its work `lambda_v g_v` is at most
    // `lambda_v a_v` (`StepReport::contact_work_bound`); a sticking
    // contact's tangential work likewise.
    report.contact_work_bound = contacts
        .iter()
        .zip(&sliding)
        .map(|(c, &slides)| {
            let (_, shares) = contact_geometry(grid, x, used, &u, c);
            let held_tangent = if slides { 0.0 } else { c.tangential.abs() };
            (c.multiplier.abs() + held_tangent)
                * contact_allowance(
                    grid,
                    (x, v),
                    used,
                    &u,
                    &shares,
                    (
                        contact_tolerance,
                        dt,
                        gap_resolution(c, penalty, report.residual_allowed),
                    ),
                )
        })
        .sum();
    // Each enclosure ended within its tolerance, so its pressure's work over
    // the step, `p (A(x_1) - A_0)`, is at most `|p|` times it.
    report.contact_work_bound += enclosures
        .iter()
        .map(|e| {
            let end = |q: usize| x[q] + DVec2::new(grid.read(&u, q, 0).0, grid.read(&u, q, 1).0);
            e.pressure.abs()
                * enclosure_allowance(
                    e,
                    (x, v),
                    end,
                    (contact_tolerance, dt, report.residual_allowed),
                )
        })
        .sum::<f64>();
    enclosure_pressures.clear();
    enclosure_pressures.extend(enclosures.iter().map(|e| e.pressure));
    #[cfg(all(test, feature = "experimental"))]
    contact::count_allowance_terms(
        grid,
        (x, v, used, &u),
        contacts,
        (contact_tolerance, dt),
        (penalty, report.residual_allowed),
    );
    report.multiplier_steps = newton_steps;
    report.push = contacts.iter().map(|c| c.multiplier).sum();
    // The sliding contacts' friction work, `sum lambda_T g_T`, never
    // positive (Acary and Collins-Craft eq. 73; maximal dissipation, the
    // force at the Coulomb bound opposing the slip): the mechanical energy
    // friction turns into heat, reported as the heat. Every contact's
    // friction work stays in the step's work (`report.work`).
    let friction_work: Vec<f64> = contacts
        .iter()
        .map(|c| {
            let (_, shares) = contact_geometry(grid, x, used, &u, c);
            c.tangential * contact_tangential_gap(grid, x, &u, &shares)
        })
        .collect();
    report.friction = -friction_work
        .iter()
        .zip(&sliding)
        .filter_map(|(&w, &slides)| slides.then_some(w))
        .sum::<f64>();
    // Where that heat goes: each contact point's share to the faces of
    // lattice 0 the point reaches, then to the particles in proportion to the mass each
    // gives a face, `m_q w_kq / m_k`, `m_k = sum_q m_q w_kq` (the explicit
    // path's carrier, `transfer::friction_heat`). On the plain B-spline
    // weights, never the basis's extrapolated ones: those can be negative
    // and would cool a particle (measured, -0.029 against +0.41 in a
    // frame's friction heat once the surface faces turned degenerate).
    // Adaptation: a contact's heat is shared over the faces that hold
    // mass, its weights renormalised on them (a face no particle reaches
    // has no material to heat). The heat goes to the body of the point in
    // contact; a point against another body's segment heats its own body,
    // every outline point being in turn the point against the other's
    // segments.
    if friction.any() && report.friction != 0.0 {
        let faces = {
            let l = grid.lattices[1];
            l.start + l.ni * l.nj
        };
        let mut held = vec![0.0; faces];
        for (q, &m) in mass.iter().enumerate() {
            if m > 0.0 {
                grid.visit_stacked(q, 0, |k, w, _| held[k] += w * m);
            }
        }
        let mut nodes = vec![0.0; faces];
        for (c, _) in contacts.iter().zip(&sliding).filter(|&(_, &slides)| slides) {
            let (_, shares) = contact_geometry(grid, x, used, &u, c);
            for share in &shares {
                let point = share.point;
                let made = -c.tangential
                    * share.weight
                    * friction_motion(grid, x, &u, &point, share.normal, &share.spread);
                let mut reach = 0.0;
                grid.visit_stacked(point.particle, 0, |k, w, _| {
                    if held[k] > 0.0 {
                        reach += w;
                    }
                });
                if reach > 0.0 {
                    grid.visit_stacked(point.particle, 0, |k, w, _| {
                        if held[k] > 0.0 {
                            nodes[k] += w / reach * made;
                        }
                    });
                }
            }
        }
        heat.resize(n, 0.0);
        for (q, made) in heat.iter_mut().enumerate() {
            if mass[q] > 0.0 {
                grid.visit_stacked(q, 0, |k, w, _| {
                    if held[k] > 0.0 {
                        *made += mass[q] * w / held[k] * nodes[k];
                    }
                });
            }
        }
    }
    // The dashpots' dissipated energy, each particle's own, into the same
    // heat as friction's.
    if !dissipated.is_empty() {
        heat.resize(n, 0.0);
        for (made, &lost) in heat.iter_mut().zip(&dissipated) {
            *made += lost;
        }
        report.viscous = dissipated.iter().sum();
    }
    let finishing = std::time::Instant::now();
    // A massless unknown has no velocity of its own (its displacement
    // follows the others', Doyen, Ern and Piperno eq. 103): the particles'
    // velocities are the massive unknowns' alone, so their kinetic energy
    // is `1/2 v M* v`.
    let massive = grid.massive();
    let mut end_velocity: Vec<f64> = (0..grid.len)
        .map(|k| {
            if !massive[k] {
                0.0
            } else {
                2.0 * u[k] / dt - v_n[k]
            }
        })
        .collect();
    let mut updates = 0.0;
    #[cfg(feature = "experimental")]
    if super::end_gap_refund::refund_on() {
        let held: Vec<&Contact> = contacts.iter().filter(|c| c.multiplier > 0.0).collect();
        // A held condition's row along `normal_part n + tangential_part t`
        // (`t` the normal turned a quarter), from its points' shares, as the
        // push is assembled below.
        let row_along = |c: &Contact, normal_part: f64, tangential_part: f64| -> Vec<f64> {
            let (_, shares) = contact_geometry(grid, x, used, &u, c);
            let mut row = vec![0.0; grid.len];
            for share in &shares {
                let direction = normal_part * share.normal + tangential_part * share.normal.perp();
                for (r, weight) in share.spread {
                    for a in 0..2 {
                        let along = share.weight * weight * direction[a];
                        grid.visit(r, a, |k, w, _| row[k] += w * along);
                    }
                }
            }
            row
        };
        // The impulse's direction: the normal alone, or with friction the
        // whole contact force, `lambda_N n + lambda_T t` over `lambda_N`.
        let normal_rows: Vec<Vec<f64>> = held.iter().map(|c| row_along(c, 1.0, 0.0)).collect();
        let rows: Vec<Vec<f64>> = if frictional {
            held.iter()
                .map(|c| row_along(c, 1.0, c.tangential / c.multiplier))
                .collect()
        } else {
            normal_rows.clone()
        };
        let tangent_rows: Vec<Vec<f64>> = if frictional {
            held.iter().map(|c| row_along(c, 0.0, 1.0)).collect()
        } else {
            Vec::new()
        };
        let band = factors.mass.as_ref().expect("built by the solve");
        let inverse = |y: &[f64]| -> Vec<f64> {
            preconditioned_cg(
                &|w: &[f64]| grid.mass_times(w, mass, settings.epsilon),
                y,
                &|r: &[f64]| band.solve(r),
                &massive,
            )
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let kinetic = |w: &[f64]| 0.5 * dot(w, &grid.mass_times(w, mass, settings.epsilon));
        let before = kinetic(&end_velocity);
        let columns: Vec<Vec<f64>> = rows.iter().map(|row| inverse(row)).collect();
        let s: Vec<Vec<f64>> = rows
            .iter()
            .map(|row| columns.iter().map(|z| dot(row, z)).collect())
            .collect();
        let b: Vec<f64> = rows.iter().map(|row| dot(row, &end_velocity)).collect();
        // The work owed: the normal push's alone (friction's is heat).
        let work: Vec<f64> = held
            .iter()
            .zip(&normal_rows)
            .map(|(c, row)| c.multiplier * dot(row, &u))
            .collect();
        let slips_before: Vec<f64> = tangent_rows
            .iter()
            .map(|row| dot(row, &end_velocity))
            .collect();
        let solved = if super::end_gap_refund::global() {
            let pushes: Vec<f64> = held.iter().map(|c| c.multiplier).collect();
            super::end_gap_refund::global_impulses(&s, &b, &work, &pushes)
        } else {
            super::end_gap_refund::impulses(&s, &b, &work)
        };
        for (z, &p) in columns.iter().zip(&solved.p) {
            end_velocity
                .iter_mut()
                .zip(z)
                .for_each(|(e, zk)| *e += p * zk);
        }
        let end_rates: Vec<f64> = normal_rows
            .iter()
            .map(|row| dot(row, &end_velocity))
            .collect();
        super::end_gap_refund::count(&solved, &end_rates);
        let slips_after: Vec<f64> = tangent_rows
            .iter()
            .map(|row| dot(row, &end_velocity))
            .collect();
        super::end_gap_refund::count_reversals(&slips_before, &slips_after);
        updates = kinetic(&end_velocity) - before;
    }
    if mode == ContactMode::Recovered {
        let band = factors.mass.as_ref().expect("built by the solve");
        let inverse = |y: &[f64]| -> Vec<f64> {
            band.solve(y)
                .into_iter()
                .zip(&massive)
                .map(|(e, &on)| if on { e } else { 0.0 })
                .collect()
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let kinetic = |w: &[f64]| 0.5 * dot(w, &grid.mass_times(w, mass, settings.epsilon));
        let before = kinetic(&end_velocity);
        // The walls' work at each point, kept at the point (eq. 26).
        for c in contacts.iter() {
            let point = c.single();
            let plane = used[point.plane];
            kept[point.particle].0 = Some(point.plane);
            kept[point.particle].1 -=
                c.multiplier * plane.inward * grid.read(&u, point.particle, plane.axis).0;
        }
        // The points in contact now, and those just released.
        let now: Vec<bool> = (0..n)
            .map(|p| {
                contacts
                    .iter()
                    .any(|c| c.single().particle == p && c.multiplier > 0.0)
            })
            .collect();
        let set: Vec<usize> = (0..n).filter(|&p| now[p] || kept[p].0.is_some()).collect();
        let row = |p: usize| -> Vec<f64> {
            let plane = used[kept[p].0.unwrap_or(0)];
            let mut g = vec![0.0; grid.len];
            grid.visit(p, plane.axis, |k, w, _| g[k] += plane.inward * w);
            g
        };
        let rows: Vec<Vec<f64>> = set.iter().map(|&p| row(p)).collect();
        if !rows.is_empty() {
            // Persistency: `v~ = v - M^-1 G^T l`, `G v~ = 0` (eqs. 29-30).
            let columns: Vec<Vec<f64>> = rows.iter().map(|g| inverse(g)).collect();
            let size = rows.len();
            let mut system: Vec<Vec<f64>> = rows
                .iter()
                .map(|g| columns.iter().map(|z| dot(g, z)).collect())
                .collect();
            let rates: Vec<f64> = rows.iter().map(|g| dot(g, &end_velocity)).collect();
            let mut impulse = rates.clone();
            for i in 0..size {
                let pivot = system[i][i];
                let pivot_row = system[i].clone();
                for r in i + 1..size {
                    let factor = system[r][i] / pivot;
                    for (e, above) in system[r][i..].iter_mut().zip(&pivot_row[i..]) {
                        *e -= factor * above;
                    }
                    impulse[r] -= factor * impulse[i];
                }
            }
            for i in (0..size).rev() {
                let tail: f64 = (i + 1..size).map(|c| system[i][c] * impulse[c]).sum();
                impulse[i] = (impulse[i] - tail) / system[i][i];
            }
            for (z, &l) in columns.iter().zip(&impulse) {
                end_velocity
                    .iter_mut()
                    .zip(z)
                    .for_each(|(e, zk)| *e -= l * zk);
            }
            // Each point's share of the dissipation, `1/2 l (G v)` (eq. 35
            // at the average velocity, eq. 32).
            for ((&p, &l), &rate) in set.iter().zip(&impulse).zip(&rates) {
                kept[p].1 += 0.5 * l * rate;
            }
            // The released points get their energy back (eqs. 41, 51-58).
            let released: Vec<usize> = (0..size).filter(|&i| !now[set[i]]).collect();
            let energy: f64 = released.iter().map(|&i| kept[set[i]].1.max(0.0)).sum();
            if energy > 0.0 {
                let mut force = vec![0.0; grid.len];
                for &i in &released {
                    let share = kept[set[i]].1.max(0.0);
                    force
                        .iter_mut()
                        .zip(&rows[i])
                        .for_each(|(e, g)| *e += share * g);
                }
                let z = inverse(&force);
                let alpha = (2.0 * energy / dot(&force, &z)).sqrt();
                end_velocity
                    .iter_mut()
                    .zip(&z)
                    .for_each(|(e, zk)| *e += alpha * zk);
            }
            for &i in &released {
                kept[set[i]] = (None, 0.0);
            }
        }
        updates = kinetic(&end_velocity) - before;
    }
    report.work = (
        contacts
            .iter()
            .map(|c| {
                c.multiplier
                    * c.points
                        .iter()
                        .map(|(point, weight)| {
                            weight
                                * match point.segment {
                                    // The segment's gap is already the
                                    // relative normal displacement over the
                                    // step.
                                    Some(_) => point_geometry(grid, x, used, &u, point).0,
                                    None => {
                                        let plane = used[point.plane];
                                        let relative = grid.read(&u, point.particle, plane.axis).0
                                            - point
                                                .partner
                                                .map_or(0.0, |q| grid.read(&u, q, plane.axis).0);
                                        plane.inward * relative
                                    }
                                }
                        })
                        .sum::<f64>()
            })
            .sum::<f64>()
            + friction_work.iter().sum::<f64>(),
        updates,
    );
    let dv: Vec<f64> = (0..grid.len)
        .map(|k| {
            if massive[k] {
                end_velocity[k] - v_n[k]
            } else {
                0.0
            }
        })
        .collect();
    #[cfg(all(test, feature = "experimental"))]
    if hooks::torque_on() {
        let middle =
            |p: usize| x[p] + 0.5 * DVec2::new(grid.read(&u, p, 0).0, grid.read(&u, p, 1).0);
        let moment = |w: &[f64]| -> f64 {
            (0..n)
                .map(|p| {
                    let change = DVec2::new(grid.read(w, p, 0).0, grid.read(w, p, 1).0);
                    mass[p] * middle(p).perp_dot(change)
                })
                .sum()
        };
        let mut push = vec![0.0; grid.len];
        for c in contacts.iter() {
            let (_, shares) = contact_geometry(grid, x, used, &u, c);
            for share in &shares {
                let (normal, spread) = (share.normal, share.spread);
                let total = share.weight * (c.multiplier * normal + c.tangential * normal.perp());
                for (r, weight) in spread {
                    for a in 0..2 {
                        let force = weight * total[a];
                        grid.visit(r, a, |k, w, _| push[k] += w * force);
                    }
                }
                if let Some((first, second, couple)) =
                    friction_couple(grid, x, &u, &share.point, normal, &spread)
                {
                    for (r, sign) in [(second, 1.0), (first, -1.0)] {
                        for a in 0..2 {
                            let force = sign * share.weight * couple * c.tangential * normal[a];
                            grid.visit(r, a, |k, w, _| push[k] += w * force);
                        }
                    }
                }
            }
        }
        for (value, &on) in push.iter_mut().zip(&massive) {
            if !on {
                *value = 0.0;
            }
        }
        let band = factors.mass.as_ref().expect("built by the solve");
        let from_push: Vec<f64> = preconditioned_cg(
            &|y: &[f64]| grid.mass_times(y, mass, settings.epsilon),
            &push,
            &|r: &[f64]| band.solve(r),
            &massive,
        )
        .into_iter()
        .map(|e| dt * e)
        .collect();
        hooks::set_torque((moment(&dv), moment(&from_push)));
    }
    #[cfg(all(test, feature = "experimental"))]
    let traced = hooks::contact_rows_start(
        grid,
        (x, v, used, &u),
        contacts,
        (penalty, report.residual_allowed),
        (settings.contact_tolerance, dt),
    );
    // Each particle moves by the step's displacement and velocity change at
    // its position, and its deformation gradient by the displacement's.
    for p in 0..n {
        let mut step_x = DVec2::ZERO;
        let mut step_v = DVec2::ZERO;
        let (_, gu) = grid.read(&u, p, 0);
        let (_, gv) = grid.read(&u, p, 1);
        for a in 0..2 {
            step_x[a] = grid.read(&u, p, a).0;
            step_v[a] = grid.read(&dv, p, a).0;
        }
        let g = DMat2::from_cols(DVec2::new(gu.x, gv.x), DVec2::new(gu.y, gv.y));
        x[p] += step_x;
        if !statics {
            v[p] += step_v;
        }
        f[p] += g;
    }
    #[cfg(all(test, feature = "experimental"))]
    if let Some(traced) = traced {
        report.trace_id = hooks::record_contact_rows(dt, hooks::contact_rows_end(traced, v));
    }
    phases[4] = finishing.elapsed().as_secs_f64();
    timing.grid = phases[0];
    timing.finishing = phases[4];
    report.timing = timing;
    report.phases = phases;
    report
}
