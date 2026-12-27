//! The elastic solid the step moves: its stored energy, its stresses, and the
//! discrete gradient that makes a step's stress carry exactly the energy's
//! change.

use super::*;

/// The solid: the shear modulus and the bulk modulus (`lambda + mu` in
/// plane strain), which stored energy they enter, the Kelvin-Voigt dashpot
/// in parallel (shear and bulk viscosity; zero, none), and the measured
/// relaxation branches on the law's parts (`relaxation`; empty, none), and
/// an active muscle fiber (`active`; none, passive).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Elastic {
    pub mu: f64,
    pub bulk: f64,
    pub law: ElasticLaw,
    pub shear_viscosity: f64,
    pub bulk_viscosity: f64,
    pub relaxation: Relaxation,
    pub active: Option<ActiveFiber>,
    /// The phase-field damage at the particle (`Damage`; none, intact).
    pub damage: Option<Damage>,
}

/// A particle's phase-field damage, `d` in `[0, 1]`, at the step's start
/// (`d0`, committed) and end (`d1`, the step's unknown; equal to `d0`
/// outside a step). The law's energy is split into the part a crack degrades,
/// `W+` (the shear term, and the volume term in expansion), and the part it
/// never degrades, `W-` (the volume term in compression,
/// `phase_field::corotated_compression_energy`: broken matter still resists
/// being crushed, Chambolle, Conti and Francfort 2018, eq. 3): stored energy
/// `omega(d) W+ + W-`, `omega(d) = (1 - d)^2` (`phase_field::degradation`;
/// Kamarei, Kumar and Lopez-Pamies 2024, eq. 19). The crack's drive stays
/// Kamarei's `W H(I1)` (the split acts on the stress only; Kumar et al. 2020
/// sec. 6 leaves the closed crack's stress open). The step's stress is
/// `omega_bar S_dg[W+] + S_dg[W-]`, `omega_bar` the endpoints' mean (not
/// `omega(d_bar)`), so the stored energy falls short of the stress's work by
/// exactly `W+_bar (omega(d0) - omega(d1)) >= 0` per reference volume, the
/// fracture work (`fracture_work`). Kamarei degrades with the step end's
/// `z^2`; the endpoint mean is the conserving step's form, declared.
///
/// Adapted, declared: the relaxation branches and the dashpot are not
/// degraded. They enter neither the degraded stress, nor the degraded
/// stored energy, nor the crack's drive. Its physical consequence: the
/// branches' elastic energy does not
/// drive the crack, so under fast loading (branches not yet relaxed) a body
/// cracks later than it would with that energy in the drive; part of a
/// rate-dependent toughness then comes from this choice, not from a
/// measurement. Under slow loading the two choices agree. To revisit after
/// reading in full the finite viscoelastic phase-field models (Yin and
/// Kaliske; Dammass, Kalina, Ambati and Kaestner 2023; Ciambella, Lancioni
/// and Stortini 2025).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Damage {
    pub d0: f64,
    pub d1: f64,
}

impl Damage {
    /// The degradation's step mean, `omega_bar = (omega(d0) + omega(d1)) /
    /// 2`, the product rule's factor on the law's discrete gradient: exactly
    /// 1.0 at `d0 = d1 = 0`, so an intact particle steps as without damage.
    pub(crate) fn mean_degradation(&self) -> f64 {
        use crate::matter::materials::solid::phase_field::degradation;
        0.5 * (degradation(self.d0).0 + degradation(self.d1).0)
    }

    /// The fracture work per reference volume over the step, `W+_bar
    /// (omega(d0) - omega(d1))`, `W+_bar = (W+0 + W+1) / 2` the degradable
    /// energy at the step's ends (`Elastic::degradable_energy`): what the
    /// degraded stress's work leaves out of the stored energy (product rule
    /// with endpoint means), `>= 0` when `d1 >= d0`.
    pub(crate) fn fracture_work(&self, w0: f64, w1: f64) -> f64 {
        use crate::matter::materials::solid::phase_field::degradation;
        0.5 * (w0 + w1) * (degradation(self.d0).0 - degradation(self.d1).0)
    }
}

/// A muscle fiber in the solid: its measured record, its direction in the
/// reference configuration (unit) and its activation in `[0, 1]`, the
/// host's input (`matter`'s `HillMuscle`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActiveFiber {
    pub muscle: crate::matter::materials::solid::hill_muscle::HillMuscle,
    pub fiber: DVec2,
    pub activation: f64,
}

impl ActiveFiber {
    /// The fiber's active second Piola-Kirchhoff stress at `c`, on the
    /// curves' plateau at zero fiber speed, the only pair with read
    /// numbers (`hill_muscle::Curves::PLATEAU_ISOMETRIC`, declared there).
    pub(crate) fn second_pk(&self, c: DMat2) -> DMat2 {
        self.muscle.active_second_pk(
            c,
            self.fiber,
            self.activation,
            0.0,
            crate::matter::materials::solid::hill_muscle::Curves::PLATEAU_ISOMETRIC,
        )
    }

    /// `second_pk`'s derivative at `c` along `d` (`HillMuscle::
    /// active_second_pk_tangent`).
    pub(crate) fn second_pk_tangent(&self, c: DMat2, d: DMat2) -> DMat2 {
        self.muscle.active_second_pk_tangent(
            c,
            d,
            self.fiber,
            self.activation,
            0.0,
            crate::matter::materials::solid::hill_muscle::Curves::PLATEAU_ISOMETRIC,
        )
    }
}

/// What a kept step did to a solid (`Elastic::committed`).
pub(crate) struct Committed {
    /// The solid after the step.
    pub(crate) solid: Elastic,
    /// The energy the plastic law dissipated per reference volume.
    pub(crate) plastic: f64,
    /// What the step did to the relaxation branches (their heat, the strain
    /// against their record's limit).
    pub(crate) relaxed: Relaxed,
    /// The iterations Norton's return took (`j2_hencky::norton_return`;
    /// zero for any other law), and where it flowed outside its record's
    /// validity (`Stepped::outside`).
    pub(crate) iterations: u32,
    pub(crate) outside: Option<crate::matter::materials::solid::j2_hencky::Beyond>,
}

/// The stored energy the step differentiates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ElasticLaw {
    /// A research law, the mac gates' solid only: the isochoric part's
    /// corotated shear and `K / 2 (J - 1)^2`. No material of `matter` has
    /// it, and a constitutive law does not belong in `spacetime`: kept for
    /// those gates' measured history, to be retired or moved to `matter`
    /// when the folders are brought in line. The simulation path never
    /// uses it.
    Isochoric,
    /// The corotated material's own law, `matter`'s
    /// `corotated_elastic_energy_density_f64` and its stress, with
    /// `lambda = bulk - mu` (Stomakhin et al. 2013).
    Corotated,
    /// J2 (von Mises) plasticity on Hencky elasticity, `matter`'s
    /// `HenckyJ2`, with the particle's own plastic state; its step's stress
    /// is Love and Sulsky's algorithmic stress
    /// (`algorithmic_stress_over`).
    HenckyJ2(HenckyJ2, PlasticMetric),
    /// The compressible neo-Hookean solid in plane strain (Simo and
    /// Pister's form), `matter`'s `neo_hookean`, with `lambda = bulk - mu`.
    NeoHookean,
    /// Ogden's solid in principal stretches, `matter`'s `ogden`, with its
    /// own terms and bulk modulus (`mu`, `bulk` hold its small-strain
    /// moduli, for the preconditioner and the controller's norm).
    Ogden(crate::matter::materials::solid::ogden::Ogden),
    /// A barotropic liquid, `W = K/2 (J - 1)^2` with `K = bulk` and no shear
    /// stiffness (`mu = 0`), `matter`'s `liquid::barotropic`.
    Barotropic,
}

impl Elastic {
    /// The research law with these moduli.
    pub fn isochoric(mu: f64, bulk: f64) -> Self {
        Self {
            mu,
            bulk,
            law: ElasticLaw::Isochoric,
            shear_viscosity: 0.0,
            bulk_viscosity: 0.0,
            relaxation: Relaxation::none(),
            active: None,
            damage: None,
        }
    }

    /// J2 plasticity on Hencky elasticity with the Lame moduli, the
    /// uniaxial yield stress, the linear hardening modulus and the
    /// viscoplastic viscosity (zero: rate independent), the material
    /// unstrained and unyielded.
    pub fn hencky_j2(
        lambda: f64,
        mu: f64,
        yield_stress: f64,
        hardening: f64,
        viscosity: f64,
    ) -> Self {
        Self {
            mu,
            bulk: lambda + mu,
            law: ElasticLaw::HenckyJ2(
                HenckyJ2 {
                    shear: mu,
                    bulk: lambda + 2.0 * mu / 3.0,
                    yield_stress,
                    hardening,
                    viscosity,
                    norton: None,
                },
                PlasticMetric::unstrained(),
            ),
            shear_viscosity: 0.0,
            bulk_viscosity: 0.0,
            relaxation: Relaxation::none(),
            active: None,
            damage: None,
        }
    }

    /// The same J2 law with Norton's power-law flow in place of its yield,
    /// hardening and linear viscosity (which must be zero).
    pub fn with_norton(mut self, law: crate::matter::materials::Norton) -> Self {
        let ElasticLaw::HenckyJ2(mut j2, state) = self.law else {
            panic!("Norton's flow on the J2 law only");
        };
        assert!(
            j2.yield_stress == 0.0 && j2.hardening == 0.0 && j2.viscosity == 0.0,
            "Norton's flow replaces the yield, the hardening and the linear viscosity"
        );
        j2.norton = Some(law);
        self.law = ElasticLaw::HenckyJ2(j2, state);
        self
    }

    /// Ogden's law (`ElasticLaw::Ogden`): its small-strain shear modulus
    /// `mu = 1/2 sum_i mu_i alpha_i` and, in plane strain, `bulk = lambda +
    /// mu` with `lambda = K - 2 mu / 3`.
    pub fn ogden(law: crate::matter::materials::solid::ogden::Ogden) -> Self {
        let mu = law.shear();
        Self {
            mu,
            bulk: law.bulk + mu / 3.0,
            law: ElasticLaw::Ogden(law),
            shear_viscosity: 0.0,
            bulk_viscosity: 0.0,
            relaxation: Relaxation::none(),
            active: None,
            damage: None,
        }
    }

    /// A barotropic liquid of modulus `bulk` (`ElasticLaw::Barotropic`):
    /// `mu = 0`, and in plane strain `lambda = bulk`.
    pub fn barotropic(bulk: f64) -> Self {
        Self {
            mu: 0.0,
            bulk,
            law: ElasticLaw::Barotropic,
            shear_viscosity: 0.0,
            bulk_viscosity: 0.0,
            relaxation: Relaxation::none(),
            active: None,
            damage: None,
        }
    }

    /// The neo-Hookean law (`ElasticLaw::NeoHookean`) with its Lame moduli.
    pub fn neo_hookean(lambda: f64, mu: f64) -> Self {
        Self {
            law: ElasticLaw::NeoHookean,
            ..Self::corotated(lambda, mu)
        }
    }

    /// The corotated material's law with its Lame moduli.
    pub fn corotated(lambda: f64, mu: f64) -> Self {
        Self {
            mu,
            bulk: lambda + mu,
            law: ElasticLaw::Corotated,
            shear_viscosity: 0.0,
            bulk_viscosity: 0.0,
            relaxation: Relaxation::none(),
            active: None,
            damage: None,
        }
    }

    /// The same solid carrying phase-field damage `d` (start and end equal).
    /// Only the corotated law: the crack's drive reads its Biot stress and
    /// its strength energies as the 3D corotated law's (`phase_field`); any
    /// other law refuses.
    pub fn with_damage(self, d: f64) -> Result<Self, &'static str> {
        if self.law != ElasticLaw::Corotated {
            return Err("phase-field damage needs the corotated law");
        }
        if !(0.0..=1.0).contains(&d) {
            return Err("damage lies in [0, 1]");
        }
        Ok(Self {
            damage: Some(Damage { d0: d, d1: d }),
            ..self
        })
    }

    /// The same solid with a Kelvin-Voigt dashpot of shear viscosity `eta`
    /// and bulk viscosity `zeta` in parallel (`matter`'s
    /// `newtonian_viscous_stress`).
    pub fn with_viscosity(self, eta: f64, zeta: f64) -> Self {
        Self {
            shear_viscosity: eta,
            bulk_viscosity: zeta,
            ..self
        }
    }

    /// The same solid with the relaxation spectrum `spectrum` on its law's
    /// parts, its moduli the relaxed ones (`materials::relaxation`). The
    /// corotated law only: J2 with branches is not built (its combination
    /// with plasticity is unverified).
    pub fn with_relaxation(
        self,
        spectrum: &crate::matter::materials::relaxation::RelaxationSpectrum,
    ) -> Result<Self, crate::matter::materials::relaxation::RelaxationError> {
        assert!(
            self.law == ElasticLaw::Corotated,
            "relaxation branches on the corotated law only (J2 with branches is not built)"
        );
        Ok(Self {
            relaxation: Relaxation::corotated(spectrum, self.bulk - self.mu, self.mu)?,
            ..self
        })
    }

    /// Whether the solid has a dashpot.
    pub(crate) fn is_viscous(&self) -> bool {
        self.shear_viscosity != 0.0 || self.bulk_viscosity != 0.0
    }

    /// The unrelaxed P-wave modulus, `(lambda + 2 mu) (1 + sum kappa_p)`:
    /// the stiffness a fast event meets.
    pub(crate) fn unrelaxed_p_modulus(&self) -> f64 {
        let (lambda, mu) = self.lame();
        (lambda + 2.0 * mu) * self.relaxation.unrelaxed_p_ratio()
    }

    /// Whether the solid has relaxation branches.
    pub(crate) fn is_relaxing(&self) -> bool {
        !self.relaxation.is_empty()
    }

    /// Whether the solid carries a fiber with a nonzero activation.
    pub(crate) fn is_active(&self) -> bool {
        self.active.is_some_and(|a| a.activation != 0.0)
    }

    /// The work per reference volume the active fiber does ON the body over
    /// a step from `C_n` to `C_{n+1}`: its stress at the midpoint, the same
    /// term the step's stress adds (`step_stress`), contracted as the step
    /// contracts every stress, with the sign of work given rather than
    /// absorbed: `-1/2 S(C_m) : (C_{n+1} - C_n)` (a passive stress's `1/2 S :
    /// dC` is the energy the body stores; a fiber pulling while it shortens
    /// gives energy). Not a stored energy: a power the muscle puts in,
    /// booked by the ledger as such.
    pub(crate) fn active_work_over(&self, c0: DMat2, c1: DMat2) -> f64 {
        match self.active {
            Some(fiber) if fiber.activation != 0.0 => {
                let s = fiber.second_pk(0.5 * (c0 + c1));
                let d = c1 - c0;
                -0.5 * (s.x_axis.dot(d.x_axis) + s.y_axis.dot(d.y_axis))
            }
            _ => 0.0,
        }
    }

    /// The relaxed Lame moduli the branches' parts take, `(lambda, mu)`.
    pub(crate) fn lame(&self) -> (f64, f64) {
        (self.bulk - self.mu, self.mu)
    }

    /// The dashpot's second Piola-Kirchhoff stress over a step of length
    /// `dt` from `C_n` to `C_{n+1}`: the Newtonian law on the Green strain
    /// rate `E_dot = Z / dt`, `Z = (C_{n+1} - C_n) / 2` (Barbic eq. 2.34's
    /// Lagrangian form). With `F_{n+1/2} = (F_n + F_{n+1}) / 2`, `sym(F^T dF)
    /// = Z` exactly, so its work over the step is `Z : S_D = dt D(E_dot)`,
    /// the law's dissipation (`viscous_dissipation`), never negative.
    /// Adaptation, derived: the rate at the step's midpoint as the strain
    /// increment over the step.
    pub(crate) fn viscous_stress_over(&self, c0: DMat2, c1: DMat2, dt: f64) -> DMat2 {
        let rate = (c1 - c0) * (0.5 / dt);
        newtonian_viscous_stress(rate, self.shear_viscosity, self.bulk_viscosity)
    }

    /// The energy per reference volume the dashpot dissipates over that
    /// step, `dt D(E_dot)` (J/m^3 in SI).
    pub(crate) fn viscous_dissipation_over(&self, c0: DMat2, c1: DMat2, dt: f64) -> f64 {
        let rate = (c1 - c0) * (0.5 / dt);
        dt * newtonian_dissipation(rate, self.shear_viscosity, self.bulk_viscosity)
    }
}

/// `sqrt(C)` of a symmetric positive definite `C`.
pub(crate) fn sqrt_spd(c: DMat2) -> DMat2 {
    let s = c.determinant().max(0.0).sqrt();
    let t = (c.x_axis.x + c.y_axis.y + 2.0 * s)
        .max(f64::MIN_POSITIVE)
        .sqrt();
    (c + DMat2::from_diagonal(DVec2::splat(s))) * t.recip()
}

pub(crate) fn rotation(f: DMat2) -> DMat2 {
    crate::matter::kinematics::polar_decomposition::polar_decomposition_2d(f)
}

impl Elastic {
    /// Stored energy per unit reference volume (per unit density),
    /// `mu |F^ - R^|^2 + K / 2 (J - 1)^2`, as `elastic::shear_energy` and
    /// the gates' volume energy write it.
    pub fn energy(&self, f: DMat2) -> f64 {
        // An intact particle (`d0 = 0`) stores the law's energy as is: the
        // split's sum would differ from it by round-off.
        let base = match self.damage.filter(|d| d.d0 != 0.0) {
            Some(damage) => {
                let kept = self.compression_energy(f);
                crate::matter::materials::solid::phase_field::degradation(damage.d0).0
                    * (self.law_energy(f) - kept)
                    + kept
            }
            None => self.law_energy(f),
        };
        if self.is_relaxing() {
            base + self.relaxation.energy(f.transpose() * f, self.lame())
        } else {
            base
        }
    }

    /// The part of the law's energy a crack never degrades (`Damage`): the
    /// volume term in compression (`phase_field::corotated_compression_energy`);
    /// zero without damage.
    fn compression_energy(&self, f: DMat2) -> f64 {
        if self.damage.is_none() {
            return 0.0;
        }
        let (lambda, _) = self.lame();
        crate::matter::materials::solid::phase_field::corotated_compression_energy(
            f.transpose() * f,
            lambda,
        )
    }

    /// The part of the law's energy a crack degrades, `W+ = W - W-`
    /// (`Damage`); the whole law's energy without damage.
    pub(crate) fn degradable_energy(&self, f: DMat2) -> f64 {
        self.law_energy(f) - self.compression_energy(f)
    }

    /// Whether the solid carries damage whose step mean degradation is below
    /// 1 (an intact particle steps exactly as without damage).
    fn degrading(&self) -> bool {
        self.damage.is_some_and(|d| d.mean_degradation() != 1.0)
    }

    /// The compression part's discrete gradient over the step,
    /// `S-(C_m) + (2 g- / n) D` with `g- = dW- - 1/2 S-(C_m) : D` (the law's
    /// `algorithmic_stress` form on `W-`, its increment from `D` itself,
    /// `phase_field::corotated_compression_increment`), so `1/2 S : D = dW-`
    /// exactly.
    fn compression_algorithmic_stress(&self, c0: DMat2, c1: DMat2) -> DMat2 {
        use crate::matter::materials::solid::phase_field::{
            corotated_compression_increment, corotated_compression_second_pk,
        };
        let (lambda, _) = self.lame();
        let stress = corotated_compression_second_pk(0.5 * (c0 + c1), lambda);
        let dc = c1 - c0;
        let norm2 = dc.x_axis.length_squared() + dc.y_axis.length_squared();
        if norm2 <= 1e-28 {
            return stress;
        }
        let contracted = stress.x_axis.dot(dc.x_axis) + stress.y_axis.dot(dc.y_axis);
        let gap = corotated_compression_increment(c0, c1, lambda) - 0.5 * contracted;
        stress + (2.0 * gap / norm2) * dc
    }

    /// The elastic law's own stored energy, the branches' left out, not
    /// degraded.
    pub(crate) fn law_energy(&self, f: DMat2) -> f64 {
        if let ElasticLaw::HenckyJ2(law, state) = &self.law {
            return law.energy_at(f.transpose() * f, state);
        }
        if let ElasticLaw::Ogden(law) = &self.law {
            return crate::matter::materials::solid::ogden::ogden_energy(f.transpose() * f, law);
        }
        if self.law == ElasticLaw::Barotropic {
            return crate::matter::materials::liquid::barotropic::barotropic_energy_of_f(
                f, self.bulk,
            );
        }
        if self.law == ElasticLaw::NeoHookean {
            return crate::matter::materials::solid::neo_hookean::neo_hookean_energy(
                f.transpose() * f,
                self.bulk - self.mu,
                self.mu,
            );
        }
        if self.law == ElasticLaw::Corotated {
            return crate::matter::materials::solid::corotated::stress::corotated_elastic_energy_density(
                f,
                self.bulk - self.mu,
                self.mu,
            );
        }
        let j = f.determinant();
        let fh = f * j.max(f64::MIN_POSITIVE).sqrt().recip();
        let d = fh - rotation(fh);
        self.mu * (d.x_axis.length_squared() + d.y_axis.length_squared())
            + 0.5 * self.bulk * (j - 1.0).powi(2)
    }

    /// Kirchhoff stress `tau = dpsi/dF F^T`, as `elastic::shear_kirchhoff`
    /// and the gates' `K J (J - 1) I` write it.
    pub(crate) fn kirchhoff(&self, f: DMat2) -> DMat2 {
        if let ElasticLaw::HenckyJ2(law, state) = &self.law {
            return f * law.second_pk_at(f.transpose() * f, state).0 * f.transpose();
        }
        if let ElasticLaw::Ogden(law) = &self.law {
            return crate::matter::materials::solid::ogden::ogden_kirchhoff(f, law);
        }
        if self.law == ElasticLaw::Barotropic {
            return crate::matter::materials::liquid::barotropic::barotropic_kirchhoff(
                f, self.bulk,
            );
        }
        if self.law == ElasticLaw::NeoHookean {
            return crate::matter::materials::solid::neo_hookean::neo_hookean_kirchhoff(
                f,
                self.bulk - self.mu,
                self.mu,
            );
        }
        if self.law == ElasticLaw::Corotated {
            return crate::matter::materials::solid::corotated::stress::corotated_elastic_stress(
                f,
                self.bulk - self.mu,
                self.mu,
            );
        }
        let j = f.determinant();
        let fh = f * j.max(f64::MIN_POSITIVE).sqrt().recip();
        let tau = 2.0 * self.mu * (fh - rotation(fh)) * fh.transpose();
        let mean = 0.5 * (tau.x_axis.x + tau.y_axis.y);
        tau - DMat2::from_diagonal(DVec2::splat(mean))
            + DMat2::from_diagonal(DVec2::splat(self.bulk * j * (j - 1.0)))
    }

    /// The first Piola-Kirchhoff stress `P = tau F^-T` the step's stress
    /// derives from (`kirchhoff`), for the probes' exact solutions.
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn first_pk(&self, f: DMat2) -> DMat2 {
        self.kirchhoff(f) * f.inverse().transpose()
    }

    /// The algorithmic stress of Gonzalez, CMAME 190 (2000), eqs. 32-33,
    /// for the separable energy `W = W_dev(C) + U(J)` (his eqs. 54-55):
    /// `S = 2 dW_dev(C_n, C_n+1) + 2 p dG(C_n, C_n+1)` with `G = J - 1`, `p =
    /// (U(J_n+1) - U(J_n)) / (J_n+1 - J_n)` his `dW_C(Theta_n, Theta_n+1)`, both
    /// discrete derivatives his eq. 12 quotient form. Adapted: `Theta = J`
    /// at each point (his smooth solutions have `Theta = zeta`, p. 1772; no
    /// `Theta` field is projected), no incompressibility multiplier (`lambda
    /// = 0`, `U` the material's own bulk energy, not a penalty), and the
    /// bases at the midpoint strain or, with `trapezoid`, the two ends'
    /// average. Then `1/2 S : (C_n+1 - C_n) = W_dev(C_n+1) - W_dev(C_n) +
    /// U(J_n+1) - U(J_n)` exactly.
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn split_stress(&self, c0: DMat2, c1: DMat2, trapezoid: bool) -> DMat2 {
        let jacobian = |c: DMat2| c.determinant().max(0.0).sqrt();
        let volume = |j: f64| 0.5 * self.bulk * (j - 1.0).powi(2);
        // S_vol = 2 U'(J) dJ/dC = U'(J) J C^-1; 2 dG/dC = J C^-1.
        let two_dg = |c: DMat2| jacobian(c) * c.inverse();
        let deviatoric_stress =
            |c: DMat2| self.second_pk(c) - self.bulk * (jacobian(c) - 1.0) * two_dg(c);
        let deviatoric_energy = |c: DMat2| self.energy_of_c(c) - volume(jacobian(c));
        let contract = |a: DMat2, b: DMat2| a.x_axis.dot(b.x_axis) + a.y_axis.dot(b.y_axis);
        let mid = 0.5 * (c0 + c1);
        let dc = c1 - c0;
        let norm2 = dc.x_axis.length_squared() + dc.y_axis.length_squared();
        let base = |f: &dyn Fn(DMat2) -> DMat2| {
            if trapezoid {
                0.5 * (f(c0) + f(c1))
            } else {
                f(mid)
            }
        };
        let dev_base = base(&deviatoric_stress);
        let g_base = match hooks::volumetric_base() {
            1 => two_dg(mid),
            2 => 0.5 * (two_dg(c0) + two_dg(c1)),
            _ => base(&two_dg),
        };
        let (j0, j1) = (jacobian(c0), jacobian(c1));
        let pressure = if (j1 - j0).abs() > 1e-14 {
            (volume(j1) - volume(j0)) / (j1 - j0)
        } else {
            self.bulk * (0.5 * (j0 + j1) - 1.0)
        };
        if norm2 <= 1e-28 {
            return dev_base + pressure * g_base;
        }
        let dev = dev_base
            + (2.0
                * (deviatoric_energy(c1) - deviatoric_energy(c0) - 0.5 * contract(dev_base, dc))
                / norm2)
                * dc;
        let dg = g_base + (2.0 * (j1 - j0 - 0.5 * contract(g_base, dc)) / norm2) * dc;
        dev + pressure * dg
    }

    /// A Kelvin-Voigt viscous second Piola-Kirchhoff stress, the material's
    /// own small-strain elasticity times `beta` acting on the Green strain
    /// rate: `S_v = beta (lambda tr(E_dot) I + 2 mu E_dot)`, `E_dot = sym(F^T
    /// F_dot)`, so its dissipation `S_v : E_dot = beta (lambda tr(E_dot)^2 +
    /// 2 mu |E_dot|^2)` is never negative. Stiffness-proportional (Rayleigh
    /// `beta`) damping: a mode of frequency `w` gets the damping ratio `beta w
    /// / 2`. A probe's material term, test-only.
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn viscous_stress(&self, f: DMat2, f_dot: DMat2, beta: f64) -> DMat2 {
        let rate = f.transpose() * f_dot;
        let e_dot = 0.5 * (rate + rate.transpose());
        let lambda = self.bulk - self.mu;
        let trace = e_dot.x_axis.x + e_dot.y_axis.y;
        beta * (lambda * trace * DMat2::IDENTITY + 2.0 * self.mu * e_dot)
    }

    /// The deviatoric part of the stored energy, `W(F) - U(J)` with `U(J) =
    /// K / 2 (J - 1)^2` (the probes' energy ledger with a `Theta` field).
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn deviatoric_energy(&self, f: DMat2) -> f64 {
        self.energy(f) - 0.5 * self.bulk * (f.determinant() - 1.0).powi(2)
    }

    /// The stress of Gonzalez 2000 eq. 32 with `Theta` constant per cell
    /// (his sec. 4.2 with `m_dis = 1`, eq. 53: the cell's mean `J`) and
    /// `lambda = 0`: the deviatoric discrete derivative of `split_stress`
    /// plus `2 p dG` with the CELL's pressure `p` (the secant of `U` over
    /// the cell's `Theta_n`, `Theta_n+1`). Then `sum_p V0 1/2 S : dC = sum_p
    /// V0 dW_dev + sum_cells V p dTheta = dE` with the stored energy `E =
    /// sum_p V0 W_dev + sum_cells V U(Theta)` exactly.
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn mixed_stress(
        &self,
        c0: DMat2,
        c1: DMat2,
        pressure: f64,
        trapezoid: bool,
    ) -> DMat2 {
        let jacobian = |c: DMat2| c.determinant().max(0.0).sqrt();
        let two_dg = |c: DMat2| jacobian(c) * c.inverse();
        let deviatoric_stress =
            |c: DMat2| self.second_pk(c) - self.bulk * (jacobian(c) - 1.0) * two_dg(c);
        let deviatoric_energy =
            |c: DMat2| self.energy_of_c(c) - 0.5 * self.bulk * (jacobian(c) - 1.0).powi(2);
        let contract = |a: DMat2, b: DMat2| a.x_axis.dot(b.x_axis) + a.y_axis.dot(b.y_axis);
        let mid = 0.5 * (c0 + c1);
        let dc = c1 - c0;
        let norm2 = dc.x_axis.length_squared() + dc.y_axis.length_squared();
        let base = |f: &dyn Fn(DMat2) -> DMat2| {
            if trapezoid {
                0.5 * (f(c0) + f(c1))
            } else {
                f(mid)
            }
        };
        let dev_base = base(&deviatoric_stress);
        let g_base = base(&two_dg);
        if norm2 <= 1e-28 {
            return dev_base + pressure * g_base;
        }
        let dev = dev_base
            + (2.0
                * (deviatoric_energy(c1) - deviatoric_energy(c0) - 0.5 * contract(dev_base, dc))
                / norm2)
                * dc;
        let (j0, j1) = (jacobian(c0), jacobian(c1));
        let dg = g_base + (2.0 * (j1 - j0 - 0.5 * contract(g_base, dc)) / norm2) * dc;
        dev + pressure * dg
    }

    /// The split stress with its volumetric part in `P`: `F_mid S_dev + p
    /// cof(F_mid)`, `S_dev` the deviatoric discrete derivative of
    /// `mixed_stress`, `p` the secant of `U` between the ends' `J`. In 2D
    /// `J = det F` is quadratic in `F`, so `cof(F_mid) : (F_1 - F_0) = J_1 -
    /// J_0` exactly and the energy identity needs no correction; `P
    /// F_mid^T = F_mid S_dev F_mid^T + p J(F_mid) I` is symmetric, so angular
    /// momentum is kept too. A probe's diagnostic of the volumetric term.
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn cofactor_volumetric(&self, f0: DMat2, f1: DMat2, trapezoid: bool) -> DMat2 {
        let mid = 0.5 * (f0 + f1);
        let deviatoric =
            self.mixed_stress(f0.transpose() * f0, f1.transpose() * f1, 0.0, trapezoid);
        let (j0, j1) = (f0.determinant(), f1.determinant());
        let pressure = self.bulk * (0.5 * (j0 + j1) - 1.0);
        let cofactor = DMat2::from_cols(
            DVec2::new(mid.y_axis.y, -mid.y_axis.x),
            DVec2::new(-mid.x_axis.y, mid.x_axis.x),
        );
        mid * deviatoric + pressure * cofactor
    }

    /// A discrete gradient of `W(F)` in `F` itself: the two ends' `P`
    /// averaged, then corrected along `F_1 - F_0` so that `P : dF = dW`
    /// exactly (Gonzalez 2000 eq. 12's quotient correction, in `F`). A
    /// probe's diagnostic: it keeps the energy but not angular momentum
    /// exactly (his eq. 16 needs `F_{n+1/2} S` with a symmetric `S`).
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn trapezoid_first_pk(&self, f0: DMat2, f1: DMat2) -> DMat2 {
        let base = 0.5 * (self.first_pk(f0) + self.first_pk(f1));
        let df = f1 - f0;
        let norm2 = df.x_axis.length_squared() + df.y_axis.length_squared();
        if norm2 <= 1e-28 {
            return base;
        }
        let contracted = base.x_axis.dot(df.x_axis) + base.y_axis.dot(df.y_axis);
        let gap = self.energy(f1) - self.energy(f0) - contracted;
        base + (gap / norm2) * df
    }

    /// `W(C)` through `F = sqrt(C)`: the energy depends on `F` through `C`
    /// alone. Test builds only: the probes, the research path and the
    /// increment's own test compare against it; the step uses each law's
    /// increment (`energy_increment`).
    #[cfg(test)]
    pub(crate) fn energy_of_c(&self, c: DMat2) -> f64 {
        self.energy(sqrt_spd(c))
    }

    /// The stored energy's change from `C_n` to `C_{n+1}`, computed from the
    /// increment `dC` itself: the part of the law the discrete gradient's
    /// quotient divides by `|dC|^2`, so its round-off must be relative to the
    /// change, not to the energies (`algorithmic_stress`). Each law supplies
    /// its own exact form; a law without one must not use the quotient.
    pub(crate) fn energy_increment(&self, c0: DMat2, c1: DMat2) -> f64 {
        match self.law {
            ElasticLaw::Corotated => {
                crate::matter::materials::solid::corotated::stress::corotated_energy_increment(
                    c0,
                    c1,
                    self.bulk - self.mu,
                    self.mu,
                )
            }
            ElasticLaw::NeoHookean => {
                crate::matter::materials::solid::neo_hookean::neo_hookean_energy_increment(
                    c0,
                    c1,
                    self.bulk - self.mu,
                    self.mu,
                )
            }
            ElasticLaw::Ogden(law) => {
                crate::matter::materials::solid::ogden::ogden_energy_increment(c0, c1, &law)
            }
            ElasticLaw::Barotropic => {
                crate::matter::materials::liquid::barotropic::barotropic_energy_increment(
                    c0, c1, self.bulk,
                )
            }
            ElasticLaw::Isochoric => isochoric_energy_increment(c0, c1, self.mu, self.bulk),
            // Its own exact increment, the return's included (the step's
            // length enters only through the viscoplastic rate).
            ElasticLaw::HenckyJ2(law, state) => law.step(c0, c1, &state, 0.0).energy_change,
        }
    }

    /// The step's stress between `C_n` and `C_{n+1}` over a step of length
    /// `dt`: for the plastic law, Love and Sulsky's algorithmic stress
    /// (their eqs. 81-83), `S_bar + [2 (dW + dD) - S_bar : dC] / |dC|^2 dC`
    /// with `S_bar` the mean of the two ends' pulled-back stresses (eq. 82,
    /// the backward Euler flow's) and `dD` the step's dissipation (eq. 74),
    /// so `1/2 S : dC = dW + dD` exactly; `dW` from the increment
    /// (`HenckyJ2::step`). Adaptation, declared: their `S_bar` pulls back
    /// the deviatoric stress and the volume is a separate field (their
    /// three-field form); here the whole stress, the step displacement-only.
    /// Every other law: `algorithmic_stress`.
    pub(crate) fn algorithmic_stress_over(&self, c0: DMat2, c1: DMat2, dt: f64) -> DMat2 {
        let ElasticLaw::HenckyJ2(law, state) = &self.law else {
            return self.algorithmic_stress(c0, c1);
        };
        let stepped = law.step(c0, c1, state, dt);
        let mean = 0.5 * (law.second_pk_at(c0, state).0 + law.second_pk_at(c1, &stepped.state).0);
        let dc = c1 - c0;
        let norm2 = dc.x_axis.length_squared() + dc.y_axis.length_squared();
        if norm2 == 0.0 {
            return mean;
        }
        let contracted = mean.x_axis.dot(dc.x_axis) + mean.y_axis.dot(dc.y_axis);
        let gap = stepped.energy_change + stepped.dissipated - 0.5 * contracted;
        mean + (2.0 * gap / norm2) * dc
    }

    /// The step's whole stress between `C_n` and `C_{n+1}`: the law's
    /// (`algorithmic_stress_over`), the dashpot's (`viscous_stress_over`) and
    /// the relaxation branches' (`Relaxation::step_stress`). The one
    /// definition the internal force and its derivative use.
    pub(crate) fn step_stress(&self, c0: DMat2, c1: DMat2, dt: f64) -> DMat2 {
        self.step_stress_from(c0, c1, dt, None)
    }

    /// What this solid's step from `C_n` over `dt` starts from, fixed while
    /// the step is solved: its relaxation branches' (`Relaxation::start`);
    /// none without branches.
    pub(crate) fn step_start(&self, c0: DMat2, dt: f64) -> Option<super::relaxation::BranchStart> {
        self.is_relaxing()
            .then(|| self.relaxation.start(c0, dt, self.lame()))
    }

    /// `step_stress` from its start parts (`step_start` at the same `C_n` and
    /// `dt`), formed in place when `None`: the same values either way.
    pub(crate) fn step_stress_from(
        &self,
        c0: DMat2,
        c1: DMat2,
        dt: f64,
        start: Option<&super::relaxation::BranchStart>,
    ) -> DMat2 {
        let mut s = self.algorithmic_stress_over(c0, c1, dt);
        // With damage: `omega_bar S_dg[W+] + S_dg[W-] = omega_bar S_dg[W] +
        // (1 - omega_bar) S_dg[W-]` (the parts' increments sum to the law's).
        // An intact particle (`omega_bar = 1`) keeps the law's stress as is.
        if let Some(damage) = self.damage.filter(|_| self.degrading()) {
            let omega_bar = damage.mean_degradation();
            s = s * omega_bar + self.compression_algorithmic_stress(c0, c1) * (1.0 - omega_bar);
        }
        if self.is_viscous() {
            s += self.viscous_stress_over(c0, c1, dt);
        }
        if self.is_relaxing() {
            s += match start {
                Some(start) => self
                    .relaxation
                    .step_stress_from(c0, c1, dt, self.lame(), start),
                None => self.relaxation.step_stress(c0, c1, dt, self.lame()),
            };
        }
        // The active fiber's, at the step's midpoint (`active_work_over`).
        if let Some(fiber) = self.active.filter(|a| a.activation != 0.0) {
            s += fiber.second_pk(0.5 * (c0 + c1));
        }
        s
    }

    /// The derivative of `step_stress` in `C_{n+1}` along `dc`.
    ///
    /// The corotated law's, derived here from `algorithmic_stress`: with
    /// `C_m = (C_n + C_{n+1}) / 2`, `D = C_{n+1} - C_n`, `n = |D|^2` and `g =
    /// dW - 1/2 S(C_m) : D`, the stress is `S(C_m) + (2 g / n) D`, so
    /// `dS = S'(C_m)[dc / 2] + (2 dg / n - 4 g (D : dc) / n^2) D + (2 g / n)
    /// dc`, `dg = 1/2 (S(C_{n+1}) - S(C_m)) : dc - 1/2 S'(C_m)[dc / 2] : D`
    /// (`d(dW) = 1/2 S(C_{n+1}) : dc`, `S = 2 dW/dC`), and `S'(C_m)[dc / 2]`
    /// alone where the quotient is not formed. `S'` is `matter`'s
    /// `corotated_second_pk_tangent`. The dashpot's is exact, it being linear
    /// in `C_{n+1}`.
    ///
    /// An active fiber's is its tangent at the midpoint along `dc / 2`
    /// (`ActiveFiber::second_pk_tangent`).
    ///
    /// Declared scaffold, to be replaced by each law's derived tangent: the
    /// plastic law, the research law, a solid with relaxation branches (Liu
    /// and Guan's derived tangent, their App. B eq. B.10, not built) and the
    /// probes' variants of the base stress take central differences of
    /// `step_stress` itself (`step_stress_tangent_by_differences`).
    #[cfg(test)]
    pub(crate) fn step_stress_tangent(&self, c0: DMat2, c1: DMat2, dt: f64, dc: DMat2) -> DMat2 {
        self.step_stress_tangents(c0, c1, dt, [dc])[0]
    }

    /// `step_stress_tangent` along each of `dcs`: `S(C_m)`, `S(C_{n+1})` and
    /// `dW` do not depend on the direction, so they are evaluated once. Each
    /// direction's value is the same expression on the same inputs as alone.
    #[cfg(test)]
    pub(crate) fn step_stress_tangents<const N: usize>(
        &self,
        c0: DMat2,
        c1: DMat2,
        dt: f64,
        dcs: [DMat2; N],
    ) -> [DMat2; N] {
        self.step_stress_tangents_from(c0, c1, dt, dcs, None)
    }

    /// `step_stress_tangents` from the step's start parts (`step_start`),
    /// formed in place when `None`: the same values either way.
    pub(crate) fn step_stress_tangents_from<const N: usize>(
        &self,
        c0: DMat2,
        c1: DMat2,
        dt: f64,
        dcs: [DMat2; N],
        start: Option<&super::relaxation::BranchStart>,
    ) -> [DMat2; N] {
        #[cfg(all(test, feature = "experimental"))]
        if hooks::split() || hooks::trapezoid() {
            return dcs.map(|dc| self.step_stress_tangent_by_differences(c0, c1, dt, dc));
        }
        // A solid with relaxation branches: the law's derived tangent plus the
        // branches' (`Relaxation::step_stress_tangents`); central differences
        // of the whole step stress for a law without a derived tangent (the
        // branches' would otherwise be counted twice), and as the derived
        // one's test oracle.
        let derived_branches = self.is_relaxing() && self.has_derived_tangent();
        if self.is_relaxing() && !derived_branches {
            return dcs.map(|dc| self.step_stress_tangent_by_differences(c0, c1, dt, dc));
        }
        // The active fiber's stress is taken at the midpoint (`step_stress`):
        // its derivative in `C_{n+1}` is its tangent there along `dc / 2`.
        let fiber = self.active.filter(|a| a.activation != 0.0);
        let colon = |a: DMat2, b: DMat2| a.x_axis.dot(b.x_axis) + a.y_axis.dot(b.y_axis);
        let mid = 0.5 * (c0 + c1);
        let d = c1 - c0;
        let norm2 = colon(d, d);
        // `S(C_m)`, `g` and `S(C_{n+1})`, where the quotient is formed and a
        // derived tangent exists (the law decides, not the direction).
        let shared = std::cell::OnceCell::new();
        let shared = || {
            *shared.get_or_init(|| {
                let s_mid = self.second_pk(mid);
                let g = self.energy_increment(c0, c1) - 0.5 * colon(s_mid, d);
                (s_mid, g, self.second_pk(c1))
            })
        };
        // The corotated law's derivatives at `C_m`, formed once for every
        // direction, the law's and the branches' (`CorotatedAt`): the same
        // expressions as `corotated_second_pk_tangent`, so the same bits.
        use crate::matter::materials::solid::corotated::stress::CorotatedAt;
        let corotated = matches!(self.law, ElasticLaw::Corotated);
        let at_mid = (corotated || derived_branches).then(|| CorotatedAt::new(mid));
        let law_tangent = |dc: DMat2| match &at_mid {
            Some(at) if corotated => {
                let (lambda, mu) = self.lame();
                Some(at.tangent(0.5 * dc, lambda, mu))
            }
            _ => self.second_pk_tangent(mid, 0.5 * dc),
        };
        // A degrading particle's stress is `omega_bar S_dg[W] + (1 - omega_bar)
        // S_dg[W-]` (`step_stress`), `d` fixed: its tangent is the same
        // combination of the law's (below) and the compression part's, the
        // latter derived as the law's from `algorithmic_stress`'s form with
        // `S-` (`compression_algorithmic_stress`) and its tangent
        // `phase_field::corotated_compression_second_pk_tangent`.
        let omega_bar = self
            .damage
            .filter(|_| self.degrading())
            .map(|d| d.mean_degradation());
        let compression_parts = || {
            use crate::matter::materials::solid::phase_field::{
                corotated_compression_increment, corotated_compression_second_pk,
            };
            let (lambda, _) = self.lame();
            let s_mid = corotated_compression_second_pk(mid, lambda);
            let g = corotated_compression_increment(c0, c1, lambda) - 0.5 * colon(s_mid, d);
            (
                s_mid,
                g,
                corotated_compression_second_pk(c1, lambda),
                lambda,
            )
        };
        let compression = omega_bar.map(|_| compression_parts());
        let compression_tangent =
            |dc: DMat2, (s_mid, g, s_end, lambda): (DMat2, f64, DMat2, f64)| {
                let d_mid =
                crate::matter::materials::solid::phase_field::corotated_compression_second_pk_tangent(
                    mid,
                    0.5 * dc,
                    lambda,
                );
                if norm2 <= 1e-28 {
                    return d_mid;
                }
                let dg = 0.5 * colon(s_end - s_mid, dc) - 0.5 * colon(d_mid, d);
                d_mid
                    + d * (2.0 * dg / norm2 - 4.0 * g * colon(d, dc) / (norm2 * norm2))
                    + dc * (2.0 * g / norm2)
            };
        let mut out = dcs.map(|dc| {
            let Some(d_mid) = law_tangent(dc) else {
                // Differences of the whole step stress, the fiber's with it.
                return self.step_stress_tangent_by_differences(c0, c1, dt, dc);
            };
            let active = fiber.map_or(DMat2::ZERO, |f| f.second_pk_tangent(mid, 0.5 * dc));
            let law = if norm2 <= 1e-28 {
                d_mid
            } else {
                let (s_mid, g, s_end) = shared();
                let dg = 0.5 * colon(s_end - s_mid, dc) - 0.5 * colon(d_mid, d);
                d_mid
                    + d * (2.0 * dg / norm2 - 4.0 * g * colon(d, dc) / (norm2 * norm2))
                    + dc * (2.0 * g / norm2)
            };
            let law = match (omega_bar, compression) {
                (Some(w), Some(parts)) => law * w + compression_tangent(dc, parts) * (1.0 - w),
                _ => law,
            };
            let law = if fiber.is_some() { law + active } else { law };
            if self.is_viscous() {
                law + newtonian_viscous_stress(
                    dc * (0.5 / dt),
                    self.shear_viscosity,
                    self.bulk_viscosity,
                )
            } else {
                law
            }
        });
        if let (true, Some(at_mid)) = (derived_branches, &at_mid) {
            let formed;
            let start = match start {
                Some(start) => start,
                None => {
                    formed = self.relaxation.start(c0, dt, self.lame());
                    &formed
                }
            };
            let branches =
                self.relaxation
                    .step_stress_tangents(c0, c1, dt, self.lame(), dcs, (at_mid, start));
            for (o, b) in out.iter_mut().zip(branches) {
                *o += b;
            }
        }
        out
    }

    /// The derivative of `second_pk` at `c` along `d`, `matter`'s derived
    /// tangent of the law; `None` for a law without one.
    /// Whether the law has a derived tangent (`second_pk_tangent` is `Some`),
    /// asked without computing one.
    fn has_derived_tangent(&self) -> bool {
        matches!(
            self.law,
            ElasticLaw::Ogden(_)
                | ElasticLaw::Barotropic
                | ElasticLaw::NeoHookean
                | ElasticLaw::Corotated
        )
    }

    fn second_pk_tangent(&self, c: DMat2, d: DMat2) -> Option<DMat2> {
        let (lambda, mu) = (self.bulk - self.mu, self.mu);
        match self.law {
            ElasticLaw::Ogden(law) => {
                Some(crate::matter::materials::solid::ogden::ogden_second_pk_tangent(c, d, &law))
            }
            ElasticLaw::Barotropic => Some(
                crate::matter::materials::liquid::barotropic::barotropic_second_pk_tangent(
                    c,
                    d,
                    lambda + mu,
                ),
            ),
            ElasticLaw::NeoHookean => Some(
                crate::matter::materials::solid::neo_hookean::neo_hookean_second_pk_tangent(
                    c, d, lambda, mu,
                ),
            ),
            ElasticLaw::Corotated => Some(
                crate::matter::materials::solid::corotated::stress::corotated_second_pk_tangent(
                    c, d, lambda, mu,
                ),
            ),
            _ => None,
        }
    }

    /// `step_stress_tangent` by central differences of `step_stress` in
    /// `C_{n+1}`, step `h = 1e-6 max(1, |C_{n+1}|) / |dc|` (the order of the
    /// solve's own differences): the scaffold of the laws without a derived
    /// tangent, and the derived one's cross-check.
    pub(crate) fn step_stress_tangent_by_differences(
        &self,
        c0: DMat2,
        c1: DMat2,
        dt: f64,
        dc: DMat2,
    ) -> DMat2 {
        #[cfg(all(test, feature = "experimental"))]
        hooks::add_differenced_tangent();
        let size = |m: DMat2| {
            m.x_axis
                .x
                .abs()
                .max(m.x_axis.y.abs())
                .max(m.y_axis.x.abs())
                .max(m.y_axis.y.abs())
        };
        let along = size(dc);
        if along == 0.0 {
            return DMat2::ZERO;
        }
        let h = 1e-6 * size(c1).max(1.0) / along;
        (self.step_stress(c0, c1 + dc * h, dt) - self.step_stress(c0, c1 - dc * h, dt)) * (0.5 / h)
    }

    /// The stress of the static mode (`Inputs::statics`) at `C`: the law's
    /// own `S(C)`, the relaxation branches and the dashpot left out. It is
    /// `step_stress` with `C_n = C_{n+1} = C` and the branches relaxed: a
    /// discrete gradient is consistent, `grad_bar W(C, C) = grad W(C)`
    /// (Gonzalez, CMAME 190 (2000), eq. 12's quotient vanishing at `dC = 0`;
    /// Li and Wu, arXiv 2012.13064, eq. (4)), the dashpot's stress is zero at
    /// zero strain rate, and a branch relaxed at `C` (`Relaxation::relax_at`)
    /// stores and pushes nothing: the record's long-time limit, the relaxed
    /// moduli (Blanc et al. 2016, `M(0) = M_r`). One definition: the
    /// dynamic step's at rest, not a second law. The plastic law is refused
    /// (its return map carries the history of a load path, `dt`'s rate
    /// included; the static mode for it comes after the elastic one).
    pub(crate) fn static_stress(&self, c: DMat2) -> DMat2 {
        assert!(
            !self.is_plastic(),
            "the static mode takes elastic laws only (a plastic law's history comes later)"
        );
        match self.damage.filter(|d| d.d0 != 0.0) {
            Some(damage) => {
                let (lambda, _) = self.lame();
                let kept =
                    crate::matter::materials::solid::phase_field::corotated_compression_second_pk(
                        c, lambda,
                    );
                crate::matter::materials::solid::phase_field::degradation(damage.d0).0
                    * (self.second_pk(c) - kept)
                    + kept
            }
            None => self.second_pk(c),
        }
    }

    /// The derivative of `static_stress` at `C` along `dc`: the law's derived
    /// tangent (`second_pk_tangent`), or, for a law without one, central
    /// differences of `static_stress` (the declared scaffold of
    /// `step_stress_tangent_by_differences`, same step).
    pub(crate) fn static_stress_tangent(&self, c: DMat2, dc: DMat2) -> DMat2 {
        // A damaged solid below `d = 0` takes the differences below (the
        // compression part switches at `J = 1`; declared scaffold).
        let damaged = self.damage.is_some_and(|d| d.d0 != 0.0);
        if !damaged && let Some(d) = self.second_pk_tangent(c, dc) {
            return d;
        }
        let size = |m: DMat2| {
            m.x_axis
                .x
                .abs()
                .max(m.x_axis.y.abs())
                .max(m.y_axis.x.abs())
                .max(m.y_axis.y.abs())
        };
        let along = size(dc);
        if along == 0.0 {
            return DMat2::ZERO;
        }
        let h = 1e-6 * size(c).max(1.0) / along;
        (self.static_stress(c + dc * h) - self.static_stress(c - dc * h)) * (0.5 / h)
    }

    /// The solid after a kept step from `C_n` to `C_{n+1}` of length `dt`,
    /// and what the step did (`Committed`): the plastic law's state advanced
    /// by its return map, the branches' internal strains by their update;
    /// every other solid unchanged.
    pub(crate) fn committed(&self, c0: DMat2, c1: DMat2, dt: f64) -> Committed {
        let mut out = Committed {
            solid: *self,
            plastic: 0.0,
            relaxed: Relaxed::default(),
            iterations: 0,
            outside: None,
        };
        if let ElasticLaw::HenckyJ2(law, state) = &self.law {
            let stepped = law.step(c0, c1, state, dt);
            out.solid.law = ElasticLaw::HenckyJ2(*law, stepped.state);
            out.plastic = stepped.dissipated;
            out.iterations = stepped.iterations;
            out.outside = stepped.outside;
        }
        if self.is_relaxing() {
            (out.solid.relaxation, out.relaxed) =
                self.relaxation.committed(c0, c1, dt, self.lame());
        }
        out
    }

    /// Whether the law carries a state its steps advance.
    pub(crate) fn is_plastic(&self) -> bool {
        matches!(self.law, ElasticLaw::HenckyJ2(..))
    }

    /// Whether the solid carries a state its kept steps advance: a plastic
    /// law's, or relaxation branches'.
    pub(crate) fn carries_state(&self) -> bool {
        self.is_plastic() || self.is_relaxing()
    }

    /// The whole stress at one point, `C` with the Green strain rate
    /// `e_dot`, in the solid's present state: the law's (`second_pk`), the
    /// dashpot's at that rate, and the branches' (`Relaxation::stress`).
    /// For the error estimate's accelerations (`estimate`); the step itself
    /// uses `step_stress`.
    #[cfg(all(test, feature = "experimental"))]
    pub(crate) fn point_stress(&self, c: DMat2, e_dot: DMat2) -> DMat2 {
        let mut s = self.second_pk(c);
        if self.is_viscous() {
            s += newtonian_viscous_stress(e_dot, self.shear_viscosity, self.bulk_viscosity);
        }
        if self.is_relaxing() {
            s += self.relaxation.stress(c, self.lame());
        }
        s
    }

    /// The second Piola-Kirchhoff stress `S(C) = F^-1 tau F^-T` with `F =
    /// sqrt(C)`.
    pub(crate) fn second_pk(&self, c: DMat2) -> DMat2 {
        if let ElasticLaw::Ogden(law) = &self.law {
            return crate::matter::materials::solid::ogden::ogden_second_pk(c, law);
        }
        if self.law == ElasticLaw::Barotropic {
            return crate::matter::materials::liquid::barotropic::barotropic_second_pk(
                c, self.bulk,
            );
        }
        if self.law == ElasticLaw::NeoHookean {
            return crate::matter::materials::solid::neo_hookean::neo_hookean_second_pk(
                c,
                self.bulk - self.mu,
                self.mu,
            );
        }
        let f = sqrt_spd(c);
        let inv = f.inverse();
        inv * self.kirchhoff(f) * inv.transpose()
    }

    /// The discrete gradient stress of eq. 54 between `C_n` and `C_{n+1}`.
    /// With the probes' switch (`hooks::set_trapezoid`) the base stress the
    /// quotient correction completes is the average of the two ends'
    /// instead of the midpoint strain's: Gonzalez, CMAME 190 (2000), eq. 12
    /// with that base, an adaptation of its base only. His energy and
    /// angular momentum proofs (eqs. 16, 19-21) use only the correction and
    /// the stress's symmetry, which the average keeps, and his eq. 22 holds
    /// for it as the average differs from `DW(C_{n+1/2})` by `O(|M|^2)`.
    pub(crate) fn algorithmic_stress(&self, c0: DMat2, c1: DMat2) -> DMat2 {
        #[cfg(all(test, feature = "experimental"))]
        if hooks::split() {
            return self.split_stress(c0, c1, hooks::trapezoid());
        }
        let stress = self.second_pk(0.5 * (c0 + c1));
        #[cfg(all(test, feature = "experimental"))]
        let stress = if hooks::trapezoid() {
            0.5 * (self.second_pk(c0) + self.second_pk(c1))
        } else {
            stress
        };
        let dc = c1 - c0;
        let norm2 = dc.x_axis.length_squared() + dc.y_axis.length_squared();
        if norm2 <= 1e-28 {
            return stress;
        }
        let contracted = stress.x_axis.dot(dc.x_axis) + stress.y_axis.dot(dc.y_axis);
        // The energy's change from the increment itself (the corotated law's
        // exact identity, `corotated_energy_increment`), not as the
        // difference of two energies: theirs carries `C = F^T F`'s round-off,
        // about `eps |S| |C|`, whatever `dC` is, and divided by `|dC|` at a
        // particle near its turning point (its `dC` near zero, its
        // neighbours' not) it was a force of 1e-9, the residual's noise Newton
        // stalled on (measured: none of a vibrating bar's 5 stalls with the
        // correction off). Computed from `dC`, the numerator's round-off is
        // relative to the change and the correction's stays near `eps |S|`.
        // Liu & Guan, arXiv 2305.15812, sec. 4.3, name the quotient's
        // fragility at small increments.
        let gap = self.energy_increment(c0, c1) - 0.5 * contracted;
        stress + (2.0 * gap / norm2) * dc
    }
}

/// The isochoric research law's energy change between right Cauchy-Green
/// tensors `c0` and `c1`, computed from the increment `dC = C_1 - C_0`
/// itself (the reason of `corotated_energy_increment`): the energies'
/// difference carries `C`'s round-off, about `eps |S| |C|`, whatever `dC`
/// is, and the discrete gradient's quotient divides it by `|dC|`. Measured
/// on the bar with massless bottom rows: compressed particles nearly at
/// rest within a step (`|dC|` about 1e-9) had their step stress jump by
/// 4e-4 to 7e-4 for a move of 1e-15 cells, against `|S| eps |C| / |dC|`
/// = 3e-4, and Newton stalled at its cap on that noise.
///
/// The law (`law_energy`, at `F = sqrt(C)`, so `J = sqrt(det C) > 0`): `W =
/// mu |F_hat - R(F_hat)|^2 + K/2 (J - 1)^2`, `F_hat = F / sqrt(J)`. In 2D,
/// `C_hat = C / J` has `det C_hat = 1`, so `|F_hat - R|^2 = tr C_hat - 2 tr
/// U_hat + 2` with `tr U_hat = sqrt(tr C_hat + 2)` (`(tr U)^2 = tr C + 2
/// det U` for a 2 x 2 symmetric positive definite `U`): `W = mu (a - 2
/// sqrt(a + 2) + 2) + K/2 (J - 1)^2`, `a = tr C / J`. Exact identities
/// (derived on the page; the first two as in `corotated_energy_increment`):
/// `det C_1 - det C_0 = tr(adj(C_0) dC) + det(dC)`, `J_1 - J_0 = (det C_1 -
/// det C_0) / (J_0 + J_1)`, `a_1 - a_0 = (tr dC J_0 - tr C_0 (J_1 - J_0)) /
/// (J_0 J_1)`, `sqrt(a_1 + 2) - sqrt(a_0 + 2) = (a_1 - a_0) / (sqrt(a_1 +
/// 2) + sqrt(a_0 + 2))`, `(J_1 - 1)^2 - (J_0 - 1)^2 = (J_1 - J_0) (J_1 + J_0
/// - 2)`. No term is a difference of two energies.
fn isochoric_energy_increment(c0: DMat2, c1: DMat2, mu: f64, bulk: f64) -> f64 {
    let dc = c1 - c0;
    let [[a, b], [c, d]] = [c0.x_axis.to_array(), c0.y_axis.to_array()];
    let [[da, db], [dcc, dd]] = [dc.x_axis.to_array(), dc.y_axis.to_array()];
    let det_change = a * dd + d * da - b * dcc - c * db + (da * dd - db * dcc);
    let (j0, j1) = (
        c0.determinant().max(0.0).sqrt(),
        c1.determinant().max(0.0).sqrt(),
    );
    let j_change = det_change / (j0 + j1);
    let (tr0, tr_change) = (a + d, da + dd);
    let (a0, a1) = (tr0 / j0, (tr0 + tr_change) / j1);
    let a_change = (tr_change * j0 - tr0 * j_change) / (j0 * j1);
    let root_change = a_change / ((a1 + 2.0).sqrt() + (a0 + 2.0).sqrt());
    mu * (a_change - 2.0 * root_change) + 0.5 * bulk * j_change * (j0 + j1 - 2.0)
}

#[cfg(test)]
mod isochoric_increment_tests {
    use super::*;

    /// The increment equals the energies' difference where that difference
    /// is accurate (a large change), and stays relative to the change where
    /// it is not (changes of 1e-12 under a standing strain).
    #[test]
    fn the_isochoric_increment_matches_the_energies_and_keeps_small_changes() {
        let solid = Elastic::isochoric(1.3e6, 2.0e6);
        let f0 = DMat2::from_cols(DVec2::new(0.97, 0.02), DVec2::new(-0.01, 1.01));
        let c0 = f0.transpose() * f0;
        let big = DMat2::from_cols(DVec2::new(0.03, -0.01), DVec2::new(-0.01, 0.02));
        let c1 = c0 + big;
        let exact = solid.energy_of_c(c1) - solid.energy_of_c(c0);
        let increment = isochoric_energy_increment(c0, c1, solid.mu, solid.bulk);
        assert!(
            (increment - exact).abs() <= 1e-9 * exact.abs(),
            "large change: {increment} against {exact}"
        );
        // Changes of 1e-12 and twice that: the increment is linear in a
        // small change up to O(|dC|^2), here about 1e-11 of it; the
        // energies' difference carried its round-off, `eps |W|` with `|W|`
        // about 1e3, about 4e-6 of the increment. (Not checked against
        // `1/2 S(C_m) : dC`: this research law's stored stress differs from
        // its energy's gradient by about 1e-5 relative, measured here; the
        // discrete gradient's quotient keeps `S : dC = 2 dW` regardless.)
        // Dyadic entries, so `C_0 + dC` is exact and the increment sees the
        // `dC` given (otherwise the sum's rounding, about 2e-16 on a change
        // of 1e-12, changes `dC` itself by up to 2e-4).
        let c0 = DMat2::from_cols(DVec2::new(0.9375, 0.015625), DVec2::new(0.015625, 1.015625));
        let unit = 2f64.powi(-40);
        let small = DMat2::from_cols(DVec2::new(3.0 * unit, -unit), DVec2::new(-unit, 2.0 * unit));
        let once = isochoric_energy_increment(c0, c0 + small, solid.mu, solid.bulk);
        let twice = isochoric_energy_increment(c0, c0 + 2.0 * small, solid.mu, solid.bulk);
        assert!(
            (twice - 2.0 * once).abs() <= 1e-9 * once.abs(),
            "small change: {twice} against twice {once}"
        );
    }
}

#[cfg(test)]
mod step_stress_tangent_tests {
    use super::*;

    /// The derived tangent of the corotated step stress (the discrete
    /// gradient's quotient, the dashpot and an active fiber included) against central
    /// differences of the same stress: steps large and small (the quotient
    /// formed), and one too small for it (the midpoint's tangent alone).
    #[test]
    fn the_step_stress_tangent_matches_its_differences() {
        let (lambda, mu) = (2.0e6, 1.3e6);
        let solids = [
            Elastic::corotated(lambda, mu),
            Elastic::corotated(lambda, mu).with_viscosity(50.0, 100.0 / 3.0),
            // An active fiber (a test stress, the check being the derivative).
            Elastic {
                active: Some(ActiveFiber {
                    muscle: crate::matter::materials::solid::hill_muscle::HillMuscle::new(
                        3.0e5, 0.010, 0.040, 0.0,
                    ),
                    fiber: DVec2::new(0.8, 0.6),
                    activation: 0.7,
                }),
                ..Elastic::corotated(lambda, mu)
            },
        ];
        let c0 = DMat2::from_cols(DVec2::new(1.1, 0.04), DVec2::new(0.04, 0.93));
        let steps = [
            DMat2::from_cols(DVec2::new(0.02, -0.01), DVec2::new(-0.01, 0.03)),
            DMat2::from_cols(DVec2::new(2e-5, 1e-5), DVec2::new(1e-5, -3e-5)),
            DMat2::ZERO,
        ];
        let units = [
            DMat2::from_cols(DVec2::X, DVec2::ZERO),
            DMat2::from_cols(DVec2::ZERO, DVec2::Y),
            DMat2::from_cols(DVec2::Y, DVec2::X),
        ];
        let size = |m: DMat2| (m.x_axis.length_squared() + m.y_axis.length_squared()).sqrt();
        for solid in solids {
            for step in steps {
                let c1 = c0 + step;
                for dc in units {
                    let derived = solid.step_stress_tangent(c0, c1, 1e-3, dc);
                    let differences = solid.step_stress_tangent_by_differences(c0, c1, 1e-3, dc);
                    let error = size(derived - differences);
                    assert!(
                        error <= 1e-5 * size(derived).max(mu),
                        "step {step}, dC {dc}: derived {derived}, differences {differences}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod damage_tests {
    use super::*;

    /// One particle in uniaxial strain under a ramp, its damage rising by a
    /// given schedule (any `d1 >= d0` in `[0, 1]`: the identity holds for
    /// every one, converged or not). Each step closes the ledger: the
    /// stored energy's change plus the fracture work equals the stress's
    /// work, `1/2 S : dC`, to round-off; the fracture work is never negative.
    #[test]
    fn a_damaged_particle_books_its_fracture_work_exactly() {
        let (lambda, mu) = (2.0e6, 1.3e6);
        let mut solid = Elastic::corotated(lambda, mu)
            .with_damage(0.0)
            .expect("the corotated law takes damage");
        let steps = 400;
        let strain = |k: usize| 0.04 * k as f64 / steps as f64;
        let f_at = |k: usize| DMat2::from_diagonal(DVec2::new(1.0 + strain(k), 1.0));
        let damage_at = |k: usize| (k as f64 / steps as f64).powi(2);
        let mut worst = 0.0f64;
        for k in 0..steps {
            let (f0, f1) = (f_at(k), f_at(k + 1));
            let (c0, c1) = (f0.transpose() * f0, f1.transpose() * f1);
            let (d0, d1) = (damage_at(k), damage_at(k + 1));
            let stepping = Elastic {
                damage: Some(Damage { d0, d1 }),
                ..solid
            };
            let s = stepping.step_stress(c0, c1, 1.0);
            let dc = c1 - c0;
            let work = 0.5 * (s.x_axis.dot(dc.x_axis) + s.y_axis.dot(dc.y_axis));
            let stored0 = Elastic {
                damage: Some(Damage { d0, d1: d0 }),
                ..solid
            }
            .energy(f0);
            let fracture = stepping
                .damage
                .expect("damaged")
                .fracture_work(solid.degradable_energy(f0), solid.degradable_energy(f1));
            assert!(fracture >= 0.0, "step {k}: {fracture}");
            solid = Elastic {
                damage: Some(Damage { d0: d1, d1 }),
                ..solid
            };
            let stored1 = solid.energy(f1);
            let defect = (stored1 - stored0) + fracture - work;
            // The energies' scale, and the law's own round-off near the
            // identity, `mu |F - I|` (its stress level): measured, the same
            // defect of 6.4e-14 J/m^3 at the first step with and without the
            // damage, where the stored energy is 0.023.
            let scale = stored1.abs() + stored0.abs() + fracture + mu * strain(k + 1);
            worst = worst.max(defect.abs() / scale);
        }
        assert!(
            worst <= 1e-12,
            "the ledger's largest defect over its scale: {worst:e}"
        );
    }

    /// A fully broken particle (`d = 1`) carries no stress in expansion and
    /// shear, and keeps the law's volume stress in compression
    /// (`phase_field::corotated_compression_second_pk`): crushed, it pushes
    /// back as intact matter's volume term does, and its stored energy's
    /// change equals the stress's work, `1/2 S : dC`, exactly (to round-off)
    /// over a compression ramp, with no fracture work (`d` does not change).
    #[test]
    fn a_broken_particle_resists_compression_only() {
        let (lambda, mu) = (2.0e6, 1.3e6);
        let broken = Elastic {
            damage: Some(Damage { d0: 1.0, d1: 1.0 }),
            ..Elastic::corotated(lambda, mu)
        };
        // Stretched and sheared: no stress at all.
        let f = DMat2::from_cols(DVec2::new(1.08, 0.03), DVec2::new(0.05, 1.02));
        let (c0, c1) = (DMat2::IDENTITY, f.transpose() * f);
        assert_eq!(broken.step_stress(c0, c1, 0.01), DMat2::ZERO);
        assert_eq!(broken.energy(f), 0.0);
        // Crushed: the volume stress pushes back, and the ledger closes.
        let steps = 200;
        let f_at =
            |k: usize| DMat2::from_diagonal(DVec2::splat(1.0 - 0.2 * k as f64 / steps as f64));
        let mut worst = 0.0f64;
        for k in 0..steps {
            let (f0, f1) = (f_at(k), f_at(k + 1));
            let (c0, c1) = (f0.transpose() * f0, f1.transpose() * f1);
            let s = broken.step_stress(c0, c1, 0.01);
            let dc = c1 - c0;
            let work = 0.5 * (s.x_axis.dot(dc.x_axis) + s.y_axis.dot(dc.y_axis));
            let change = broken.energy(f1) - broken.energy(f0);
            let scale = broken.energy(f1) + lambda * 1e-3;
            worst = worst.max((change - work).abs() / scale);
            if k > 0 {
                // Compressive: the stress opposes the crushing (`S : dC < 0`
                // means energy stored).
                assert!(work > 0.0, "step {k}: work {work:e}");
            }
        }
        assert!(
            worst <= 1e-12,
            "the ledger's largest defect over its scale: {worst:e}"
        );
        assert!(broken.energy(f_at(steps)) > 0.0);
    }

    /// A degrading particle's derived tangent (`omega_bar` times the law's
    /// plus `1 - omega_bar` times the compression part's) against central
    /// differences of its step stress: partly and fully broken, in
    /// compression and in expansion, away from the switch at `J = 1`.
    #[test]
    fn the_degrading_tangent_matches_its_differences() {
        let solid = Elastic::corotated(2.0e6, 1.3e6);
        let size = |m: DMat2| m.x_axis.length() + m.y_axis.length();
        let dc = DMat2::from_cols(DVec2::new(1.0, 0.3), DVec2::new(0.3, -0.5));
        let crushed = (
            DMat2::from_cols(DVec2::new(0.93, 0.01), DVec2::new(-0.02, 0.95)),
            DMat2::from_cols(DVec2::new(0.9, 0.02), DVec2::new(-0.01, 0.92)),
        );
        let stretched = (
            DMat2::from_cols(DVec2::new(1.02, 0.01), DVec2::new(-0.03, 0.99)),
            DMat2::from_cols(DVec2::new(1.05, 0.02), DVec2::new(-0.01, 0.97)),
        );
        for (d0, d1) in [(0.2, 0.45), (1.0, 1.0)] {
            for (f0, f1) in [crushed, stretched] {
                let stepping = Elastic {
                    damage: Some(Damage { d0, d1 }),
                    ..solid
                };
                let (c0, c1) = (f0.transpose() * f0, f1.transpose() * f1);
                let derived = stepping.step_stress_tangent(c0, c1, 1.0, dc);
                let differenced = stepping.step_stress_tangent_by_differences(c0, c1, 1.0, dc);
                let scale = size(differenced).max(size(solid.step_stress_tangent(c0, c1, 1.0, dc)));
                assert!(
                    size(derived - differenced) <= 1e-6 * scale,
                    "d {d0} {d1}: {derived:?} against {differenced:?}"
                );
            }
        }
    }

    /// An intact particle (`d = 0`) steps bit for bit as without damage.
    #[test]
    fn an_intact_particle_steps_as_without_damage() {
        let plain = Elastic::corotated(2.0e6, 1.3e6);
        let intact = plain.with_damage(0.0).expect("corotated");
        let f0 = DMat2::from_cols(DVec2::new(1.02, 0.01), DVec2::new(-0.03, 0.99));
        let f1 = DMat2::from_cols(DVec2::new(1.05, 0.02), DVec2::new(-0.01, 0.97));
        let (c0, c1) = (f0.transpose() * f0, f1.transpose() * f1);
        let dc = DMat2::from_cols(DVec2::new(1.0, 0.3), DVec2::new(0.3, -0.5));
        assert_eq!(
            plain.step_stress(c0, c1, 0.01),
            intact.step_stress(c0, c1, 0.01)
        );
        assert_eq!(
            plain.step_stress_tangent(c0, c1, 0.01, dc),
            intact.step_stress_tangent(c0, c1, 0.01, dc)
        );
        assert_eq!(plain.energy(f1), intact.energy(f1));
    }

    /// Damage only on the corotated law, and only in `[0, 1]`.
    #[test]
    fn damage_refuses_another_law() {
        assert!(Elastic::isochoric(1.0, 1.0).with_damage(0.0).is_err());
        assert!(Elastic::corotated(1.0, 1.0).with_damage(1.5).is_err());
    }
}
