use glam::{Mat2, Vec2};

use crate::materials::svd::svd2;
use crate::materials::utils::{MIN_J, elastic_wave_dt, lame_from_young, polar_decomposition_2d};
use crate::materials::{ConstitutiveModel, MaterialModel, MaterialParams};
use crate::particle::{Particle, Particles};

/// Granular-fluid mixture: Tait EOS bulk pressure + corotated elastic deviatoric + SVD plasticity.
///
/// Constitutive law (Dunatunga & Kamrin 2015, §3):
///   τ = τ_EOS + τ_corotated_dev
///   τ_EOS  = −k·((ρ/ρ₀)^γ − 1)·I                 — weakly-compressible fluid bulk (Tait EOS)
///   τ_dev  = 2µ·h·dev[(F−R)·Fᵀ] + λ·h·(J−1)·J·I  — corotated elastic (shape-restoring + vol)
///
/// Plasticity: SVD clamp on F singular values (Stomakhin 2013 §4 — identical to StomakhinMaterial).
///   Jp accumulates plastic volume change. h = exp(ξ·(1−Jp)) hardens on compression.
///
/// This differs from:
///   - `BinghamFluidMaterial` (purely fluid, no elastic restoring force)
///   - `DruckerPragerMaterial` (no EOS pressure, rate-independent DP)
///   - `StomakhinMaterial` (no EOS, purely elastic+plastic)
///
/// Use for: wet terrain substrates, wet granular flows, biological cell matrices.
/// Ref: Kamrin 2015 granular-fluid; SoftZoo's own mud material (`mud.py`) independently
/// confirms the same fluid-EOS + corotated blend CONCEPT -- but its own specific
/// parameters (a single fixed set, linear not Tait EOS, θ_c=0.025) do NOT match this
/// file's three presets below; see each preset's own honest-disclosure doc comment.
#[derive(Debug, Clone, Copy)]
pub struct GranularFluidMaterial {
    /// Elastic shear modulus µ — corotated deviatoric stiffness.
    pub mu: f32,
    /// Elastic first Lamé λ — volumetric elastic contribution.
    pub lambda: f32,
    /// Rest density ρ₀. EOS pressure is zero when ρ = ρ₀.
    pub rest_density: f32,
    /// EOS bulk stiffness k. Tait EOS: p = k·((ρ/ρ₀)^γ − 1).
    pub eos_stiffness: f32,
    /// EOS exponent γ. 7 for near-incompressible; 1–3 for compressible granular flow.
    pub eos_power: f32,
    /// Hardening exponent ξ. h = exp(ξ·(1−Jp)). 0 = perfect plasticity.
    pub hardening_exponent: f32,
    /// Compression limit θ_c — singular values clamped at (1−θ_c).
    pub compression_limit: f32,
    /// Stretch limit θ_s — singular values clamped at (1+θ_s).
    pub stretch_limit: f32,
    /// Jp lower bound — prevents h from exploding under sustained compression.
    pub min_plastic_jacobian: f32,
    /// Jp upper bound — limits plastic volume expansion.
    pub max_plastic_jacobian: f32,
    /// EOS pressure floor. 0.0 = no tensile (stable free surface).
    pub pressure_floor: f32,
}

impl GranularFluidMaterial {
    /// Raw field constructor, for consistency with every other material struct
    /// in this crate (`sand.rs`/`fluid.rs`/`snow.rs`/etc. all have a `::new()`
    /// — this was the sole exception). Takes the physically-meaningful
    /// parameters directly; the remaining numerical-stability fields default
    /// to the same values the `saturated_loam` preset already uses (eos_power
    /// 7.0 = standard near-incompressible Tait EOS, pressure_floor 0.0 = no
    /// tensile). For a ready-made preset, prefer `saturated_loam`/
    /// `consolidated_clay`/`cytoplasmic` instead.
    pub fn new(
        lambda: f32,
        mu: f32,
        rest_density: f32,
        eos_stiffness: f32,
        hardening_exponent: f32,
        compression_limit: f32,
    ) -> Self {
        Self {
            mu,
            lambda,
            rest_density,
            eos_stiffness,
            eos_power: 7.0,
            hardening_exponent,
            compression_limit,
            stretch_limit: 0.01,
            min_plastic_jacobian: 0.2,
            max_plastic_jacobian: 3.0,
            pressure_floor: 0.0,
        }
    }

    /// Saturated loam: eos_stiffness=200, ξ=5, θ_c=0.4 — yields easily, flows under load.
    ///
    /// HONEST DISCLOSURE (audit): the constitutive LAW above (Tait EOS +
    /// corotated elastic + Stomakhin SVD plasticity) is real and cited. These specific
    /// shape-parameter VALUES (eos_stiffness, hardening_exponent, compression_limit,
    /// stretch_limit, plastic-Jacobian bounds, rest_density) are NOT — checked directly
    /// against SoftZoo's own mud material (`mud.py`, the file this module's top doc
    /// pointed to) and they don't trace to it: SoftZoo uses one fixed parameter set
    /// (not three material variants), a different (linear, not Tait power-law) EOS
    /// form, and its compression limit (θ_c=0.025) is off by ~12-24x from this preset's
    /// 0.4. They also don't trace to Dunatunga & Kamrin 2015 (a granular-only paper,
    /// no mud/fluid blend or these numbers). This preset's real-world name ("saturated
    /// loam") is illustrative/hand-tuned, not a measured real-loam value -- same
    /// honesty standard as `FORAGING_RECOVERY_RATE` elsewhere in this codebase: the
    /// mechanism is real, this specific calibration is not yet, and shouldn't be
    /// presented as if it were. Needs a real geotechnical/soil-mechanics source before
    /// any claim of "this is real loam" would be honest.
    ///
    /// BUG FIXED (found via `soil_horizons.rs`): this preset used
    /// `eos_power=7.0`, the near-incompressible WATER value -- directly contradicting
    /// `eos_power`'s own field doc ("7 for near-incompressible; 1-3 for compressible
    /// granular flow") for a preset whose `compression_limit=0.4` explicitly allows 40%
    /// compression. A power-7 EOS evaluated at real gravity-settling compression levels
    /// produces enormous pressure (measured: ~750 against `eos_stiffness=200` at just
    /// 20% compression), driving violent particle separation. That separation is real
    /// dilation, which (see `update_particle`'s own hardening-scale clamp, fixed
    /// alongside this) drove `hardening_scale` to its floor, weakening the material's
    /// OWN restoring stiffness further -- a genuine, unbounded positive-feedback
    /// (dilate -> weaken -> dilate more), never previously caught because the only
    /// existing test asserted `J>0`, not settling. Fixed to `eos_power=2.0` (within the
    /// field's own documented granular-flow range) -- verified via an isolated
    /// gravity-settling repro: `max_speed` now decays 39->0.9 over 400 steps instead of
    /// oscillating at 80-140 indefinitely.
    pub fn saturated_loam(young_modulus: f32, poisson_ratio: f32) -> Self {
        let (lambda, mu) = lame_from_young(young_modulus, poisson_ratio);
        Self {
            mu,
            lambda,
            rest_density: 1.0,
            eos_stiffness: 200.0,
            eos_power: 2.0,
            hardening_exponent: 5.0,
            compression_limit: 0.4,
            stretch_limit: 0.01,
            min_plastic_jacobian: 0.2,
            max_plastic_jacobian: 3.0,
            pressure_floor: 0.0,
        }
    }

    /// Consolidated clay: eos_stiffness=500, ξ=3, θ_c=0.3 — higher stiffness, slower creep.
    ///
    /// Same honest disclosure as `saturated_loam` above: real cited law, hand-tuned
    /// (not measured) shape parameters -- not yet verified against real consolidated-
    /// clay geotechnical data.
    ///
    /// Same real fix as `saturated_loam`: `eos_power` 7.0->2.0, same
    /// near-incompressible/granular-flow mismatch, same measured instability.
    pub fn consolidated_clay(young_modulus: f32, poisson_ratio: f32) -> Self {
        let (lambda, mu) = lame_from_young(young_modulus, poisson_ratio);
        Self {
            mu,
            lambda,
            rest_density: 1.2,
            eos_stiffness: 500.0,
            eos_power: 2.0,
            hardening_exponent: 3.0,
            compression_limit: 0.3,
            stretch_limit: 0.01,
            min_plastic_jacobian: 0.3,
            max_plastic_jacobian: 2.5,
            pressure_floor: 0.0,
        }
    }

    /// Cytoplasmic matrix: eos_stiffness=50, ξ=1, large yield surface.
    /// Use for biological cell interiors and soft tissue matrices.
    ///
    /// Same honest disclosure as `saturated_loam` above: real cited law, hand-tuned
    /// (not measured) shape parameters -- not yet verified against real cytoplasm
    /// rheology literature.
    ///
    /// Same real fix as `saturated_loam`: `eos_power` 7.0->2.0. This
    /// preset's low `eos_stiffness=50` made it the least severely affected of the
    /// three (the hardening-floor fix alone already gave it an if slow, settling
    /// trend), but the same near-incompressible/granular-flow mismatch applied here
    /// too, so fixed for consistency and real margin.
    pub fn cytoplasmic(young_modulus: f32, poisson_ratio: f32) -> Self {
        let (lambda, mu) = lame_from_young(young_modulus, poisson_ratio);
        Self {
            mu,
            lambda,
            rest_density: 1.0,
            eos_stiffness: 50.0,
            eos_power: 2.0,
            hardening_exponent: 1.0,
            compression_limit: 0.6,
            stretch_limit: 0.05,
            min_plastic_jacobian: 0.1,
            max_plastic_jacobian: 5.0,
            pressure_floor: 0.0,
        }
    }
}

impl MaterialModel for GranularFluidMaterial {
    fn constitutive_model(&self) -> ConstitutiveModel {
        ConstitutiveModel::GranularFluid
    }

    fn init_particle(&self, particle: &mut Particle) {
        particle.plastic_volume_ratio = 1.0;
        particle.hardening_scale = 1.0;
    }

    fn kirchhoff_stress(&self, particles: &Particles, i: usize) -> Mat2 {
        let f = particles.deformation_gradient[i];
        let j = f.determinant().max(MIN_J);

        let density = (self.rest_density / j).max(1.0e-6);
        let ratio = (density / self.rest_density.max(1.0e-6)).max(1.0e-6);
        let pressure =
            (self.eos_stiffness * (ratio.powf(self.eos_power) - 1.0)).max(self.pressure_floor);

        let h = particles.hardening_scale[i];
        let r = polar_decomposition_2d(f);
        let mu_eff = self.mu * h;
        let coro = 2.0 * mu_eff * (f - r) * f.transpose();
        let tr = coro.x_axis.x + coro.y_axis.y;
        let dev_coro = coro - Mat2::from_diagonal(Vec2::splat(tr * 0.5));

        let lam_vol = self.lambda * h * (j - 1.0) * j * Mat2::IDENTITY;

        Mat2::from_diagonal(Vec2::splat(-pressure)) + dev_coro + lam_vol
    }

    fn stress_volume(&self, particles: &Particles, i: usize) -> f32 {
        particles.volume[i].max(1.0e-6)
    }

    fn update_particle(&self, particles: &mut Particles, i: usize, dt: f32) {
        let f_trial = (Mat2::IDENTITY + dt * particles.velocity_gradient[i])
            * particles.deformation_gradient[i];

        if self.compression_limit > 0.0 || self.stretch_limit > 0.0 {
            let (u, sigma, vt) = svd2(f_trial);
            let sigma_c = Vec2::new(
                sigma
                    .x
                    .clamp(1.0 - self.compression_limit, 1.0 + self.stretch_limit),
                sigma
                    .y
                    .clamp(1.0 - self.compression_limit, 1.0 + self.stretch_limit),
            );
            let jp_new = particles.plastic_volume_ratio[i] * (sigma.x * sigma.y)
                / (sigma_c.x * sigma_c.y).max(1.0e-10);
            particles.plastic_volume_ratio[i] =
                jp_new.clamp(self.min_plastic_jacobian, self.max_plastic_jacobian);
            // BUG FIXED: floor was 0.1, not 1.0. `h` scales BOTH the
            // deviatoric (`mu_eff`) and volumetric (`lam_vol`) elastic terms in
            // `kirchhoff_stress` -- under real net dilation (Jp>1, e.g. gravity-driven
            // shear at a free surface), this formula SOFTENS the material (h<1), which
            // is a genuine, unbounded positive feedback: soften -> weaker restoring
            // force -> more dilation -> soften further, with nothing to stop it short
            // of the clamp floor. Unlike the compression side (Jp<1, h>1, hardening --
            // a self-STABILIZING effect: resists further compression), there is
            // no physical mechanism here that should let dilation make the material
            // weaker than its own baseline (h=1) stiffness. Clamping the floor to 1.0
            // preserves the intended compression-hardening behavior (h up to
            // 7.0) while removing the runaway: dilation now floors out at baseline
            // stiffness instead of collapsing toward zero resistance.
            particles.hardening_scale[i] = (self.hardening_exponent
                * (1.0 - particles.plastic_volume_ratio[i]))
                .exp()
                .clamp(1.0, 7.0);
            particles.deformation_gradient[i] = u * Mat2::from_diagonal(sigma_c) * vt;
        } else {
            particles.deformation_gradient[i] = f_trial;
        }

        let j = particles.deformation_gradient[i].determinant().max(MIN_J);
        let v = (particles.initial_volume[i] * j).max(1.0e-6);
        particles.volume[i] = v;
        particles.density[i] = particles.mass[i] / v;
    }

    fn params(&self) -> MaterialParams {
        MaterialParams {
            model: ConstitutiveModel::GranularFluid as u32,
            mu: self.mu,
            lambda: self.lambda,
            rest_density: self.rest_density,
            eos_stiffness: self.eos_stiffness,
            eos_power: self.eos_power,
            hardening_exponent: self.hardening_exponent,
            compression_limit: self.compression_limit,
            stretch_limit: self.stretch_limit,
            volume_ratio_min: self.min_plastic_jacobian,
            volume_ratio_max: self.max_plastic_jacobian,
            pressure_floor: self.pressure_floor,
            ..Default::default()
        }
    }

    fn timestep_bound(
        &self,
        density: f32,
        hardening_scale: f32,
        cell_width: f32,
        material_cfl: f32,
        _viscous_cfl: f32,
    ) -> f32 {
        elastic_wave_dt(
            self.lambda,
            self.mu,
            hardening_scale,
            density,
            MIN_J,
            cell_width,
            material_cfl,
        )
    }

    fn needs_density_recompute(&self) -> bool {
        false
    }
}
