use glam::Vec2;

use crate::fields::Field;
use crate::particle::Particles;

/// Archimedes buoyancy -- lighter particles rise, heavier particles sink.
///
/// Applies `Δv = −gravity · (fluid_density / particle.density) · dt` per particle.
/// The solver already applies gravity (−g) to all particles; this field adds +g·(ρ_fluid/ρ)
/// so the net acceleration on the particle is `g·(ρ_fluid/ρ − 1)`:
///   - ρ_particle < ρ_fluid: net upward (floats)
///   - ρ_particle = ρ_fluid: zero net (neutrally buoyant, hovers)
///   - ρ_particle > ρ_fluid: net downward but weaker than free-fall (sinks slower)
///
/// `gravity` should match `SimConfig::gravity` exactly.
///
/// Scope: the surrounding fluid is not simulated. If it is, buoyancy already
/// comes from its pressure, and this field would count it twice.
///
/// Missing physics, declared: the added mass of the fluid the particle drags
/// along. For a small sphere the Maxey-Riley equation with the Auton added-mass
/// correction (Farazmand & Haller 2015, arXiv:1310.2450, eqs. 1 and 3) gives
/// the gravity-plus-buoyancy acceleration `(1 - 3R/2) g` with
/// `R = 2 rho_f / (rho_f + 2 rho_p)`: finite as `rho_p -> 0` (a bubble rises at
/// `2g`). Without it the acceleration here grows as `rho_f / rho_p` without
/// bound, which is why `min_density` exists: a floor against division by zero,
/// not physics. The engine's particles are extruded columns rather than
/// spheres, so the sphere's coefficient does not carry over unchanged.
///
/// # IRL calibration
/// For water (ρ₀ = 1000 kg/m³), the ratio `ρ_fluid/ρ` this field applies:
/// - Wood (ρ ≈ 600 kg/m³): ρ_fluid/ρ ≈ 1.67, floats ~60% submerged
/// - Steel (ρ ≈ 7800 kg/m³): ρ_fluid/ρ ≈ 0.13, sinks
/// - Ice (ρ ≈ 917 kg/m³): ρ_fluid/ρ ≈ 1.09, floats ~8% above the surface
///
/// In grid units, set `fluid_density` to match your fluid material's `rest_density`.
#[derive(Debug, Clone, Copy)]
pub struct BuoyancyField {
    /// Reference fluid density -- typically the `rest_density` of the surrounding fluid material.
    pub fluid_density: f32,
    /// Gravitational direction and magnitude -- should match `SimConfig::gravity`.
    pub gravity: Vec2,
    /// Density floor against division by zero for near-vacuum particles (see
    /// the type's doc: a guard, not physics).
    pub min_density: f32,
}

impl BuoyancyField {
    pub const fn new(fluid_density: f32, gravity: Vec2) -> Self {
        Self {
            fluid_density,
            gravity,
            min_density: 1.0e-4,
        }
    }

    /// For a fluid sim: `fluid_density` is your water/mud material's `rest_density`,
    /// `gravity` matches `SimConfig::gravity`.
    pub fn for_fluid(fluid_density: f32, gravity: Vec2) -> Self {
        Self::new(fluid_density, gravity)
    }
}

impl Field for BuoyancyField {
    fn acceleration(&self, particles: &Particles, i: usize) -> Vec2 {
        let rho = particles.density[i].max(self.min_density);
        -self.gravity * (self.fluid_density / rho)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fields::EARTH_GRAVITY_M_S2;
    use crate::particle::Particle;

    fn particle_with_density(rho: f32) -> Particles {
        let mut p = Particle::zeroed();
        p.density = rho;
        Particles::from(vec![p])
    }

    /// Net acceleration (solver gravity + this field) for a particle of density `rho`,
    /// per the field's doc comment: g·(ρ_fluid/ρ − 1).
    fn net_with_gravity(field: &BuoyancyField, gravity: Vec2, rho: f32) -> Vec2 {
        let soa = particle_with_density(rho);
        gravity + field.acceleration(&soa, 0)
    }

    #[test]
    fn lighter_than_fluid_floats_up() {
        let gravity = Vec2::new(0.0, -EARTH_GRAVITY_M_S2);
        let field = BuoyancyField::new(1000.0, gravity); // water
        let net = net_with_gravity(&field, gravity, 600.0); // wood
        assert!(net.y > 0.0, "wood in water must net upward: {net:?}");
    }

    #[test]
    fn denser_than_fluid_sinks_slower_than_free_fall() {
        let gravity = Vec2::new(0.0, -EARTH_GRAVITY_M_S2);
        let field = BuoyancyField::new(1000.0, gravity); // water
        let net = net_with_gravity(&field, gravity, 7800.0); // steel
        assert!(
            net.y < 0.0,
            "steel in water must still net downward: {net:?}"
        );
        assert!(
            net.y > gravity.y,
            "steel must sink slower than free fall: net={:.3} free_fall={:.3}",
            net.y,
            gravity.y
        );
    }

    #[test]
    fn matching_density_hovers() {
        let gravity = Vec2::new(0.0, -EARTH_GRAVITY_M_S2);
        let field = BuoyancyField::new(1000.0, gravity);
        let net = net_with_gravity(&field, gravity, 1000.0);
        assert!(
            net.length() < 1e-4,
            "neutrally buoyant particle must have ~zero net acceleration: {net:?}"
        );
    }
}
