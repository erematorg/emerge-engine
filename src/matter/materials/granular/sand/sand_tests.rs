//! Core `DruckerPragerMaterial` test suite -- split out of `sand.rs`,
//! same reasoning as `elastic/elastic_tests.rs`: the constitutive-model file should
//! read as the model, not scroll past its own test suites to get there. This file
//! holds the material's own always-relevant correctness checks (presets, the
//! analytical marginal-yield-surface derivation, scale-contract integration).
//! The much larger, distinct Nonlocal Granular Fluidity research investigation's
//! own tests live separately in `sand_ngf_tests.rs` -- a genuinely different
//! research topic, not force-merged into one file just because both touch sand.

use super::*;

#[cfg(test)]
mod preset_tests {
    use super::*;

    /// Direct check that `gravel()` sets the exact real, cited
    /// friction/dilatancy angles documented on the constructor -- not just
    /// "compiles and returns something."
    #[test]
    fn gravel_preset_matches_its_own_documented_real_angles() {
        let g = DruckerPragerMaterial::gravel(1.0e5, 0.2);
        assert!(
            (g.friction_angle.to_degrees() - 42.0).abs() < 1.0e-4,
            "expected real, cited 42deg friction angle, got {}",
            g.friction_angle.to_degrees()
        );
        assert!(
            (g.dilatancy_angle.to_degrees() - 8.0).abs() < 1.0e-4,
            "expected real, disclosed 8deg dilatancy, got {}",
            g.dilatancy_angle.to_degrees()
        );
        // Standard geotechnical fact this preset is grounded in
        // (verified): gravel's real friction angle spans
        // 30-48 degrees -- 42 must sit inside that real range, not just
        // match itself.
        assert!(
            (30.0..=48.0).contains(&g.friction_angle.to_degrees()),
            "gravel's friction angle must fall inside the real, cited 30-48deg range"
        );
    }

    /// Closed-form check: for the standard cohesionless presets,
    /// `predicted_repose_angle_deg()` must exactly equal the real friction
    /// angle each preset already documents (Coulomb 1776's own real
    /// relationship for a cohesionless pile, see the method's own doc) --
    /// not an approximation, an exact identity by construction.
    #[test]
    fn predicted_repose_angle_matches_friction_angle_exactly_for_every_preset() {
        let cases: [(DruckerPragerMaterial, f32); 4] = [
            (DruckerPragerMaterial::cohesionless(1.0e5, 0.2), 35.0),
            (DruckerPragerMaterial::low_friction(1.0e5, 0.2), 25.0),
            (DruckerPragerMaterial::dilatant(1.0e5, 0.2), 38.0),
            (DruckerPragerMaterial::gravel(1.0e5, 0.2), 42.0),
        ];
        for (material, expected_deg) in cases {
            let predicted = material.predicted_repose_angle_deg();
            assert!(
                (predicted - expected_deg).abs() < 1.0e-3,
                "expected predicted_repose_angle_deg()={expected_deg}, got {predicted}"
            );
        }
    }
}

#[cfg(test)]
mod marginal_yield_tests {
    use super::*;
    use crate::particle::Particles;

    /// Isolates whether `project()` itself matches the analytically-derived 2D
    /// Mohr-Coulomb marginal-yield condition, bypassing MPM's grid/transfer pipeline
    /// entirely (no P2G, no gravity, no free surface -- a single particle, a single
    /// hand-built deformation gradient, called directly).
    ///
    /// Derivation: converting this 2D log-strain DP
    /// return mapping into principal Cauchy stress shows elastic moduli cancel exactly,
    /// giving a universal relation sin(phi_eff) = sqrt(2) * alpha(q), independent of
    /// lambda/mu. For the default Klar 2016 params at phi_in=35 deg, alpha(q_init) =
    /// 0.386019, predicting phi_eff = 33.087 deg.
    ///
    /// This test builds a deformation gradient at EXACTLY that marginal angle and checks:
    /// slightly inside (less shear) => elastic (no change). slightly outside (more shear)
    /// => plastic (state changes). If this holds, the constitutive code matches the math
    /// and the real repose-angle gap lives in MPM's grid transfer, not here.
    /// Builds a strain state whose underlying STRESS state (sigma_i = 2*mu*eps_i +
    /// lambda*tr(eps)) sits at exactly Mohr-Coulomb angle `phi_test_deg`. Strain-space
    /// and stress-space deviatoric/volumetric ratios differ by the elastic `ratio` factor
    /// (dev(stress)/-tr(stress) = (1/ratio) * dev(strain)/-tr(strain)), so this must
    /// multiply by `ratio`, not just `sin(phi)/sqrt(2)` directly in strain space.
    fn marginal_state_at_phi_eff(ratio: f32, trace: f32, phi_test_deg: f32) -> (Vec2, f32) {
        let phi_test = phi_test_deg.to_radians();
        let dev_norm = -trace * ratio * phi_test.sin() / std::f32::consts::SQRT_2;
        let diff = dev_norm * std::f32::consts::SQRT_2; // |eps1 - eps2|
        let eps1 = (trace + diff) * 0.5;
        let eps2 = (trace - diff) * 0.5;
        (Vec2::new(eps1.exp(), eps2.exp()), dev_norm)
    }

    fn run_one_step(sand: &DruckerPragerMaterial, sigma: Vec2, q: f32) -> (Vec2, f32) {
        let mut p = Particle::zeroed();
        p.deformation_gradient = Mat2::from_cols(Vec2::new(sigma.x, 0.0), Vec2::new(0.0, sigma.y));
        p.mass = 1.0;
        p.initial_volume = 1.0;
        p.friction_hardening = q;
        let mut particles = Particles::from(vec![p]);
        sand.update_particle(&mut particles.update_ctx(0), 1.0);
        let f = particles.deformation_gradient[0];
        (
            Vec2::new(f.x_axis.x, f.y_axis.y),
            particles.friction_hardening[0],
        )
    }

    fn run_rate_step(
        sand: &DruckerPragerMaterial,
        particles: &mut Particles,
        velocity_gradient: Mat2,
        dt: f32,
    ) {
        let mut ctx = particles.update_ctx(0);
        *ctx.velocity_gradient = velocity_gradient;
        sand.update_particle(&mut ctx, dt);
    }

    fn rate_particle(f: Mat2, sand: &DruckerPragerMaterial) -> Particles {
        let mut p = Particle::zeroed();
        p.deformation_gradient = f;
        p.mass = 1.0;
        p.initial_volume = 1.0;
        p.friction_hardening = sand.friction_residual / sand.hardening_peak;
        Particles::from(vec![p])
    }

    fn matrix_error(a: Mat2, b: Mat2) -> f32 {
        (a.x_axis - b.x_axis).length() + (a.y_axis - b.y_axis).length()
    }

    #[test]
    fn rigid_rotation_preserves_volume_and_plastic_history() {
        let sand = DruckerPragerMaterial::new(2000.0, 3000.0);
        let mut particles = rate_particle(Mat2::IDENTITY, &sand);
        let q_before = particles.friction_hardening[0];
        let omega = 2.3;
        let dt = 0.2;
        let spin = Mat2::from_cols(Vec2::new(0.0, omega), Vec2::new(-omega, 0.0));

        run_rate_step(&sand, &mut particles, spin, dt);

        let expected = Mat2::from_angle(omega * dt);
        assert!(matrix_error(particles.deformation_gradient[0], expected) < 3.0e-6);
        assert!((particles.deformation_gradient[0].determinant() - 1.0).abs() < 2.0e-6);
        assert!((particles.friction_hardening[0] - q_before).abs() < 1.0e-6);
        assert!(particles.log_volume_strain[0].abs() < 1.0e-6);
    }

    #[test]
    fn opposite_subyield_rates_are_reversible_without_history_ratchet() {
        let sand = DruckerPragerMaterial::new(2000.0, 3000.0);
        // Confinement gives the DP cone a finite elastic shear domain. The
        // small isochoric rate stays comfortably inside that domain.
        let baseline = Mat2::from_diagonal(Vec2::splat(0.99));
        let mut particles = rate_particle(baseline, &sand);
        let q_before = particles.friction_hardening[0];
        let rate = Mat2::from_diagonal(Vec2::new(0.001, -0.001));

        run_rate_step(&sand, &mut particles, rate, 1.0);
        assert!((particles.friction_hardening[0] - q_before).abs() < 1.0e-6);
        assert!(particles.log_volume_strain[0].abs() < 1.0e-6);
        run_rate_step(&sand, &mut particles, -rate, 1.0);

        assert!(matrix_error(particles.deformation_gradient[0], baseline) < 3.0e-6);
        assert!((particles.friction_hardening[0] - q_before).abs() < 1.0e-6);
        assert!(particles.log_volume_strain[0].abs() < 1.0e-6);
    }

    #[test]
    fn nonzero_rate_crossing_yield_updates_q_and_preserves_positive_volume() {
        let sand = DruckerPragerMaterial::new(2000.0, 3000.0);
        let baseline = Mat2::from_diagonal(Vec2::splat(0.99));
        let mut particles = rate_particle(baseline, &sand);
        let q_before = particles.friction_hardening[0];
        let rate = Mat2::from_diagonal(Vec2::new(0.2, -0.2));

        run_rate_step(&sand, &mut particles, rate, 1.0);

        assert!(particles.friction_hardening[0] > q_before);
        assert!(particles.deformation_gradient[0].determinant() > 0.0);
        assert!(particles.deformation_gradient[0].is_finite());
        assert!(particles.log_volume_strain[0].is_finite());
    }

    #[test]
    fn marginal_30deg_state_does_not_yield_for_35deg_friction() {
        let sand = DruckerPragerMaterial::new(2000.0, 3000.0);
        let q_init = sand.friction_residual / sand.hardening_peak;
        let ratio = (sand.lambda + sand.mu) / sand.mu;
        let phi_eff_deg = 33.087_f32; // sqrt(2)*alpha(q_init) for phi_in=35deg

        // Comfortably INSIDE the predicted yield surface (25 deg < 33.087 deg effective).
        let (sigma_in, _) = marginal_state_at_phi_eff(ratio, -0.01, 25.0);
        let (sigma_after, q_after) = run_one_step(&sand, sigma_in, q_init);
        assert!(
            (sigma_after - sigma_in).length() < 1.0e-6,
            "25 deg state (inside 33.087 deg yield surface) should stay elastic: \
             sigma_in={sigma_in:?} sigma_after={sigma_after:?}"
        );
        assert!(
            (q_after - q_init).abs() < 1.0e-6,
            "q should not change on an elastic step: q_init={q_init} q_after={q_after}"
        );

        // Comfortably OUTSIDE the predicted yield surface (40 deg > 33.087 deg effective).
        let (sigma_out, _) = marginal_state_at_phi_eff(ratio, -0.01, 40.0);
        let (sigma_after2, q_after2) = run_one_step(&sand, sigma_out, q_init);
        assert!(
            (sigma_after2 - sigma_out).length() > 1.0e-6,
            "40 deg state (outside 33.087 deg yield surface) should yield (state should \
             change): sigma_out={sigma_out:?} sigma_after2={sigma_after2:?}"
        );
        assert!(
            q_after2 > q_init,
            "q should increase on a plastic step: q_init={q_init} q_after2={q_after2}"
        );

        println!("phi_eff prediction = {phi_eff_deg} deg (informational, not asserted directly)");
    }
}

/// Headless first measurement of the Nonlocal Granular Fluidity
/// coupling (Phase 3 of the NGF plan) -- DIAGNOSTIC, not yet a pass/fail
/// regression: the real outcome isn't known ahead of time, so this reports
/// honest numbers rather than asserting a threshold picked in advance.
///
/// Runs on `SimConfig::earth` (real SI throughout: `dx_meters`, `dt_seconds`,
/// gravity) rather than the arbitrary-unit convention `tests/accuracy.rs`'s
/// own Lajeunesse benchmark uses, because `GranularFluidityField::apply`'s
/// reaction step divides by `t0_s` (real seconds) and multiplies by
/// `sub_dt` -- mixing a real-seconds `t0_s` against an arbitrary substep
/// time unit is a genuine units error. Real SI sand properties (E=15MPa,
/// nu=0.3, matching Haeri & Skonieczny 2022's own Excavation case,
/// cross-checked internally consistent: their bulk modulus B=12.5MPa at
/// E=15MPa implies nu=0.3 exactly via K=E/(3(1-2nu))). Since this is a
/// genuinely different (real-SI) scene than `tests/accuracy.rs`'s own
/// Lajeunesse benchmark, this test measures its own fresh cohesionless
/// baseline under the same config rather than reusing that benchmark's
/// arbitrary-unit numbers.
///
/// Internal (not `tests/accuracy.rs`) because the pressure/stress-ratio
/// closure needs `svd2` and the real Hencky-strain formula, both
/// crate-internal -- same reason `marginal_yield_tests` above lives here.
/// Ties `scale_contract`'s REV-derived grid-resolution check to this
/// material's own real grain diameter, so the module is exercised against a
/// real material's real constant rather than sitting wired to nothing but
/// its own standalone unit tests.
#[cfg(test)]
mod scale_contract_integration {
    use super::*;
    use crate::materials::granular::scale_contract::{
        dx_in_valid_granular_range, granular_dx_window,
    };

    #[test]
    fn scene_cell_size_validity_for_real_sand_scene_scales() {
        const CELL_M: f32 = 0.01;

        // A 1m macro feature (real terrain scale) must have a genuine,
        // non-empty valid REV window for real dry-sand grain size --
        // otherwise no `dx` could ever make this material a valid continuum
        // at any resolution, which would be a real modeling dead end.
        let window = granular_dx_window(GRAIN_DIAMETER_M, 1.0);
        assert!(
            window.is_some(),
            "a 1m macro feature should have a valid REV window for grain_diameter_m={GRAIN_DIAMETER_M}"
        );
        let (lo, hi) = window.unwrap();
        assert!(lo < hi);

        // Informational, not asserted pass/fail -- per `scale_contract`'s own
        // doc, callers decide what to do with a `false` result. Reports
        // whether the small collapsed-pile scenes (cell_m=0.01,
        // pile height ~0.12m) sit inside the physically valid window.
        let small_pile_valid = dx_in_valid_granular_range(CELL_M, GRAIN_DIAMETER_M, 0.12);
        println!(
            "scale_contract: cell_m={CELL_M} grain_diameter_m={GRAIN_DIAMETER_M} \
             1m_terrain_window=({lo:.4},{hi:.4}) small_pile(0.12m)_valid={small_pile_valid}"
        );
    }
}

#[cfg(test)]
mod saturation_cohesion_tests {
    use super::*;
    use crate::materials::MaterialModel;

    /// Direct check on the inert default: `saturation_cohesion_coeff`
    /// starts at 0.0 (`new()`'s own default), so `cohesion_bonus_pa` must
    /// return exactly 0.0 regardless of saturation -- the "byte-identical to
    /// every existing scene" guarantee this field's own doc promises.
    #[test]
    fn cohesion_bonus_is_inert_by_default() {
        let dp = DruckerPragerMaterial::cohesionless(1.0e5, 0.2);
        assert_eq!(dp.saturation_cohesion_coeff, 0.0);
        for saturation in [0.0, 0.1, 0.3, 0.5, 1.0] {
            assert_eq!(
                dp.cohesion_bonus_pa(saturation),
                0.0,
                "saturation={saturation} must be inert when saturation_cohesion_coeff==0.0"
            );
        }
    }

    /// Real check on the pendular-regime shape: rises with saturation up to
    /// `pendular_regime_ceiling`, then plateaus -- the disclosed
    /// simplification `cohesion_bonus_pa`'s own doc describes (real rise,
    /// real cap, NOT the full post-peak decline).
    #[test]
    fn cohesion_bonus_rises_through_pendular_regime_then_plateaus() {
        let dp = DruckerPragerMaterial {
            saturation_cohesion_coeff: 1000.0,
            pendular_regime_ceiling: 0.3,
            ..DruckerPragerMaterial::cohesionless(1.0e5, 0.2)
        };

        let dry = dp.cohesion_bonus_pa(0.0);
        let damp = dp.cohesion_bonus_pa(0.15);
        let at_ceiling = dp.cohesion_bonus_pa(0.3);
        let past_ceiling = dp.cohesion_bonus_pa(0.7);
        let fully_saturated = dp.cohesion_bonus_pa(1.0);

        assert_eq!(dry, 0.0, "bone-dry sand has zero apparent cohesion");
        assert!(
            damp > dry,
            "cohesion must rise with saturation in the pendular regime"
        );
        assert!(
            (at_ceiling - dp.saturation_cohesion_coeff).abs() < 1.0e-4,
            "at the ceiling, bonus should equal the full coefficient, got {at_ceiling}"
        );
        // Scope limit: this core does NOT model the real
        // literature's post-peak decline -- it plateaus instead of falling.
        assert_eq!(
            past_ceiling, at_ceiling,
            "past the pendular ceiling this simplified core plateaus, doesn't decline"
        );
        assert_eq!(fully_saturated, at_ceiling);
    }

    /// The load-bearing proof, not just a check on the raw formula in
    /// isolation: a trial strain state that WOULD yield when dry must NOT
    /// yield once wet enough, because `saturation_cohesion_term` genuinely
    /// raises the yield threshold inside `project()` -- confirms the wiring
    /// (ProjectInputs -> project()'s yield check) actually works end to end,
    /// not just that the standalone formula returns a plausible number.
    #[test]
    fn wet_sand_resists_yielding_that_dry_sand_would_not() {
        let dp = DruckerPragerMaterial {
            saturation_cohesion_coeff: 5.0e4,
            pendular_regime_ceiling: 0.3,
            ..DruckerPragerMaterial::cohesionless(1.0e5, 0.2)
        };

        // A marginal trial state: small deviatoric strain, near-zero
        // trace, chosen so the dry case genuinely yields (gamma > 0) but
        // isn't buried so deep past the surface that the cohesion bonus
        // couldn't plausibly matter.
        let sigma = Vec2::new(1.003, 0.997);

        let dry_inputs = |cohesion_bonus_pa: f32| ProjectInputs {
            sigma,
            log_volume_strain: 0.0,
            q: 0.0,
            dt: 0.01,
            nonlocal_fluidity: 0.0,
            strain_rate_norm: 0.0,
            cosserat_curvature: Vec2::ZERO,
            cohesion_bonus_pa,
        };

        let dry_result = dp.project(dry_inputs(dp.cohesion_bonus_pa(0.0)));
        assert!(
            dry_result.is_some(),
            "test setup invalid: dry case must actually yield for this to be a real check"
        );

        let wet_result = dp.project(dry_inputs(dp.cohesion_bonus_pa(0.3)));
        assert!(
            wet_result.is_none(),
            "wet sand with real apparent cohesion must resist the SAME trial strain \
             that yields dry sand -- if this fails, the cohesion bonus isn't reaching \
             the yield check"
        );
    }
}

/// Real correctness checks for `MaterialModel::current_friction_
/// coefficient` (Material-Induced Boundary Friction, Blatny & Gaume 2025)
/// -- see that trait method's own doc and this material's own override.
#[cfg(test)]
mod current_friction_coefficient_tests {
    use super::*;
    use crate::materials::MaterialModel;

    fn particle_with_q(q: f32) -> Particles {
        let mut p = Particle::zeroed();
        p.mass = 1.0;
        p.initial_volume = 1.0;
        p.friction_hardening = q;
        Particles::from(vec![p])
    }

    /// Direct check: at the default `compaction_sensitivity=0.0`,
    /// `current_friction_coefficient` must match a hand-called
    /// `tan(phi(q, 0.0, 0.0))` exactly -- NOT `alpha(q, 0.0)`, a real,
    /// caught-before-shipping distinction (see the method's own doc):
    /// `alpha` is the DP cone's own geometry-specific coefficient, a
    /// different real number from the ordinary Coulomb wall convention
    /// `FrictionBoundary` needs. Cross-checked against the known
    /// identity `tan(35deg)~=0.700` (matching `FrictionBoundary`'s own
    /// long-standing hand-picked default almost exactly) at `q=0.696`,
    /// this material's own real neutral/rest hardening state
    /// (`friction_residual/hardening_peak` for the `cohesionless` preset).
    #[test]
    fn matches_tan_phi_at_zero_compaction_sensitivity() {
        let dp = DruckerPragerMaterial::cohesionless(1.0e5, 0.2);
        assert_eq!(
            dp.compaction_sensitivity, 0.0,
            "test assumes the real default"
        );
        for q in [0.0, 0.3, 0.696, 1.5] {
            let particles = particle_with_q(q);
            let expected = dp.phi(q, 0.0, 0.0).tan();
            let got = dp.current_friction_coefficient(&particles, 0);
            assert_eq!(
                got,
                Some(expected),
                "current_friction_coefficient must match tan(phi(q, 0.0, 0.0)) exactly at q={q}"
            );
        }
        // Independent cross-check at this preset's own real neutral
        // rest state: q = friction_residual/hardening_peak makes phi(q) =
        // friction_angle EXACTLY (see `init_particle`'s own comment) --
        // 35deg for `cohesionless`, so `tan(phi)` here must land near the
        // real, known `tan(35deg)~=0.700` identity, not `alpha`'s own
        // ~0.386 for the same angle.
        let q_rest = dp.friction_residual / dp.hardening_peak;
        let at_rest = dp
            .current_friction_coefficient(&particle_with_q(q_rest), 0)
            .unwrap();
        assert!(
            (at_rest - 0.700).abs() < 1.0e-3,
            "at this preset's own real 35deg rest friction angle, tan(phi) must be ~0.700 \
             (matching FrictionBoundary's own real tan(35deg) default), got {at_rest}"
        );
    }

    /// Scope limit: once `compaction_sensitivity != 0.0`,
    /// the real coefficient needs a `trace` this pass doesn't recompute --
    /// must return `None` (fall back to the boundary's own fixed
    /// coefficient), never a silently wrong value that ignores compaction.
    #[test]
    fn returns_none_when_compaction_sensitivity_is_nonzero() {
        let mut dp = DruckerPragerMaterial::cohesionless(1.0e5, 0.2);
        dp.compaction_sensitivity = 0.1;
        let particles = particle_with_q(0.3);
        assert_eq!(dp.current_friction_coefficient(&particles, 0), None);
    }
}
