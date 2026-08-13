//! Live-adjustable GPU simulation parameters (force fields, directional grip,
//! thermal/resource attachment) -- split out of `step.rs` (was ~120 of its
//! ~1000 lines). These are simple setters/attachers with no timing-sensitive
//! device state, unlike `step_frame`/`encode_substep` which stay together in
//! `step.rs` per that file's own "highest-risk, done last and alone" doc.

use super::super::step_params::{
    GpuAsflipParams, GpuCohesionParams, GpuFieldEntry, GpuMaterialMassParams, GpuResourceParams,
    GpuThermalParams, MAX_FORCE_FIELDS,
};
use super::GpuSimulation;

impl GpuSimulation {
    /// Attach real grid-mediated cohesion/surface-tension (Continuum Surface
    /// Force, Brackbill/Kothe/Zemach 1992; grid-mass-as-color-field variant:
    /// GIMP-CSF, Yang et al., CMES 86(3), 2012) -- see `GpuCohesionParams`'
    /// own doc for the full derivation. `grid_cohesion_main` computes the
    /// real formula, force = gamma * kappa * grad(c) (curvature-weighted,
    /// not a gradient-only proxy -- an earlier gradient-only version was
    /// live-tested and found unstable: no curvature gating means a FLAT
    /// interface gets the LARGEST force instead of ~zero, a genuine positive
    /// feedback loop, see `grid_cohesion_main_inner`'s own doc in
    /// `grid_update.wgsl` for the full empirical story).
    ///
    /// `gamma_si_n_per_m`: real surface tension, N/m (water at ~20C: 0.0728).
    /// `rho_kg_m3`: the fluid's real rest density (must match the material's
    /// own SI density for the color field to mean anything physically).
    ///
    /// REAL, RE-DERIVED conversion -- `SimConfig::stress_from_si`
    /// was tried first (its own doc names surface tension as an intended
    /// use) and found WRONG for this specific usage: that helper bakes in
    /// `dt_seconds²` for a stress meant to be plugged directly into a
    /// constitutive law (where the REST of the P2G pipeline applies dt
    /// exactly once, elsewhere); this pass instead computes a real force and
    /// integrates it as an impulse (`F*dt`) itself, so an extra `dt_seconds²`
    /// double-counts time at the WRONG scale (the full configured `dt_seconds`
    /// instead of the substep's own `dt`), silently shrinking the real force
    /// by ~5 orders of magnitude -- confirmed: computed `gamma_grid`
    /// came out 7.28e-3 (vs. the correctly-derived 728 below), and the
    /// resulting cohesion was empirically indistinguishable from noise.
    ///
    /// Real derivation: a cell's real force = gamma_SI * grad(c)_SI *
    /// dx_meters² (curvature-role term times the cell's real area) =
    /// gamma_SI * grad(c)_grid * dx_meters (chain rule: grad_SI = grad_grid /
    /// dx_meters). Converting that real force (N) to this engine's grid-force
    /// units (mass_grid = mass_SI/dx_meters², length_grid = length_SI/
    /// dx_meters, time kept in real seconds) divides by dx_meters³ again:
    /// `gamma_grid = gamma_SI / dx_meters²` -- no `dt_seconds`, no density,
    /// because THIS formula's own `grad` already carries the density
    /// normalization (`mass/rest_density_grid`) and dt is applied exactly
    /// once, correctly, via the shader's own `* step_params.dt`.
    ///
    /// `gamma_si_n_per_m <= 0.0` disables (the default) -- `grid_cohesion_main`
    /// returns immediately for every cell, real zero cost beyond dispatch
    /// overhead.
    pub fn set_cohesion_si(&mut self, gamma_si_n_per_m: f32, rho_kg_m3: f32) {
        let gamma_grid = gamma_si_n_per_m / (self.config.dx_meters * self.config.dx_meters);
        let rest_density_grid = rho_kg_m3 * self.config.dx_meters * self.config.dx_meters;
        self.cohesion_params = GpuCohesionParams {
            gamma_grid,
            rest_density_grid,
            _pad0: 0.0,
            _pad1: 0.0,
        };
    }

    /// TEMPORARY diagnostic accessor, verifying a real hand
    /// calculation before trusting it -- see chat. Read-only, no cost.
    pub fn cohesion_gamma_grid(&self) -> f32 {
        self.cohesion_params.gamma_grid
    }

    /// Add a non-uniform body force field for the GPU path.
    /// Entries are uploaded and dispatched every substep until cleared.
    /// Panics if `MAX_FORCE_FIELDS` is exceeded.
    pub fn add_force_field_gpu(&mut self, entry: GpuFieldEntry) {
        assert!(
            self.force_field_entries.len() < MAX_FORCE_FIELDS,
            "add_force_field_gpu: MAX_FORCE_FIELDS ({MAX_FORCE_FIELDS}) exceeded"
        );
        self.force_field_entries.push(entry);
    }

    /// Remove all GPU force field entries.
    pub fn clear_force_fields_gpu(&mut self) {
        self.force_field_entries.clear();
    }

    /// Update the preferred grip direction live (e.g. player/AI steering input) --
    /// GPU counterpart to `DirectionalContactGrip::set_easy_direction`. Takes effect
    /// on the very next `step_frame` (re-uploaded fresh every frame, see that
    /// function's own `grip_params` upload). Only has a visible effect on particles
    /// with `contact_group != 0` and only once `set_grip_friction` has set
    /// `mu_easy != mu_resist` -- symmetric friction (the default) makes direction
    /// irrelevant, same "no bias without input" principle as `RatchetFrictionBoundary`.
    ///
    /// KNOWN OPEN ISSUE: this API is correctly wired -- reaches
    /// `resolve_contact.wgsl`'s `grip_params` uniform, and the resulting
    /// directional effect is correctly signed (the "easy" direction genuinely
    /// retains more speed). But its magnitude is measurably unstable run to
    /// run, unlike CPU's `DirectionalContactGrip` which is consistent -- see
    /// `gpu_directional_grip_is_direction_aware`'s `#[ignore]` reason in
    /// `tests/gpu.rs` for measured numbers and the likely (not confirmed)
    /// root cause. Usable, but not yet equivalent to CPU's steering.
    pub fn set_grip_direction(&mut self, direction: glam::Vec2) {
        self.grip_params.easy_direction = direction.normalize_or_zero();
    }

    /// Update the grip friction coefficients live -- GPU counterpart to
    /// `DirectionalContactGrip::set_friction`. Set `mu_easy == mu_resist` to disable
    /// directional asymmetry entirely (ordinary symmetric Coulomb friction) whenever
    /// there's no real steering intent.
    pub fn set_grip_friction(&mut self, mu_easy: f32, mu_resist: f32) {
        assert!(
            (0.0..=1.0).contains(&mu_easy) && (0.0..=1.0).contains(&mu_resist),
            "set_grip_friction: mu_easy and mu_resist must be in [0.0, 1.0]"
        );
        self.grip_params.mu_easy = mu_easy;
        self.grip_params.mu_resist = mu_resist;
    }

    /// Attach day-night/ambient thermal diffusion -- GPU counterpart to CPU's
    /// `Simulation::with_thermal`/`thermal_config_mut`. Real PDE (Fourier's law
    /// `∂T/∂t = α·∇²T` plus Newton cooling), see `GpuThermalParams`' own doc. Enables
    /// all 4 thermal passes starting next `step_frame`; call `set_thermal_ambient`
    /// afterward for live day-night oscillation.
    ///
    /// - `conductivity_w_m_k` / `heat_capacity_j_kg_k` / `density_kg_m3`: real SI
    ///   material constants (α = k/(ρ·c_p) -- see `ThermalConfig::density`'s own doc
    ///   for the fix: this GPU port had the identical missing-density bug
    ///   as the CPU path, found+fixed the same day, alpha was 1000x too fast for water)
    /// - `grid_cell_size_m`: physical cell size (pass `SimConfig::dx_meters`, NOT
    ///   `grid_cell_size` which is always 1.0 -- same trap `ThermalConfig`'s own doc
    ///   warns about)
    /// - `ambient`: background temperature; `cooling_rate`: Newton cooling k_c (1/s,
    ///   0.0 = none)
    pub fn attach_thermal_gpu(
        &mut self,
        conductivity_w_m_k: f32,
        heat_capacity_j_kg_k: f32,
        density_kg_m3: f32,
        grid_cell_size_m: f32,
        ambient: f32,
        cooling_rate: f32,
    ) {
        assert!(
            density_kg_m3 > 0.0,
            "attach_thermal_gpu: density_kg_m3 must be a real value (kg/m^3) -- \
             there is no physically sane default (see ThermalConfig::density's own doc)"
        );
        let alpha = conductivity_w_m_k
            / (density_kg_m3 * heat_capacity_j_kg_k * grid_cell_size_m * grid_cell_size_m);
        self.thermal_params = GpuThermalParams {
            alpha,
            ambient,
            cooling_rate,
            enabled: 1,
        };
        // Retained separately for phase_transition's latent-heat debit -- alpha already
        // folds heat_capacity in and can't be recovered back out of it.
        self.thermal_heat_capacity = Some(heat_capacity_j_kg_k);
    }

    /// Update the ambient/boundary temperature live (e.g. day-night oscillation) --
    /// GPU counterpart to CPU's `thermal_config_mut().ambient = ...`. No-op (with a
    /// debug assert) if thermal hasn't been attached yet.
    pub fn set_thermal_ambient(&mut self, ambient: f32) {
        debug_assert!(
            self.thermal_params.enabled != 0,
            "set_thermal_ambient: call attach_thermal_gpu first"
        );
        self.thermal_params.ambient = ambient;
    }

    /// Attach resource regrowth -- GPU counterpart to CPU's `ScalarDiffusionField` +
    /// a logistic-growth `source` (Verhulst 1838, `dφ/dt = r·φ·(1−φ/K)`), see
    /// `GpuResourceParams`' own doc for why this is baked in as the one real source
    /// term rather than staying generic (WGSL has no function pointers, same
    /// known trade-off as `SpatialDragField`'s GPU port). State is carried in
    /// `particle.scalar_field`, NOT `particle.temperature` -- real fix:
    /// this and `attach_thermal_gpu` used to both hijack `temperature` as their
    /// carrier, meaning the two could never be attached in the same scene together.
    /// They now use separate fields and compose freely.
    ///
    /// - `diffusivity`: spatial spread rate D, grid-units²/s
    /// - `ambient`: value assigned to empty cells (no particle mass)
    /// - `resource_r`: logistic growth rate r, 1/s
    /// - `resource_k`: logistic carrying capacity K
    pub fn attach_resource_field_gpu(
        &mut self,
        diffusivity: f32,
        ambient: f32,
        resource_r: f32,
        resource_k: f32,
    ) {
        self.resource_params = GpuResourceParams {
            diffusivity,
            ambient,
            resource_r,
            resource_k,
            enabled: 1,
            _pad: [0; 3],
        };
    }

    /// Attach ASFLIP -- GPU counterpart to CPU's `SimConfig::asflip_blend`
    /// (Fei, Guo, Wu, Huang, Gao 2021). Takes effect starting the next `step_frame`:
    /// dispatches the fused `g2p_asflip_fused` pass instead of the ordinary split
    /// g2p/particles_update pair (see `SubstepGates::asflip_active`). `blend` is
    /// clamped to `[0.0, 1.0]` matching CPU's own field doc (~0.97 is the paper's own
    /// reference value, `nepluno/pyasflip`). `blend <= 0.0` behaves as fully disabled
    /// (same real gate as CPU's `asflip_blend > 0.0` check) -- byte-identical to never
    /// having called this at all.
    ///
    /// On first call with `blend > 0.0`, grows `buffers.asflip_snapshot` from its
    /// placeholder to real `grid_res²` size and rebuilds `resource_bind_group` to
    /// point at it -- see `GpuBuffers::asflip_snapshot`'s own doc for why this buffer
    /// is lazily grown instead of always allocated at full size (a measured OOM
    /// regression otherwise). Subsequent calls (e.g. re-tuning `blend`) are cheap --
    /// the buffer is already grown, no reallocation or bind-group rebuild happens again.
    pub fn attach_asflip_gpu(&mut self, blend: f32) {
        let blend = blend.clamp(0.0, 1.0);
        self.asflip_params = GpuAsflipParams {
            blend,
            enabled: if blend > 0.0 { 1 } else { 0 },
            _pad: [0; 2],
        };
        if blend > 0.0 && !self.buffers.asflip_snapshot_grown {
            self.buffers
                .grow_asflip_snapshot(&self.device, self.config.grid_res);
            self.resource_bind_group = self
                .pipelines
                .make_resource_bind_group(&self.device, &self.buffers);
        }
    }

    /// Enable `ColorMode::GridVolume`'s per-cell per-material mass tracking --
    /// real, opt-in cost (an extra P2G atomic scatter + grid_clear zeroing every
    /// substep), off by default. Without this, grid-volume rendering still works
    /// but shades every occupied cell with one material's optics (see
    /// `grid_volume.wgsl`'s own doc for that honest limitation).
    ///
    /// On first call, grows `buffers.material_mass` from its placeholder to real
    /// `grid_res² x MAX_RENDER_MATERIAL_SLOTS` size and rebuilds `contact_bind_group`
    /// -- mirrors `attach_asflip_gpu`'s exact lazy-allocation pattern and the same
    /// real OOM-avoidance reasoning (`buffers.rs`'s `material_mass` doc).
    pub fn attach_grid_material_render_gpu(&mut self) {
        self.material_mass_params = GpuMaterialMassParams {
            enabled: 1,
            _pad: [0; 3],
        };
        if !self.buffers.material_mass_grown {
            self.buffers
                .grow_material_mass(&self.device, self.config.grid_res);
            self.contact_bind_group = self
                .pipelines
                .make_contact_bind_group(&self.device, &self.buffers);
        }
    }
}
