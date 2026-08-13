// P2G — scatter particle mass, momentum and stress to the 3×3 grid neighbourhood.
// One thread per particle. Uses fixed-point atomicAdd (WebGPU has no atomic<f32>).

struct Particle {
    x:                    vec2<f32>,
    v:                    vec2<f32>,
    velocity_gradient:    mat2x2<f32>,
    deformation_gradient: mat2x2<f32>,
    mass:                 f32,
    initial_volume:       f32,
    volume:               f32,
    density:              f32,
    material_id:          u32,
    plastic_volume_ratio: f32,
    hardening_scale:      f32,
    friction_hardening:   f32,
    log_volume_strain:    f32,
    temperature:          f32,
    user_tag:             u32,
    activation:           f32,
    activation_dir:       vec2<f32>,
    muscle_group_id:      u32,
    contact_group:        u32,
    sleeping:             u32,
    pinned:               u32,
    scalar_field:         f32,
    internal_pressure:    f32,
}

struct MaterialParams {
    model:                   u32,
    lambda:                  f32,
    mu:                      f32,
    hardening_exponent:      f32, // Snow: ξ;  VonMises: yield_stress
    compression_limit:       f32, // Snow: θ_c;  DP: dilatancy ψ;  Bingham: yield_stress
    stretch_limit:           f32,
    rest_density:            f32,
    eos_stiffness:           f32,
    eos_power:               f32,
    dynamic_viscosity:       f32,
    volume_ratio_min:        f32,
    volume_ratio_max:        f32,
    dp_h0:                   f32,
    dp_h1:                   f32,
    dp_h2:                   f32,
    dp_h3:                   f32,
    active_stress_coeff:     f32,
    hardening_modulus:       f32,
    thermal_viscosity_coeff: f32,
    thermal_expansion:       f32,
    pressure_floor:          f32,
    bulk_viscosity:          f32,
    critical_shear_rate:     f32,
    cohesion_coeff:          f32,
}

struct StepParams {
    grid_res:           u32,
    particle_count:     u32,
    dt:                 f32,
    kernel_d_inverse:   f32,
    gravity:            vec2<f32>,
    boundary_thickness: u32,
    reserved_velocity_slot: f32,
    sleep_threshold:    f32,
    _pad0:              u32,
    _pad1:              u32,
    _pad2:              u32,
}

const MAX_MATERIALS:        u32 = {{MAX_MATERIALS}}u;
const BSPLINE_INNER_LIMIT:  f32 = 0.5;
const BSPLINE_OUTER_LIMIT:  f32 = 1.5;
const BSPLINE_CENTER_COEFF: f32 = 0.75;
const BSPLINE_OUTER_SCALE:  f32 = 0.5;
const CELL_CENTER_OFFSET:   f32 = 0.5;
const NUM_FLOOR:            f32 = 1e-6;
// Fixed-point scales trade quantisation against accumulator range.  Each atomic
// addition is range-checked below; an unrepresentable contribution reports an
// explicit solver failure rather than wrapping, saturating, or clipping velocity.
const MASS_ATOMIC_SCALE:    f32 = 1000000.0;
// Raised 1e5 -> 1e6, matching MASS_ATOMIC_SCALE exactly. REAL
// ROOT CAUSE of the GPU-only fluid fps collapse (55 -> 1 fps measured live in
// basic_showcase_gpu.rs/basic_fluids_gpu.rs), found by direct measurement, not
// guessed:
//
// `grid_update.wgsl` computes `vel = momentum / mass` from these two
// SEPARATELY-quantized fixed-point accumulators (WebGPU has no atomic<f32>).
// At 1e5 the momentum quantum (1e-5) was 10x COARSER than the mass quantum
// (1e-6), so the numerator carried 10x the relative noise of the denominator.
//
// That asymmetry became critical after the SI mass fix dropped
// fluid particle mass to `rho0*spacing^2` = 0.1*0.49 = 0.049 (~20x lighter
// than sand's 1.0 in the same scene). A stencil corner node then holds only
// ~0.0156*0.049 = 7.6e-4 of mass, so the velocity noise floor was
// 1e-5/7.6e-4 = 1.3% for fluid vs 0.064% for sand. That noise passes straight
// into the G2P velocity gradient, makes `div_v` largely noise for isolated/
// edge fluid particles (a stray droplet flung out on impact has almost no
// real neighbors), and lets `J = J*exp(dt*div_v)` random-walk until it hits
// the real j_max safety bound -- which then triggers a full (and useless,
// since the condition is persistent, not transient) 16-deep retry ladder
// every batch. THAT is the fps collapse.
//
// This file's sibling `grid_update.wgsl` already documented half of this
// mechanism ("dividing by a near-zero mass ... amplifies
// ordinary floating-point noise into a spuriously large velocity", and
// explicitly that the risk "does NOT shrink just because SI-correct particle
// mass did") -- but treated MASS_FLOOR as the only lever and never connected
// it to the momentum quantum being the actual asymmetric term.
//
// Overflow headroom stays large and is still hard-guarded: FIXED_POINT_LIMIT
// is 2e9, so at 1e6 a single cell can hold |momentum| up to 2000 before
// tripping the existing loud STATUS_FIXED_POINT_OVERFLOW report -- versus
// realistic per-cell momentum here of order (cell mass ~1) * (max_speed ~10)
// = ~10, i.e. ~200x margin. Any future scene that genuinely exceeds it fails
// loudly rather than silently corrupting, via that same existing guard.
const MOM_ATOMIC_SCALE:     f32 = 1000000.0;
// Matches render::step_params::MAX_RENDER_MATERIAL_SLOTS exactly (Rust-side source of
// truth) -- render::OpticalTable's own real 16-slot cap, not MAX_MATERIALS' larger
// 64-material solver cap. material_id >= 16 collides into slot material_id % 16, same
// convention Renderer::set_optical_params already uses.
const MAX_RENDER_MATERIAL_SLOTS: u32 = 16u;
// Multi-field contact (GPU port, first slice) — must match
// `step_params::MAX_CONTACT_POINTS_PER_BLOCK` (Rust-side source of truth, sizes the
// `contact_points` buffer at construction) exactly, same duplicated-constant
// convention already used for MASS_ATOMIC_SCALE/MOM_ATOMIC_SCALE above. Bucketed per
// a DEDICATED finer contact-block partition, not per exact node — see that constant's
// own doc in step_params.rs for why (a first per-node version OOM'd at high grid_res;
// a re-partition then split this off from the coarser P2G-sort partition to
// fix a real scan-to-keep mismatch, see MAX_CONTACT_POINTS_PER_BLOCK's doc).
const MAX_POINTS_PER_BLOCK: u32 = 256u;
// override, not a hardcoded literal — must match resolve_contact.wgsl's
// NUM_CONTACT_BLOCKS_PER_DIM exactly, single Rust-side source of truth
// (src/gpu/step_params.rs). Needed here so gather_contact_points_main computes the SAME
// block index resolve_contact's gather_local_points reads. DEDICATED to contact-point
// bucketing — deliberately NOT the same override as particle_sort.wgsl's
// NUM_BLOCKS_PER_DIM (an unrelated partition, sort-permutation/active-block occupancy).
override NUM_CONTACT_BLOCKS_PER_DIM: u32;

@group(0) @binding(0) var<storage, read_write> particles:           array<Particle>;
@group(0) @binding(1) var<storage, read_write> grid_atomic:         array<atomic<i32>>;
@group(0) @binding(2) var<uniform>             materials:           array<MaterialParams, MAX_MATERIALS>;
@group(0) @binding(3) var<uniform>             step_params:         StepParams;
@group(0) @binding(5) var<storage, read_write> sorted_particle_ids: array<u32>;
// Multi-field contact (GPU port, first slice) — see buffers.rs doc. binding 12 is the
// SAME underlying buffer as grid_clear.wgsl's `grip_grid: array<Cell>` binding, viewed
// here as raw atomics for scatter (same dual-view convention already used for `grid`
// itself, bound as `array<Cell>` in grid_clear.wgsl and `array<atomic<i32>>` here).
@group(1) @binding(12) var<storage, read_write> grip_grid_atomic:     array<atomic<i32>>;
@group(1) @binding(13) var<storage, read_write> contact_points:       array<vec4<f32>>;
@group(1) @binding(14) var<storage, read_write> contact_point_counts: array<atomic<u32>>;

struct MaterialMassParams {
    enabled: u32,
    _pad0:   u32,
    _pad1:   u32,
    _pad2:   u32,
}
// `ColorMode::GridVolume`'s opt-in per-cell per-material mass accumulator -- see
// buffers.rs's `material_mass` doc. Shares group 1 purely for bind-group economy
// (same reason ASFLIP shares group 3), nothing to do with contact thematically.
@group(1) @binding(30) var<storage, read_write> material_mass_atomic: array<atomic<i32>>;
@group(1) @binding(31) var<uniform>              material_mass_params: MaterialMassParams;
// `(failure_code, first_particle, failure_count, reserved)`. A strict fluid
// failure is reported explicitly when this becomes nonzero; no particle is
// clipped or silently omitted from the continuum update.
@group(1) @binding(32) var<storage, read_write> solver_status: array<atomic<u32>>;

// Exact copy of resolve_contact.wgsl's block_index_of — WGSL has no cross-file
// includes, so this is duplicated the same way MASS_ATOMIC_SCALE etc. already are
// across shader files. Must stay byte-for-byte identical: gather_contact_points_main
// needs the SAME contact-block a given cell belongs to as resolve_contact's
// gather_local_points scans by this same index.
fn contact_block_index(pos: vec2<f32>, grid_res: u32) -> u32 {
    let max_cell = grid_res - 1u;
    let cell_x = u32(clamp(pos.x, 0.0, f32(max_cell)));
    let cell_y = u32(clamp(pos.y, 0.0, f32(max_cell)));
    let block_size = (grid_res + NUM_CONTACT_BLOCKS_PER_DIM - 1u) / NUM_CONTACT_BLOCKS_PER_DIM;
    let block_x = min(cell_x / block_size, NUM_CONTACT_BLOCKS_PER_DIM - 1u);
    let block_y = min(cell_y / block_size, NUM_CONTACT_BLOCKS_PER_DIM - 1u);
    return block_y * NUM_CONTACT_BLOCKS_PER_DIM + block_x;
}

fn bspline_w(d: f32) -> f32 {
    let a = abs(d);
    if a < BSPLINE_INNER_LIMIT { return BSPLINE_CENTER_COEFF - a * a; }
    if a < BSPLINE_OUTER_LIMIT { let t = BSPLINE_OUTER_LIMIT - a; return BSPLINE_OUTER_SCALE * t * t; }
    return 0.0;
}

fn det2(m: mat2x2<f32>) -> f32 {
    return m[0][0] * m[1][1] - m[0][1] * m[1][0];
}

// 2D polar decomposition R — analytical, mirrors corotated.rs.
fn polar_r(f: mat2x2<f32>) -> mat2x2<f32> {
    let x = f[0][0] + f[1][1];
    let y = f[0][1] - f[1][0];
    let n = sqrt(x * x + y * y);
    if n < NUM_FLOOR { return mat2x2<f32>(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0)); }
    let inv = 1.0 / n;
    return mat2x2<f32>(vec2<f32>(x, y) * inv, vec2<f32>(-y, x) * inv);
}

// Stress returned here is Kirchhoff for solid branches.  Fluid branch 1 returns
// Cauchy stress and P2G below uses its current particle volume.
fn kirchhoff(p: Particle, mat: MaterialParams) -> mat2x2<f32> {
    let F = p.deformation_gradient;
    let J = max(det2(F), NUM_FLOOR);
    let h = p.hardening_scale;
    let I = mat2x2<f32>(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0));

    var tau: mat2x2<f32>;
    switch mat.model {
        case 1u: { // Strict WC-MPM fluid — Tait EOS + Newtonian or Bingham viscosity
            // `volume` is the authoritative conserved state: J=V/V0, ρ=ρ0/J.
            // TEMPORARY, explicitly restoration:
            // `mat.pressure_floor` (real value -0.1, matches
            // `NewtonianFluidMaterial`'s pre-`cac544b` constructor default,
            // see that field's own doc) -- a mild tension floor, deleted
            // alongside the J clamp. NOT the same as the
            // zero-tension experiment tried and ruled out earlier the same
            // investigation (`press = max(press, 0.0)` made J climb
            // 6.2->16.1 with no plateau) -- -0.1 still allows real, mostly-
            // unbounded restoring tension, only capping the extreme tail.
            // Live-confirmed on CPU (`basic_fluids_gui.rs`, identical
            // formula, all 4 pieces -- clamp/density-cap/floor/settling-
            // damping -- together): 930+ frames, non_finite=0, water_j
            // stayed in [0.52,1.02], mud_j in [1.00,1.01].
            let fluid_j = p.volume / p.initial_volume;
            let rho   = mat.rest_density / fluid_j;
            let ratio = rho / mat.rest_density;
            let press = max(mat.eos_stiffness * (pow(ratio, mat.eos_power) - 1.0), mat.pressure_floor);
            var t     = -press * I;

            let sym  = p.velocity_gradient + transpose(p.velocity_gradient);
            let tr_s = sym[0][0] + sym[1][1];
            let dev  = sym - (tr_s * 0.5) * I;

            // Arrhenius thermal thinning: µ_eff = µ₀·exp(−k·T)
            let eff_visc = select(mat.dynamic_viscosity,
                mat.dynamic_viscosity * exp(-mat.thermal_viscosity_coeff * p.temperature),
                mat.thermal_viscosity_coeff > 0.0);

            let yield_s = mat.compression_limit; // Bingham τ₀; 0 for Newtonian
            if yield_s > 0.0 {
                // Papanastasiou (1987) exponential regularization -- smooth
                // ramp instead of a hard rigid/flowing switch at
                // critical_shear_rate. Matches bingham.rs::deviatoric_stress
                // exactly (see that doc for why a hard cutoff locks a scene:
                // a particle at the yield surface flips every substep
                // between zero and tau0/critical_shear_rate with nothing to
                // clamp the resulting spike). γ̇ uses the deviatoric strain
                // rate only — a yield criterion must not respond to pure
                // volumetric expansion/compression, which isn't shear.
                // REAL FIX: was `0.5 *`, giving a shear_rate
                // exactly HALF the correct value -- confirmed by direct
                // comparison against bingham.rs's own tested CPU formula
                // (`deviatoric_stress`: `shear_rate = (2.0*d_sq).sqrt()`,
                // matching the standard rheology definition γ̇ =
                // sqrt(2*D_dev:D_dev)). Since `eta_app = yield_s/shear_rate
                // + eff_visc` in the flowing (above-critical) regime, a
                // halved shear_rate DOUBLES the yield-stress contribution
                // to stress -- found by direct code comparison after live
                // diagnostics showed mud (the only material using this
                // branch; water is Newtonian, yield_s=0, never reaches
                // here) still spiking (v to 90-100+, J unbounded) after the
                // exact same fixes that genuinely calmed water.
                let dx = dev[0][0]; let dy = dev[1][1]; let dxy = dev[0][1];
                let shear_rate = sqrt(max(2.0 * (dx*dx + dy*dy + 2.0*dxy*dxy), 0.0));
                let m = 1.0 / mat.critical_shear_rate;
                var ramp: f32;
                if shear_rate > 1.0e-12 {
                    ramp = (1.0 - exp(-m * shear_rate)) / shear_rate;
                } else {
                    ramp = m;
                }
                let eta_app = yield_s * ramp + eff_visc;
                t = t + dev * eta_app;
            } else {
                t = t + eff_visc * dev;
            }

            // Bulk viscosity damps compression waves.
            if mat.bulk_viscosity > 0.0 {
                t = t + mat.bulk_viscosity * (tr_s * 0.5) * I;
            }

            // Sourced (von Neumann & Richtmyer 1950 + Landshoff)
            // numerical stabilizer for extreme local compression -- see
            // fluid_state::artificial_bulk_viscosity (CPU, Rust) for the
            // full derivation/citation (arXiv:2404.17057 eq. 4, the same
            // combined form used for MPM specifically). Ported bit-for-bit
            // here so CPU and GPU stay consistent -- root-caused
            // against basic_fluids_gpu.rs's real crash (a genuine MPM
            // cell-crossing-style instability under violent wall-contact
            // compression, CPU/GPU diverging chaotically once a local
            // configuration goes numerically unstable). Gated to compression
            // only (div_v<0), zero effect on smooth flow. h=1.0
            // (grid_cell_size): same known scope limit as the CPU side
            // -- not currently threaded into this function, every scene uses grid_cell_size=1.0 (exact today, not approximate).
            // c0=(eos_power+1)/2 is the Kurapatenko 1967 STRONG-shock limit
            // (see the Rust doc for the full derivation) -- upgraded from
            // the weak-shock (eos_power+1)/4 after measuring it wasn't
            // enough alone (peak J dropped ~31000->14000 but one severe
            // compression event still exceeded the representable range).
            let div_v = tr_s * 0.5;
            if div_v < 0.0 {
                let c2 = mat.eos_stiffness * mat.eos_power
                    * pow(max(ratio, 1.0e-8), mat.eos_power - 1.0) / mat.rest_density;
                let c_sound  = sqrt(max(c2, 0.0));
                let h        = 1.0;
                // Weak-shock Kurapatenko limit, NOT strong-shock -- see
                // fluid_state::artificial_bulk_viscosity's own doc (CPU) for
                // the measured reason (strong-shock made this exact
                // crash worse, panicking sooner instead of surviving on a
                // bounded plateau).
                let c0_quadratic = (mat.eos_power + 1.0) * 0.25;
                // q = rho * (c0*h^2*(div v)^2 - c1*h*c_sound*div v),  div v < 0.
                //
                // BUG FIXED (GPU copy of the same fix landed
                // on CPU in `fluid.rs::artificial_bulk_viscosity`): this was
                // `c0*(rho*h*div_v)^2 - c1*h*c_sound*div_v` -- rho^2 in the
                // quadratic term, no rho at all in the linear one, so the two
                // terms don't even share units. Both cited sources (Wang et
                // al. arXiv:2404.17057 eq. 4; `GeoTaichi`'s
                // `MaterialModel.py::artifical_viscosity`) multiply BOTH by
                // rho exactly once. Measured on the CPU twin: the old form
                // inflated q ~8x and swamped the EOS (max_speed 11 -> 130, J
                // pinned at the clamp); corrected it CUT peak expansion 3.5x.
                let quadratic = c0_quadratic * h * h * div_v * div_v;
                let linear    = 1.0 * h * c_sound * div_v;
                let q = rho * (quadratic - linear);
                if finite_scalar(q) {
                    t = t - q * I;
                }
            }

            return t;
        }
        case 2u: { // NeoHookean — Simo-Pister vol-dev split
            // REAL FIX (root-caused via a headless reproduction --
            // see elastic.rs's `j_min` doc for the full writeup): this used to
            // hard-zero stress below `NUM_FLOOR` (1e-6), matching CPU's OLD
            // behavior -- but that defeated the log-barrier's own documented
            // purpose (diverging restoring stress as J->0) at exactly the
            // moment it's needed most, letting a body under real (not the
            // demos' disclosed-weak) gravity compress past that floor and
            // then NEVER get pushed back out (stress stays permanently zero).
            // Confirmed: a real NeoHookean body under SimConfig::earth's true
            // 981-unit gravity collapsed to J=0.000000 and kept compressing
            // for 190+ more simulated seconds, never recovering -- the long-
            // standing "gravity too strong" bug. Fix: clamp to `mat.
            // volume_ratio_min` (real, per-material, same GPU param slot
            // `ViscoelasticMaterial` already uses for its own `j_min`, default
            // 0.01 -- NOT the razor-thin NUM_FLOOR) and ALWAYS compute real
            // stress, never zero -- large-but-finite at the floor, not
            // exploding (a naive clamp-to-NUM_FLOOR would blow `mu_e/J` up to
            // `mu_e*1e6`, which is why zero was chosen originally; 0.01 avoids
            // both failure modes).
            let j_floor = max(mat.volume_ratio_min, NUM_FLOOR);
            let J2 = max(det2(F), j_floor);
            let t_scale = 1.0 + mat.thermal_expansion * p.temperature;
            // Damage softening: mu_eff = mu*exp(-rate*damage), same exponential form
            // RankineMaterial uses for tensile strength (continuum damage mechanics).
            // cohesion_coeff repurposed for damage_softening_rate (see elastic.rs
            // params() -- documented reusable padding, zero for other materials).
            let damage_scale = exp(-mat.cohesion_coeff * p.friction_hardening);
            let mu_e  = mat.mu * t_scale * damage_scale;
            let lam_e = mat.lambda * t_scale * damage_scale;
            let B     = F * transpose(F);
            let tr_B  = B[0][0] + B[1][1];
            let dev_B = B - (tr_B * 0.5) * I;
            // 2D plane-strain bulk modulus (k = lam_e + mu_e, not the 3D
            // relation this used to mirror -- see elastic.rs's Rust-side fix
            // for the full derivation; CPU and GPU must match exactly here).
            // Volumetric term: k*ln(J), NOT k/2*(J^2-1) (changed,
            // mirroring elastic.rs's real fix -- the bounded (J^2-1) form has
            // only a finite compression ceiling and let a sustained driven
            // load ratchet a creature body into unrecoverable compaction; see
            // elastic.rs's kirchhoff_stress doc for the full derivation).
            let k     = lam_e + mu_e;
            // Kelvin-Voigt viscous term, same as case 9u's -- opt-in via
            // dynamic_viscosity (0.0 default, matches elastic.rs's `viscosity`
            // field added; see that file's timestep_bound for the
            // matching CFL bound this term needs).
            let sym   = p.velocity_gradient + transpose(p.velocity_gradient);
            let d     = sym * 0.5;
            let tr_d  = d[0][0] + d[1][1];
            let d_dev = d - (tr_d * 0.5) * I;
            tau = (mu_e / J2) * dev_B + (k * log(J2)) * I + mat.dynamic_viscosity * d_dev;
        }
        case 3u: { // Corotated, used standalone (no upstream plastic clamp)
            // Split out from the shared 3u-8u group (same real
            // bug/fix as case 2u's NeoHookean -- see CorotatedMaterial::
            // j_min's own doc). Snow/DP/VonMises/Rankine/SandMuI (still
            // sharing the block below) all have their OWN upstream plastic
            // clamp on F's singular values (in particles_update.wgsl) before
            // this stress function ever sees it -- Corotated used standalone
            // (e.g. `basic_jellies_gpu`) has no such clamp, so its OWN
            // volumetric term's floor is the only thing standing between it
            // and unbounded compression. Uses ITS OWN `volume_ratio_min` (not
            // shared with Snow/Sand's real, different reuse of that same
            // slot for their plastic clamp range -- Corotated doesn't
            // populate it for anything else, so this is safe).
            let t_scale = 1.0 + mat.thermal_expansion * p.temperature;
            let R     = polar_r(F);
            let mu_e  = mat.mu * h * t_scale;
            let lam_e = mat.lambda * h * t_scale;
            let j_floor3 = max(mat.volume_ratio_min, NUM_FLOOR);
            let J3 = max(det2(F), j_floor3);
            tau = 2.0 * mu_e * (F - R) * transpose(F) + lam_e * (J3 - 1.0) * J3 * I;
        }
        case 4u, 5u, 6u, 7u, 8u: { // Snow / DP / VonMises / Rankine / SandMuI
            let t_scale = 1.0 + mat.thermal_expansion * p.temperature;
            let R     = polar_r(F);
            let mu_e  = mat.mu * h * t_scale;
            let lam_e = mat.lambda * h * t_scale;
            tau = 2.0 * mu_e * (F - R) * transpose(F) + lam_e * (J - 1.0) * J * I;
        }
        case 11u: { // GranularFluid — Tait EOS pressure + corotated elastic deviatoric + SVD plasticity
            // EOS pressure: −k·((ρ/ρ₀)^γ − 1)·I
            let rho   = max(mat.rest_density / max(J, NUM_FLOOR), NUM_FLOOR);
            let ratio = rho / max(mat.rest_density, NUM_FLOOR);
            let press = max(mat.eos_stiffness * (pow(ratio, mat.eos_power) - 1.0), mat.pressure_floor);
            // Corotated elastic deviatoric: 2µ·h·dev[(F−R)·Fᵀ]
            let h      = p.hardening_scale;
            let R      = polar_r(F);
            let mu_eff = mat.mu * h;
            let coro   = 2.0 * mu_eff * (F - R) * transpose(F);
            let tr_c   = coro[0][0] + coro[1][1];
            let dev_c  = coro - (tr_c * 0.5) * I;
            // Small elastic volumetric term from λ — prevents total collapse under EOS alone
            let lam_e  = mat.lambda * h;
            let lam_vol = lam_e * (J - 1.0) * J * I;
            // Physical Kelvin--Voigt dissipation.  This exactly mirrors the
            // CPU branch: `sym = grad(v)+grad(v)^T`, `dev_sym = 2 D_dev`,
            // then sigma_visc = eta*dev_sym + zeta*div(v)*I.
            let sym_v = p.velocity_gradient + transpose(p.velocity_gradient);
            let tr_v  = sym_v[0][0] + sym_v[1][1];
            let dev_v = sym_v - (tr_v * 0.5) * I;
            let visc  = mat.dynamic_viscosity * dev_v
                      + mat.bulk_viscosity * (tr_v * 0.5) * I;
            tau = -press * I + dev_c + lam_vol + visc;
        }
        case 9u: { // Viscoelastic (Kelvin-Voigt) — elastic NeoHookean + viscous dashpot
            let j_min   = max(mat.volume_ratio_min, NUM_FLOOR);
            let J_vis   = clamp(J, j_min, 1.0 / j_min);
            let B       = F * transpose(F);
            let lnJ     = log(J_vis);
            let t_scale = 1.0 + mat.thermal_expansion * p.temperature;
            let mu_e    = mat.mu * t_scale;
            let lam_e   = mat.lambda * t_scale;
            let elastic = mu_e * (B - I) + (lam_e * lnJ) * I;
            let sym     = p.velocity_gradient + transpose(p.velocity_gradient);
            let d       = sym * 0.5;
            let tr_d    = d[0][0] + d[1][1];
            let d_dev   = d - (tr_d * 0.5) * I;
            tau = elastic + mat.dynamic_viscosity * d_dev;
        }
        default: { return mat2x2<f32>(); }
    }

    // Snow cohesion: compacted snow resists re-expansion. Only fires when Jp < 1 and J > 1.
    if mat.model == 4u && mat.cohesion_coeff > 0.0 && p.plastic_volume_ratio < 1.0 && J > 1.0 {
        tau = tau + mat.cohesion_coeff * p.plastic_volume_ratio * (J - 1.0) * J * I;
    }

    // Active stress. Viscoelastic (9) uses isotropic form (matches CPU viscoelastic.rs).
    // All other elastic models use directional F·(n₀⊗n₀)·Fᵀ (follows fiber deformation).
    if mat.active_stress_coeff > 0.0 && p.activation > 0.0 {
        if mat.model == 9u {
            tau = tau + (p.activation * mat.active_stress_coeff) * I;
        } else {
            let n  = p.activation_dir;
            let ls = dot(n, n);
            if ls > NUM_FLOOR {
                let n0      = n / sqrt(ls);
                let n_outer = mat2x2<f32>(n0 * n0.x, n0 * n0.y);
                tau = tau + F * ((p.activation * mat.active_stress_coeff) * n_outer) * transpose(F);
            } else {
                tau = tau + (p.activation * mat.active_stress_coeff) * I;
            }
        }
    }

    // Internal pre-stress (turgor-pressure-style, generic — see Particle::internal_pressure
    // doc). Isotropic -P*I, gated on the same 3 models that override pressure_scale() on the
    // CPU side (NeoHookean=2, Corotated=3, Viscoelastic=9) -- pressure_scale() is a fixed
    // per-model constant (1.0 or 0.0), not a per-instance tunable, so no new MaterialParams
    // field is needed, same style as the mat.model==4u snow-cohesion check above.
    if p.internal_pressure != 0.0 && (mat.model == 2u || mat.model == 3u || mat.model == 9u) {
        tau = tau - p.internal_pressure * I;
    }
    return tau;
}

// REAL MECHANISM, found by direct code inspection after
// dense-diagnostic tracing kept showing isolated/low-support particles near
// a wall spiking to J=20-46 with F starting near identity: this engine has
// TWO separately deliberate, separately TESTED design decisions for the
// strict fluid model -- `tait_pressure` is not clamped in tension
// (`tait_eos_is_not_pressure_clamped_in_tension`, fluid.rs) and J/volume is
// not clamped in its exponential update
// (`exponential_volume_update_is_not_j_clamped`, fluid.rs). Neither, in
// isolation, is wrong or explains this bug -- checked numerically: this
// scene's own real water eos_stiffness is only ~104 Pa (a deliberately
// derated, real-time-affordable value, see basic_fluids_gpu.rs's own doc),
// so raw Tait pressure already saturates at a small, bounded value
// (-eos_stiffness) well before any literature-standard cavitation floor
// (e.g. -1 atm) would ever engage -- a pressure floor alone would have been
// a dead end here, confirmed before writing any code.
//
// The REAL, confirmed mechanism is multiplicative, not either term alone:
// MLS-MPM's force-scatter is proportional to stress * volume. Stress is
// bounded (asymptotes at -eos_stiffness), but `p.volume` (used here,
// unclamped, exactly matching V=V0*J's own honest, tested update) is NOT --
// once a low-mass/isolated particle's J drifts even modestly above 1 (a
// single violent first-wall-impact substep is enough to start it), volume
// grows, so the SAME bounded stress produces a proportionally LARGER force,
// which (for that same low-mass particle) is a proportionally larger
// acceleration, growing J further next substep -- a genuine, self-
// reinforcing feedback loop that needs neither term individually unbounded.
//
// Fix, scoped to exactly this mechanism and nothing else: cap the
// volume CONSUMED BY THE FORCE COMPUTATION for the fluid branch, leaving
// the particle's own tracked `p.volume`/J state (and `tait_pressure`)
// completely untouched -- both existing tests above are unaffected, since
// neither exercises this function. `STRICT_FLUID_FORCE_VOLUME_RATIO_MAX`:
// an engineering ceiling (not a cited physical constant -- no
// paper gives "how expanded can a liquid MPM particle be before its
// force-scatter stops being trustworthy," same honest category as this
// exact GPU pipeline's own pre-existing STRICT_FLUID_J_MAX=50.0 exhaustion-
// backstop ceiling, step.rs), set well BELOW that existing 50.0 backstop so
// this catches the runaway while it is still a moderate, recoverable
// deviation instead of only after the backstop's own last-resort clamp.
const STRICT_FLUID_FORCE_VOLUME_RATIO_MAX: f32 = 4.0;

// stress_volume: strict fluids use their stored current volume. It is the
// authoritative V = V0 J state; F is only the common-particle
// diagnostic/phase-transition representation of the same scalar J.
// Elastic models use initial (reference) volume — J accounted for in Kirchhoff stress.
fn sv(p: Particle, mat: MaterialParams) -> f32 {
    switch mat.model {
        case 1u: {
            let v_max = p.initial_volume * STRICT_FLUID_FORCE_VOLUME_RATIO_MAX;
            return min(p.volume, v_max);
        }
        case 11u: {
            // GranularFluid: EOS is density-based — use current volume (tracks J each substep).
            return max(p.volume, NUM_FLOOR);
        }
        default: { return p.initial_volume; }
    }
}

const STATUS_INVALID_STATE: u32 = 1u;
const STATUS_FIXED_POINT_OVERFLOW: u32 = 2u;
// Leave headroom below i32::MAX so both the rounded contribution and the
// compare-exchange accumulator are representable without relying on overflow.
const FIXED_POINT_LIMIT_F: f32 = 2000000000.0;
const FIXED_POINT_LIMIT_I: i32 = 2000000000;

struct FixedPointDelta {
    value: i32,
    valid: bool,
}

fn report_solver_failure(code: u32, particle_index: u32) {
    let previous = atomicCompareExchangeWeak(&solver_status[0], 0u, code);
    if previous.exchanged {
        atomicStore(&solver_status[1], particle_index);
    }
    atomicAdd(&solver_status[2], 1u);
}

fn finite_scalar(value: f32) -> bool {
    return abs(value) <= 3.4e38;
}

fn finite_vec2(value: vec2<f32>) -> bool {
    return finite_scalar(value.x) && finite_scalar(value.y);
}

fn finite_mat2(value: mat2x2<f32>) -> bool {
    return finite_vec2(value[0]) && finite_vec2(value[1]);
}

const STRICT_FLUID_RELATIVE_TOLERANCE: f32 = 2e-4;

fn strict_fluid_state_is_admissible(p: Particle) -> bool {
    let j_f = det2(p.deformation_gradient);
    let j_volume = p.volume / p.initial_volume;
    let volume_error = abs(j_f - j_volume) / j_volume;
    let rho_volume = p.density * p.volume;
    let mass_error = abs(rho_volume - p.mass) / p.mass;
    return finite_vec2(p.x)
        && finite_vec2(p.v)
        && finite_mat2(p.velocity_gradient)
        && finite_mat2(p.deformation_gradient)
        && finite_scalar(p.mass)
        && p.mass > 0.0
        && finite_scalar(p.initial_volume)
        && p.initial_volume > 0.0
        && finite_scalar(p.volume)
        && p.volume > 0.0
        && finite_scalar(p.density)
        && p.density > 0.0
        && finite_scalar(j_f)
        && j_f > 0.0
        && finite_scalar(j_volume)
        && j_volume > 0.0
        && finite_scalar(volume_error)
        && volume_error <= STRICT_FLUID_RELATIVE_TOLERANCE
        && finite_scalar(rho_volume)
        && finite_scalar(mass_error)
        && mass_error <= STRICT_FLUID_RELATIVE_TOLERANCE;
}

fn strict_fluid_material_is_admissible(mat: MaterialParams) -> bool {
    return finite_scalar(mat.rest_density)
        && mat.rest_density > 0.0
        && finite_scalar(mat.eos_stiffness)
        && mat.eos_stiffness >= 0.0
        && finite_scalar(mat.eos_power)
        && mat.eos_power > 0.0
        && finite_scalar(mat.dynamic_viscosity)
        && mat.dynamic_viscosity >= 0.0
        && finite_scalar(mat.bulk_viscosity)
        && mat.bulk_viscosity >= 0.0
        && finite_scalar(mat.thermal_viscosity_coeff)
        && finite_scalar(mat.compression_limit)
        && mat.compression_limit >= 0.0
        && finite_scalar(mat.critical_shear_rate)
        && mat.critical_shear_rate >= 0.0
        && (mat.compression_limit == 0.0 || mat.critical_shear_rate > 0.0);
}

fn fixed_point_delta(value: f32, scale: f32, particle_index: u32) -> FixedPointDelta {
    let scaled = value * scale;
    if !(abs(scaled) <= FIXED_POINT_LIMIT_F) {
        report_solver_failure(STATUS_FIXED_POINT_OVERFLOW, particle_index);
        return FixedPointDelta(0, false);
    }
    return FixedPointDelta(i32(round(scaled)), true);
}

// WebGPU exposes integer atomics only. This compare-exchange loop is an
// explicit admission test: a contribution which would overflow is rejected
// before the integer addition, rather than wrapping or being velocity-clamped.
fn atomic_add_grid_checked(
    index: u32,
    value: f32,
    scale: f32,
    particle_index: u32,
) -> bool {
    if atomicLoad(&solver_status[0]) != 0u {
        return false;
    }
    let delta = fixed_point_delta(value, scale, particle_index);
    if !delta.valid {
        return false;
    }
    loop {
        let old = atomicLoad(&grid_atomic[index]);
        if (delta.value > 0 && old > FIXED_POINT_LIMIT_I - delta.value)
            || (delta.value < 0 && old < -FIXED_POINT_LIMIT_I - delta.value)
        {
            report_solver_failure(STATUS_FIXED_POINT_OVERFLOW, particle_index);
            return false;
        }
        let next = old + delta.value;
        let result = atomicCompareExchangeWeak(&grid_atomic[index], old, next);
        if result.exchanged {
            return true;
        }
    }
    return false;
}

fn atomic_add_grip_checked(
    index: u32,
    value: f32,
    scale: f32,
    particle_index: u32,
) -> bool {
    if atomicLoad(&solver_status[0]) != 0u {
        return false;
    }
    let delta = fixed_point_delta(value, scale, particle_index);
    if !delta.valid {
        return false;
    }
    loop {
        let old = atomicLoad(&grip_grid_atomic[index]);
        if (delta.value > 0 && old > FIXED_POINT_LIMIT_I - delta.value)
            || (delta.value < 0 && old < -FIXED_POINT_LIMIT_I - delta.value)
        {
            report_solver_failure(STATUS_FIXED_POINT_OVERFLOW, particle_index);
            return false;
        }
        let next = old + delta.value;
        let result = atomicCompareExchangeWeak(&grip_grid_atomic[index], old, next);
        if result.exchanged {
            return true;
        }
    }
    return false;
}

fn atomic_add_material_mass_checked(
    index: u32,
    value: f32,
    particle_index: u32,
) -> bool {
    if atomicLoad(&solver_status[0]) != 0u {
        return false;
    }
    let delta = fixed_point_delta(value, MASS_ATOMIC_SCALE, particle_index);
    if !delta.valid {
        return false;
    }
    loop {
        let old = atomicLoad(&material_mass_atomic[index]);
        if (delta.value > 0 && old > FIXED_POINT_LIMIT_I - delta.value)
            || (delta.value < 0 && old < -FIXED_POINT_LIMIT_I - delta.value)
        {
            report_solver_failure(STATUS_FIXED_POINT_OVERFLOW, particle_index);
            return false;
        }
        let next = old + delta.value;
        let result = atomicCompareExchangeWeak(&material_mass_atomic[index], old, next);
        if result.exchanged {
            return true;
        }
    }
    return false;
}

@compute @workgroup_size(64, 1, 1)
fn p2g_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= step_params.particle_count { return; }
    if atomicLoad(&solver_status[0]) != 0u { return; }
    let p_idx = sorted_particle_ids[gid.x];

    let p   = particles[p_idx];
    let res = step_params.grid_res;
    let dt  = step_params.dt;
    let mat = materials[p.material_id];

    // Sleeping particles still scatter normally — their mass+stress is exactly what
    // provides support to anything resting on top of them. Skipping P2G for sleeping
    // particles (an earlier version of this code did) makes them invisible to the grid:
    // an awake neighbor stacked on a sleeping one would suddenly find no support beneath
    // it, generating permanent unresolvable jitter at every awake/asleep boundary — the
    // pile could never fully settle. Frozen (x, v, F) means the SAME scatter contribution
    // every substep, so this is deterministic, not wasted-but-harmless extra work: it's
    // the actual support mechanism. The real savings are in g2p/particles_update/
    // force_fields, which skip recomputing things that provably don't change for a
    // particle whose state is frozen — not in skipping the scatter itself.

    // An invalid state would corrupt the i32 atomics. Record it so strict
    // WC-MPM never turns a failed update into an omitted particle.
    if !finite_vec2(p.x)
        || !finite_vec2(p.v)
        || !finite_mat2(p.velocity_gradient)
        || !finite_mat2(p.deformation_gradient)
        || !finite_scalar(p.mass)
        || !(p.mass > 0.0)
        || !finite_scalar(p.initial_volume)
        || !(p.initial_volume > 0.0)
        || !finite_scalar(p.volume)
        || !(p.volume > 0.0)
        || !finite_scalar(p.density)
        || !(p.density > 0.0)
    {
        report_solver_failure(STATUS_INVALID_STATE, p_idx);
        return;
    }
    if mat.model == 1u
        && (!strict_fluid_state_is_admissible(p)
            || !strict_fluid_material_is_admissible(mat))
    {
        // Do not repair an incoherent constitutive state. G2P would otherwise
        // overwrite F/rho from V and conceal the violation from the caller.
        report_solver_failure(STATUS_INVALID_STATE, p_idx);
        return;
    }

    let tau   = kirchhoff(p, mat);
    let vol   = sv(p, mat);
    let scale = -vol * step_params.kernel_d_inverse * dt;
    if !finite_mat2(tau) || !finite_scalar(vol) || !(vol > 0.0) || !finite_scalar(scale) {
        report_solver_failure(STATUS_INVALID_STATE, p_idx);
        return;
    }

    let base = vec2<i32>(i32(p.x.x), i32(p.x.y));

    // Separable quadratic B-spline: only 3 distinct x-offsets and 3 distinct y-offsets
    // occur across the 9-cell neighborhood (di, dj each range over {-1,0,1}), so the
    // 1D weight only needs computing 3+3=6 times, not fresh for all 9 combinations
    // (18 calls) as a naive nested loop does. Matches the reference algorithm's own
    // technique -- Hu et al.'s mls-mpm88 (SIGGRAPH 2018) precomputes separable per-axis
    // weights the same way, cross-multiplying them per cell instead of recomputing the
    // 2D weight from scratch every iteration.
    var wx: array<f32, 3>;
    var wy: array<f32, 3>;
    var dx: array<f32, 3>;
    var dy: array<f32, 3>;
    for (var k: i32 = 0; k <= 2; k++) {
        let di = k - 1;
        dx[k] = f32(base.x + di) + CELL_CENTER_OFFSET - p.x.x;
        dy[k] = f32(base.y + di) + CELL_CENTER_OFFSET - p.x.y;
        wx[k] = bspline_w(dx[k]);
        wy[k] = bspline_w(dy[k]);
    }

    for (var ki: i32 = 0; ki <= 2; ki++) {
        let cx = base.x + ki - 1;
        if cx < 0 || cx >= i32(res) { continue; }
        for (var kj: i32 = 0; kj <= 2; kj++) {
            let cy = base.y + kj - 1;
            if cy < 0 || cy >= i32(res) { continue; }

            let cell_dist = vec2<f32>(dx[ki], dy[kj]);
            let w = wx[ki] * wy[kj];

            let apic_v    = p.v + p.velocity_gradient * cell_dist;
            let mass_w    = w * p.mass;
            let apic_mom  = mass_w * apic_v;
            let stress_mom = (scale * w) * (tau * cell_dist);

            let base4 = (u32(cy) * res + u32(cx)) * 4u;
            if !atomic_add_grid_checked(
                base4 + 0u, apic_mom.x + stress_mom.x, MOM_ATOMIC_SCALE, p_idx
            ) { return; }
            if !atomic_add_grid_checked(
                base4 + 1u, apic_mom.y + stress_mom.y, MOM_ATOMIC_SCALE, p_idx
            ) { return; }
            if !atomic_add_grid_checked(
                base4 + 2u, mass_w, MASS_ATOMIC_SCALE, p_idx
            ) { return; }

            // Multi-field contact (GPU port, first slice): additive second scatter for
            // the "grip" field (contact_group != 0), exactly mirroring the total-field
            // scatter above — same weights, same stress/APIC contributions — into the
            // separate grip_grid accumulator. No-op (branch not taken) for every
            // particle with contact_group == 0, matching CPU's zero-cost-when-unused
            // property (`scatter_particles_to_grid`'s own doc: "a no-op call for every
            // particle with contact_group == 0").
            if p.contact_group != 0u {
                if !atomic_add_grip_checked(
                    base4 + 0u, apic_mom.x + stress_mom.x, MOM_ATOMIC_SCALE, p_idx
                ) { return; }
                if !atomic_add_grip_checked(
                    base4 + 1u, apic_mom.y + stress_mom.y, MOM_ATOMIC_SCALE, p_idx
                ) { return; }
                if !atomic_add_grip_checked(
                    base4 + 2u, mass_w, MASS_ATOMIC_SCALE, p_idx
                ) { return; }
            }

            // `ColorMode::GridVolume`'s opt-in per-cell per-material mass scatter --
            // real, gated cost: skipped entirely (branch not taken) when disabled,
            // matching every other opt-in GPU subsystem's zero-cost-when-unused gate.
            if material_mass_params.enabled != 0u {
                let cell_idx = u32(cy) * res + u32(cx);
                let slot = p.material_id % MAX_RENDER_MATERIAL_SLOTS;
                if !atomic_add_material_mass_checked(
                    cell_idx * MAX_RENDER_MATERIAL_SLOTS + slot, mass_w, p_idx
                ) { return; }
            }
        }
    }
}

// Multi-field contact (GPU port, first slice) — mirrors CPU's `gather_contact_point_cloud`
// (transfer.rs): a SECOND per-particle pass, run AFTER p2g_main has fully scattered grip
// mass (wgpu inserts the necessary barrier between separate compute dispatches
// automatically, same guarantee particle_sort's own multi-pass sequence already relies
// on). For each of a particle's 9 stencil nodes, if that node's grip mass (just written
// by p2g_main) is nonzero, atomically claims a slot in that node's point-cloud bucket and
// records this particle's (position, label). Labeling and the "only where grip already
// registered" gating exactly match CPU's `add_contact_point`/`gather_contact_point_cloud`
// semantics — see those functions' doc comments in `transfer.rs`/`grid/mod.rs` for the
// full rationale (this is what lets the LR normal fit ignore particles far from any real
// contact interface, not just cheaply skip the whole pass).
@compute @workgroup_size(64, 1, 1)
fn gather_contact_points_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= step_params.particle_count { return; }
    if atomicLoad(&solver_status[0]) != 0u { return; }
    let p_idx = sorted_particle_ids[gid.x];
    let p = particles[p_idx];
    if !(dot(p.x, p.x) >= 0.0) { return; }

    let res = step_params.grid_res;
    let label = select(-1.0, 1.0, p.contact_group != 0u);

    // Real gate, not an optimization shortcut: only a particle whose OWN home cell
    // already has nonzero grip mass this substep is near a genuine contact interface
    // (matches CPU's `add_contact_point`, which only ever appends to an ALREADY-
    // existing `contact_cells` entry — the CPU equivalent of "grip mass already
    // registered here"). Checking one representative cell (not all 9 stencil cells)
    // is deliberate: bucketing is per dedicated contact-block now (see
    // MAX_POINTS_PER_BLOCK's doc), and resolve_contact's gather_local_points scans a
    // node's own block PLUS its neighbors, so a particle recorded once in its own
    // block is already visible to every node that could plausibly need it — recording
    // once per particle avoids redundantly writing the same particle into the same
    // block bucket up to 9 times. Note this partition is now finer than P2G's own
    // block_size (that's the whole point of the re-partition), so a
    // particle's 3×3 cell stencil CAN span multiple contact blocks — still correct:
    // gather_local_points's own 3×3 NEIGHBOR-BLOCK scan is exactly what covers that.
    let home_x = clamp(u32(p.x.x), 0u, res - 1u);
    let home_y = clamp(u32(p.x.y), 0u, res - 1u);
    let home_idx = home_y * res + home_x;
    let grip_mass_bits = atomicLoad(&grip_grid_atomic[home_idx * 4u + 2u]);
    if grip_mass_bits <= 0 { return; }

    let block = contact_block_index(p.x, res);
    // NOTE for any future reader of `contact_point_counts`: this counter keeps
    // incrementing past MAX_POINTS_PER_BLOCK even though writes beyond it are dropped
    // below (an overflow signal, not silently capped) — any consumer must
    // clamp its own iteration to `min(count, MAX_POINTS_PER_BLOCK)`, never trust the
    // raw count as the number of VALID slots in `contact_points`.
    let slot_in_block = atomicAdd(&contact_point_counts[block], 1u);
    if slot_in_block >= MAX_POINTS_PER_BLOCK { return; }
    let slot = block * MAX_POINTS_PER_BLOCK + slot_in_block;
    contact_points[slot] = vec4<f32>(p.x.x, p.x.y, label, 0.0);
}
