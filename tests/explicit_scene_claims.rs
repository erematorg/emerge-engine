//! Three claims about the explicit solver, each on its own scene: where the
//! acoustic step factor (CFL) breaks on a hard impact, that water under tension
//! stops at the vapour pressure of its own temperature, and that
//! overconsolidated clay settles less.

extern crate emerge_engine as emerge;

use emerge::materials::{CavitatingEosTable, CavitatingFluidMaterial, Elastic};
use emerge::{
    FromSI, NaccMaterial, NaccProps, NeoHookeanMaterial, SimConfig, Simulation, SlipBoundary,
    SpawnRegion,
};
use glam::{IVec2, Mat2, Vec2};

const GRID: usize = 64;

/// Kinetic, stored and gravitational energy, in grid units. The stored part
/// is the potential the Neo-Hookean stress derives from (Simo-Pister split,
/// plane strain): `W = mu/2 (tr(B)/J - 2) + k/2 (ln J)^2`, `k = lambda + mu`.
fn block_energy(sim: &Simulation, (lambda, mu): (f32, f32), floor: f32) -> f64 {
    let g = sim.config().gravity.length();
    sim.particles()
        .iter()
        .map(|p| {
            let f = p.deformation_gradient;
            let j = f.determinant();
            let tr_b = f.x_axis.length_squared() + f.y_axis.length_squared();
            let ln_j = j.ln();
            let stored = 0.5 * mu * (tr_b / j - 2.0) + 0.5 * (lambda + mu) * ln_j * ln_j;
            f64::from(p.mass * (0.5 * p.v.length_squared() + g * (p.x.y - floor)))
                + f64::from(stored * p.initial_volume)
        })
        .sum()
}

/// Whether a soft block dropped from `drop_m`, tilted by `tilt`, breaks
/// within 0.6 s at the step factor `factor`: a value that is not finite, a
/// particle off the grid, a volume a quarter or four times its own, a state
/// projected back, or an energy a tenth of the drop's above the start, where
/// nothing can add any.
fn block_breaks(factor: f32, drop_m: f32, tilt: f32) -> bool {
    const DX_M: f32 = 0.01;
    let side = IVec2::new(8, 8);
    let props = Elastic {
        e_pa: 2.0e5,
        nu: 0.3,
        rho_kg_m3: 1000.0,
    };
    let config = SimConfig {
        min_dt: 1.0e-8,
        max_substeps_per_step: 4096,
        material_cfl_coefficient: factor,
        ..SimConfig::earth(GRID, DX_M, 0.001)
    };
    let material = NeoHookeanMaterial::from_physical(&props, &config);
    let floor = config.boundary_thickness as f32;
    let half = side.as_vec2() * 0.5;
    let below = half.x * tilt.sin() + half.y * tilt.cos();
    let centre = Vec2::new(GRID as f32 * 0.5, floor + drop_m / DX_M + below);
    let spawn = SpawnRegion {
        spacing: 0.5,
        box_size: side,
        box_center: centre,
        material_id: 0,
        initial_velocity_scale: 0.0,
        ..SpawnRegion::for_sim(&config)
    }
    .mass_from(&props, &config);
    let mut sim = Simulation::new(config, spawn)
        .with_default_material(Box::new(material))
        .with_boundary(Box::new(SlipBoundary::new(config.boundary_thickness)));
    let turn = Mat2::from_angle(tilt);
    // The block is laid flat on the lattice, then tilted.
    for x in &mut sim.particles_mut().x {
        *x = centre + turn * (*x - centre);
    }
    let lame = (material.lambda, material.mu);
    let mass: f32 = sim.particles().mass.iter().sum();
    let drop = f64::from(mass * config.gravity.length() * drop_m / DX_M);
    let start = block_energy(&sim, lame, floor);
    (0..600).any(|_| {
        sim.step();
        let snap = sim.diagnostics_snapshot();
        let energy = block_energy(&sim, lame, floor);
        snap.non_finite_particle_values > 0
            || snap.non_finite_grid_values > 0
            || snap.out_of_bounds_particles > 0
            || snap.min_deformation_j < 0.25
            || snap.max_deformation_j > 4.0
            || snap.j_projection_count > 0
            || !energy.is_finite()
            || energy - start > 0.1 * drop
    })
}

/// The margin behind `SimConfig::material_cfl_coefficient`: five drops, 10 to
/// 30 cm, flat and tilted, all hold at 0.9, 1.8 times the default, and all
/// break at 1.2.
#[test]
fn an_impact_holds_well_above_the_default_step_factor() {
    assert_eq!(
        SimConfig::earth(GRID, 0.01, 0.001).material_cfl_coefficient,
        0.5
    );
    let drops = [
        (0.1, 0.0),
        (0.2, 0.0),
        (0.3, 0.0),
        (0.3, 10.0f32),
        (0.3, 30.0),
    ];
    for (drop_m, tilt) in drops {
        let tilt = tilt.to_radians();
        assert!(
            !block_breaks(0.9, drop_m, tilt),
            "broke at 0.9: {drop_m} m, {tilt} rad"
        );
        assert!(
            block_breaks(1.2, drop_m, tilt),
            "held at 1.2: {drop_m} m, {tilt} rad"
        );
    }
}

/// Water that can cavitate, from the temperature `coldest_k` up: the values of
/// `basic_boiling` and `basic_cavitation`. Its sound is slowed to 60 m/s and its
/// vapour is six times lighter than the liquid, not 1700, to afford the step.
fn cavitating_water(coldest_k: f32) -> CavitatingEosTable {
    let (liquid_kg_m3, liquid_sound_m_s, tait_exponent) = (1000.0, 60.0, 7.0);
    let (vapour_kg_m3, vapour_adiabatic_index) = (liquid_kg_m3 / 6.0, 1.33);
    let least_sound_m_s = 1.0;
    CavitatingEosTable::build(
        liquid_kg_m3,
        liquid_sound_m_s,
        tait_exponent,
        vapour_kg_m3,
        vapour_adiabatic_index,
        least_sound_m_s,
        coldest_k,
    )
}

/// Three columns of the same water at 20, 60 and 90 C, put under tension by
/// their two edges: the pressure of each falls to the saturation pressure of its own
/// temperature and stops there, within 2 %, so the hottest cavitates first.
/// Weightless: a resting liquid packs its particles below the level its own
/// volume says (`KNOWN_LIMITATIONS.md`).
#[test]
fn water_under_tension_stops_at_its_vapour_pressure() {
    const DX_M: f32 = 0.02;
    const COLUMN_X: [f32; 3] = [14.0, 32.0, 50.0];
    const TEMPERATURE_K: [f32; 3] = [293.15, 333.15, 363.15];
    let side = IVec2::new(10, 10);
    let mut config = SimConfig {
        min_dt: 1.0e-7,
        max_substeps_per_step: 512,
        ..SimConfig::earth(GRID, DX_M, 0.001)
    };
    config.gravity = Vec2::ZERO;
    let water = cavitating_water(TEMPERATURE_K[0]);
    let (viscosity_pa_s, least_volume_ratio, largest_volume_ratio) = (1.0e-3, 0.5, 6.0);
    let material = CavitatingFluidMaterial::new(
        cavitating_water(TEMPERATURE_K[0]),
        DX_M,
        viscosity_pa_s,
        least_volume_ratio,
        largest_volume_ratio,
    );
    let spawn = |slot: usize| SpawnRegion {
        spacing: 0.5,
        box_size: side,
        box_center: Vec2::new(COLUMN_X[slot], 32.0),
        material_id: 0,
        mass_override: Some(1000.0 * (0.5 * DX_M).powi(2)),
        initial_velocity_scale: 0.0,
        ..SpawnRegion::for_sim(&config)
    };
    let mut sim = Simulation::new(config, spawn(0))
        .with_default_material(Box::new(material))
        .with_boundary(Box::new(SlipBoundary::new(config.boundary_thickness)));
    let _ = sim.add_body(spawn(1));
    let _ = sim.add_body(spawn(2));
    let column = sim.particles().len() / 3;
    for (i, t) in sim.particles_mut().temperature.iter_mut().enumerate() {
        *t = TEMPERATURE_K[i / column];
    }
    let mut lowest = [f32::MAX; 3];
    for _ in 0..300 {
        // Each column's two edges are drawn apart at 1.8 m/s.
        let particles = sim.particles_mut();
        for i in 0..particles.len() {
            let from_middle = particles.x[i].x - COLUMN_X[i / column];
            if from_middle.abs() > side.x as f32 * 0.5 - 1.0 {
                particles.v[i].x = 1.8 / DX_M * from_middle.signum();
            }
        }
        sim.step();
        for (i, p) in sim.particles().iter().enumerate() {
            let gauge = water
                .reconstruct(p.temperature)
                .pressure_gauge_pa(p.density / (DX_M * DX_M));
            lowest[i / column] = lowest[i / column].min(gauge);
        }
    }
    let floors = TEMPERATURE_K.map(|t| water.reconstruct(t).p_v_gauge_pa);
    for (reached, floor) in lowest.into_iter().zip(floors) {
        assert!(
            (reached / floor - 1.0).abs() <= 0.02,
            "reached {reached} Pa for a vapour pressure of {floor} Pa (gauge)"
        );
    }
    assert!(lowest[0] < lowest[1] && lowest[1] < lowest[2]);
}

/// Three samples of one kaolin, with preconsolidation pressures of 0, 2 and
/// 10 kPa (the largest load each has carried): under their own weight, the
/// larger that pressure, the higher the sample stays. Clay from Muir Wood, Mackenzie and Chan 1992 (Cambridge true triaxial tests);
/// the stiffness is its `v p' / kappa` at 10 kPa.
#[test]
fn overconsolidated_clay_settles_less() {
    const DX_M: f32 = 0.005;
    const SAMPLE_X: [f32; 3] = [12.0, 32.0, 52.0];
    let side = IVec2::new(12, 16);
    let props = [0.0, 2.0e3, 10.0e3].map(|preconsolidation_pa| NaccProps {
        elastic: Elastic {
            e_pa: 1.27e6,
            nu: 0.270,
            rho_kg_m3: 1645.0,
        },
        friction: 0.577,
        cohesion: 0.0,
        compression_index: 0.245,
        swelling_index: 0.027,
        void_ratio: 1.479,
        preconsolidation_pa,
    });
    let config = SimConfig {
        min_dt: 1.0e-6,
        max_substeps_per_step: 256,
        ..SimConfig::earth(GRID, DX_M, 0.001)
    };
    let spawn = |slot: usize| {
        SpawnRegion {
            spacing: 0.5,
            box_size: side,
            box_center: Vec2::new(SAMPLE_X[slot], 2.0 + side.y as f32 * 0.5),
            material_id: slot as u32,
            initial_velocity_scale: 0.0,
            ..SpawnRegion::for_sim(&config)
        }
        .mass_from(&props[slot], &config)
    };
    let clay = |slot: usize| Box::new(NaccMaterial::from_physical(&props[slot], &config));
    let mut sim = Simulation::new(config, spawn(0))
        .with_default_material(clay(0))
        .with_material(1, clay(1))
        .with_material(2, clay(2))
        .with_boundary(Box::new(SlipBoundary::new(config.boundary_thickness)));
    let _ = sim.add_body(spawn(1));
    let _ = sim.add_body(spawn(2));
    for _ in 0..500 {
        sim.step();
    }
    let mut top = [f32::MIN; 3];
    for p in sim.particles().iter() {
        let slot = p.material_id as usize;
        top[slot] = top[slot].max(p.x.y);
    }
    assert!(top[0] < top[1] && top[1] < top[2], "tops {top:?} cells");
}
