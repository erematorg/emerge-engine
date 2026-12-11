//! The GPU path refuses `SimConfig::total_lagrangian` before it asks for an
//! adapter, so these tests run on a machine without a GPU: the refusal
//! panics at the top of each constructor, ahead of `request_adapter`, and
//! never reaches wgpu.

use super::*;
use crate::materials::registry::MaterialRegistry;
use crate::materials::{FromSI, NeoHookeanMaterial};
use crate::solver::config::SimConfig;
use crate::spacetime::solver::total_lagrangian_solids::TotalLagrangianConfig;
use glam::Vec2;

fn precise_config() -> SimConfig {
    SimConfig {
        total_lagrangian: Some(TotalLagrangianConfig::new(1e-2)),
        ..SimConfig::standard(32, 0.1, Vec2::new(0.0, -0.3))
    }
}

fn registry(config: &SimConfig) -> MaterialRegistry {
    let mat = NeoHookeanMaterial::from_physical(
        &crate::materials::physical_props::Elastic {
            e_pa: 30.0e3,
            nu: 0.45,
            rho_kg_m3: 1000.0,
        },
        config,
    );
    MaterialRegistry::with_default(Box::new(mat))
}

#[test]
#[should_panic(expected = "the GPU path does not support the total Lagrangian solid path")]
fn new_refuses_the_precise_path_before_any_adapter() {
    let config = precise_config();
    let registry = registry(&config);
    let _ = pollster::block_on(GpuSimulation::new(config, Vec::new(), registry));
}

#[test]
#[should_panic(expected = "leave it off or run the CPU path")]
fn the_shared_check_refuses_the_flag_for_with_device_too() {
    refuse_total_lagrangian(&precise_config());
}

#[test]
fn the_shared_check_lets_the_explicit_path_through() {
    refuse_total_lagrangian(&SimConfig::standard(32, 0.1, Vec2::new(0.0, -0.3)));
}
