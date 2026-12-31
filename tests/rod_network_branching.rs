//! `rod::network` branching: the junction point is a shared array index (both
//! the trunk's last edge and the branch's first edge reference it), not two synchronized
//! `Rod`s. Checks internal force consistency at a branch vertex and that a branch
//! measurably loads the trunk through that shared point.

extern crate emerge_engine as emerge;
use emerge::fields::EARTH_GRAVITY_M_S2;
use emerge::rod::{RodMaterial, YBranchSpec, build_y_branch, network_cfl_dt, step_network};
use glam::Vec2;

#[test]
fn straight_y_branch_at_rest_has_zero_force() {
    let net = build_y_branch(YBranchSpec {
        trunk_start: Vec2::new(0.0, 0.0),
        junction: Vec2::new(0.0, 5.0),
        branch_end: Vec2::new(3.0, 8.0),
        n_trunk_points: 6,
        n_branch_points: 5,
        linear_density_kg_per_m: 0.3,
        dx_meters: 1.0,
        ea: 1000.0,
        ei: 10.0,
        axial_damping: 0.0,
        bending_damping: 0.0,
    });
    let force = emerge::rod::compute_network_internal_forces(&net, 1.0);
    for (i, f) in force.iter().enumerate() {
        assert!(
            f.length() < 1.0e-3,
            "straight Y-branch at rest length/curvature should have zero internal force, point {i}: {f:?}"
        );
    }
}

#[test]
fn branch_measurably_loads_the_trunk_through_the_shared_junction() {
    let n_trunk_points = 8;
    let junction_idx = n_trunk_points - 1; // real shared point -- part of the trunk too
    let build = |with_branch: bool| {
        let n_branch = if with_branch { 6 } else { 2 };
        let mut net = build_y_branch(YBranchSpec {
            trunk_start: Vec2::new(0.0, 20.0),
            junction: Vec2::new(0.0, 15.0),
            branch_end: Vec2::new(4.0, 12.0),
            n_trunk_points,
            n_branch_points: n_branch,
            linear_density_kg_per_m: 0.3,
            dx_meters: 1.0,
            ea: 3.0e4 * 0.02 * 0.01,
            ei: 3.0e4 * 0.02_f32.powi(3) * 0.01 / 12.0,
            axial_damping: 5.0,
            bending_damping: 0.5,
        });
        net.pinned[0] = 1;
        if !with_branch {
            // "No branch" baseline: zero stiffness strictly beyond the junction (branch-only
            // points/edges) so it neither stretch- nor bend-resists the trunk. Must be `>
            // junction_idx`, not `>=` -- junction_idx is shared with the trunk, not branch-only.
            for edge in net.edges.iter_mut() {
                if edge.a > junction_idx || edge.b > junction_idx {
                    edge.ea = 0.0;
                }
            }
            for bv in net.bending.iter_mut() {
                if bv.p0 > junction_idx || bv.p1 > junction_idx || bv.p2 > junction_idx {
                    bv.ei = 0.0;
                }
            }
        }
        net
    };

    let mut with_branch = build(true);
    let mut without_branch = build(false);

    let gravity = Vec2::new(0.0, -0.3);
    let dx_meters = 1.0;
    let mut elapsed = 0.0_f32;
    while elapsed < 2.0 {
        let dt = network_cfl_dt(&with_branch, 0.4)
            .min(network_cfl_dt(&without_branch, 0.4))
            .min(0.002);
        step_network(&mut with_branch, gravity, dx_meters, dt);
        step_network(&mut without_branch, gravity, dx_meters, dt);
        elapsed += dt;
    }

    let sag_with_branch = 15.0 - with_branch.x[junction_idx].y;
    let sag_without_branch = 15.0 - without_branch.x[junction_idx].y;

    assert!(
        sag_with_branch > sag_without_branch + 0.02,
        "trunk should sag measurably more with a real branch loading it through the shared \
         junction: with_branch={sag_with_branch:.4} without_branch={sag_without_branch:.4}"
    );
}

/// A trunk with one branch settles under its own weight, standing, bent as far
/// as beam theory allows.
///
/// A 6 cm trunk and a 4 cm branch at 40 degrees, 3 by 1 mm, E = 1e7 Pa (plant
/// parenchyma, Niklas 1992), 10 g/m, clamped by its two lowest points. The
/// branch's weight puts the moment `w b^2 sin(40) / 2` on the trunk, and a
/// cantilever of length L under a moment M moves its end `M L^2 / (2 EI)` aside.
#[test]
fn y_branch_settles_standing_under_its_own_weight() {
    let dx_meters = 0.01;
    let gravity = Vec2::new(0.0, -EARTH_GRAVITY_M_S2 / dx_meters);
    let (trunk_m, branch_m, angle) = (0.06_f32, 0.04_f32, 40.0_f32.to_radians());
    let (young_pa, width_m, thickness_m) = (1.0e7_f32, 0.003_f32, 0.001_f32);
    let ea = young_pa * width_m * thickness_m;
    let ei = young_pa * width_m.powi(3) * thickness_m / 12.0;
    let linear_density = 0.01; // kg/m
    let n_trunk_points = 8;
    let trunk_start = Vec2::new(32.0, 4.0);
    let junction = trunk_start + Vec2::new(0.0, trunk_m / dx_meters);
    let branch_end = junction + Vec2::new(angle.sin(), angle.cos()) * (branch_m / dx_meters);
    // Damping critical for one segment of the trunk.
    let segment_m = trunk_m / (n_trunk_points as f32 - 1.0);
    let (axial_damping, bending_damping) =
        RodMaterial::critical_damping(segment_m, linear_density * segment_m, ea, ei);

    let mut net = build_y_branch(YBranchSpec {
        trunk_start,
        junction,
        branch_end,
        n_trunk_points,
        n_branch_points: 6,
        linear_density_kg_per_m: linear_density,
        dx_meters,
        ea,
        ei,
        axial_damping,
        bending_damping,
    });
    net.pinned[0] = 1;
    net.pinned[1] = 1;

    let seconds = 60.0;
    let mut t = 0.0_f32;
    while t < seconds {
        let dt = network_cfl_dt(&net, 0.4).min(seconds - t);
        step_network(&mut net, gravity, dx_meters, dt);
        t += dt;
    }

    let weight_n_per_m = linear_density * EARTH_GRAVITY_M_S2;
    let end_offset = |moment: f32, length: f32| moment * length * length / (2.0 * ei);
    let flat_moment = weight_n_per_m * branch_m * branch_m / 2.0;
    // At least: the moment of the shape as built, on the trunk above its clamp.
    let least = end_offset(flat_moment * angle.sin(), trunk_m - segment_m);
    // At most: the branch laid flat, on the whole trunk, magnified by the
    // weight riding on the bent shape, 1 / (1 - P / P_Euler). The trunk's own
    // weight counts for 0.315 of itself (Greenhill's load over Euler's).
    let load = weight_n_per_m * (branch_m + 0.315 * trunk_m);
    let euler = std::f32::consts::PI.powi(2) * ei / (4.0 * trunk_m * trunk_m);
    let most = end_offset(flat_moment, trunk_m) / (1.0 - load / euler);
    let junction_idx = n_trunk_points - 1;
    let offset = (net.x[junction_idx].x - junction.x) * dx_meters;
    assert!(
        offset > least && offset < most,
        "junction {offset} m aside, beam theory gives {least} to {most}"
    );

    // Settled: less motion left than a swing of 1 % of that least offset at
    // the trunk's first frequency, 3.516 sqrt(EI / linear density) / L^2.
    let omega = 3.516 / (trunk_m * trunk_m) * (ei / linear_density).sqrt();
    let still = omega * 0.01 * least / dx_meters;
    let speed = net.v.iter().fold(0.0_f32, |m, v| m.max(v.length()));
    assert!(
        speed < still,
        "still moving at {speed} cells/s, over {still}"
    );

    // Standing: the branch still rises from the junction.
    assert!(net.x[net.len() - 1].y > net.x[junction_idx].y);
}
