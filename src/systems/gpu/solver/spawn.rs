//! Particle-population lifecycle on `GpuSimulation`: spawning (which
//! reallocates the per-particle GPU buffers) and CPU<->GPU resync.
//!
//! Split out of `gpu/solver/mod.rs` -- distinct from construction (mod.rs),
//! read-only queries (queries.rs), particle mutation (particles.rs), and the
//! actual dispatch loop (step.rs).

use crate::grid::Grid;
use crate::particle::Particle;
use crate::solver::LcgRng;
use crate::solver::density::estimate_particle_volumes_local;
use crate::solver::initialize_particles;

use super::GpuSimulation;
use super::build_bind_group_pool;

impl GpuSimulation {
    /// Append a new particle region to the simulation.
    ///
    /// Generates particles CPU-side, appends to the internal mirror, recomputes
    /// initial volumes for just the new group (local-only, same technique CPU's
    /// `Simulation::add_body` already uses -- see `estimate_particle_volumes_local`'s
    /// doc), then uploads the new particles.
    ///
    /// GPU buffer growth is amortized (Vec-style doubling), not exact-fit every call:
    /// when the new total still fits within `particle_capacity`, this is a sub-range
    /// `write_buffer` of just the new particles -- no reallocation, no bind group
    /// rebuild. Only the rarer call that exceeds capacity pays the full
    /// reallocate + reupload-everything + rebuild-bind-groups cost, and it grows
    /// capacity generously (`max(new total, capacity * 2)`) so subsequent spawns
    /// stay on the fast path (issue #6: the host application spawns per creature and terrain chunk).
    ///
    /// Returns the index range the new particles occupy in the internal mirror.
    /// The host application uses this as `creature_id → particle_range` for ownership tracking.
    ///
    /// Call before `step_frame` -- mid-frame spawning is not supported.
    pub fn spawn_region(
        &mut self,
        spawn: crate::solver::config::SpawnRegion,
    ) -> std::ops::Range<usize> {
        let start = self.particles.len();
        spawn.validate_for_sim(&self.config);
        debug_assert!(
            self.registry.is_registered(spawn.material_id),
            "spawn_region: material_id {} is not registered -- call solver.set_material({}, ...) first",
            spawn.material_id,
            spawn.material_id
        );
        let mut rng = LcgRng::new(spawn.rng_seed);
        let declared = spawn.declared_mass(self.registry.get(spawn.material_id));
        let new_particles = initialize_particles(&self.config, spawn, &mut rng);
        self.particles
            .extend(new_particles.into_iter().map(|mut p| {
                if let Some(mass) = declared {
                    p.mass = mass;
                }
                p
            }));
        let n = self.particles.len();

        // Local-only volume estimate for the new group -- only scatters/gathers near
        // the new particles' own AABB, not the whole particle set (see import doc).
        let mut tmp_grid = Grid::new(self.config.grid_res);
        {
            let mut tmp_soa = crate::particle::Particles::from(std::mem::take(&mut self.particles));
            estimate_particle_volumes_local(&mut tmp_soa, &mut tmp_grid, None, n, start, true);
            self.particles = tmp_soa.to_vec();
        }

        if n <= self.particle_capacity {
            // Fast path: existing buffers already have room, upload only the new slice.
            self.buffers
                .upload_particles_at(&self.queue, start, &self.particles[start..n]);
        } else {
            // Slow path: grow capacity with Vec-style amortized doubling so future
            // spawns (the common usage pattern -- many creatures/chunks over a session)
            // land on the fast path above instead of paying this every time.
            let new_capacity = n.max(self.particle_capacity.max(1) * 2);
            self.buffers.particles = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mpm_particles"),
                size: (new_capacity * core::mem::size_of::<Particle>()) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.buffers.sorted_particle_ids = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mpm_sorted_particle_ids"),
                size: (new_capacity * core::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.buffers.readback_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mpm_particle_staging"),
                size: (new_capacity * core::mem::size_of::<Particle>()) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.particle_capacity = new_capacity;
            self.buffers.upload_particles(&self.queue, &self.particles);
            // buffers.particles was just reallocated above -- cached bind groups
            // reference the old buffer object and would be stale (or invalid) without
            // this. Only needed on this slow path -- the fast path's sub-range write
            // targets the SAME buffer object, so existing bind groups stay valid.
            self.bind_group_pool =
                build_bind_group_pool(&self.device, &self.pipelines, &self.buffers);
        }

        self.particle_count = n;
        // Re-arm the sleep-warmup window (see `last_spawn_frame`'s doc) so
        // freshly-spawned particles get the same "don't sleep-score yet" grace
        // period the initial construction batch got, instead of sleep_threshold
        // applying at v=0 on their very first substep.
        self.last_spawn_frame = self.frame_index;
        self.pending_readback = None; // old staging is gone
        self.rebuild_spatial_hash();
        start..n
    }

    /// Rebuilds `spatial_hash` from the current `self.particles` immediately -- for
    /// callers (spawn, explicit sync) that need a query to be safe to call right after
    /// this returns, without depending on the lazy dirty-flag path (`ensure_spatial_hash_fresh`
    /// in queries.rs) firing first. O(N), same real cost class as the linear scans it
    /// replaces for QUERIES, but paid once per mutation instead of once per query -- a
    /// real win whenever more than one query happens against the same particle state
    /// (e.g. the host application's ecology calling `sense_local`/`centroid`/`phenotype` per creature per
    /// frame). Readback completion in `step.rs` does NOT call this directly anymore --
    /// it just marks `spatial_hash_dirty`, deferring the rebuild to the first query that
    /// actually needs it (see `spatial_hash`'s doc in `mod.rs` for why).
    pub(super) fn rebuild_spatial_hash(&mut self) {
        let positions: Vec<glam::Vec2> = self.particles.iter().map(|p| p.x).collect();
        self.spatial_hash
            .borrow_mut()
            .rebuild(&positions, self.particles.len());
        self.spatial_hash_dirty.set(false);
    }

    /// Remove all particles where `predicate` returns true. Returns count removed.
    ///
    /// GPU counterpart to `Simulation::remove_particles` (CPU) -- same predicate
    /// API (typical pattern: tag with a sentinel, then `remove_particles(|p| p.user_tag
    /// == DEAD)`). Unlike CPU's in-place `Vec::retain`, this reallocates every
    /// per-particle GPU buffer to the smaller size and re-uploads -- the exact
    /// same reallocate-and-reupload pattern `spawn_region` already uses to grow,
    /// just shrinking instead. Same-cost-class operation, not free -- don't
    /// call every frame for large removals any more than you'd call `spawn_region`
    /// every frame (see that method's doc).
    ///
    /// Calls `sync_particles_blocking` first: the predicate needs genuinely
    /// current particle state (e.g. current temperature for an evaporation rule),
    /// not whatever the CPU mirror happened to hold from the last readback.
    pub fn remove_particles<F: Fn(&Particle) -> bool>(&mut self, predicate: F) -> usize {
        self.sync_particles_blocking();
        let before = self.particles.len();
        self.particles.retain(|p| !predicate(p));
        let removed = before - self.particles.len();
        if removed == 0 {
            return 0;
        }

        let n = self.particles.len();
        self.buffers.particles = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mpm_particles"),
            size: (n * core::mem::size_of::<Particle>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.buffers.sorted_particle_ids = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mpm_sorted_particle_ids"),
            size: (n * core::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        self.buffers.readback_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mpm_particle_staging"),
            size: (n * core::mem::size_of::<Particle>()) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        self.particle_count = n;
        // This reallocation is exact-fit (shrinking), unlike spawn_region's amortized
        // growth -- must reset particle_capacity to match the new buffer size, or
        // spawn_region's fast-path check (`n <= particle_capacity`) would believe there's
        // headroom that doesn't exist any more and write past the buffer's real end.
        self.particle_capacity = n;
        self.pending_readback = None; // old staging is gone
        self.buffers.upload_particles(&self.queue, &self.particles);
        // buffers.particles was just reallocated above -- cached bind groups reference
        // the old buffer object and would be stale (or invalid) without this.
        self.bind_group_pool = build_bind_group_pool(&self.device, &self.pipelines, &self.buffers);
        self.rebuild_spatial_hash();
        removed
    }

    /// Blocking GPU → CPU particle sync. Updates `self.particles` immediately.
    /// Stalls the CPU until all in-flight GPU work completes -- use only after step_frame
    /// when you need current positions right now (e.g. rendering). Not for the hot path.
    pub fn sync_particles_blocking(&mut self) {
        // Safe no-op once the device is lost -- see step_frame's identical guard.
        if self.is_device_lost() {
            return;
        }
        // If an async readback is in-flight, the staging buffer may be mapped or pending map.
        // Wait for it to complete, then consume it to unmap the staging buffer before reuse.
        // Ok and Err differ: `finish_readback` calls get_mapped_range, which a
        // failed map has nothing valid for; only `abandon_readback` (unmap only)
        // is safe on Err (issue #10, see GpuBuffers::abandon_readback).
        if let Some(flag) = self.pending_readback.take() {
            self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
            match flag.lock().ok().and_then(|mut g| g.take()) {
                Some(Ok(())) => {
                    let _ = self.buffers.finish_readback(self.particle_count);
                }
                Some(Err(_)) => {
                    self.readback_error_count += 1;
                    self.buffers.abandon_readback();
                }
                None => {}
            }
        }
        self.particles =
            self.buffers
                .readback_blocking(&self.device, &self.queue, self.particle_count);
        self.rebuild_spatial_hash();
        // The GPU has just been drained, so the last frame's stats are ready too.
        self.sync_frame_stats();
    }

    /// Like `sync_particles_blocking`, but only for the given particle index ranges --
    /// updates just `self.particles[range]` for each range, leaving the rest of the CPU
    /// mirror as whatever the last async/full sync delivered. For callers that only need
    /// a small, known subset of particles current every frame (e.g. a handful of live
    /// creatures inside a much larger terrain/water scene) instead of the whole buffer --
    /// see `GpuBuffers::readback_ranges_blocking`'s doc for why this is cheaper than
    /// repeated full syncs, not just "less data" but batched into one CPU↔GPU round-trip.
    /// Ranges may overlap or be given in any order; each is written independently.
    pub fn sync_particle_ranges_blocking(&mut self, ranges: &[std::ops::Range<usize>]) {
        // Safe no-op once the device is lost -- see step_frame's identical guard.
        if self.is_device_lost() {
            return;
        }
        // Same real fix as sync_particles_blocking -- see that function's comment.
        if let Some(flag) = self.pending_readback.take() {
            self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
            match flag.lock().ok().and_then(|mut g| g.take()) {
                Some(Ok(())) => {
                    let _ = self.buffers.finish_readback(self.particle_count);
                }
                Some(Err(_)) => {
                    self.readback_error_count += 1;
                    self.buffers.abandon_readback();
                }
                None => {}
            }
        }
        let results = self
            .buffers
            .readback_ranges_blocking(&self.device, &self.queue, ranges);
        for (range, data) in ranges.iter().zip(results) {
            self.particles[range.clone()].copy_from_slice(&data);
        }
        self.rebuild_spatial_hash();
    }
}
