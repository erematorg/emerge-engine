//! Matter domain: what things are made of.
//!
//! `materials` -- constitutive models, `MaterialModel` trait, `MaterialRegistry`.
//! `particle` -- the `Particle` struct, the per-particle state every model reads/writes.
//!
//! Part of the emerge domain taxonomy (matter/forces/energy/information/
//! spacetime/organism/systems).
//! Re-exported at crate root (`pub use matter::materials;` etc in `lib.rs`) so
//! every existing `crate::materials::`/`crate::particle::` path and every downstream
//! `emerge::materials::`/`emerge::particle::` path keeps resolving unchanged --
//! this move only changes where the files physically live, not any public API.

pub mod kinematics;
pub mod materials;
pub mod particle;
