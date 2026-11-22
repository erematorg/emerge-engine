//! Solid constitutive laws: continuum models that compute stress from the
//! deformation gradient, with an elastic, elastic-plastic, hardening or
//! damage response. Hyperelastic (`elastic` NeoHookean, `corotated`),
//! viscoelastic (`viscoelastic`, Kelvin-Voigt), yield and fracture
//! (`von_mises`, `rankine`; the phase-field crack's split and energy,
//! `phase_field`), tension-only (`no_compression`), cap plasticity
//! (`nacc`, Cam-Clay), hardening-cohesion snow (`snow`, Stomakhin), and a
//! muscle fiber's active stress (`hill_muscle`, Millard et al. 2013).
//!
//! Grouped by what the model computes, not by the everyday name of the
//! substance: snow and Cam-Clay soils are solids here because their laws are
//! continuum elastic-plastic ones, while sand's friction-dilatancy laws live
//! in `granular`.

pub mod corotated;
pub mod elastic;
pub mod hill_muscle;
pub(crate) mod j2_hencky;
pub mod nacc;
pub(crate) mod neo_hookean;
pub mod no_compression;
pub(crate) mod ogden;
pub mod phase_field;
pub mod rankine;
pub mod snow;
pub mod viscoelastic;
pub mod viscoplastic_records;
pub mod von_mises;
