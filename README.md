# emerge

A 2D physics engine for matter that flows, piles up, bends and breaks. Written in Rust.

- **Matter as a continuum.** Soft and plastic solids, liquids, gas, snow, sand and soil. A material is a law and its measured properties.
- **Contact and forces.** Walls, friction, bodies that press on each other, force fields, heat and changes of phase.
- **Real physics, checked.** Laws come from published sources, cited in the code. [VALIDATION.md](VALIDATION.md) lists what is tested and against what, [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) what is still wrong.
- **Light.** Pure Rust with few dependencies. GPU compute and a debug renderer are optional features.

emerge is a library, not a game engine: it moves matter and answers questions about it, and the rest is up to your program.

## Status

emerge is under active development. There is no release yet, and the API can change. The [milestones](https://github.com/erematorg/emerge-engine/milestones) list the work under way.

Two solvers live side by side. The **precise path** is where the project is going: an implicit step in double precision that accounts for all the energy. The **explicit solver** is in maintenance and still runs what the precise path does not. [ARCHITECTURE.md](ARCHITECTURE.md#solver-paths) says which one runs what.

## Run an example

With a recent stable Rust toolchain, from the repository root:

```sh
cargo run --example headless                      # no window: prints what happens
cargo run --example basic_sand --features render  # a window: sand to push and pour
```

[examples/README.md](examples/README.md) lists them all.

## Quick start

Clone the repository next to your project, then point Cargo at the folder:

```toml
[dependencies]
emerge = { package = "emerge-engine", path = "../emerge-engine" }
```

A `git = ...` dependency does not work: the repository uses SHA-256 object names, which Cargo cannot read yet.

Drop an elastic block on the floor, on the precise path:

```rust
use emerge::prelude::*;

// 40 cells of 1 cm, 60 frames per second, Earth's gravity.
let config = SimConfig::earth(40, 0.01, 1.0 / 60.0)
    .with_total_lagrangian(TotalLagrangianConfig::new(1e-1));
let mut sim = Simulation::empty(config);

let props = Elastic { e_pa: 1.0e6, nu: 0.3, rho_kg_m3: 1000.0 };
let material = sim.register_material(Box::new(CorotatedMaterial::from_physical(&props, &config)));

let _ = sim.add_body(
    SpawnRegion::for_sim(&config)
        .box_of(IVec2::new(8, 4))
        .at(Vec2::new(20.0, 16.0))
        .spacing(0.5)
        .material(material.id())
        .mass_from(&props, &config),
);

sim.step();
```

`examples/cpu/tl_live.rs` is the full program.

## Documentation

- [Architecture](ARCHITECTURE.md): how the code is laid out, and where new code goes
- [Materials](src/matter/materials/README.md), [forces and walls](src/forces/README.md), [rods](src/spacetime/rod/README.md)
- [Using a simulation](src/spacetime/solver/README.md#api-reference), and [plugging in your own code](src/spacetime/solver/README.md#extension-seams)
- [Changelog](CHANGELOG.md)

## Community

Questions, ideas and things made with emerge go in the [discussions](https://github.com/erematorg/emerge-engine/discussions). Something wrong or missing goes in an [issue](https://github.com/erematorg/emerge-engine/issues). If you are not sure, pick either. The [Code of Conduct](CODE_OF_CONDUCT.md) applies everywhere.

## Contributing

Code, physics sources, tests and documentation are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) says how to start.

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
