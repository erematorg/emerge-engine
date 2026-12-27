# emerge

A 2D physics engine for matter that flows, piles up, bends and breaks. Written in Rust.

Soft and stiff solids, clay, liquids, gas, snow, sand and soil. The laws come from published sources, cited in the code. emerge is a library, not a game engine: it moves matter, and the rest is up to your program.

It is under active development: there is no release yet, and the API will change. [CHANGELOG.md](CHANGELOG.md) says what breaks, [VALIDATION.md](VALIDATION.md) what is tested and against what, and [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) what is still wrong.

## Try it

Install [Rust](https://rustup.rs), then:

```sh
git clone https://github.com/erematorg/emerge-engine
cd emerge-engine
cargo run --example basic_sand --features render
```

The first build takes a while, then a window opens with sand in it. The left mouse button pushes it, the right one pulls it, holding P pours more, and Escape quits. [examples/README.md](examples/README.md) lists the other scenes.

## Use it

Put the clone next to your own project, then point Cargo at it in your `Cargo.toml`:

```toml
[dependencies]
emerge = { package = "emerge-engine", path = "../emerge-engine" }
```

A `git = ...` dependency does not work: Cargo cannot read SHA-256 repositories yet.

[src/lib.rs](src/lib.rs) opens with a short example, and [ARCHITECTURE.md](ARCHITECTURE.md) explains how the code is laid out.

You can bring your own material, force or wall without changing the engine: [plug in your own code](src/spacetime/solver/README.md#extension-seams).

## Take part

Questions and ideas go in the [discussions](https://github.com/erematorg/emerge-engine/discussions), problems in the [issues](https://github.com/erematorg/emerge-engine/issues). [CONTRIBUTING.md](CONTRIBUTING.md) says how to start.

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
