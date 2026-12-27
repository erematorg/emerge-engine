# emerge

A 2D physics engine for matter that flows, piles up, bends and breaks. Written in Rust.

Soft and plastic solids, liquids, gas, snow, sand and soil. The laws come from published sources, cited in the code. emerge is a library, not a game engine: it moves matter, and the rest is up to your program.

It is under active development: there is no release yet, and the API can change. [VALIDATION.md](VALIDATION.md) lists what is tested and against what, [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) what is still wrong.

## Try it

With [Rust](https://rustup.rs) installed, from a clone of this repository:

```sh
cargo run --example basic_sand --features render
```

It opens a window with sand to push and pour. [examples/README.md](examples/README.md) lists the others.

## Use it

Clone the repository next to your project, then point Cargo at the folder:

```toml
[dependencies]
emerge = { package = "emerge-engine", path = "../emerge-engine" }
```

A `git = ...` dependency does not work: Cargo cannot read SHA-256 repositories yet.

[src/lib.rs](src/lib.rs) opens with a short example, and [ARCHITECTURE.md](ARCHITECTURE.md) explains its two solvers and the layout of the code.

## Take part

Questions and ideas go in the [discussions](https://github.com/erematorg/emerge-engine/discussions), problems in the [issues](https://github.com/erematorg/emerge-engine/issues). [CONTRIBUTING.md](CONTRIBUTING.md) says how to start.

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
