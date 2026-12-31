# Contributing to emerge

emerge is a 2D physics engine written in Rust. Take part however you like: with
code, a question, an idea, a source, or by telling us where we are wrong.

I maintain emerge alone, so I answer when I can, not on a schedule. Small
contributions are welcome, and so are first ones. Thanks for taking the time to
look.

## Questions, ideas and problems

A question, an idea or something you made goes in the
[discussions](https://github.com/erematorg/emerge-engine/discussions). When the
talk is about physics, what counts is what can be shown: a source, a measurement
or a derivation that holds, whoever it comes from.

Something wrong or missing goes in an issue. There are short forms for a bug (a
crash, or matter that does not behave as it should) and a feature. Use one if it
helps, or open a blank issue and write it your own way.

For a security problem, follow [the security page](.github/SECURITY.md) instead. The
[Code of Conduct](.github/CODE_OF_CONDUCT.md) applies everywhere.

## A first contribution

If you want a place to start, the issues labelled
[`good first issue`](https://github.com/erematorg/emerge-engine/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
are small and say where to look. Leave a word in the issue when you take one, so
that nobody does the same work twice.

You can open a draft pull request early, just to ask a question. Simple English
is fine.

## What every pull request needs

AI is one of the development tools behind this project. Use it or not, and say
so if you like. Every change meets the same bar: whoever brings it must be able
to explain what it does and show how it was checked.

Keep each pull request to one thing, small enough to review, and open an issue
first for a large idea. A large change that shows no sign of having been checked
may be closed without a full review.

## Workflow

1. Fork the repository, or create a branch if you have write access.
2. Branch from `main`. Keep the branch short-lived and about one thing.
3. Open a pull request against `main`. Nothing is pushed to `main` directly.
4. CI must be green before the merge.
5. Answer a review with new commits rather than a force-push, so that the
   history stays readable.
6. The pull request is squash-merged and the branch is deleted.

`main` always builds and passes its tests. Releases are tags on `main`.

## Before you open a pull request

Get Rust from <https://rustup.rs>, or bring it up to date with `rustup update`.
These are the checks CI runs:

```sh
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo clippy --all-targets -- -D warnings
cargo test --all-features -j 2
```

`-j 2` keeps the linker within the memory of a normal machine.

The whole test run is long. `cargo test --lib contact` runs only the unit tests
with `contact` in their name. If you only changed text, leave it all to CI.

To run a windowed example: `cargo run --features render --example <name>`.

## Rules for code

- No warnings. Fix the cause; do not add `#[allow(...)]`.
- A bug fix comes with a test that fails without it.
- Comments explain why: a physical invariant, a numerical constraint, a source.
  History belongs in Git.
- The core stays pure Rust, with few dependencies and no game-engine types.
- No abstractions for needs that do not exist yet.
- [src/README.md](src/README.md) says where code goes. Read the `README.md`
  of the folder you change.

## Rules for physics

- Every law, constant and numerical method cites its source, in the code.
- Anything not copied verbatim from the source is declared as an adaptation.
- A numerical change reports the conserved quantities before and after.
- A material is named after its constitutive model (`NeoHookeanMaterial`), not
  after a substance (`mud`, `rock`).

To add a material, follow
[src/matter/README.md](src/matter/README.md#adding-a-material-model).

## Commits

[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):
`type: imperative summary`, at most 72 characters, no trailing period. A scope
is optional: one plain word for the part you touched, as in `fix(contact): ...`.
Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`, `ci`,
`chore`, `style`, `revert`. A breaking change takes a `!` after the type.

The same words are used everywhere:

| Change | Label | Commit and branch |
|---|---|---|
| Something broken | `kind/bug` | `fix` |
| A result that is off | `kind/accuracy` | `fix` |
| Something new | `kind/feature` | `feat` |
| Faster or lighter | `kind/performance` | `perf` |
| Simpler code, same behaviour | `kind/cleanup` | `refactor` |
| Documentation | `kind/docs` | `docs` |
| Checks and releases | `kind/ci` | `ci` |

A branch is named `type/topic`, for example `fix/corner-contact`. Don't worry
about getting this right: a pull request becomes one commit, and its message is
settled at the merge.

Add a body only for what the diff cannot show: a root cause, a measurement with
the scene and hardware, an approach that was tried and rejected.

## Tests the CI does not run

GPU tests need real hardware: software adapters give verdicts that differ from
real GPUs. If you touch the GPU or render code, run them and say so in the pull
request:

```sh
cargo test --profile quick --features gpu --test gpu -- --test-threads=1
cargo test --profile quick --features render --lib -- --ignored systems::render::tests systems::gpu::solver::device_lost_tests
cargo test --profile quick --features gpu --test solver -- --ignored gpu
```

Long tests are marked `#[ignore = "slow: ..."]` and run every week in the
`slow tests` workflow, which finds them by that mark. Diagnostic probes in
`tests/probes/` are ignored too:
`cargo test --test probes <module>:: -- --ignored --nocapture`.

Benchmarks: `cargo bench --bench scaling`.

## License

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as the project is, under [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE), without any additional terms or conditions.
