# Contributing to emerge

emerge is a 2D continuum physics engine in pure Rust. Anyone can contribute: a
bug report, a physics source, a test, a fix.

## Report a problem

Use the issue forms: Bug report, Physics gap (behaviour that is missing or
wrong, with a published source) or Feature. Include the smallest scene that
shows the problem; a failing test is ideal. For a question, open a blank issue.
For a security problem, follow [SECURITY.md](SECURITY.md) instead.

The project has one maintainer, so answers are best effort.

## Workflow

1. Fork the repository, or create a branch if you have write access.
2. Branch from `main`. Keep the branch short-lived and about one thing.
3. Open a pull request against `main`. Nothing is pushed to `main` directly.
4. CI must be green before the merge.
5. Address review comments with new commits. Do not force-push a branch under
   review; the history of a pull request stays readable.
6. The pull request is squash-merged and the branch is deleted.

`main` always builds and passes its tests. Releases are tags on `main`.

## Before you open a pull request

You need a Rust toolchain that supports edition 2024. These are the checks CI
runs:

```sh
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo clippy --all-targets -- -D warnings
cargo test --all-features -j 2
```

`-j 2` keeps the linker within the memory of a normal machine; without it, the
full feature set can crash it with `STATUS_STACK_BUFFER_OVERRUN`.

## Rules for code

- No warnings. Fix the cause; do not add `#[allow(...)]`.
- A bug fix comes with a test that fails without it.
- Comments explain why: a physical invariant, a numerical constraint, a source.
  History belongs in Git.
- The core stays pure Rust, with few dependencies and no game-engine types.
- No abstractions for needs that do not exist yet.
- [ARCHITECTURE.md](ARCHITECTURE.md) says where code goes. Read the `README.md`
  of the folder you change.

## Rules for physics

- Every law, constant and numerical method cites its source, in the code.
- Anything not copied verbatim from the source is declared as an adaptation.
- A numerical change reports the conserved quantities before and after.
- A material is named after its constitutive model (`NeoHookeanMaterial`), not
  after a substance (`mud`, `rock`).

To add a material, follow
[src/matter/materials/README.md](src/matter/materials/README.md#adding-a-material-model).

## Commits

[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):
`type(scope): imperative summary`, at most 72 characters, no trailing period.
Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `chore`, `ci`,
`style`.

Add a body only for what the diff cannot show: a root cause, a measurement with
the scene and hardware, an approach that was tried and rejected.

Notable changes go in [CHANGELOG.md](CHANGELOG.md), which follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Tests the CI does not run

GPU tests need real hardware: software adapters give verdicts that differ from
real GPUs. If you touch the GPU or render code, run them and say so in the pull
request:

```sh
cargo test --profile quick --features gpu --test gpu -- --test-threads=1
cargo test --profile quick --features render --lib -- --ignored systems::render::tests systems::gpu::solver::device_lost_tests
cargo test --profile quick --features gpu --test solver -- --ignored gpu
```

Long-horizon tests are marked `#[ignore = "slow: ..."]` and run weekly in the
`slow tests` workflow, which lists them. Diagnostic probes in `tests/probes/`
are ignored too: `cargo test --test probes <module>:: -- --ignored --nocapture`.

Benchmarks: `cargo bench --bench scaling`.

## License

Your contribution is licensed like the project, under MIT or Apache-2.0 at the
user's option. See the [License section of the README](README.md#license).
