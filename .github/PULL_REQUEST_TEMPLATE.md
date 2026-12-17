## What and why

<!-- What changes, and the issue it closes: "Closes #123". -->

## Domain

- [ ] matter
- [ ] forces
- [ ] energy
- [ ] spacetime
- [ ] infrastructure

## Physics (delete this section if no numerical physics changes)

- Source (authors, title, year, equation or section numbers), also cited in the code:
- Anything not copied verbatim from the source, and why:
- Test that checks it, in `tests/physics_correctness.rs` or `tests/accuracy.rs` (known limit, conserved quantity, or measured value):
- Conserved quantities measured before and after, with numbers:

## Testing

<!-- Commands you ran and what they showed. -->

- [ ] `cargo test --all-features -j 2` passes
- [ ] `cargo clippy --all-targets --all-features -- -D warnings` is clean, no `#[allow(...)]` added
- [ ] `cargo fmt --check` is clean
- [ ] New behaviour has a test that fails without the change

## Performance (delete this section if the hot path is untouched)

<!-- Before and after, with the scene and hardware: "336 -> 72 us, dam break, 2912 particles". -->

## Breaking change (delete this section if none)

- [ ] `CHANGELOG.md` entry under `[Unreleased]`
- [ ] Migration note in this description: what changed, why, how to update

## Documentation

- [ ] The README of the changed folder is up to date
- [ ] New public items have doc comments

## For a new material

- [ ] The steps in ["Adding a material model"](../src/matter/materials/README.md#adding-a-material-model) are done

## Notes for the reviewer

<!-- Tradeoffs, doubts, what you left out on purpose. -->
