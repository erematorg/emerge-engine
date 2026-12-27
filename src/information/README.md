# Information

**What senses, decides and remembers inside the simulated world.**

A creature's nervous system is part of the world; a logger watching the
simulation from outside is not. That is the line this folder draws. A
locomotion controller that reads the world and drives muscles belongs here.
A tool that records frames to a file belongs in `systems`, even though both
could loosely be called "information".

What senses, decides, and remembers **in** the simulated world -- not tooling that observes it from outside (see `systems::diagnostics` for that).

## Core API

- `control::Lnn` -- Liquid Time-constant Network locomotion controller ([Hasani et al.](https://arxiv.org/abs/2006.04439), arXiv 2020, AAAI 2021). A genome/weight vector is itself information; this is a real in-world decision-making system, not an authoring tool. It is not part of the substep loop: the caller integrates it between steps and writes its output into `Particle::activation` / `activation_dir` (`examples/cpu/basic_creature.rs`).
- `control::ChemotaxisSensor` -- reads a chemical gradient and returns the Keller-Segel drift velocity a controller can steer toward. Sensing, not a force.
- `measures` [feature = "experimental"] -- discrete Shannon entropy of spatial, kinetic and phase distributions, local mutual information between two phases, and KL divergence, Jensen-Shannon divergence, cross-entropy and total variation between distributions. All histogram-based, O(N); there is no continuous (k-NN) estimator.

## Scope & Limits

- Strictly in-world: a `FrameLogger` or NDJSON stats collector has no physical law behind it and belongs in `systems`, not here, even though both could loosely be called "information."
- `measures` is feature-gated experimental.

## Status

`Lnn` is a working controller, run with hand-set weights (`Lnn::coupled_traveling_wave`). No trained walker exists yet: no training loop drives it, and `spacetime::diff` (the gradient chain) does not use `Lnn`; its own comments record its trained gaits collapsing (`diff/train.rs`, `diff/config.rs`). `measures` is experimental but functionally complete (no external dependencies, pure Rust).
