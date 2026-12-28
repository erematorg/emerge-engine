# Runtime

**When to step the simulation.**

A screen refreshes at whatever rate it likes; physics needs a fixed, steady
timestep or it stops being reliable. This folder holds the accumulator that
keeps the two apart, so a simulation behaves identically on a 60 Hz and a
144 Hz display.

Only *when*, never *how much*: how finely a step is subdivided is the solver's
own CFL decision, in `spacetime`.

## Core API

- `FixedStepController` / `FixedStepConfig` -- decouples real frame rate from a fixed physics `dt` via the standard accumulator pattern (accumulate real elapsed time, step the sim in fixed increments, carry remainder forward). Used across every GPU demo so physics behavior doesn't depend on display refresh rate.

## Status

The accumulator is covered by the unit tests in `fixed_step.rs`.
