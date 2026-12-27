# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed

- Precise path: a change to the particles or their materials that the path would lose between two frames now panics with the particle and the field, instead of being silently overwritten or ignored (#90).
- Explicit solver: a material that states its rest density now gives each particle the volume `m / rho0` at spawn, on every spawn path. The estimate from the grid read low density at a free surface, so thin and small elastic bodies were too stiff (a two-cell bar carried elastic waves 12 % too fast). Scenes built from SI properties are softer at their surfaces than before.
