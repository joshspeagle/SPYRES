# Safe Rust Workspace Crates (`crates/spyres-*`)

`SPYRES` organizes all physics kernels, evolution solvers, and binary data formats across its Cargo workspace crates under `crates/`. Every crate enforces `#![forbid(unsafe_code)]` via `[workspace.lints.rust]` except `spyres-crlibm-sys`, which wraps vendored C99 `crlibm 1.0beta4` math functions with `#![deny(unsafe_op_in_unsafe_fn)]`.

Build and browse the full native Rust API documentation locally with `cargo doc`:

```bash
cargo doc --workspace --no-deps --exclude spyres-py --open
```

Online documentation deployments publish the generated crate pages at [Rust API documentation (`/rustdoc/`)](/rustdoc/).

## Core Infrastructure and Numerics

| Crate | Cargo Description |
| :--- | :--- |
| `spyres-const` | Physical, mathematical, and astronomical CGS constants for `SPYRES` |
| `spyres-crlibm-sys` | Safe Rust FFI bindings to vendored INRIA `crlibm 1.0beta4` entry points used by MESA `26.4.1` `CRMATH` |
| `spyres-math` | IEEE-754 `float64` elementary and domain-safe mathematical intrinsics for `SPYRES` |
| `spyres-utils` | IEEE-754 finiteness guards, string/integer dictionaries, and reaction-network token lexer for `SPYRES` |
| `spyres-hdf5` | Read-only Safe Rust HDF5 file-format reader (with its own DEFLATE decoder) for the HDF5 files MESA reads |
| `spyres-autodiff` | Forward-mode first-order dual and second-order hyperdual numbers for `SPYRES` |
| `spyres-interp1d` | 1D piecewise-monotonic and monotonicity-preserving cubic splines for `SPYRES` |
| `spyres-interp2d` | 2D bicubic, piecewise-monotonic, and Akima surface interpolation for `SPYRES` |
| `spyres-mtx` | Dense, banded, sparse, and block-tridiagonal linear algebra |
| `spyres-num` | Root-finding, optimization, quadrature, ODE, and Newton solvers |

## Microphysics Crates

| Crate | Cargo Description |
| :--- | :--- |
| `spyres-chem` | Safe Rust chemical elements, nuclide catalogs, solar abundance scales, and composition moments for `SPYRES` |
| `spyres-ionization` | Safe Rust ionic charge tables, 4D `(Z, X, logQ, logT)` partial-pressure and neutral-fraction interpolators, and Dupuis/Paquette diffusion charges |
| `spyres-neu` | Thermal neutrino energy loss rates and derivatives (Itoh et al. 1996) |
| `spyres-rates` | Nuclear reaction rates, plasma screening, weak reactions, and electron captures for `SPYRES` |
| `spyres-net` | Nuclear reaction networks, analytical Jacobians, `approx21`, and stiff one-zone burners for `SPYRES` |
| `spyres-eos` | Safe Rust equation of state (`eos`) for `SPYRES` |
| `spyres-kap` | Safe Rust radiative, conductive, and Compton opacity (`kap`) for `SPYRES` |
| `spyres-atm` | Surface boundary conditions, `T(tau)` relations, irradiated atmospheres, and atmosphere tables for `SPYRES` |
| `spyres-colors` | Safe Rust bolometric and synthetic photometry for `SPYRES` |
| `spyres-turb` | Convective and turbulent mixing (`MLT`, `TDC`, semiconvection, thermohaline) |

## Stellar Evolution, Binary, and Pulsation Crates

| Crate | Cargo Description |
| :--- | :--- |
| `spyres-star` | Core 1D stellar structure, Henyey hydrostatic/hydrodynamic solver, and evolution engine (`star_data` and `star`) |
| `spyres-binary` | Binary star orbital mechanics, Roche-lobe overflow, angular momentum loss, tides, and coupled binary evolution for `SPYRES` |
| `spyres-astero` | Asteroseismic scaling relations, surface corrections, separation ratios, and optimization drivers for `SPYRES` |
| `spyres-gyre` | Safe Rust port of the `GYRE 8.1` oscillation code as bundled with MESA `26.4.1` |
| `spyres-adipls` | Safe Rust port of MESA `26.4.1` `ADIPLS` (parameter parsing, `FGONG`/`AMDL` models, shooting solver, and mode post-processing) |
| `spyres-stella` | Safe Rust port of MESA `26.4.1` `STELLA` (four-stage supernova light-curve pipeline: `eve2`, `xronfict`, `xstella6_mesa`, and `stella_extras` in PR `#2193`; `#172`) |

## Schemas, Tables, Testing, and Python Extension

| Crate | Cargo Description |
| :--- | :--- |
| `spyres-schema` | Declarative MESA `.defaults` and `columns.list` schema parser and Fortran namelist validator |
| `spyres-data` | Physics table `SHA-256` manifest, `.safetensors` `F64`/`I64` reader/writer, and MESA table converters |
| `spyres-testing` | Baseline reference parser and numerical comparison harness for `SPYRES` |
| `spyres-replay` | Replays routine calls captured from an instrumented MESA `26.4.1` build through the `SPYRES` ports |
| `spyres-replay-state` | Replays per-cell MESA `26.4.1` star routines from captured star state through the `SPYRES` ports |
| `spyres-bench` | Four-stage microphysics, stellar, binary, and asteroseismology benchmark suite for `SPYRES` |
| `spyres-py` | `PyO3` Python extension bridge (`spyres._rust`) for `SPYRES` |
