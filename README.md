<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/joshspeagle/SPYRES/main/docs/assets/brand/lockup-large-dark.svg">
    <img src="https://raw.githubusercontent.com/joshspeagle/SPYRES/main/docs/assets/brand/lockup-large-light.svg" alt="SPYRES" width="420">
  </picture>
</p>

# SPYRES: Stellar Physics in pYthon and Rust for Evolution Simulations

[![CI](https://github.com/joshspeagle/SPYRES/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/joshspeagle/SPYRES/actions/workflows/ci.yml)
[![Docs](https://github.com/joshspeagle/SPYRES/actions/workflows/docs.yml/badge.svg?branch=main)](https://joshspeagle.github.io/SPYRES/)
[![License: GPL v3+](https://img.shields.io/badge/License-GPL_v3%2B-blue.svg)](https://raw.githubusercontent.com/joshspeagle/SPYRES/main/LICENSE)
[![Reference: MESA 26.4.1](https://img.shields.io/badge/reference-MESA_26.4.1-6f42c1.svg)](https://github.com/MESAHub/mesa/releases/tag/26.4.1)
[![Rust 1.100](https://img.shields.io/badge/Rust-1.100-dea584.svg)](https://github.com/joshspeagle/SPYRES/blob/main/rust-toolchain.toml)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg)](https://github.com/joshspeagle/SPYRES/blob/main/pyproject.toml)

**SPYRES** (*Stellar Physics in pYthon and Rust for Evolution Simulations*) computes the lives of stars. Its aim is all of the physics of [MESA (Modules for Experiments in Stellar Astrophysics)](https://github.com/MESAHub/mesa), but better: at least as correct, more robust and faster at equal accuracy.

It has two engines:

- **`mesa-26.4.1`** is what you can install today. It reproduces MESA `26.4.1` bit for bit, its bugs included, and stays available for comparison.
- **`spyres`** is in development for `v0.3.0`. It takes MESA's physics as its default and departs from it where there are strong reasons. Every departure will be listed with its evidence. It is not released yet, and no speed or accuracy is claimed for it here.

The released engine is a port of [MESA (Modules for Experiments in Stellar Astrophysics)](https://github.com/MESAHub/mesa) release `26.4.1` (git tag `26.4.1`, Zenodo record `19722306`) to Safe Rust (`crates/`, enforcing `#![forbid(unsafe_code)]` across all crates except the sole vendored `crlibm` FFI wrapper `spyres-crlibm-sys`) with a Python front end (`src/spyres/`, `PyO3` extension `spyres._rust`), checked against stored MESA `26.4.1` runs and bundled test-suite codes ([`notes/SCOPE.md`](https://raw.githubusercontent.com/joshspeagle/SPYRES/main/notes/SCOPE.md)).

## Install

```bash
pip install spyres
spyres data fetch
spyres data verify
```

## Architecture & Scope Principles

1. **Canonical Safe Rust Engine (`strict` and `fast` Modes)**: Physics and evolution algorithms live in Safe Rust (`crates/`), with a default hardware-independent `strict` numerics mode (`crlibm 1.0beta4` matching `CRMATH`, no FMA) judged directly against MESA `26.4.1` and a `fast` mode validated against `strict` (`#165`).
2. **Python Front End and NumPy Bindings**: Python (`src/spyres/`) drives model configuration, namelist parsing, harness diagnostics, and `matplotlib` plotting (`spyres.plotting`) over contiguous `numpy.float64` views into `spyres._rust`.
3. **Evidence-Gated Reference Comparison**: Every status table, end-to-end trajectory comparison (`notes/audit/case_table.md`), and dashboard counter below is generated mechanically from the repository, `benchmarks/dashboard/port_manifest/`, `benchmarks/history_harness/`, coverage reports, and the GitHub API (`#143`, `#145`, `#174`).

## Development Progress Dashboard

[![routines ported](https://img.shields.io/endpoint?url=https://joshspeagle.github.io/SPYRES/badges/routines-ported.json)](https://joshspeagle.github.io/SPYRES/benchmarks/progress-dashboard/) [![exact MESA oracle](https://img.shields.io/endpoint?url=https://joshspeagle.github.io/SPYRES/badges/exact-oracle.json)](https://joshspeagle.github.io/SPYRES/benchmarks/progress-dashboard/) [![cases passing](https://img.shields.io/endpoint?url=https://joshspeagle.github.io/SPYRES/badges/cases-passing.json)](https://github.com/joshspeagle/SPYRES/blob/main/notes/audit/case_table.md) [![undeclared failures](https://img.shields.io/endpoint?url=https://joshspeagle.github.io/SPYRES/badges/undeclared-failures.json)](https://github.com/joshspeagle/SPYRES/blob/main/notes/audit/case_table.md) [![rust coverage](https://img.shields.io/endpoint?url=https://joshspeagle.github.io/SPYRES/badges/rust-coverage.json)](https://joshspeagle.github.io/SPYRES/benchmarks/progress-dashboard/) [![rust coverage (+ cases)](https://img.shields.io/endpoint?url=https://joshspeagle.github.io/SPYRES/badges/rust-coverage-cases.json)](https://joshspeagle.github.io/SPYRES/benchmarks/progress-dashboard/) [![python coverage](https://img.shields.io/endpoint?url=https://joshspeagle.github.io/SPYRES/badges/python-coverage.json)](https://joshspeagle.github.io/SPYRES/benchmarks/progress-dashboard/) [![packages closed](https://img.shields.io/endpoint?url=https://joshspeagle.github.io/SPYRES/badges/packages-closed.json)](https://github.com/joshspeagle/SPYRES/issues/140)

The [live progress dashboard](https://joshspeagle.github.io/SPYRES/benchmarks/progress-dashboard/) is generated from this repository each time the documentation site is built after a merge to `main`: port coverage by module, upstream test-suite cases, test and code health, open work, and the headline history across merges. The badges above read the same numbers. Per-case results are in the [case table](https://github.com/joshspeagle/SPYRES/blob/main/notes/audit/case_table.md).

## Repository Layout

| Directory | Contents |
| :--- | :--- |
| [`crates/`](https://github.com/joshspeagle/SPYRES/tree/main/crates/) | Canonical Safe Rust Cargo workspace crates (`#![forbid(unsafe_code)]` across all crates except `spyres-crlibm-sys`) and `crates/spyres-py` (`PyO3` extension) |
| [`src/spyres/`](https://github.com/joshspeagle/SPYRES/tree/main/src/spyres/) | Python front end, `PyO3` bindings (`spyres._rust`), test harness, and plotting tools |
| [`tests/`](https://github.com/joshspeagle/SPYRES/tree/main/tests/) | Unit, doctest, hybrid bridge, autodiff, and `hypothesis` property test suites |
| [`benchmarks/`](https://github.com/joshspeagle/SPYRES/tree/main/benchmarks/) | Upstream trajectory harness (`benchmarks/history_harness/`), port manifest and dashboard data (`benchmarks/dashboard/`), and Fortran comparators (`benchmarks/fortran_mesa/`) |
| [`docs/`](https://github.com/joshspeagle/SPYRES/tree/main/docs/) | MkDocs Material documentation website (`mkdocs.yml`) |
| [`scripts/`](https://github.com/joshspeagle/SPYRES/tree/main/scripts/) | Reproducible MESA `26.4.1` reference builders, port-manifest builder, and figure scripts |
| [`notes/`](https://github.com/joshspeagle/SPYRES/tree/main/notes/) | Scope and the `v0.1.0` definition ([`SCOPE.md`](https://raw.githubusercontent.com/joshspeagle/SPYRES/main/notes/SCOPE.md)), and the generated case table and reports ([`audit/`](https://github.com/joshspeagle/SPYRES/tree/main/notes/audit/)) |

## Development Quickstart

```bash
# Build and install the Safe Rust PyO3 extension (spyres._rust) and Python package
maturin develop --release -m crates/spyres-py/Cargo.toml
pip install -e ".[test,docs]" --no-build-isolation

# Fetch and verify MESA 26.4.1 physics and test-input bundles
spyres data fetch --include-test-inputs
spyres data verify --include-test-inputs

# Verify the generated case table, port manifest, and progress dashboard
spyres harness table --check
spyres dashboard check

# Run Python unit, doc-snippet, and harness verification suites plus static checks
pytest
ruff check src tests
ruff format --check --line-length 80 src tests
mypy --strict src tests

# Run Safe Rust workspace tests and clippy checks
cargo test --workspace --exclude spyres-py --release
cargo clippy --workspace --all-targets -- -D warnings

# Build the MkDocs Material documentation website
python scripts/docs/figures/build_docs_figures.py
mkdocs build --strict
```

## License & Upstream Attribution

`SPYRES` is distributed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**; see [`LICENSE`](https://raw.githubusercontent.com/joshspeagle/SPYRES/main/LICENSE) for full terms. Its scope includes ports of GPL-3.0 code bundled with MESA (GYRE, ForUM) and of ADIPLS; the vendored `crlibm` sources keep their own `LGPL-2.1-or-later` licence. Physical equations, numerical algorithms, reference test cases, and converted physics tables derive from [MESA (Modules for Experiments in Stellar Astrophysics)](https://github.com/MESAHub/mesa) by Bill Paxton, Frank Timmes, Josiah Schwab, Evan Bauer, Adam Jermyn, and the MESA Team.
