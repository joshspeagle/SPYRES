# Changelog

All notable changes to `SPYRES` (formerly `FlexMESA`) are documented in this file.

## [Unreleased]

## [0.1.0]

First public release: a port of MESA release `26.4.1` (git tag `26.4.1`, commit `c8c2026`, Zenodo record `19722306`) to Safe Rust, with a Python front end and command line (`#140`). The release target is defined in `notes/SCOPE.md`: the `90` `star`, `8` `binary` and `8` `astero` test-suite cases of MESA `26.4.1` run from unmodified inlists to upstream's termination with upstream's per-stage step counts, full histories bit-identical to stored MESA `26.4.1` runs, and declared artifacts byte-equal in strict mode (`#143`). The measured state of each case is the generated case table (`notes/audit/case_table.md`, written by `spyres harness` from the nightly strict campaign) and the declared-gap ledger (`benchmarks/history_harness/known_gaps.toml`, `#144`); per-module exact-hexadecimal results are in `benchmarks/module_hex/module_hex_summary.json` (`#165`). This file does not restate those counts.

Until the `v0.3.0` unpin, `SPYRES` reproduces MESA `26.4.1` including its known bugs; upstream bugs and possible improvements are recorded in the deferred register (`#169`, `#727`) rather than changed (`#804`).

### Added
- **Safe Rust Physics & Evolution Workspace (`crates/spyres-*`)**: Implemented microphysics crates (`const`, `utils`, `crlibm-sys`, `math`, `autodiff`, `interp1d`, `interp2d`, `mtx`, `num`, `neu`, `turb`, `chem`, `ionization`, `colors`, `eos`, `kap`, `rates`, `atm`, `net`), evolution engines (`star`, `binary`, `astero`), and pulsation solvers (`spyres-gyre`, `spyres-adipls`).
- **Hardware-Independent Strict Numerics**: Canonical `NumericsMode::Strict` backed by `crlibm 1.0beta4` (`CRMATH`) with deterministic floating-point evaluation alongside `fast` mode (`spyres.set_numerics_mode`).
- **Python Front End & `spyres` CLI**: Built `spyres._rust` via `PyO3` and `maturin` with `spyres data {fetch,verify,status,clean-cache}`, `spyres trace`, `spyres diff {mod,history,artifacts,restart}`, and `spyres plot`.
- **Checksummed Physics Bundles (`data-v1`)**: `SHA-256`-checked distribution of EOS, opacity, nuclear network, and color tables stored under `$SPYRES_DATA_DIR`, plus runtime derived spline caches under `$SPYRES_CACHE_DIR`.
- **Multi-Platform Release Pipeline (`.github/workflows/release.yml`, `RELEASING.md`)**: Automated builds of `linux-x86_64` (`manylinux_2_28`), `linux-aarch64` (`manylinux_2_28`), and `macos-arm64` `cp312-abi3` limited-API wheels (tested across Python `3.12`, `3.13`, and `3.14`), source distribution (`sdist`, with `crates/spyres-crlibm-sys` C sources and target config headers checked), cross-platform strict determinism comparison, TestPyPI smoke testing, PyPI Trusted Publishing, and checksummed GitHub Releases.

## [Pre-Release History]

### Project Rename (`S0`)
- Renamed the repository, all `30` Cargo crates (`crates/spyres-*`), the Python package (`src/spyres`, `spyres._rust`), CLI (`spyres`), `SPYRES_*` environment variables, and CI workflows from `FlexMESA` to `SPYRES` (*Stellar Physics in pYthon and Rust for Evolution Simulations*, `spyres`), while preserving MESA `26.4.1` reference artifacts, `data-v1` archives, `FM*` binary magic headers, and historical provenance records.

### Post-Audit Re-Baselining & Governance (`#140`-`#174`)
- Pinned upstream reference exclusively to **MESA release `26.4.1`** (`c8c2026`, Zenodo `19722306`), replacing pre-audit `0b2e6bb` bundles (`mesa-test-inputs-v2`, `mesa-histories-v1`, `mesa-module-hex-v1`) (`#141`).
- Replaced step-capped smoke pass assertions with uncapped trajectory comparison against stored MESA `26.4.1` histories (`flexmesa trace`, `flexmesa harness`, `notes/audit/case_table.md`, baseline `0 / 106` passing) and governed `102` declared known gaps in `benchmarks/history_harness/known_gaps.toml` (`#143`, `#144`, `#143`-`#20`).
- Implemented script-generated progress dashboard and line-level port manifest (`benchmarks/dashboard/port_manifest.toml`, `flexmesa dashboard`) alongside `notes/audit/defaults_diff_26_4_1.md` and `docs/benchmarks/{known-gaps,coverage-map}.md` (`#174`).
- Separated canonical Safe Rust `"strict"` numerics (`crlibm 1.0beta4` matching `CRMATH`) from `"fast"` hardware intrinsics and derived `float64` JAX layers (`#165`, `#166`, `#165`).
- Implemented upstream MESA `26.4.1` `LOGS/history.data`, `LOGS/profileN.data`, `LOGS/profiles.index`, and `binary_history.data` log formatting and reporting (`#163`).
- Removed synthetic MESA I-VI figure generators and landmark tables, corrected pre-audit documentation/scorecard claims, and added MESA `26.4.1` `file:line` citation and non-synthetic figure regression checks (`#142`, `#145`).

### Initial Pre-Audit Scaffolding (Wave 0-1)
- Initial repository scaffolding, `CLAUDE.md` contributor instructions, GitHub issue and pull request templates, `pyproject.toml`, and `Cargo.toml` workspace configuration (#1).
- Initial pre-audit MESA codebase census, dependency DAG, and migration specifications in `docs/design/` (archived as pre-audit historical records under `notes/SCOPE.md` and `#145`) (#1).
- Wave 0 specification (`docs/design/wave-0-spec.md`) and upstream `test_output` reference parser and numerical comparison utilities (`flexmesa.testing.golden`, `crates/flexmesa-testing`) (#7).
- Declarative MESA `<pkg>/defaults/*.defaults` and `*_columns.list` schema parser and legacy Fortran `&namelist` (`inlist`) parser (`flexmesa.schema`, `crates/flexmesa-schema`) (#8).
- Physics table `SHA-256` manifest (`src/flexmesa/data/manifest.toml`), memory-mapped `.safetensors` (`float64`/`int64`) loader, and ASCII-to-`.safetensors` converters (`flexmesa.data`, `crates/flexmesa-data`) (#9).
- Wave 1 specification (`docs/design/wave-1-spec.md`), CODATA/IAU CGS constants (`flexmesa.constants`, `crates/flexmesa-const`), finiteness guards and stream tokenizers (`flexmesa.utils`, `crates/flexmesa-utils`) (#14).
- IEEE-754 `float64` math wrappers (`flexmesa.math`, `crates/flexmesa-math`) and forward-mode dual/hyper-dual numbers (`flexmesa.auto_diff`, `crates/flexmesa-autodiff`) (#15).
- 1D Steffen/Huynh spline interpolation (`flexmesa.interp_1d`, `crates/flexmesa-interp1d`) and 2D bicubic/Akima surface interpolation (`flexmesa.interp_2d`, `crates/flexmesa-interp2d`) (#16).
- Dense, banded, and block-tridiagonal linear solvers (`flexmesa.mtx`, `crates/flexmesa-mtx`), root-finders, simplex optimization, and Runge-Kutta/Rosenbrock ODE integrators (`flexmesa.num`, `crates/flexmesa-num`) (#17).
