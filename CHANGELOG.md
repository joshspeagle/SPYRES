# Changelog

All notable changes to `SPYRES` (formerly `FlexMESA`) are documented in this file.

## [Unreleased]

### Changed
- **Purpose and priorities (`#2484`)**: The README, documentation, scope and contributor rules now state what the `spyres` engine is for: all of the physics of MESA, but better. Each row of `benchmarks/migration_map/departures.toml` names its `kind` (`physics` or `numerics`), and `spyres map check` requires it, with a `physics_argument` for an approved physics departure.

## [0.2.0]

Migration-contract release (`#1809`), building on the `v0.1.0` MESA `26.4.1` baseline (tag `26.4.1`, commit `c8c2026`, Zenodo record `19722306`) before any upstream unpin in `v0.3.0` (`#804`). This release adds the searchable MESA-to-SPYRES migration map, provenance-tracking inlist resolver, versioned `spyres-config/1` configuration pipeline, Fortran extras analyzer and skeleton generator, public Python and Rust extras APIs, CI enforcement gates, Layer-4 `spyres-runner` restructuring (`#1841`), and STELLA `S0` through `S1c-3` standalone ports (`#172`).

Acceptance counts from `#1844`, measured on release candidate `1cfc1ac43`:

- Default 106-case strict history harness campaign: 106/106 strict `"pass"`, all histories bit-identical to MESA `26.4.1` and all declared artifacts matching ([run 51668022817](https://github.com/joshspeagle/SPYRES/actions/runs/51668022817))
- `via_config=true` 106-case strict campaign: 106/106 strict `"pass"`, all histories bit-identical to MESA `26.4.1` and all declared artifacts matching ([run 51668026586](https://github.com/joshspeagle/SPYRES/actions/runs/51668026586))
- `rust_extras=true` 106-case strict campaign: 106/106 strict `"pass"`, all histories bit-identical to MESA `26.4.1` and all declared artifacts matching ([run 51668030538](https://github.com/joshspeagle/SPYRES/actions/runs/51668030538))
- Photo-restart checks (`--require-photo-restart --min-photo-restarts 67`): 67/67 restarts pass in the default run and 67/67 in the `via_config` run; the other 39 cases are not restarted upstream, and the `rust_extras` run omits restarts by design
- Cross-platform strict determinism and `CLI ./re` checks: identical bits on `ubuntu-latest` `x86_64` and `macos-latest` `aarch64` with 1 and 4 threads for `1.3M_ms_high_Z` (219 steps) and `jdot_gr_check` (231 steps), run uncapped; `CLI ./re` check passes
- Rust `--ignored` suite and Level-2 module-hex checks: 40 declared ignored tests accounted for, 0 unexpected; 307,667/307,667 probed module values at 0 ULP over 21 modules
- Line coverage (Rust unit-only and `src/spyres`): 89.39% Rust (366,601 of 410,124 lines), below the project's 90% floor; 90.32% Python (49,852 of 55,194 lines) (runs [51701104017](https://github.com/joshspeagle/SPYRES/actions/runs/51701104017), [51710309041](https://github.com/joshspeagle/SPYRES/actions/runs/51710309041) and [51707007143](https://github.com/joshspeagle/SPYRES/actions/runs/51707007143), `#2243`)

### Added
- **Migration Map & Lookup (`#1817`-`#1823`, `#2004`, `#2024`, `#2102`)**: Added `benchmarks/migration_map/` TOML fragments covering MESA `26.4.1` controls (`#1916`), history/profile columns (`#1912`), hooks (`#1910`), fields (`#1917`), routines (`#1938`), internal writes (`#1911`, `#2072`), and `pgstar`/`pgbinary` `plot_support`/`plot_option` mappings (`#2106`), plus `spyres map {check,lookup,regenerate}` (`#1908`, `#1940`, `#2017`), Fortran type metadata (`#2033`), `HOOK_REGISTRY` `python_name` bijection (`#2065`), and rendered map documentation (`#2069`).
- **Inlist Resolver, Conflict Rules & Policy (`#1811`-`#1816`)**: Added provenance-tracking inlist resolution (`#1933`), synthetic settings conflict corpus (`#1907`), declarative conflict rules and 106-case triage (`#1937`), policy flags (`--strict-config`, `--strict-internal-writes`, `--config`) with `acknowledge` handling (`#2020`), frozen control structs with recorded overrides (`#2032`, `#2039`, `#2045`, `#2057`), and `spyres-run-record/1` JSON emission and campaign gate (`#2050`, `#2052`).
- **`spyres-config/1` Conversion & Execution (`#1824`-`#1828`, `#2005`, `#586`)**: Added the `spyres-config/1` schema specification (`#1914`), `spyres convert` resolver, status reporting, and CI 106-case sweep (`#2021`, `#2029`, `#2041`), native config intake across `star`/`binary`/`astero` (`#2053`), `spyres run` config driver and hosted comparator (`#2078`, `#2076`), `./re` photo restart support in `spyres run` and `spyres trace` (`#2080`), `--via-config` harness mode (`#2066`), and MESA `26.4.1` stock work-template reference bundles (`#2104`, `#2097`).
- **Fortran Extras Tooling & Public Extras APIs (`#1829`-`#1835`, `#2002`, `#2003`)**: Added Fortran extras analyzer (`#1934`), Rust and Python skeleton generator `spyres extras skeleton` (`#2019`, `#2023`, `#2025`, `#2042`), `s%` field accessor validation (`#2044`), Rust extras design and case-name enforcement (`#2028`, `#2030`), frozen Rust extras API (`#2054`), public `spyres.extras` base classes, loader, and case-extras migration (`#2048`, `#2071`), worked Rust extras handlers in `examples/extras/` (`#2043`, `#2064`, `#2070`, `#2079`, `#2083`, `#2084`, `#2085`, `#2086`), and `--rust-extras` campaign mode with run-record provenance (`#2060`, `#2062`).
- **STELLA Port (`#172`)**: Added `mesa-stella` bundle manifest, recipe, and routine inventory (`S0`, `#2108`), `crates/spyres-stella` `eve2` port and `mesa-stella-v2` oracle (`S1a`, `#2128`), `xronfict` opacity/EOS port (`S1b`, `#2143`), `mesa-stella-v4` bundle bump and dead-code classification (`S1c-0`, `#2158`), zero-`COMMON` sparse LU solver (`S1c-1`, `#2166`), `StradState` and 13 physics/Jacobian modules (`S1c-2`, `#2180`), the `xstella6_mesa` driver, postprocessing, CI wiring, and registry updates (`S1c-3`, `#2192`), and the `stella_extras` post-processor (`S1d`, `#2193`). All four stages of the `star/test_suite/ccsn_IIp` STELLA chain are compared byte for byte against MESA `26.4.1` in the test suite (`eve2` 5/5, `xronfict` 32/32, `xstella6_mesa` 15/15, `stella_extras` 34/34 files), and the branches unreachable from what MESA ships are recorded as explicit errors under `#2197` (`#2198`).
- **Portable Math & Data Bundles**: Added portable pure-Rust glibc `2.39` `expf`, `logf`, and `atanf` (`#2131`) and the default non-test `roche_data` bundle (`scripts/data/build_roche_data.py`, `bundle_hashes/roche_data.sha256.tsv`, `#2179`).
- **Migration-Map Evidence Settlement (`#2058`)**: Retired the transitional evidence allowlist (`#2056`, `#2063`) and drove `benchmarks/migration_map_unevidenced_ratchet.toml` down to `5` remaining `routine:ported` rows (`0` `routine:partial`, `0` non-routine) via non-routine, `gyre`, core, remaining-routine, `internal_write`, and final closeout batches (`#2090`, `#2099`, `#2132`, `#2134`, `#2155`, `#2157`, `#2168`), alongside `R8`/`#2011`/`#2101`/`#2103` audits and remaps (`#2036`, `#2038`, `#2105`, `#2114`, `#2129`, `#2133`).

### Changed
- **Layer-4 `spyres-runner` Extraction & Canonical Entries (`#1841`)**: Split probes/env helpers (`F3a`, `#2014`), extracted `crates/spyres-runner` (`F3b`, `#2018`, `F3c`, `#2026`), relocated ADIPLS test staging and added the default-wheel `dev-probes` exclusion check (`F3d-1`, `#2167`), removed `resolve_mesa_test_inputs_dir()` from Layer 2/3 production `src/` with `roche_data` and `spyres_utils::ScratchTempDir` (`F3d-2`, `#2179`), and introduced canonical `*RunOptions` and suite entry points (`F3d-3`, `#2185`).
- **Data Bundle Hygiene (`#1903`)**: Retired `mesa-astero-tracks-v1` in favor of `mesa-histories-v4` `runs/<case>/tracks/` (`#2027`, `#2031`).
- **Oracle Catalog & gcov Checks (`#1839`, `#1840`, `#2008`, `#2093`)**: Added `run_all_oracles.py --check` (`#1909`, `#2092`, `#2096`) and gcov reachability auditing (`#2046`).

### Fixed
- **Profile, `gyre`, `astero`, & Hook Fixes**: Wired `profile_extra` columns and fixed `gyre` HDF5 wide-shift handling (`#2100`, `#2009`, `#2089`), fixed `profile:QQ`, `profile:grav_eff`, and `profile:tau_cool` (`#2068`), wired `other_*` hooks (`#2091`), removed the primary-mode fallback in `eval_alt_surface_corr` (`#2047`), reverted `read_samples_from_file` to upstream `#1389` (`#2049`), and fixed `star` test temp-directory races (`#2074`).
- **Archive & Test Harness Fixes**: Drained trailing tar padding before closing the `zstd` pipe to prevent `SIGPIPE` (`#2156`), fixed `op_mono` hook test controls and tracked unpackaged `--ignored` fixtures (`#2191`, `#2190`, `#2136`), eliminated vacuous early returns under `SPYRES_REQUIRE_ZERO_SKIPS` (`#2137`), failed loudly on case-run verdicts (`#2082`), and omitted photo-restart flags when `campaign.yml` runs with `rust_extras=true` (`#2095`).

- **Acceptance-Campaign Fixes (`#1844`)**: `spyres-config/1` now carries the `rn` model-copy steps (`pre_copy`) and single-stage log directories, and fails loudly on missing model files (`#2200`, `#2202`); astero search tracks are written again in the `rust_extras` and `via_config` harness modes (`#2203`, `#2204`); the `pulse_fgong_atm` FGONG test compares all 69,535 words exactly against a new MESA capture bundle `mesa-adipls-captures-v2` (`#2190`, `#2199`).

- **Run-Record Provenance (`#2234`)**: Direct runs now record every inlist load and stage reset, static `astero` configuration records use the same data-directory fallback, and the acceptance comparator compares settings provenance like with like (`#2237`).

### Documentation
- Added the `v0.2.0` docs audit (`#1906`), `Migrating from MESA` guide (`#2040`), diagnostic instrument switches section (`#2179`), and contributor `Map-Impact:` workflow updates (`#2034`, `#2013`).

### CI & Governance
- Added fail-closed `Map-Impact:` PR trailer checking (`#2037`) and updated it to count `routine_inventory.json`, `port_status_na/`, and `port_manifest/` as routine-map impact (`#2111`).
- Enforced `#1844` acceptance-campaign gates in `campaign.yml` and added `scripts/ci/compare_acceptance_campaigns.py` (`#2184`), mutually excluding `via_config` with `rust_extras` and requiring `--min-photo-restarts 67`.
- Split merged registry fragments (`#2012`) and added `v2` rebaseline updates (`#2094`).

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
