# Live Progress & Verification Dashboard

<!-- BEGIN GENERATED DASHBOARD -->
Generated mechanically by `spyres dashboard render` from [`port_manifest.toml`](https://github.com/joshspeagle/SPYRES/blob/main/benchmarks/dashboard/port_manifest.toml), [`benchmarks/history_harness/`](https://github.com/joshspeagle/SPYRES/tree/main/benchmarks/history_harness), `cargo llvm-cov`, `pytest --cov`, and the GitHub API ([#174](https://github.com/joshspeagle/SPYRES/issues/174)). Reference: **MESA release `26.4.1`** (commit `c8c2026`, Zenodo `19722306`).

### Headline Status

| Metric | Value | Source |
| :--- | ---: | :--- |
| `star` + `star_data` + `binary` + `astero` ported (unchecked) | 45,127 / 144,952 (31.1%; `star`+`binary`+`astero`: 32.2%) | [`port_manifest.toml`](https://github.com/joshspeagle/SPYRES/blob/main/benchmarks/dashboard/port_manifest.toml) |
| Upstream lines with MESA reference evidence (all 26 modules) | 5,640 / 497,703 (1.1%) | [`port_manifest.toml`](https://github.com/joshspeagle/SPYRES/blob/main/benchmarks/dashboard/port_manifest.toml) |
| In-scope `v0.1.0` ported (excl. `stella` `#172` and `plotting` `#173`) | 48,687 / 399,854 (12.2%) | [`port_manifest.toml`](https://github.com/joshspeagle/SPYRES/blob/main/benchmarks/dashboard/port_manifest.toml) |
| Deferred post-`v0.1.0` scope (`stella`, [#172](https://github.com/joshspeagle/SPYRES/issues/172)) | 62,117 LOC (238 routines; neither N/A nor unmapped) | [`port_manifest.toml`](https://github.com/joshspeagle/SPYRES/blob/main/benchmarks/dashboard/port_manifest.toml) |
| Out-of-scope N/A routines (`port_status_na.toml`) | 815 routines (30,564 routine lines) | [`port_manifest.toml`](https://github.com/joshspeagle/SPYRES/blob/main/benchmarks/dashboard/port_manifest.toml) |
| End-to-end MESA `26.4.1` cases passing (`90`/`8`/`8`) | 106 / 106 (0 tolerance pass, 0 declared gaps, 0 unmeasured pre-strict, 0 no reference yet, 0 undeclared failures) | [`case_table.md`](https://github.com/joshspeagle/SPYRES/blob/main/notes/audit/case_table.md) |
| Strict mode bit-identical across machines (`#165`) | gated in CI by scripts/check_strict_determinism.py (x86_64 vs aarch64, 1 vs 4 threads; 474,062 math vectors + uncapped star/1.3M_ms_high_Z + binary/jdot_gr_check run with unsupported controls ignored; a bit-identity check, not a comparison with MESA) | [#165](https://github.com/joshspeagle/SPYRES/issues/165) |
| Strict-mode kernels bit-identical to MESA `26.4.1` (`#165`) | math: 403,258/403,258 CRMATH 0 ULP (70,804 libm <= 1 ULP); 305,967/305,967 probed module hex 0 ULP (12 with every probed value at 0 ULP, 16 non-math probed) | [#165](https://github.com/joshspeagle/SPYRES/issues/165) |
| Test line coverage (Rust `llvm-cov` / Python `pytest --cov`) | 84.3% (167,669/199,007) / 90.2% (32,373/35,885) | [`coverage_summary.json`](https://github.com/joshspeagle/SPYRES/blob/main/benchmarks/dashboard/coverage_summary.json) |
| Road-to-`v0.1.0` packages ([#140](https://github.com/joshspeagle/SPYRES/issues/140)) & open PRs | 36 closed, 33 open; 3 open PR(s) | [`github_snapshot.json`](https://github.com/joshspeagle/SPYRES/blob/main/benchmarks/dashboard/github_snapshot.json) |
| Deferred upstream-divergence backlog ([#169](https://github.com/joshspeagle/SPYRES/issues/169)) | 140 open (133 upstream bugs, 7 enhancements, 10 `parity-pending`) | [`github_snapshot.json`](https://github.com/joshspeagle/SPYRES/blob/main/benchmarks/dashboard/github_snapshot.json) |

### 1. Port Coverage by Module (MESA `26.4.1`)

Progress is measured by **upstream MESA `26.4.1` source lines by status**, never by lines of Rust or Python written. No file starts with MESA reference evidence; raising a status requires a pull request that supplies the corresponding routine counterparts or generated MESA `26.4.1` evidence. A raise from absent to partial may instead rest on a sampled independent review of the file's routine map, recorded in `notes/audit/routine_map_reviews/`.

| Module | Upstream LOC | Absent | Stub | Partial | Ported (unchecked) | Kernel ref. vectors | Case-level evidence | Deferred (#172) | N/A routines | Rust LOC | Python/JAX LOC | % Ported | % With Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `star` | 120,509 | 17,101 | 6,378 | 54,084 | 37,306 | 5,640 | 0 | 0 | 73 | 134,884 | 4,009 | 35.6% | 4.7% |
| `star_data` | 4,870 | 34 | 0 | 4,836 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0.0% | 0.0% |
| `binary` | 11,638 | 2,885 | 0 | 6,572 | 2,181 | 0 | 0 | 0 | 11 | 16,710 | 1,244 | 18.7% | 0.0% |
| `astero` | 7,935 | 2,185 | 0 | 5,750 | 0 | 0 | 0 | 0 | 20 | 14,245 | 1,295 | 0.0% | 0.0% |
| `eos` | 28,666 | 7,676 | 0 | 20,990 | 0 | 0 | 0 | 0 | 19 | 15,911 | 9,911 | 0.0% | 0.0% |
| `kap` | 22,430 | 10,250 | 0 | 12,180 | 0 | 0 | 0 | 0 | 15 | 13,783 | 3,359 | 0.0% | 0.0% |
| `net` | 13,452 | 0 | 0 | 13,452 | 0 | 0 | 0 | 0 | 0 | 13,796 | 728 | 0.0% | 0.0% |
| `rates` | 17,217 | 192 | 0 | 17,025 | 0 | 0 | 0 | 0 | 0 | 6,859 | 1,478 | 0.0% | 0.0% |
| `neu` | 2,184 | 352 | 0 | 0 | 1,832 | 0 | 0 | 0 | 0 | 1,972 | 1,236 | 83.9% | 0.0% |
| `atm` | 6,853 | 2,468 | 0 | 4,385 | 0 | 0 | 0 | 0 | 4 | 2,734 | 984 | 0.0% | 0.0% |
| `turb` | 2,033 | 0 | 0 | 681 | 1,352 | 0 | 0 | 0 | 0 | 3,249 | 3,116 | 66.5% | 0.0% |
| `chem` | 4,195 | 373 | 0 | 3,822 | 0 | 0 | 0 | 0 | 5 | 2,626 | 930 | 0.0% | 0.0% |
| `ionization` | 3,859 | 2,226 | 0 | 1,633 | 0 | 0 | 0 | 0 | 3 | 4,507 | 1,033 | 0.0% | 0.0% |
| `colors` | 3,823 | 0 | 0 | 3,823 | 0 | 0 | 0 | 0 | 23 | 4,385 | 1,521 | 0.0% | 0.0% |
| `num` | 20,045 | 3,507 | 0 | 16,538 | 0 | 0 | 0 | 0 | 20 | 7,308 | 3,657 | 0.0% | 0.0% |
| `mtx` | 5,802 | 676 | 0 | 5,126 | 0 | 0 | 0 | 0 | 16 | 16,872 | 1,851 | 0.0% | 0.0% |
| `interp_1d` | 4,969 | 2,015 | 0 | 2,954 | 0 | 0 | 0 | 0 | 0 | 1,181 | 1,311 | 0.0% | 0.0% |
| `interp_2d` | 13,565 | 6,661 | 0 | 6,784 | 120 | 0 | 0 | 0 | 0 | 2,853 | 2,288 | 0.9% | 0.0% |
| `auto_diff` | 14,353 | 0 | 0 | 14,353 | 0 | 0 | 0 | 0 | 0 | 5,813 | 1,234 | 0.0% | 0.0% |
| `math` | 936 | 0 | 0 | 936 | 0 | 0 | 0 | 0 | 0 | 4,144 | 577 | 0.0% | 0.0% |
| `const` | 256 | 0 | 0 | 0 | 256 | 0 | 0 | 0 | 2 | 368 | 329 | 100.0% | 0.0% |
| `utils` | 3,633 | 1,033 | 0 | 2,600 | 0 | 0 | 0 | 0 | 40 | 5,221 | 2,994 | 0.0% | 0.0% |
| `gyre` | 55,708 | 29,427 | 0 | 26,281 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0% | 0.0% |
| `adipls` | 30,923 | 20,829 | 0 | 10,094 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0% | 0.0% |
| `stella` | 62,117 | 62,117 | 0 | 0 | 0 | 0 | 0 | 62,117 | 0 | 0 | 0 | 0.0% | 0.0% |
| `plotting` | 35,732 | 35,732 | 0 | 0 | 0 | 0 | 0 | 0 | 559 | 0 | 12,579 | 0.0% | 0.0% |
| **Subtotal: star + star_data + binary + astero** | 144,952 | 22,205 | 6,378 | 71,242 | 39,487 | 5,640 | 0 | 0 | 109 | 165,839 | 6,548 | 31.1% | 3.9% |
| **Subtotal: in-scope v0.1.0 (excl. #172 & #173)** | 399,854 | 109,890 | 6,378 | 234,899 | 43,047 | 5,640 | 0 | 0 | 256 | 279,421 | 45,085 | 12.2% | 1.4% |
| **Total (all 26 modules)** | 497,703 | 207,739 | 6,378 | 234,899 | 43,047 | 5,640 | 0 | 62,117 | 815 | 279,421 | 57,664 | 9.8% | 1.1% |

*Notes*: `star_data` state structs reside in `crates/spyres-star`. `stella` (`#172`, `238` routines, `62,117` upstream LOC) is tracked as deferred post-`v0.1.0` work (`deferred_scope`), never N/A and never unmapped. Bridge, testing, and benchmark infrastructure account for an additional `25,374` Rust lines (`spyres-py`, `spyres-testing`, `spyres-bench`) and `43,883` Python lines (`spyres.testing`, `spyres.bench`). For plotting ([#173](https://github.com/joshspeagle/SPYRES/issues/173)), `spyres.plotting` currently provides `34` `plot_*` builders against `46` upstream `pgstar`/`pgbinary` panel modules.

### 2. Verification & Numerics Status

| Check | Status | Notes |
| :--- | :--- | :--- |
| Strict mode bit-identical across machines & thread counts (Level 1) | `gated in CI by scripts/check_strict_determinism.py (x86_64 vs aarch64, 1 vs 4 threads; 474,062 math vectors + uncapped star/1.3M_ms_high_Z + binary/jdot_gr_check run with unsupported controls ignored; a bit-identity check, not a comparison with MESA)` | Measured in [#165](https://github.com/joshspeagle/SPYRES/issues/165) CI jobs (`x86_64` vs `aarch64`) |
| Strict-mode kernels bit-identical to MESA `26.4.1` hex outputs (Level 2) | `math: 403,258/403,258 CRMATH 0 ULP (70,804 libm <= 1 ULP); 305,967/305,967 probed module hex 0 ULP (12 with every probed value at 0 ULP, 16 non-math probed)` | `348,321` exact IEEE-754 values captured across 24 in-scope module test suites (`mesa-module-hex-v1`); measured in [#165](https://github.com/joshspeagle/SPYRES/issues/165) |

| Module | Upstream `26.4.1` Exact Values (`test_output` / hex) | Strict Bit-Identical Compared (`#165`) |
| :--- | ---: | :--- |
| `const` | 23 | `23/23 (0 ULP)` |
| `utils` | 0 | `0` |
| `math` | 102 | `403,258 CRMATH (0 ULP) + 70,804 libm (<= 1 ULP)` |
| `mtx` | 22 | `7/22 (0 ULP partial)` |
| `auto_diff` | 774 | `387/387 (0 ULP)` |
| `num` | 570 | `0` |
| `interp_1d` | 234 | `22/234 (0 ULP partial)` |
| `interp_2d` | 104 | `4/104 (0 ULP partial)` |
| `chem` | 1,102 | `1,102/1,102 (0 ULP)` |
| `colors` | 234 | `10/234 (0 ULP partial)` |
| `eos` | 391 | `391/391 (0 ULP)` |
| `kap` | 54 | `21/21 (0 ULP)` |
| `rates` | 3,685 | `3,639/3,639 (0 ULP)` |
| `neu` | 340,000 | `300,000/300,000 (0 ULP)` |
| `net` | 140 | `116/124 (0 ULP partial)` |
| `ionization` | 41 | `31/31 (0 ULP)` |
| `atm` | 90 | `39/39 (0 ULP)` |
| `turb` | 136 | `71/71 (0 ULP)` |
| `star_data` | 0 | `0` |
| `gyre` | 136 | `0` |
| `adipls` | 92 | `0` |
| `star` | 386 | `0` |
| `binary` | 5 | `5/5 (0 ULP)` |
| `astero` | 0 | `0` |

### 3. End-to-End Cases (`benchmarks/history_harness`)

| Suite | `26.4.1` Cases | Stored `26.4.1` Refs | No Ref Yet | Strict-Validated | Diagnostic Runs | Reach Upstream Term | Within Numeric Tol | Bit-Identical Pass (`pass`) | Tolerance Pass | Declared Gaps | Undeclared Failures |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `star` | 90 | 90 | 0 | 90 | 0 | 90 | 89 | 90 | 0 | 0 | 0 |
| `binary` | 8 | 8 | 0 | 8 | 0 | 8 | 8 | 8 | 0 | 0 | 0 |
| `astero` | 8 | 8 | 0 | 8 | 0 | 8 | 8 | 8 | 0 | 0 | 0 |
| **Total** | **106** | **106** | **0** | **106** | **0** | **106** | **105** | **106** | **0** | **0** | **0** |

- **Full per-case table**: [`notes/audit/case_table.md`](https://github.com/joshspeagle/SPYRES/blob/main/notes/audit/case_table.md).
- **Declared gaps by owning package**: .
- **Full-history bit-identical measured**: `106 / 106` (`0` unmeasured pre-strict).
- **Trajectory comparison figures ([#173](https://github.com/joshspeagle/SPYRES/issues/173))**: `0` committed.

### 4. Controls & Defaults Coverage (`#147`, `#149`)

| Namelist | Upstream `26.4.1` Scalars | Matched in `SPYRES` | Defaults Agree | Value Mismatch | Active Limit `None` | Non-Scalar Rust | Unimplemented |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `star &controls` | 1,444 | 1,208 | 1,208 | 0 | 0 | 17 | 219 |
| `star &star_job` | 455 | 228 | 228 | 0 | 0 | 1 | 226 |
| `binary &binary_controls + &binary_job` | 209 | 155 | 155 | 0 | 0 | 1 | 53 |
| `astero &astero_search_controls` | 150 | 137 | 137 | 0 | 0 | 1 | 12 |
| `eos &eos` | 102 | 60 | 60 | 0 | 0 | 0 | 42 |
| `kap &kap` | 36 | 21 | 21 | 0 | 0 | 0 | 15 |
| `star &pgstar` | 2,900 | 0 | 0 | 0 | 0 | 0 | 2,900 |
| `binary &pgbinary` | 1,329 | 0 | 0 | 0 | 0 | 0 | 1,329 |

Full scalar diff: [`notes/audit/defaults_diff_26_4_1.md`](https://github.com/joshspeagle/SPYRES/blob/main/notes/audit/defaults_diff_26_4_1.md) (loud errors on unknown controls tracked in [#147](https://github.com/joshspeagle/SPYRES/issues/147); defaults alignment tracked in [#149](https://github.com/joshspeagle/SPYRES/issues/149)).

### 5. Test & Code Health

- **Rust workspace line coverage (`cargo llvm-cov`)**: **84.3%** (`167,669` / `199,007` lines across `29` crates).
- **Python package statement coverage (`pytest --cov`)**: **90.2%** (`32,373` / `35,885` statements across `27` subpackages).
- **Ignored / skipped tests**: `21` Rust `#[ignore]` ([#143](https://github.com/joshspeagle/SPYRES/issues/143), [#154](https://github.com/joshspeagle/SPYRES/issues/154), [#160](https://github.com/joshspeagle/SPYRES/issues/160), [#162](https://github.com/joshspeagle/SPYRES/issues/162), [#286](https://github.com/joshspeagle/SPYRES/issues/286)) and `24` Python `xfail`/`skip` ([#43](https://github.com/joshspeagle/SPYRES/issues/43), [#154](https://github.com/joshspeagle/SPYRES/issues/154), [#156](https://github.com/joshspeagle/SPYRES/issues/156), [#161](https://github.com/joshspeagle/SPYRES/issues/161), [#291](https://github.com/joshspeagle/SPYRES/issues/291), [#295](https://github.com/joshspeagle/SPYRES/issues/295), [#340](https://github.com/joshspeagle/SPYRES/issues/340), [#349](https://github.com/joshspeagle/SPYRES/issues/349), [#358](https://github.com/joshspeagle/SPYRES/issues/358), [#402](https://github.com/joshspeagle/SPYRES/issues/402), [#413](https://github.com/joshspeagle/SPYRES/issues/413), [#420](https://github.com/joshspeagle/SPYRES/issues/420), [#433](https://github.com/joshspeagle/SPYRES/issues/433), [#672](https://github.com/joshspeagle/SPYRES/issues/672), [#680](https://github.com/joshspeagle/SPYRES/issues/680); `0` unlinked).
- **Static & documentation gates**: `cargo clippy --all-targets -- -D warnings`, `RUSTDOCFLAGS='-D warnings' cargo doc`, `ruff check`, `ruff format --check`, `mypy --strict`, `mkdocs build --strict`, and MESA `26.4.1` `file:line` citation resolution enforced in CI.
- **Test classification & listed routine oracles (`W4`, `#563`)**: `139` oracle files, `258` invariant files, `2` regression files (out of `399` test files totaling `2,639` test functions); `0` tracked mislabeled files; `335` / `3423` mapped MESA routines (`9.8%`) have a listed oracle test.

#### Test Classification & Routines with a Listed Oracle Test (W4)

| Module | Oracle Files | Invariant Files | Regression Files | Tracked Mislabeled | Routines with Listed Oracle Test |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `star` | `41` | `105` | `1` | `0` | `34/1197` (`2.8%`) |
| `binary` | `5` | `17` | `0` | `0` | `4/116` (`3.4%`) |
| `astero` | `1` | `11` | `0` | `0` | `0/93` (`0.0%`) |
| `eos` | `16` | `6` | `0` | `0` | `33/169` (`19.5%`) |
| `kap` | `10` | `2` | `0` | `0` | `1/140` (`0.7%`) |
| `net` | `4` | `10` | `0` | `0` | `11/119` (`9.2%`) |
| `rates` | `5` | `2` | `0` | `0` | `13/196` (`6.6%`) |
| `neu` | `3` | `1` | `0` | `0` | `2/13` (`15.4%`) |
| `atm` | `4` | `1` | `0` | `0` | `17/43` (`39.5%`) |
| `turb` | `4` | `3` | `0` | `0` | `6/25` (`24.0%`) |
| `chem` | `3` | `1` | `0` | `0` | `8/45` (`17.8%`) |
| `ionization` | `2` | `2` | `0` | `0` | `0/32` (`0.0%`) |
| `colors` | `3` | `0` | `0` | `0` | `3/52` (`5.8%`) |
| `num` | `6` | `2` | `0` | `0` | `43/104` (`41.3%`) |
| `mtx` | `6` | `1` | `0` | `0` | `15/100` (`15.0%`) |
| `interp_1d` | `4` | `0` | `0` | `0` | `9/37` (`24.3%`) |
| `interp_2d` | `4` | `1` | `0` | `0` | `8/33` (`24.2%`) |
| `auto_diff` | `1` | `2` | `0` | `0` | `67/534` (`12.5%`) |
| `math` | `2` | `8` | `0` | `0` | `2/19` (`10.5%`) |
| `const` | `2` | `0` | `0` | `0` | `-` |
| `utils` | `0` | `8` | `0` | `0` | `0/27` (`0.0%`) |
| `gyre` | `8` | `3` | `0` | `0` | `58/283` (`20.5%`) |
| `adipls` | `3` | `4` | `0` | `0` | `1/46` (`2.2%`) |
| `plotting` | `0` | `4` | `0` | `0` | `-` |
| `tooling` | `2` | `64` | `1` | `0` | `-` |

#### Rust Line Coverage by Crate (`cargo llvm-cov`)

| Crate | Executable Lines | Covered Lines | Line Coverage |
| :--- | ---: | ---: | ---: |
| `spyres-adipls` | 6,300 | 5,110 | 81.1% |
| `spyres-astero` | 9,949 | 8,231 | 82.7% |
| `spyres-atm` | 1,813 | 1,646 | 90.8% |
| `spyres-autodiff` | 3,589 | 2,969 | 82.7% |
| `spyres-bench` | 3,403 | 2,230 | 65.5% |
| `spyres-binary` | 10,934 | 9,425 | 86.2% |
| `spyres-chem` | 1,074 | 1,044 | 97.2% |
| `spyres-colors` | 2,587 | 2,065 | 79.8% |
| `spyres-const` | 19 | 19 | 100.0% |
| `spyres-crlibm-sys` | 78 | 78 | 100.0% |
| `spyres-data` | 1,032 | 734 | 71.1% |
| `spyres-eos` | 10,750 | 9,582 | 89.1% |
| `spyres-gyre` | 10,385 | 8,933 | 86.0% |
| `spyres-interp1d` | 645 | 570 | 88.4% |
| `spyres-interp2d` | 1,824 | 1,533 | 84.0% |
| `spyres-ionization` | 1,979 | 1,822 | 92.1% |
| `spyres-kap` | 8,914 | 6,310 | 70.8% |
| `spyres-math` | 1,598 | 1,441 | 90.2% |
| `spyres-mtx` | 11,811 | 9,824 | 83.2% |
| `spyres-net` | 9,851 | 9,349 | 94.9% |
| `spyres-neu` | 1,034 | 992 | 95.9% |
| `spyres-num` | 4,941 | 4,471 | 90.5% |
| `spyres-rates` | 4,435 | 3,979 | 89.7% |
| `spyres-replay` | 1,331 | 972 | 73.0% |
| `spyres-schema` | 787 | 656 | 83.4% |
| `spyres-star` | 84,764 | 71,032 | 83.8% |
| `spyres-testing` | 249 | 194 | 77.9% |
| `spyres-turb` | 1,666 | 1,576 | 94.6% |
| `spyres-utils` | 1,265 | 882 | 69.7% |

#### Python Statement Coverage by Subpackage (`pytest --cov`)

| Subpackage | Statements | Covered | Coverage |
| :--- | ---: | ---: | ---: |
| `spyres` | 510 | 429 | 84.1% |
| `spyres.astero` | 271 | 268 | 98.9% |
| `spyres.atm` | 198 | 194 | 98.0% |
| `spyres.auto_diff` | 563 | 482 | 85.6% |
| `spyres.bench` | 1,360 | 1,355 | 99.6% |
| `spyres.binary` | 331 | 322 | 97.3% |
| `spyres.chem` | 246 | 234 | 95.1% |
| `spyres.colors` | 450 | 372 | 82.7% |
| `spyres.constants` | 107 | 107 | 100.0% |
| `spyres.data` | 818 | 678 | 82.9% |
| `spyres.eos` | 3,514 | 3,338 | 95.0% |
| `spyres.interp_1d` | 429 | 385 | 89.7% |
| `spyres.interp_2d` | 1,053 | 863 | 82.0% |
| `spyres.ionization` | 334 | 312 | 93.4% |
| `spyres.kap` | 1,469 | 1,409 | 95.9% |
| `spyres.math` | 178 | 178 | 100.0% |
| `spyres.mtx` | 640 | 532 | 83.1% |
| `spyres.net` | 148 | 148 | 100.0% |
| `spyres.neu` | 452 | 439 | 97.1% |
| `spyres.num` | 1,699 | 1,503 | 88.5% |
| `spyres.plotting` | 4,482 | 4,037 | 90.1% |
| `spyres.rates` | 496 | 484 | 97.6% |
| `spyres.schema` | 137 | 112 | 81.8% |
| `spyres.star` | 1,314 | 1,168 | 88.9% |
| `spyres.testing` | 13,547 | 12,007 | 88.6% |
| `spyres.turb` | 1,049 | 934 | 89.0% |
| `spyres.utils` | 90 | 83 | 92.2% |

### 6. Work Tracking (`#140` & `#169`)

| `#140` Phase | Closed | Open | Open Issues |
| :--- | ---: | ---: | :--- |
| Phase 0 | 6 | 0 | none |
| Phase A | 4 | 0 | none |
| Phase B | 5 | 0 | none |
| Phase C | 21 | 16 | [#152](https://github.com/joshspeagle/SPYRES/issues/152), [#153](https://github.com/joshspeagle/SPYRES/issues/153), [#154](https://github.com/joshspeagle/SPYRES/issues/154), [#155](https://github.com/joshspeagle/SPYRES/issues/155), [#156](https://github.com/joshspeagle/SPYRES/issues/156), [#157](https://github.com/joshspeagle/SPYRES/issues/157), [#158](https://github.com/joshspeagle/SPYRES/issues/158), [#159](https://github.com/joshspeagle/SPYRES/issues/159), [#160](https://github.com/joshspeagle/SPYRES/issues/160), [#161](https://github.com/joshspeagle/SPYRES/issues/161), [#162](https://github.com/joshspeagle/SPYRES/issues/162), [#231](https://github.com/joshspeagle/SPYRES/issues/231), [#286](https://github.com/joshspeagle/SPYRES/issues/286), [#295](https://github.com/joshspeagle/SPYRES/issues/295), [#365](https://github.com/joshspeagle/SPYRES/issues/365), [#436](https://github.com/joshspeagle/SPYRES/issues/436) |
| Phase D | 0 | 3 | [#170](https://github.com/joshspeagle/SPYRES/issues/170), [#171](https://github.com/joshspeagle/SPYRES/issues/171), [#172](https://github.com/joshspeagle/SPYRES/issues/172) |
| Phase E | 1 | 1 | [#173](https://github.com/joshspeagle/SPYRES/issues/173) |
| Deferred scope | 0 | 13 | [#477](https://github.com/joshspeagle/SPYRES/issues/477), [#706](https://github.com/joshspeagle/SPYRES/issues/706), [#707](https://github.com/joshspeagle/SPYRES/issues/707), [#708](https://github.com/joshspeagle/SPYRES/issues/708), [#709](https://github.com/joshspeagle/SPYRES/issues/709), [#710](https://github.com/joshspeagle/SPYRES/issues/710), [#711](https://github.com/joshspeagle/SPYRES/issues/711), [#712](https://github.com/joshspeagle/SPYRES/issues/712), [#713](https://github.com/joshspeagle/SPYRES/issues/713), [#714](https://github.com/joshspeagle/SPYRES/issues/714), [#715](https://github.com/joshspeagle/SPYRES/issues/715), [#716](https://github.com/joshspeagle/SPYRES/issues/716), [#721](https://github.com/joshspeagle/SPYRES/issues/721) |

- **Open pull requests (3)**: [#1172](https://github.com/joshspeagle/SPYRES/pull/1172), [#1173](https://github.com/joshspeagle/SPYRES/pull/1173), [#1180](https://github.com/joshspeagle/SPYRES/pull/1180) (draft).
- **Deferred upstream-divergence backlog ([#169](https://github.com/joshspeagle/SPYRES/issues/169))**: `140` open issues (`133` `upstream-bug`, `7` `enhancement`; `10` marked `parity-pending` for upstream restoration before `v0.1.0`).

### 7. Headline History Across Merges

| Date (UTC) | Commit | Event | Engine % Ported | All % With Evidence | Passing Cases | Rust Cov | Python Cov | `#140` Closed/Total | `#169` Backlog |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2026-11-16` | `f707f99` | PR #199 (#141, #143, #145, #163) | 13.9% | 0.0% | 0/106 | 74.9% | 87.8% | 4/32 | 17 |
| `2026-11-16` | `9c77162` | PR #195 (#165) | 13.9% | 0.0% | 0/106 | 71.6% | 87.7% | 5/32 | 17 |
| `2026-11-16` | `8e1b8b4` | PR #201 (#161) | 13.9% | 0.0% | 0/106 | 71.6% | 87.7% | 5/32 | 17 |
| `2026-11-17` | `f005f2e` | main merge | 13.9% | 0.0% | 0/106 | 72.0% | 87.8% | 6/32 | 17 |
| `2026-11-17` | `39e6407` | main merge | 13.9% | 0.0% | 0/106 | 72.0% | 87.8% | 7/32 | 17 |
| `2026-11-17` | `bdd7b91` | main merge | 13.9% | 0.0% | 0/106 | 71.1% | 87.6% | 8/32 | 17 |
| `2026-11-17` | `69e6f68` | main merge | 13.9% | 0.0% | 0/106 | 71.2% | 87.9% | 7/32 | 17 |
| `2026-11-17` | `c34f5e7` | main merge | 13.9% | 0.0% | 0/106 | 71.2% | 87.9% | 7/32 | 17 |
| `2026-11-17` | `0b78ce7` | main merge | 13.9% | 0.0% | 0/106 | 71.2% | 87.9% | 8/32 | 17 |
| `2026-11-17` | `6df1dcf` | main merge | 13.9% | 0.0% | 0/106 | 71.2% | 87.7% | 8/32 | 17 |
| `2026-11-17` | `0fec8d2` | main merge | 13.9% | 0.0% | 0/106 | 71.2% | 87.7% | 7/32 | 17 |
| `2026-11-18` | `28a3e51` | main merge | 13.9% | 0.0% | 0/106 | 71.2% | 87.7% | 7/32 | 17 |
| `2026-11-18` | `663ea6f` | main merge | 13.9% | 0.0% | 0/106 | 71.2% | 87.7% | 7/32 | 17 |
| `2026-11-18` | `5549331` | main merge | 13.9% | 0.0% | 0/106 | 71.1% | 87.7% | 9/32 | 17 |
| `2026-11-18` | `dd2352d` | main merge | 13.9% | 0.0% | 0/106 | 71.1% | 87.7% | 9/32 | 17 |
| `2026-11-18` | `d565c82` | main merge | 13.9% | 0.0% | 0/106 | 71.1% | 87.7% | 9/32 | 17 |
| `2026-11-18` | `3153e32` | main merge | 13.9% | 0.0% | 0/106 | 71.1% | 89.6% | 9/32 | 17 |
| `2026-11-18` | `916f075` | main merge | 13.9% | 0.0% | 0/106 | 71.1% | 89.6% | 9/32 | 17 |
| `2026-11-18` | `33dff54` | main merge | 13.9% | 0.0% | 0/106 | 71.1% | 87.6% | 10/32 | 18 |
| `2026-11-18` | `2c061b7` | main merge | 13.9% | 0.0% | 0/106 | 71.1% | 87.6% | 10/32 | 18 |
| `2026-11-18` | `995df81` | main merge | 13.9% | 0.0% | 0/106 | 71.1% | 87.6% | 10/33 | 18 |
| `2026-11-18` | `81b23b3` | main merge | 13.9% | 0.0% | 0/106 | 71.1% | 87.6% | 10/33 | 18 |
| `2026-11-18` | `3f7fa73` | main merge | 13.9% | 0.0% | 0/106 | 70.8% | 87.7% | 11/33 | 18 |
| `2026-11-18` | `3b76009` | main merge | 13.9% | 0.0% | 0/106 | 70.8% | 87.7% | 11/33 | 18 |
| `2026-11-18` | `9fb0df9` | main merge | 13.9% | 0.0% | 0/106 | 70.8% | 87.7% | 12/33 | 18 |
| `2026-11-19` | `93de419` | main merge | 13.9% | 0.0% | 0/106 | 73.6% | 87.9% | 12/33 | 18 |
| `2026-11-19` | `b1e4aa2` | main merge | 13.9% | 0.0% | 0/106 | 73.6% | 87.9% | 12/33 | 18 |
| `2026-11-19` | `1131259` | main merge | 13.9% | 0.0% | 0/106 | 74.0% | 87.9% | 12/34 | 18 |
| `2026-11-19` | `e9d1948` | main merge | 13.9% | 0.0% | 0/106 | 73.0% | 88.2% | 13/34 | 22 |
| `2026-11-19` | `986a6aa` | main merge | 13.9% | 0.0% | 0/106 | 73.1% | 88.2% | 13/34 | 28 |
| `2026-11-19` | `86313c2` | main merge | 13.9% | 0.0% | 0/106 | 73.4% | 88.2% | 13/34 | 32 |
| `2026-11-19` | `226cc16` | main merge | 18.8% | 0.0% | 0/106 | 73.3% | 88.1% | 13/34 | 35 |
| `2026-11-20` | `8b3e430` | main merge | 22.3% | 0.0% | 0/106 | 74.0% | 87.8% | 14/34 | 40 |
| `2026-11-20` | `e038ee0` | main merge | 26.1% | 1.0% | 0/106 | 74.8% | 87.8% | 15/34 | 40 |
| `2026-11-20` | `9ca6e68` | main merge | 26.1% | 1.0% | 0/106 | 74.8% | 87.8% | 15/34 | 40 |
| `2026-11-20` | `486c9d6` | main merge | 30.2% | 1.0% | 0/106 | 74.8% | 87.8% | 15/34 | 40 |
| `2026-11-20` | `e96914a` | main merge | 30.2% | 1.0% | 0/106 | 74.7% | 87.8% | 15/34 | 40 |
| `2026-11-20` | `aaa29e9` | main merge | 30.2% | 1.0% | 0/106 | 74.7% | 87.8% | 15/34 | 42 |
| `2026-11-20` | `e8042fa` | main merge | 30.2% | 1.0% | 0/106 | 74.8% | 87.8% | 15/34 | 42 |
| `2026-11-20` | `70963ef` | main merge | 30.2% | 1.0% | 0/106 | 74.9% | 87.8% | 15/34 | 42 |
| `2026-11-20` | `32028cd` | main merge | 30.2% | 1.0% | 0/106 | 75.0% | 87.8% | 15/34 | 42 |
| `2026-11-20` | `e0e987f` | main merge | 30.2% | 1.0% | 0/106 | 75.3% | 87.8% | 15/35 | 42 |
| `2026-11-20` | `ff8132b` | main merge | 30.2% | 1.0% | 0/106 | 75.3% | 87.8% | 16/36 | 42 |
| `2026-11-21` | `4a4b688` | main merge | 30.2% | 1.0% | 0/106 | 75.3% | 87.5% | 16/36 | 42 |
| `2026-11-21` | `e3ec226` | main merge | 30.2% | 1.0% | 0/106 | 75.3% | 87.5% | 16/36 | 42 |
| `2026-11-21` | `c921137` | main merge | 30.2% | 1.0% | 0/106 | 75.3% | 87.5% | 16/36 | 42 |
| `2026-11-21` | `0afe156` | main merge | 30.2% | 1.0% | 0/106 | 75.3% | 87.5% | 16/36 | 42 |
| `2026-11-21` | `ca49f4c` | main merge | 30.2% | 1.0% | 0/106 | 75.3% | 87.5% | 16/36 | 43 |
| `2026-11-21` | `7d8f040` | main merge | 30.2% | 1.0% | 0/106 | 75.3% | 87.6% | 16/36 | 43 |
| `2026-11-21` | `b1a7813` | main merge | 30.2% | 1.0% | 0/106 | 75.3% | 87.6% | 16/36 | 43 |
| `2026-11-21` | `da20d9c` | main merge | 30.2% | 1.0% | 0/106 | 75.3% | 87.6% | 16/36 | 43 |
| `2026-11-21` | `f171cca` | main merge | 30.2% | 1.0% | 0/106 | 75.3% | 87.6% | 16/36 | 44 |
| `2026-11-21` | `55452c9` | main merge | 30.2% | 1.0% | 0/106 | 75.3% | 87.6% | 16/36 | 44 |
| `2026-11-21` | `3195d37` | main merge | 30.2% | 1.0% | 0/106 | 75.4% | 87.6% | 16/36 | 44 |
| `2026-11-21` | `5f955f5` | main merge | 30.2% | 1.0% | 0/106 | 75.4% | 87.6% | 16/36 | 44 |
| `2026-11-21` | `d9d6453` | main merge | 30.2% | 1.0% | 0/106 | 75.4% | 87.6% | 16/36 | 44 |
| `2026-11-21` | `fbbec5a` | main merge | 30.2% | 1.0% | 0/106 | 75.5% | 87.6% | 16/36 | 44 |
| `2026-11-21` | `0363593` | main merge | 30.2% | 1.0% | 0/106 | 75.5% | 87.6% | 16/36 | 44 |
| `2026-11-21` | `ba2c12c` | main merge | 30.2% | 1.0% | 0/106 | 75.5% | 87.6% | 16/36 | 44 |
| `2026-11-21` | `7bae492` | main merge | 30.2% | 1.0% | 0/106 | 75.5% | 87.6% | 16/36 | 44 |
| `2026-11-21` | `d1fe407` | main merge | 30.2% | 1.0% | 0/106 | 75.5% | 87.6% | 16/36 | 45 |
| `2026-11-21` | `b5d4ba2` | main merge | 30.2% | 1.0% | 0/106 | 75.5% | 87.6% | 16/36 | 45 |
| `2026-11-21` | `a9009d6` | main merge | 30.2% | 1.0% | 0/106 | 75.5% | 87.6% | 16/36 | 45 |
| `2026-11-21` | `7defc98` | main merge | 30.2% | 1.0% | 0/106 | 75.5% | 87.6% | 16/36 | 45 |
| `2026-11-22` | `c3f7d00` | main merge | 30.2% | 1.0% | 0/106 | 75.5% | 87.6% | 16/36 | 45 |
| `2026-11-22` | `8c82649` | main merge | 30.2% | 1.0% | 0/106 | 75.5% | 87.6% | 16/36 | 45 |
| `2026-11-22` | `d348390` | main merge | 30.2% | 1.0% | 0/106 | 75.8% | 87.7% | 16/36 | 45 |
| `2026-11-22` | `9b2d1f7` | main merge | 30.2% | 1.0% | 0/106 | 75.8% | 87.7% | 16/36 | 45 |
| `2026-11-22` | `5b937c9` | main merge | 30.2% | 1.0% | 0/106 | 75.8% | 87.7% | 16/36 | 45 |
| `2026-11-22` | `a3ddf16` | main merge | 30.2% | 1.0% | 0/106 | 75.8% | 87.7% | 16/36 | 45 |
| `2026-11-22` | `d97b204` | main merge | 30.7% | 1.0% | 0/106 | 75.8% | 87.6% | 16/36 | 45 |
| `2026-11-22` | `f0b9899` | main merge | 30.7% | 1.0% | 0/106 | 75.8% | 87.6% | 16/36 | 45 |
| `2026-11-22` | `17ce9c2` | main merge | 30.7% | 1.0% | 0/106 | 75.8% | 87.6% | 16/36 | 45 |
| `2026-11-22` | `2dff765` | main merge | 30.7% | 1.1% | 0/106 | 75.8% | 87.6% | 17/36 | 45 |
| `2026-11-22` | `92994ac` | main merge | 30.7% | 1.1% | 0/106 | 75.8% | 87.6% | 17/36 | 45 |
| `2026-11-22` | `c6ab776` | main merge | 30.7% | 1.1% | 0/106 | 76.2% | 87.7% | 17/37 | 46 |
| `2026-11-22` | `eef96a8` | main merge | 30.7% | 1.1% | 3/106 | 76.2% | 87.7% | 18/37 | 46 |
| `2026-11-22` | `ced60f0` | main merge | 30.7% | 1.1% | 3/106 | 76.2% | 87.7% | 17/37 | 46 |
| `2026-11-23` | `1c1830c` | main merge | 30.7% | 1.1% | 3/106 | 76.2% | 87.7% | 17/37 | 46 |
| `2026-11-23` | `5f94fbe` | main merge | 30.7% | 1.1% | 3/106 | 76.2% | 87.7% | 17/37 | 46 |
| `2026-11-23` | `1fa1165` | main merge | 30.7% | 1.1% | 3/106 | 76.2% | 87.7% | 17/37 | 46 |
| `2026-11-23` | `0d22aa3` | main merge | 30.7% | 1.1% | 3/106 | 76.2% | 87.7% | 19/40 | 46 |
| `2026-11-23` | `54c803d` | main merge | 30.7% | 1.1% | 3/106 | 76.2% | 87.7% | 19/40 | 46 |
| `2026-11-23` | `b9e57eb` | main merge | 30.7% | 1.1% | 4/106 | 76.2% | 87.7% | 19/40 | 47 |
| `2026-11-23` | `550a9f9` | main merge | 30.7% | 1.1% | 4/106 | 76.2% | 87.7% | 19/41 | 51 |
| `2026-11-23` | `565a212` | main merge | 30.7% | 1.1% | 4/106 | 76.2% | 87.7% | 19/41 | 51 |
| `2026-11-23` | `72eea1e` | main merge | 30.7% | 1.1% | 4/106 | 76.2% | 87.7% | 19/41 | 51 |
| `2026-11-23` | `125b0ab` | main merge | 30.7% | 1.1% | 4/106 | 76.2% | 87.7% | 20/42 | 52 |
| `2026-11-23` | `f418498` | main merge | 30.7% | 1.1% | 4/106 | 76.2% | 87.7% | 20/42 | 52 |
| `2026-11-23` | `d0c7711` | main merge | 30.7% | 1.1% | 4/106 | 76.2% | 87.7% | 21/42 | 52 |
| `2026-11-23` | `54e1a65` | main merge | 30.7% | 1.1% | 4/106 | 76.2% | 87.7% | 22/43 | 52 |
| `2026-11-23` | `5799a16` | main merge | 30.7% | 1.1% | 4/106 | 76.2% | 87.7% | 23/45 | 52 |
| `2026-11-23` | `d9fcaf8` | main merge | 30.7% | 1.1% | 4/106 | 76.2% | 87.7% | 23/45 | 52 |
| `2026-11-23` | `21b7a74` | main merge | 30.7% | 1.1% | 4/106 | 76.2% | 87.7% | 26/46 | 54 |
| `2026-11-23` | `51c7bf7` | main merge | 30.7% | 1.1% | 4/106 | 76.2% | 87.7% | 26/48 | 54 |
| `2026-11-23` | `b7d27df` | main merge | 30.7% | 1.1% | 4/106 | 76.3% | 87.7% | 26/49 | 55 |
| `2026-11-23` | `851777e` | main merge | 30.7% | 1.1% | 5/106 | 76.3% | 87.7% | 26/49 | 55 |
| `2026-11-23` | `d72d62b` | main merge | 30.7% | 1.1% | 5/106 | 76.3% | 87.7% | 26/49 | 55 |
| `2026-11-24` | `b61193e` | main merge | 30.7% | 1.1% | 5/106 | 76.3% | 87.7% | 26/50 | 60 |
| `2026-11-24` | `f903a65` | main merge | 30.7% | 1.1% | 5/106 | 76.3% | 87.7% | 26/50 | 62 |
| `2026-11-24` | `e734399` | main merge | 30.7% | 1.1% | 5/106 | 76.3% | 87.7% | 26/50 | 62 |
| `2026-11-24` | `d88e910` | main merge | 30.7% | 1.1% | 5/106 | 76.3% | 87.7% | 26/50 | 62 |
| `2026-11-24` | `f89cdbb` | main merge | 30.7% | 1.1% | 5/106 | 76.3% | 87.7% | 26/50 | 62 |
| `2026-11-24` | `06ce88c` | main merge | 30.7% | 1.1% | 25/106 | 76.3% | 87.7% | 26/50 | 63 |
| `2026-11-24` | `50b1b83` | main merge | 30.7% | 1.1% | 25/106 | 76.3% | 87.7% | 26/50 | 66 |
| `2026-11-24` | `89fede1` | main merge | 30.7% | 1.1% | 25/106 | 76.3% | 87.7% | 26/50 | 66 |
| `2026-11-24` | `b343040` | main merge | 30.7% | 1.1% | 27/106 | 76.3% | 87.7% | 27/50 | 69 |
| `2026-11-24` | `1958352` | main merge | 30.7% | 1.1% | 27/106 | 76.3% | 87.7% | 27/50 | 69 |
| `2026-11-24` | `05d9893` | main merge | 30.7% | 1.1% | 32/106 | 76.3% | 87.7% | 28/50 | 69 |
| `2026-11-25` | `83dbf2d` | main merge | 30.7% | 1.1% | 35/106 | 77.0% | 87.8% | 29/50 | 71 |
| `2026-11-25` | `4fd18fc` | main merge | 30.7% | 1.1% | 39/106 | 77.0% | 87.8% | 31/54 | 71 |
| `2026-11-26` | `ef0d47c` | main merge | 30.7% | 1.1% | 43/106 | 77.0% | 87.8% | 32/55 | 71 |
| `2026-11-26` | `6705948` | main merge | 30.7% | 1.1% | 43/106 | 77.0% | 87.8% | 32/55 | 71 |
| `2026-11-26` | `2493662` | main merge | 30.7% | 1.1% | 43/106 | 77.0% | 87.8% | 32/55 | 71 |
| `2026-11-26` | `1ed0b7d` | main merge | 30.7% | 1.1% | 43/106 | 77.0% | 87.8% | 32/55 | 72 |
| `2026-11-27` | `b0a3dc2` | main merge | 30.7% | 1.1% | 44/106 | 77.0% | 87.8% | 32/56 | 75 |
| `2026-11-27` | `8cc7650` | main merge | 30.7% | 1.1% | 44/106 | 77.0% | 87.8% | 32/56 | 75 |
| `2026-11-27` | `72660d6` | main merge | 30.7% | 1.1% | 46/106 | 77.0% | 87.8% | 32/56 | 75 |
| `2026-11-27` | `2456762` | main merge | 30.7% | 1.1% | 46/106 | 77.0% | 87.8% | 32/56 | 75 |
| `2026-11-27` | `8857ff2` | main merge | 30.7% | 1.1% | 46/106 | 77.0% | 87.8% | 32/56 | 75 |
| `2026-11-27` | `1c4e546` | main merge | 30.7% | 1.1% | 46/106 | 77.0% | 87.8% | 32/56 | 75 |
| `2026-11-27` | `964c717` | main merge | 30.7% | 1.1% | 57/106 | 77.0% | 87.8% | 32/56 | 75 |
| `2026-11-27` | `6197a69` | main merge | 30.7% | 1.1% | 62/106 | 77.0% | 87.8% | 32/56 | 79 |
| `2026-11-28` | `dc390490` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 32/56 | 89 |
| `2026-11-28` | `b56fcb64` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 32/56 | 89 |
| `2026-11-28` | `da9ecf19` | main merge | 31.1% | 1.0% | 63/106 | 77.0% | 87.8% | 32/56 | 89 |
| `2026-11-28` | `784acc96` | main merge | 31.1% | 1.0% | 63/106 | 77.0% | 87.8% | 32/56 | 99 |
| `2026-11-28` | `6f35d6a1` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 32/56 | 99 |
| `2026-11-28` | `7901ff6f` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 32/56 | 100 |
| `2026-11-28` | `48385686` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 32/56 | 103 |
| `2026-11-28` | `74c240af` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 32/56 | 103 |
| `2026-11-28` | `770c14b7` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 32/56 | 103 |
| `2026-11-28` | `af8e2a38` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-28` | `17464744` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-28` | `7dc49a46` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-28` | `62fa7e02` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-28` | `cd7dd193` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-28` | `e59e923a` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-28` | `ce8e347b` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-28` | `b20319d7` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-28` | `190d0323` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-28` | `74307d71` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-28` | `cd468dbb` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-28` | `a72705b9` | main merge | 31.1% | 1.1% | 63/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-28` | `c05f636d` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 103 |
| `2026-11-29` | `54069983` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 104 |
| `2026-11-29` | `bbc0b101` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 104 |
| `2026-11-29` | `9ab645f1` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 104 |
| `2026-11-29` | `4671ab4a` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 104 |
| `2026-11-29` | `8fabfafe` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 104 |
| `2026-11-29` | `a170d1d4` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 104 |
| `2026-11-29` | `7491e347` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 105 |
| `2026-11-29` | `a296f6e8` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 105 |
| `2026-11-29` | `3a35fa2d` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 105 |
| `2026-11-29` | `da73687e` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 105 |
| `2026-11-29` | `69bed9bd` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 105 |
| `2026-11-29` | `9b227f4b` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 105 |
| `2026-11-29` | `8ca25ca4` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 107 |
| `2026-11-29` | `1363aa85` | main merge | 31.1% | 1.1% | 74/106 | 77.0% | 87.8% | 35/56 | 107 |
| `2026-11-29` | `e01c8899` | main merge | 31.1% | 1.1% | 75/106 | 77.0% | 87.8% | 35/56 | 107 |
| `2026-11-29` | `cc392cec` | main merge | 31.1% | 1.1% | 75/106 | 77.0% | 87.8% | 35/56 | 107 |
| `2026-11-29` | `36275e85` | main merge | 31.1% | 1.1% | 75/106 | 77.0% | 87.8% | 35/56 | 107 |
| `2026-11-29` | `02de53d8` | main merge | 31.1% | 1.1% | 75/106 | 77.0% | 87.8% | 35/56 | 109 |
| `2026-11-29` | `dd738730` | main merge | 31.1% | 1.1% | 85/106 | 77.0% | 87.8% | 35/56 | 109 |
| `2026-11-30` | `e3aff512` | main merge | 31.1% | 1.1% | 85/106 | 77.0% | 87.8% | 35/56 | 109 |
| `2026-11-30` | `a9016a67` | main merge | 31.1% | 1.1% | 85/106 | 77.0% | 87.8% | 35/56 | 110 |
| `2026-11-30` | `c4f0db86` | main merge | 31.1% | 1.1% | 85/106 | 77.0% | 87.8% | 35/56 | 111 |
| `2026-11-30` | `b779f365` | main merge | 31.1% | 1.1% | 87/106 | 77.0% | 87.8% | 35/56 | 111 |
| `2026-11-30` | `5398abf6` | main merge | 31.1% | 1.1% | 87/106 | 77.0% | 87.8% | 35/57 | 111 |
| `2026-11-30` | `1032edd2` | main merge | 31.1% | 1.1% | 89/106 | 77.0% | 87.8% | 35/57 | 111 |
| `2026-11-30` | `2b0e84f9` | main merge | 31.1% | 1.1% | 89/106 | 77.0% | 87.8% | 35/57 | 111 |
| `2026-11-30` | `280d060e` | main merge | 31.1% | 1.1% | 89/106 | 77.0% | 87.8% | 35/57 | 112 |
| `2026-11-30` | `5f623ba0` | main merge | 31.1% | 1.1% | 89/106 | 77.0% | 87.8% | 35/57 | 124 |
| `2026-11-30` | `1c54d906` | main merge | 31.1% | 1.1% | 89/106 | 77.0% | 87.8% | 35/57 | 124 |
| `2026-12-01` | `6624fede` | main merge | 31.1% | 1.1% | 89/106 | 82.8% | 88.3% | 35/57 | 131 |
| `2026-12-01` | `bb90aa69` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 35/57 | 131 |
| `2026-12-01` | `46a7498f` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 35/57 | 134 |
| `2026-12-01` | `b2b74401` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 134 |
| `2026-12-01` | `ec41e430` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 134 |
| `2026-12-01` | `db0273dd` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 135 |
| `2026-12-01` | `f6a64bae` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 136 |
| `2026-12-01` | `c3f75192` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 138 |
| `2026-12-01` | `c8b6ac4f` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 139 |
| `2026-12-01` | `f89d72f6` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 139 |
| `2026-12-02` | `cf436894` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 139 |
| `2026-12-02` | `02cd8f7c` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 139 |
| `2026-12-02` | `d44b0798` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 139 |
| `2026-12-02` | `9bf5ef05` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 139 |
| `2026-12-02` | `9540269d` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 139 |
| `2026-12-02` | `c85a2c5f` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-02` | `cd35bc96` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 6/18 | 74 |
| `2026-12-02` | `beb30343` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-02` | `2df4bfc7` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-02` | `4eb0abcb` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-02` | `ef0fbaf5` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-02` | `6eef6a66` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-03` | `ad5c897d` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-03` | `0a96a525` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-03` | `b9c51eb8` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-03` | `14ec84b5` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-03` | `48c4ebd4` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-03` | `9cd8aad5` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-03` | `aef1bb79` | main merge | 31.1% | 1.1% | 96/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-03` | `ce8d8751` | main merge | 31.1% | 1.1% | 105/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-04` | `73c580ff` | main merge | 31.1% | 1.1% | 0/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-04` | `daa75591` | main merge | 31.1% | 1.1% | 0/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-04` | `8238dae6` | main merge | 31.1% | 1.1% | 0/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-04` | `c2f1db0a` | main merge | 31.1% | 1.1% | 0/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-04` | `6a1f7938` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-04` | `c4ad38c7` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-04` | `cf177f7e` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-04` | `037497c9` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-04` | `6e12a2fa` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-04` | `c3110d2a` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-04` | `2e888466` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `6a0edccf` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `27e3f36e` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `924668b7` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `d89be541` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `e12186cc` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `1d459c19` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `c9fa8dbc` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `5cba9302` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `0938d869` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `1675688d` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `816efe1c` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `f8c16e13` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `de4dfb8c` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `58e59cdf` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `c5dbcaaf` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `4fa7c95a` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `2621c7be` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `b1635bee` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `bb70ca44` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `0e147728` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `d5e1b29f` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `2b4f85eb` | main merge | 31.1% | 1.1% | 106/106 | 82.8% | 88.3% | 36/69 | 140 |
| `2026-12-05` | `d917dd36` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
| `2026-12-05` | `4aaf25b7` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
| `2026-12-05` | `110a5aa3` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
| `2026-12-05` | `21762057` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
| `2026-12-05` | `fced8629` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
| `2026-12-05` | `89f1fe38` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
| `2026-12-05` | `b653e88a` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
| `2026-12-05` | `67c08b8b` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
| `2026-12-06` | `8c6dfaa5` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
| `2026-12-06` | `f271bb5b` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
| `2026-12-06` | `4d610561` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
| `2026-12-06` | `dbfcb720` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
| `2026-12-06` | `f831ef6d` | main merge | 31.1% | 1.1% | 106/106 | 84.3% | 90.2% | 36/69 | 140 |
<!-- END GENERATED DASHBOARD -->
