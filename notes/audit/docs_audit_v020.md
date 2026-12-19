# `v0.2.0` Documentation Audit & Navigation Proposal

- **Work Package / Issue**: [#1902](https://github.com/joshspeagle/SPYRES/issues/1902) (`[v0.2.0] Documentation audit and revamp (V2-D0)`)
- **Parent Release Tracker**: [#1809](https://github.com/joshspeagle/SPYRES/issues/1809) (`Road to v0.2.0: migration map, converter, settings contract, and extras`)
- **Related Prior Doc / Benchmark Audits**: [#142](https://github.com/joshspeagle/SPYRES/issues/142), [#146](https://github.com/joshspeagle/SPYRES/issues/146)
- **PR #1 Scope (`V2-D0`)**: This document records the complete repository-wide audit of `README.md`, `docs/`, `notes/`, and rendered API/figure sources on `origin/main` (`a40833ad0`), alongside a concrete `mkdocs.yml` navigation restructuring and governance-text proposal awaiting the project lead's sign-off. **No** navigation edits, stale-page removals, or governance-prose edits are applied in PR #1; implementation follows in PR #2 after sign-off and avoids colliding with concurrent photo-restart work ([#1904](https://github.com/joshspeagle/SPYRES/issues/1904)).

---

## 1. Summary Counts

Audited every on-disk Markdown file across `README.md`, `docs/`, and `notes/` (`74` files verified on `origin/main`), plus the `7` build-time virtual status pages rendered in memory by `scripts/docs/mkdocs_hooks.py` (`mkdocs.yml` nav contains `58` unique `.md` targets: `51` on-disk `docs/` pages + `7` build-time virtual pages, with `docs/assets/vendor/katex/README.md` excluded via `exclude_docs`).

### 1.1 On-Disk Markdown Corpus (`74` Files)

| Area | Files | `keep` | `update` | `regenerate` | `archive_or_remove` | `needs_josh_approval` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `README.md` | 1 | 0 | 1 | 0 | 0 | 0 |
| `docs/` (excluding virtual hook pages) | 52 | 21 | 26 | 1 | 4 | 0 |
| `notes/` | 21 | 17 | 0 | 1 | 1 | 2 |
| **Total (On-Disk Markdown)** | **74** | **38** | **27** | **2** | **5** | **2** |

### 1.2 Build-Time Virtual Site Pages (`7` Pages in `mkdocs.yml`)

| Scope | Pages | `keep` | `update` | `regenerate` | `archive_or_remove` | `needs_josh_approval` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Virtual `docs/benchmarks/*.md` (`scripts/docs/mkdocs_hooks.py`) | 7 | 3 | 4 | 0 | 0 | 0 |

---

## 2. Complete On-Disk Markdown Audit Table (`74` Files)

Columns record accuracy against `origin/main`, whether quantitative status figures are script-generated vs. hand-typed, prose register compliance (`docs/writing.md` and `.claude/rules/docs-upkeep.md`), verified findings, and recommended action.

| Page | Accurate vs main? | Status figures generated? | Register / Prose | Finding | Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `README.md` | Partial | Yes (all 8 badges read `badges/*.json`) | Clean; zero em-dashes | Line 35 links `packages closed` badge to `#140`; line 49 frames `notes/` only around `v0.1.0`; lines 17 & 29 describe shipped `strict` mode as using `spyres-crlibm-sys` C FFI whereas `spyres-crlibm-sys` is only a `[dev-dependencies]` test oracle for pure-Rust `spyres-math` (line 83 also cites `crlibm` LGPL wording); lacks `v0.2.0` migration entry points. | `update` |
| `docs/index.md` | Partial | Yes (`mkdocs_hooks.py` fills summary block) | Good domain register; zero em-dashes | Line 8 repeats the `spyres-crlibm-sys` runtime exception framing (`crates/spyres-py` does not depend on `spyres-crlibm-sys`); Documentation Map cards omit `Rust Crates`, `Warnings`, `Bibliography`, `Settings Contract`, and upcoming `v0.2.0` `"MESA to SPYRES"` / migration guides; Figure 1 carries run date `2026-12-05`. | `update` |
| `docs/writing.md` | Yes | N/A (style guide) | Compliant model prose; zero em-dashes | Rules (`<= 25`-word sentences, zero code in `concepts/`, single-home facts, zero internal decision numbers) match `main`. | `keep` |
| `docs/assets/vendor/katex/README.md` | Yes | N/A (vendor asset inventory) | Factual notice; excluded via `mkdocs.yml` | Accurately inventories vendored KaTeX `0.16.9`; `"verified npm package tarball"` (line 8) refers to tarball integrity, not physics. | `keep` |
| `docs/design/brand.md` | Yes | Yes (`scripts/docs/brand.py --check` passes) | Spec format (exempt per `writing.md:3`) | Brand tokens, typography, WCAG checks, and SVG marks pass `brand.py --check` cleanly. | `keep` |
| `docs/design/settings-contract.md` | Partial (`v0.2.0` spec `#1810`) | Static target counts (`106-case`, lines 304, 316) | Dense spec; `parity` (L304), `verified` (L315); >30w sentences | Approved `#1810` design note for `#1811`-`#1816`, not yet active on `main`; replace `"effective-value digest parity"` (L304) and `"verified"` (L315) as implementation lands, and elevate in `v0.2.0` nav. | `update` |
| `docs/start/what-it-does.md` | Partial | Static `106-case` in CLI bullet (L30) | Clean MESA comparison table; zero em-dashes | Accurately covers Python/`FMPHOTO2`/MESA `.photo`/CLI subcommands on `main`, but hardcodes `106-case` (L30) and needs `v0.2.0` workflow commands (`spyres map`, `spyres convert`, `spyres run`, `spyres extras`). | `update` |
| `docs/start/is-it-right.md` | Partial | Static `106` count repeated (L3, L15, L24) | Clear bullets; 1 >30w sentence (L16) | Pre-tag framing ("`v0.1.0` targets... What Remains Outside `v0.1.0` Scope", L3, L12); frames `v0.2.0` migration tools as future and repeats static `106` count alongside dashboard links. | `update` |
| `docs/start/install.md` | Yes | No status tables; sizes checked by CI test | Clear commands; 1 >30w sentence (L143) | `test_install_md_mesa_artifacts_matches_bundles_manifest` confirms line 149 matches `bundles.toml` (`106 cases`, `1.21 GB` / `7.43 GB`); verify PyPI wheel wording vs source install and update line 143 if `#1903` retires `mesa-astero-tracks-v1`. | `keep` |
| `docs/start/quickstart.md` | Yes | N/A | Clean runnable CPU tutorials | Five CPU examples (`eos`+`net`, duals/IFT, `star`, `binary`, `astero`+`plotting`) match `main`; optionally cross-link `"Migrating from MESA"` (`#1842`) once published. | `keep` |
| `docs/start/principles.md` | Partial | N/A | Crisp <=25w sentences; zero em-dashes | Lines 7 & 13 state `strict` calls vendored `crlibm` C wrapper `spyres-crlibm-sys`, whereas `spyres-math` runs pure-Rust `crlibm` (`spyres-crlibm-sys` is test-only in `[dev-dependencies]`); also add `FrozenControls` cross-link once `#1815` lands. | `update` |
| `docs/concepts/index.md` | Yes | N/A | Clean domain overview; zero code | Accurately introduces the seven domain concept pages. | `keep` |
| `docs/concepts/stellar-structure.md` | Yes | Generated figure (`wave4.py`, `2026-12-05`) | Zero code; 1 `In plain words` tip | Accurate equations, staggered mesh, and figure provenance. | `keep` |
| `docs/concepts/equations-of-state.md` | Yes | Generated figure (`wave3a.py`, `2026-12-05`) | Zero code; 1 `In plain words` tip | Accurate 7-component EOS, blending, and Coulomb crystallization explanation. | `keep` |
| `docs/concepts/opacities-and-atmospheres.md` | Yes | Two generated figures (`wave3b.py`, `wave2.py`) | Zero code; 1 `In plain words` tip | Accurate Rosseland/`op_mono`/atmosphere/Kurucz photometry concepts and captions. | `keep` |
| `docs/concepts/nuclear-burning.md` | Yes | Generated figure (`build_docs_figures.py`) | Zero code; 1 `In plain words` tip | Accurate nuclear catalog (`347`), network, and Itoh neutrino overview. | `keep` |
| `docs/concepts/mixing-and-rotation.md` | Yes | Generated figure (`build_docs_figures.py`) | Zero code; 1 `In plain words` tip | Accurate MLT/TDC, overshooting, diffusion, phase separation, and rotation prose. | `keep` |
| `docs/concepts/binaries.md` | Yes | Generated figure (`wave5.py`, `2026-12-05`) | Zero code; 1 `In plain words` tip | Accurate Roche, Ritter/Kolb, Kerr ISCO, torque, and Hut tidal overview. | `keep` |
| `docs/concepts/asteroseismology.md` | Partial | Hand-typed suite pass claim on L18 | Zero code; 1 `In plain words` tip | Line 18 hand-types `"passes all 8 MESA 26.4.1 gyre_* suite cases"` contrary to `docs/writing.md:32` and `.claude/rules/docs-upkeep.md:50` (replace with link to `progress-dashboard.md` / `case_table.md`); schematic figure properly labelled per `#142`. | `update` |
| `docs/guides/index.md` | Partial (`v0.2.0`) | N/A | Clean; zero em-dashes | Accurate for current guides, but needs `"Migrating from MESA"` (`#1842`) and settings-contract guidance placed first for `v0.2.0`. | `update` |
| `docs/guides/inlists-and-models.md` | Partial (`v0.2.0`) | N/A | Clear MESA workflow examples | Accurately covers Python `parse_inlist_bundle`, multi-stage `rn`, `.mod`, `.photo` (`FMPHOTO2` + MESA), and `LOGS`; needs `v0.2.0` `spyres convert` / `spyres-config/1` TOML workflow (`#1826`, `#1828`) and `CFG-*` conflict-resolution links. | `update` |
| `docs/guides/custom-physics-hooks.md` | Partial (`v0.2.0`) | N/A | Clear Python + Rust snippets | Documents `StarExtras`, `BinaryExtras`, step loops, and `photo_xtra` on `main`; needs `v0.2.0` `spyres extras skeleton`, `examples/extras/`, read-only `s%`/`b%` MESA accessors, and `override_control` / `CFG-RTW-*` rules (`#1815`, `#1830`, `#1832`). | `update` |
| `docs/guides/plotting.md` | Yes | Generated figure (`wave2.py`, `2026-12-05`) | Clean examples; zero em-dashes | Accurate headless plotting builders and CLI commands; `#1809` defers plotting revamp to `v0.4.0`. | `keep` |
| `docs/guides/performance-and-numerics.md` | Partial | N/A (links stale benchmark docs) | Clear; zero em-dashes | Line 7/14/23 inherit `crlibm` / `strict` phrasing; line 37 links stale `evolution-profiling.md` and `kernel-scorecards.md` (`#146` / `#1902`); update links once benchmark pages are cleaned up. | `update` |
| `docs/guides/troubleshooting.md` | Partial | N/A | Clear CLI examples; 1 >30w sentence (L181) | Uses legacy FlexMESA names `--out fm_out` (L93, L94, L145, L187, L230), `fm.replay` (L186, L190), and `fm_nocache` (L232); `binary/wind_fed_bhhmxb` (L162) matches `case_manifest.toml`; add `CFG-*` / `--strict-config` debugging section for `v0.2.0`. | `update` |
| `docs/how-it-works/index.md` | Partial | Static `106-case` in L16 | Concise; zero em-dashes | Hardcodes `106-case` (`L16`); also mention `v0.2.0` config provenance/conflict pipeline alongside the solver/validation overview. | `update` |
| `docs/how-it-works/architecture.md` | Partial | Generated figure (`build_docs_figures.py`) | Clean Python/Rust tabs; zero em-dashes | Line 80 omits that `spyres-math` implements `crlibm` in pure Safe Rust with `spyres-crlibm-sys` as a test-only `[dev-dependencies]` C oracle; `scripts/autodiff/translate_mesa_dual.py` (L51) verified present. | `update` |
| `docs/how-it-works/solvers-and-remeshing.md` | Yes | N/A | Technical register + code tabs | Staggered Henyey solver, `from_zams`, `from_pre_ms`, `.mod`, `FMPHOTO2` (`v31`), `photo_mesa`, remeshing, `H211b`, HLLC Riemann, and `RSP`/`RSP2` match `main`. | `keep` |
| `docs/how-it-works/validation.md` | Partial | Static `106` / `90` / `8` / `8` (L16, L20, L41) | Clear; zero em-dashes | Line 9 cites `crlibm 1.0beta4` without pure-Rust note; line 15 links stale `kernel-scorecards.md`; repeats `106-case` counts in prose (`L16, L20, L41`) instead of linking `case_table.md` solely. | `update` |
| `docs/benchmarks/overview.md` | **No** (stale Nov 2026 captures + count mismatch) | Generated (`render_benchmark_pages.py`), stale `b5b6abd` input | 2 >30w sentences; `#146` raw capture wording | Flagged by `#146` & `#1902`: `2026-11-17` raw captures show divergent Wave 4 (`star_*` diffs `2.10e-06` to factor `12.6`, unequal `dt`/`work`) predating `v0.1.0` `106/106` star engine; L11 states `106/106 passing` + `3 declared gaps`, contradicting `known-gaps.md` (`0` Declared Gaps). Coupled to `test_benchmark_provenance.py`. | `archive_or_remove` |
| `docs/benchmarks/kernel-scorecards.md` | **No** (stale Nov 2026 captures, `#146`) | Generated (`render_benchmark_pages.py`), stale `b5b6abd` input | 3 >30w sentences; cites `post-51e1adc` (L77) | Flagged by `#146` & `#1902`: Section 4 reports pre-`v0.1.0` failures (`need_to_setvars = .true.`, `ierr -1`, `9.15%` Newton diff, unequal `star_remesh` / `star_evolve_step`), and Sections 1-2 mix MESA `0-1` with Ref. Fortran `2-3`. Coupled to `test_benchmark_provenance.py`. | `archive_or_remove` |
| `docs/benchmarks/evolution-profiling.md` | **No** (stale Nov 2026 `e0e987fc` diagnostics) | Generated (`render_evolution_profile_report.py`), frozen `e0e987fc` | 21 >30w sentences; dense commit notes | Profiles `2026-11-20` runs at pre-`v0.1.0` `e0e987fc` where all 4 cases used `allow_unsupported_controls = true` (`diagnostic (2-3 controls ignored)`, `max \|d log rho_c\| = 3.1060`) and were gaps; on `main` all 4 pass strictly (`case_table.md`). Coupled to `test_evolution_profile.py`. | `archive_or_remove` |
| `docs/benchmarks/mesa_paper_figures.md` | **No** (obsolete `#142` placeholder) | No (static placeholder roadmap table) | Uses `"golden"` path (`L38`), pre-`v0.1.0` prose | States `"Candidate MESA I-VI overplot figures await diagnostic figure builders"` (`L13`), summarizes partial/pending statuses (`L17-L22`), and reads `tests/fixtures/golden/star_test/history.data` (`L38`); superseded by `106/106` harness histories and `build_docs_figures.py`. Coupled to `test_docs_snippets.py:308` & `test_mesa_paper_figures.py`. | `archive_or_remove` |
| `docs/benchmarks/known-gaps.md` | **No** (self-contradictory vs `known_gaps.toml`) | Generated (`render_known_gaps_page.py`) | 3 >30w sentences; `parity` in test names (`L70-L71`) | `--check` passes, **but** lines `12-15` & `36` report `0` Declared Gaps / `Known-Gaps Registry (0 Cases)` while `known_gaps.toml` holds `3` `[[gaps]]` (`ccsn_IIp`, `ppisn`, `wd_acc_small_dm`, `#1904` `gap_kind = "photo_restart"`) and line `125` asserts `assert len(gaps) == 3` (`render_known_gaps_page.py:125-130` filters `r.verdict.startswith("declared gap")` whereas baseline marks them `"pass"`; `_ISSUE_FOCUS` also omits `#1904`; line `6` cites `#140`). Coordinate with `#1904` and fix renderer filter. | `regenerate` |
| `docs/benchmarks/pgstar-coverage.md` | Yes (`main`) | Yes (`render_pgstar_coverage.py`) | Honest hand-classification disclosure (`L6`) | Generated inventory (`42` families, `123` windows, `31` approximate, `11` partial, `0` absent); `--check` requires built `spyres._rust`. Matches `main`; `#1809` defers plotting revamp to `v0.4.0`. | `keep` |
| `docs/benchmarks/tolerance-and-discrepancy-ledger.md` | Partial | Mixed (static values in S1.2/S2; links live S3) | Dense; pre-`v0.1.0` triage & `dt_pt_golden.rs` | Section 2 documents 11 real upstream behaviors with `file:line` (`2.1`..`2.11`), **but** retains pre-tag prose (`L122` `"pending post-v0.1.0 triage"`, `L128` `"deferred past v0.1.0"`), pre-`#146` typed ULP/floor prose (`L35` `7.86e6` ULP / `4.83e-9`..`7.20e-9`), and `L84` cites `dt_pt_golden.rs` + `L106` notes `RSP2_flag`. Audit Section 2 provenance and update `v0.1.0` -> `v0.2.0`/`v0.3.0` triage links. | `update` |
| `docs/reference/bibliography.md` | Yes | N/A | Clean bibliographic style; zero em-dashes | Accurately cites MESA I-VI, EOS, OPAL/OP/Kurucz, nuclear, neutrino, turb, binary, GYRE/ADIPLS, and `crlibm` primary sources. | `keep` |
| `docs/reference/citing.md` | Partial (`v0.2.0`) | N/A (static version `0.1.0`) | Clean; follows U of T dept ordering (`L12`) | Matches `CITATION.cff` (`0.1.0`) on `main`, **but** hardcodes `0.1.0` and `@software{spyres_0_1_0}` (`L10, L25, L28`); bump to `0.2.0` alongside `CITATION.cff` / `pyproject.toml` at release. | `update` |
| `docs/reference/defaults.md` | Partial (`v0.2.0`) | N/A | Clean tables and snippet; zero em-dashes | Matches `main`, except `L13` (`crlibm` C/FMA wording without pure-Rust note) and missing `v0.2.0` `spyres-config/1`, `FrozenControls`, `override_control`, `--strict-config`, `run_record.json` (`#1810`) + link to `"MESA to SPYRES"` map (`#1823`). | `update` |
| `docs/reference/glossary.md` | Partial (`v0.2.0`) | N/A | Crisp definitions; zero em-dashes | Matches `main`, except `L15, L42` (`crlibm` pure-Rust clarification) and lacking `v0.2.0` contract terms (`spyres-config/1`, `FrozenControls`, `override_control`, `CFG-*`, `run_record.json`). | `update` |
| `docs/reference/notation.md` | Yes | N/A | Clean CGS constants table & snippet | Constants and symbols match `spyres.constants` and `const_def.f90`. | `keep` |
| `docs/reference/rust-crates.md` | Partial | N/A (`32` matches `Cargo.toml`) | Clean crate tables; zero em-dashes | All `32` `Cargo.toml` workspace crates are accurately tabled, **but** lines `3` & `18` should clarify that `spyres-crlibm-sys` is only a `[dev-dependencies]` C oracle for `spyres-math`, so the shipped runtime engine has zero `unsafe`. | `update` |
| `docs/reference/warnings.md` | Partial (`v0.2.0`) | N/A | Crisp warning index; 1 >30w sentence (`L31`) | Matches `main` (`allow_unsupported_controls`, `SPYRES_REQUIRE_ZERO_SKIPS`, `SPYRES_ADIPLS_CAPTURES` naming `*_parity.rs` test files), **but** needs the five `v0.2.0` `CFG-*` warning classes, severities, `--strict-config`, and `acknowledge` docs (`#1810`). | `update` |
| `docs/reference/api/index.md` | Partial | N/A (`48/48` Py, `2/2` `_rust`) | Clean index; 1 >30w sentence (`L89`) | Line `3` repeats `spyres-crlibm-sys` runtime exception phrasing; line `21` links `spyres.testing.compare.golden`; will need `v0.2.0` entries for `spyres.map`, `spyres.convert`, `spyres.config`, and new CLI commands (`#1823`-`#1830`). | `update` |
| `docs/reference/api/star.md` | Partial (`v0.2.0`) | Links live status pages | 12 >30w sentences (`L5`=123w, `L6`=190w); `FMPHOTO2` real header | Covers `4` directives (`17/54` Py, `37` allowlisted JAX, `49/49` `_rust`). Dense multi-clause bullets (`L5-L7`) violate `docs/writing.md` length limits; also needs `FrozenControls`, `override_control`, `run_record`, read-only `s%`, and `StarExtras` skeleton APIs in `v0.2.0`. | `update` |
| `docs/reference/api/binary.md` | Partial (`v0.2.0`) | Links `known-gaps.md` | 5 >30w sentences; `FMBINCP1` real header | Covers `3` directives (`12/25` Py, `13` allowlisted JAX, `23/23` `_rust`). Split long bullet prose (`L3, L5, L6, L8`) and document `v0.2.0` `FrozenControls`, `b%` accessors, and `BinaryExtras` skeletons. | `update` |
| `docs/reference/api/astero.md` | Yes (`main`) | N/A | 3 >30w sentences; clean technical API | Covers `3` directives (`20/22` Py, `2` allowlisted JAX, `24/24` `_rust`); matches `AsteroAdipls` and `GyreMesa`. | `keep` |
| `docs/reference/api/eos.md` | Yes | N/A | 1 >30w sentence (`L10`); clear API | Covers `8` directives (`74/74` Py, `37/37` `_rust`); matches `main`. | `keep` |
| `docs/reference/api/opacity-atm-colors.md` | Yes | N/A | 5 >30w sentences; clear technical API | Covers `7` directives (`88/91` Py, `3` allowlisted JAX in `atm`, `45/45` `_rust`); matches `main`. | `keep` |
| `docs/reference/api/nuclear.md` | Yes | N/A | 6 >30w sentences; clear technical API | Covers `11` directives (`99/106` Py, `7` allowlisted JAX, `66/66` `_rust`); matches `main`. | `keep` |
| `docs/reference/api/numerics.md` | Partial | N/A | 10 >30w sentences; clear math specs | Covers `41` directives (`312/316` Py, `4` allowlisted `mtx`, `53/53` `_rust`). **Inaccurate on `L49`**: states `"strict"` evaluates vendored `crlibm 1.0beta4 ... encapsulated in spyres-crlibm-sys`, whereas `spyres-math` uses pure Safe Rust `crlibm` (`spyres-crlibm-sys` is test-only in `[dev-dependencies]`). | `update` |
| `docs/reference/api/io-plotting.md` | Partial (`v0.2.0`) | N/A | 2 >30w sentences (`L49, L67`) | Covers `32` directives (`74/74` Py, `10/10` `_rust`) accurately for `main`; needs `v0.2.0` TOML config, converter, map, and `run_record` submodules added as they land (`docs-upkeep.md`). | `update` |
| `docs/reference/api/internal-testing-bench.md` | Partial (`#142`/`#146` prose + audience) | N/A (`106-case` phrasing on `L22`) | 17 >30w sentences (`L22`=82w); `"parity"` (`L22`), `"golden"` (`L12-14, L34`) | Covers `73` directives (`52/52` Py, `19/19` `_rust`). Line `22` uses banned `"parity"` in prose and is overly dense; lines `12-14` & `34` showcase `spyres.testing.compare.golden` (`#146` naming tension); maintainer-only `[dev]` docs should move under a Verification/Maintainers section away from end-user `Reference`. | `update` |
| `notes/README.md` | Partial (`v0.2.0`) | Yes (points to `audit/case_table.md`) | Concise governance index; zero em-dashes | Directory summary (`L5-L9`) is clean (`audit/Docs` needs no per-file table row), **but** line `11` names only `#140` and `#169` as live trackers (`v0.2.0` uses `#1809` and continuation deferred trackers `#727`/`#728`), and line `7` describes `SCOPE.md` solely as `v0.1.0`. Governance edit needs lead approval. | `needs_josh_approval` |
| `notes/SCOPE.md` | Partial (`v0.1.0` -> `v0.2.0`) | **No** (hand-typed `Status today` table `L70-L99`) | Contains `"parity"` (`L20, L23`); uses `exact` vs `strict` (`L159-165`) | Governance text pre-dates `v0.1.0` completion & `#1809`: (1) cites `#140` only (`L5`); (2) typo `(#866, #866)` (`L64-L65`); (3) hand-typed `Status today` counts (`L70-L99`); (4) `L104-L111` treats `GYRE`/`ADIPLS` as unported future work; (5) `L145` & `L150-L165` omit approved `#1810` `spyres-config/1` / `FrozenControls` details and call `"strict"` arithmetic `"exact"` (`L159-L165`). | `needs_josh_approval` |
| `notes/audit/case_table.md` | Yes (`main`) | Yes (`spyres harness`) | Clean generated report + legend | Canonical generated 106-case table (`106` strict `pass`, `3` declared gaps in `known_gaps.toml` `#1904`, `0` undeclared failures). Owned by harness / `#1904`. | `keep` |
| `notes/audit/coverage-map.md` | Frozen historical (`2026-11-16`) | No (explicit `2026-11-16` archive banner `L12`) | Frozen `FlexMESA` / `PORTED` baseline | Explicitly retained as historical `2026-11-16` baseline (`CLAUDE.md:9`, `notes/README.md:9`) and parsed by `scripts/dashboard/build_port_manifest.py` (with `L12` disclaimer). | `keep` |
| `notes/audit/defaults_diff_26_4_1.md` | Yes | Yes (`diff_mesa_defaults.py --check` OK) | Clean generated diff table | `2158/2396` upstream scalars match (`0` mismatches, `21` non-scalar, `217` no Rust field). `--check` passes on `main`. | `keep` |
| `notes/audit/evolution_profile_26_4_1.md` | Historical (`e0e987fc`) | Yes (`render_evolution_profile_report.py --check` OK) | Dense diagnostic notes + RTX 5080 JAX model | `#168` pre-`v0.1.0` snapshot (`e0e987fc`, all `4` cases diagnostic with ignored controls); shares renderer with stale `docs/benchmarks/evolution-profiling.md`. Either archive/remove alongside `evolution-profiling.md` & `test_evolution_profile.py` or decouple with an explicit frozen-`e0e987fc` header. | `archive_or_remove` |
| `notes/audit/fast_vs_strict.md` | Partial check needed | Yes (`generate_fast_vs_strict_report.py`; no `--check` flag) | Clean report; lacks HTML `GENERATED` comment | `47` math sections (`474,062` inputs) + `5`-step `1.3M_ms_high_Z` captured pre-final `v0.1.0` (`fast_vs_strict.json` carries no commit/date metadata); still linked by `tolerance-and-discrepancy-ledger.md:137`. Regenerate post-`v0.1.0` with recorded commit provenance and `--check` support. | `regenerate` |
| `notes/audit/gyre_adipls_measurement.md` | Yes (historical G1 capture) | Yes (`gyre_adipls_measurement.py --check` OK) | Model provenance & non-verification disclosure | Measured `7` GYRE/ADIPLS capture-replay cases cleanly; explicitly notes end-to-end SPYRES-star pulsation lives elsewhere (`case_table.md` now tracks those end-to-end). `--check` passes. | `keep` |
| `notes/audit/pgstar_inventory_26_4_1.md` | Yes (`26.4.1` inlists) | Yes (`pgstar_inventory.py`; `--check` needs `_rust`) | Clean generated matrix | Inventories `pgstar`/`pgbinary` flags across bundled test-suite inlists (`93` star, `8` binary, `8` astero cases). Keep for `#173`. | `keep` |
| `notes/audit/unported_branches.md` | Yes | Yes (`render_unported_branches.py --check` OK) | Clean generated audit | `1214` Rust files scanned, `45` tracked hits, `0` undeclared Tier-1/2 hits, `0` contradictions. `--check` passes on `main`. | `keep` |
| `notes/audit/unsupported_controls_26_4_1.md` | Yes | Yes (`report_unsupported_controls.py --check` OK) | Clean generated report | `106/106` strict control pass (`0` unsupported, `78` cases using `895` plotting keys). `--check` passes on `main`. | `keep` |
| `notes/audit/routine_map_reviews/README.md` | Yes | N/A (policy doc for `#610`) | Clear gate spec; mentions `parity`/`verified` grading terms | Governs `#610` manifest review records checked by `_port_manifest_verify.py`. | `keep` |
| `notes/audit/routine_map_reviews/610b.md` | Frozen `#610b` review | Yes (commit `459dd125` snapshot) | Historical review (`FlexMESA`, `parity`) | Committed `#610` review record referenced by `610b.toml`; validated by `_port_manifest_verify.py`. | `keep` |
| `notes/audit/routine_map_reviews/b0_fast_autodiff.md` | Frozen `#1145` review | Yes (`bc7bc8fa` snapshot) | Historical review (`parity`) | Committed `#1145` review record referenced by `b0_fast_autodiff.toml`. | `keep` |
| `notes/audit/routine_map_reviews/b0_fast_binary_astero.md` | Frozen `#1100` review | Yes (`31701ea1` snapshot) | Historical review (`parity`) | Committed `#1100` review record referenced by `b0_fast_binary_astero.toml`. | `keep` |
| `notes/audit/routine_map_reviews/b0_fast_gyre_adipls.md` | Frozen `#1100` review | Yes (`8c6dfaa5` snapshot) | Historical review (`parity`) | Committed `#1100` review record referenced by `b0_fast_gyre_adipls.toml`. | `keep` |
| `notes/audit/routine_map_reviews/b0_fast_micro.md` | Frozen `#1146` review | Yes (`bc7bc8fa` snapshot) | Historical review (`verified`, `parity`) | Committed `#1146` review record referenced by `b0_fast_micro.toml`. | `keep` |
| `notes/audit/routine_map_reviews/b0_fast_num.md` | Frozen `#1101` review | Yes (`1129765e` snapshot) | Historical review (`parity`) | Committed `#1101` review record referenced by `b0_fast_num.toml`. | `keep` |
| `notes/audit/routine_map_reviews/b0_fast_rates_net.md` | Frozen `#1100` review | Yes (`31701ea1` snapshot) | Historical review (`verified`, `parity`) | Committed `#1100` review record referenced by `b0_fast_rates_net.toml`. | `keep` |
| `notes/audit/routine_map_reviews/b0_fast_regrade.md` | Frozen `#1143` review | Yes (`66a0b4ba` snapshot) | Historical review (`parity`) | Committed `#1143` review record; historical audit provenance. | `keep` |
| `notes/audit/routine_map_reviews/b0_fast_star.md` | Frozen `#1100` review | Yes (`bc6a4442` snapshot) | Historical review (`verified`, `parity`) | Committed `#1100` review record referenced by `b0_fast_star.toml`. | `keep` |

---

## 3. Build-Time Virtual Pages (`scripts/docs/mkdocs_hooks.py`, `7` Pages)

These seven pages appear in `mkdocs.yml` `nav:` under `docs/benchmarks/` and are rendered in memory on every `mkdocs build` (never committed). Without `origin/dashboard-data:history.tsv` and MESA test-input bundles locally, `mkdocs build --strict` raises `FileNotFoundError` in `load_published_history`.

| Virtual Page (in `mkdocs.yml`) | Generator Module / Script | Accurate vs main? | Finding | Action |
| :--- | :--- | :--- | :--- | :--- |
| `benchmarks/progress-dashboard.md` | `spyres.testing.dashboard.dashboard` + `_render` | Partial (`#1904` + `#140` coupling) | `load_published_history` requires `origin/dashboard-data:history.tsv` (`closed_140 / total_140 / deferred_169`); `_collect` counts `declared_gaps` from baseline `verdict` rather than `known_gaps.toml` `[[gaps]]` (`0` vs `3` `#1904` photo-restart gaps); `#140` closed/open metrics need `#1809` tracking in `v0.2.0`. | `update` |
| `benchmarks/module-scorecard.md` | `spyres.testing.dashboard._scorecard` | Partial (`#1904` + `#140` labels) | Dynamically computes routine, oracle, coverage, and `[Parity]` issue metrics; inherits `baseline_run_26_4_1.json` gap count (`0` vs `3` in `known_gaps.toml`) and `#140`/`[Parity]` backlog taxonomy. | `update` |
| `benchmarks/coverage-map.md` | `scripts/docs/render_coverage_map_page.py` | Partial (`#1904` gap count) | Heading (`line 581`) prints `{hh_tot['passing']} / {hh_tot['total']} Strict Passes, {hh_tot['declared_gaps']} Declared Gaps` (`0` vs `3` `#1904` entries in `known_gaps.toml`); `test_mesa_paper_figures.py:329` currently assumes `0` gaps path as well. | `update` |
| `benchmarks/case-status-history.md` | `scripts/docs/render_case_status_history.py` | Yes (needs full git history) | Mechanically traces `baseline_run_26_4_1.json` git history and `case_timings.toml`; cleanly refuses shallow clones. | `keep` |
| `benchmarks/routine-table.md` | `spyres.testing.inventory.routine_table` | Yes | Mechanically renders per-routine coverage & `.json` from `port_manifest` and `routine_inventory`; `routine-table.md` & `.json` verified by `test_docs_snippets.py`. | `keep` |
| `benchmarks/oracle-provenance.md` | `spyres.testing.inventory._oracle_provenance` | Yes | Mechanically traces exact oracle sources and coverage census (`#1520`); keep paired with `oracle-provenance.json`. | `keep` |
| `benchmarks/python-inventory.md` | `scripts/dashboard/build_python_inventory.py` | Partial (`v0.2.0`) | Mechanically inventories Python/JAX symbols vs allowlist; `v0.2.0` map/converter modules will expand its Python surface cleanly as PRs merge. | `update` |

---

## 4. Rendered Docstrings, API Coverage Allowlist & Figure/Tutorial Sources

`docs/reference/api/*.md` renders `186` `:::` `mkdocstrings` directives (`griffe` over `src/`), plus `328` hand-documented `spyres._rust` symbols verified by `scripts/docs/check_api_coverage.py`. Rust `cargo doc` (`docs.yml`) publishes crate-level docs from `crates/*/src/lib.rs` to `/rustdoc/`. `scripts/docs/figures/build_docs_figures.py` generates diagnostic and benchmark PNGs at site build time.

| Source | Coverage / Scope | Finding | Action |
| :--- | :--- | :--- | :--- |
| `scripts/docs/check_api_coverage.py` & `docs/api_coverage_allowlist.toml` | `796/862` Python symbols (`66` allowlisted frozen JAX `#166`); `328/328` `_rust` symbols (`_rust.pyi` declares `405` `def` signatures) | Gate passes cleanly (`0` unallowlisted missing symbols). As `v0.2.0` adds `spyres.map`, `spyres.convert`, `spyres.config`, and extras skeletons, register every new submodule `:::` directive in `docs/reference/api/` in the same PR (`docs-upkeep.md`). | `keep` |
| `src/spyres/star/model.py` (`L748`) | Rendered by `::: spyres.star.model` in `docs/reference/api/star.md` | `verify_photo_restart` docstring reads: `"Verify bit-identical .photo restart parity over n_steps steps."` Internal `FMPHOTO2` check uses prohibited `#142` phrasing (`"parity"` on an internal round-trip); clarify as internal `FMPHOTO2` round-trip check vs MESA `.photo` check (`photo_mesa`). | `update` |
| `src/spyres/testing/compare/golden.py` (`L2-L10`, `L25-L35`) | Rendered by `::: spyres.testing.compare.golden` in `docs/reference/api/internal-testing-bench.md` | Docstring calls MESA `test_output` files `"golden"` and `"numerical parity"` (`#142`/`#146` prohibited vocabulary); module name `golden` itself is retained or aliased pending decision, while docstring prose should call them upstream reference files (`<= 1e-12` relative tolerance). | `update` |
| `src/spyres/_rust.pyi` (`L10`) & `src/spyres/neu/inputs.py` (`L43`) & `src/spyres/testing/` | Type stubs (`405` `def`s) and internal testing docstrings (`dashboard/_scorecard.py`, `harness/cli/harness.py`, `harness/photo_restart.py`) | `_rust.pyi:10` retains `"borrowed zero-copy"` phrasing (`test_docs_snippets.py` already forbids `"zero-copy"` in `docs/` & `README.md`); `neu/inputs.py:43` (`# parity`), `harness.py:298`, and `photo_restart.py:173` retain `"parity"` prose in docstrings/help strings (`testing.dashboard`/`harness` docstrings render into `internal-testing-bench.md`). | `update` |
| `crates/spyres-binary/src/lib.rs` (`L11-L14`) & `crates/spyres-astero/src/lib.rs` (`L10-L13`) | Published to `/rustdoc/` in `.github/workflows/docs.yml` | Both crate headers claim the coupled `BinarySystem` driver / `astero` search driver and `test_suite` runners are `"**unverified** against real MESA output (pending #143, #154, #160 / #162, #170, #171)"`, which is stale pre-`v0.1.0` prose contradicting `case_table.md` (`8/8` binary, `8/8` astero passing). | `update` |
| `crates/spyres-math/src/lib.rs` (`L11, L27-L30`) | Published to `/rustdoc/` | Line 11 accurately documents pure-Rust INRIA `crlibm` with `spyres-crlibm-sys` as `"test-only C oracle"` (contradicting stale prose in `docs/`), **but** line 27 states glibc emulation remains `"until v0.2.0"` whereas `notes/SCOPE.md:146` schedules `#198` glibc removal at `v0.3.0`. Align target version (`v0.3.0`). | `update` |
| `crates/spyres-testing/src/lib.rs` (`L2-L9`) & `crates/spyres-bench/src/lib.rs` (`L3`) | Published to `/rustdoc/` | `spyres-testing/src/lib.rs` uses `"Golden baseline parser"` / `"numerical parity"`; `spyres-bench/src/lib.rs` cites `"25 migrated SPYRES workloads"` while `benchmarks/raw/26.4.1/provenance.json` tracks `28` workloads (`24` MESA-anchored). | `update` |
| `scripts/docs/figures/{build_docs_figures,wave2,wave3a,wave3b,wave4,wave5}.py` | Generates `15` PNGs under `docs/assets/figures/` at site build | **Finding**: All `9` diagnostic physics PNGs (`neu_regimes`, `interp_stencil_accuracy`, `turb_mlt_tdc_comparison`, `colors_kurucz_sed_johnson`, `eos_helm_skye_phase_diagram`, `wave3b_microphysics_diagnostics`, `wave4_star_structure_evolution`, `wave5_astero_echelle_surface_corr`, `wave5_binary_rlof_evolution`) are actively embedded in `docs/`. **However, all `6` benchmark PNGs (`wave1..wave4_benchmark_staircase.png`, `wave5_benchmark_speedup.png`) are unreferenced anywhere in `docs/`**, depend on `scripts/docs/raw_benchmarks.py` (`benchmarks/raw/26.4.1/` Nov 2026 captures flagged by `#146`), and perpetuate legacy `wave*` naming (`docs-upkeep.md` domain-framing rule). Remove orphaned `wave*_benchmark_*` builders or replace with post-`v0.1.0` domain-named figures. | `archive_or_remove` (orphaned benchmark figure builders) / `keep` (9 diagnostic figures) |

---

## 5. Proposed `v0.2.0` Navigation Restructuring (For Project Lead Approval)

### 5.1 Design Rationale

Current `mkdocs.yml` (`58` unique `.md` targets) separates documentation into `Start`, `Concepts`, `Guides`, `How It Works`, and a sprawling `Reference` tab containing `14` `Validation Ledgers` alongside `Settings Contract (v0.2.0)` buried at the bottom of `Reference` (`line 154`) and stale `#142`/`#146` benchmark pages (`overview.md`, `kernel-scorecards.md`, `evolution-profiling.md`, `mesa_paper_figures.md`) in the default user reference hierarchy.

For `v0.2.0`, incoming MESA `26.4.1` users arrive for four concrete journeys:
1. Looking up what an existing MESA control, column, hook, `s%`/`b%` field, or routine maps to in SPYRES (`"MESA to SPYRES"` searchable tab, [#1823](https://github.com/joshspeagle/SPYRES/issues/1823)).
2. Converting a MESA work directory (`inlist`, `rn`, `.mod`, `.photo`, custom extras) into `spyres-config/1` TOML (`spyres convert`), handling Rust/Python extras skeletons, and running it with `spyres run` (`"Migrating from MESA"` guide, [#1842](https://github.com/joshspeagle/SPYRES/issues/1842)).
3. Understanding `CFG-{OVR,INERT,INCON,STAGE,RTW}-*` warnings, `FrozenControls`, `override_control`, `--strict-config`, and `run_record.json` provenance ([`docs/design/settings-contract.md`](../../docs/design/settings-contract.md), [#1810](https://github.com/joshspeagle/SPYRES/issues/1810)).
4. Inspecting honest, script-generated verification evidence and declared gaps without encountering pre-`v0.1.0` divergent captures or placeholder roadmaps ([#142](https://github.com/joshspeagle/SPYRES/issues/142), [#146](https://github.com/joshspeagle/SPYRES/issues/146), [#1902](https://github.com/joshspeagle/SPYRES/issues/1902)).

### 5.2 Proposed `mkdocs.yml` `nav:` Structure

```yaml
nav:
  - Home: index.md
  - Start:
      - What SPYRES Does: start/what-it-does.md
      - Is SPYRES Right for You: start/is-it-right.md
      - Installation & Data Setup: start/install.md
      - 5-Minute Quickstart: start/quickstart.md
      - Core Principles & Array Layout: start/principles.md
  - Migrate from MESA:
      - Migrating from MESA: guides/migrating-from-mesa.md          # new (#1842, V2-D5)
      - Inlists, Models & Converted Setups: guides/inlists-and-models.md
      - Settings & Conflict Contract: design/settings-contract.md   # promoted from Reference bottom
      - Custom Physics Hooks & Extras: guides/custom-physics-hooks.md
      - Diagnostic Plotting: guides/plotting.md
      - Performance & Numerics: guides/performance-and-numerics.md
      - Troubleshooting & Conflict Warnings: guides/troubleshooting.md
      - Guides Overview: guides/index.md
  - MESA to SPYRES:                                                 # new top-level tab (#1823, V2-M6)
      - Overview & CLI Lookup: mesa-map/index.md                    # build-time via mkdocs_hooks.py
      - Controls: mesa-map/controls.md                              # build-time searchable
      - History & Profile Columns: mesa-map/columns.md              # build-time searchable
      - Extras Hooks: mesa-map/hooks.md                             # build-time searchable
      - Model Fields (s% / b%): mesa-map/fields.md                  # build-time searchable
      - Subroutines & Functions: mesa-map/routines.md               # build-time searchable
  - Concepts:
      - Overview: concepts/index.md
      - 1D Stellar Structure & Evolution: concepts/stellar-structure.md
      - Equations of State: concepts/equations-of-state.md
      - Opacities, Atmospheres & Photometry: concepts/opacities-and-atmospheres.md
      - Nuclear Networks, Rates & Neutrinos: concepts/nuclear-burning.md
      - Convection, Mixing & Rotation: concepts/mixing-and-rotation.md
      - Interacting Binaries: concepts/binaries.md
      - Asteroseismology: concepts/asteroseismology.md
  - How It Works:
      - Overview: how-it-works/index.md
      - Architecture & Splines: how-it-works/architecture.md
      - Solvers, Timestepping & Remeshing: how-it-works/solvers-and-remeshing.md
      - MESA 26.4.1 Validation: how-it-works/validation.md
  - Reference:
      - Python API Reference:
          - Package Overview & Dispatch: reference/api/index.md
          - 1D Stellar Structure & Evolution (star): reference/api/star.md
          - Interacting Binaries & Accretors (binary): reference/api/binary.md
          - Asteroseismology & Optimization (astero): reference/api/astero.md
          - Equations of State (eos): reference/api/eos.md
          - Opacity, Atmospheres & Photometry (kap, atm, colors): reference/api/opacity-atm-colors.md
          - Nuclear Networks, Rates & Neutrinos (chem, ionization, neu, rates, net): reference/api/nuclear.md
          - Foundational Numerics & Convection (constants, math, interp, mtx, num, turb): reference/api/numerics.md
          - I/O, Config, Schemas & Plotting (schema, config, data, plotting): reference/api/io-plotting.md
      - Safe Rust Crates: reference/rust-crates.md
      - Controls, Settings & Defaults: reference/defaults.md
      - Warnings, CFG Codes & Errors: reference/warnings.md
      - Glossary & Contract: reference/glossary.md
      - Physical Notation & Units: reference/notation.md
      - Bibliography: reference/bibliography.md
      - Citing SPYRES: reference/citing.md
  - Verification:
      - Live Progress Dashboard: benchmarks/progress-dashboard.md    # build-time virtual
      - Declared Known Gaps: benchmarks/known-gaps.md               # regenerated w/ #1904 fix
      - Per-Case Status History: benchmarks/case-status-history.md  # build-time virtual
      - Port Coverage Map (26 Modules): benchmarks/coverage-map.md  # build-time virtual
      - Module Scorecard: benchmarks/module-scorecard.md            # build-time virtual
      - Routine Port Table: benchmarks/routine-table.md             # build-time virtual
      - Oracle Provenance Report: benchmarks/oracle-provenance.md   # build-time virtual
      - Python & JAX Inventory: benchmarks/python-inventory.md      # build-time virtual
      - PGSTAR & PGBINARY Coverage: benchmarks/pgstar-coverage.md
      - Tolerance & Discrepancy Ledger: benchmarks/tolerance-and-discrepancy-ledger.md
      - Internal Testing & Benchmark API: reference/api/internal-testing-bench.md
      - Project Standards:
          - Writing the Docs: writing.md
          - Visual Brand: design/brand.md
```

### 5.3 Pages Proposed for Removal / Archiving from `mkdocs.yml` & `docs/benchmarks/`

1. Remove `docs/benchmarks/mesa_paper_figures.md` (obsolete `#142` placeholder waiting on builders that now exist, references `tests/fixtures/golden/`).
2. Remove or archive out of active site nav `docs/benchmarks/overview.md` and `docs/benchmarks/kernel-scorecards.md` (Nov 2026 `b5b6abd` raw captures with divergent Wave 4 & mixed Ref. Fortran comparators flagged by `#146` & `#1902`, plus `overview.md` contradicts `known-gaps.md`), until fresh `v0.1.0`/`v0.2.0` benchmarks exist with matching `star_*` paths.
3. Remove or archive out of active site nav `docs/benchmarks/evolution-profiling.md` (`#168` `e0e987fc` diagnostic runs with unsupported controls ignored; keep or retire `notes/audit/evolution_profile_26_4_1.md` consistently).
4. Retire the `6` unreferenced `wave*_benchmark_staircase.png` / `wave5_benchmark_speedup.png` generators in `scripts/docs/figures/` that read the same Nov 2026 raw captures (`scripts/docs/raw_benchmarks.py`).
5. **Coupled CI tests requiring synchronized PR #2 updates**:
   - `tests/dashboard_docs/test_docs_snippets.py` (`nav_entries >= 53` at L124, `mesa_paper_figures.md` at L308, ledger URIs at L131-L136)
   - `tests/dashboard_docs/test_mesa_paper_figures.py` (`test_mesa_paper_figures_page_is_non_synthetic_roadmap` at L230-L245, `test_coverage_map_live_status_bullets_exclude_stale_claims` at L329+)
   - `tests/dashboard_docs/test_benchmark_provenance.py` (`docs/benchmarks/{overview,kernel-scorecards}.md` + `_BENCH_FIG_SCRIPTS`)
   - `tests/dashboard_docs/test_evolution_profile.py` (`docs/benchmarks/evolution-profiling.md`)

*(Alternative lightweight option for `Guides` vs `Migrate from MESA`: keep `Guides` as the tab title and place `Migrating from MESA` `#1842` and `Settings & Conflict Contract` at the top of `Guides`, avoiding an extra top-level tab when `"MESA to SPYRES"` `#1823` and `Verification` are added. Decision requested from Josh below.)*

---

## 6. Proposed Governance, `SCOPE.md`, and Rule Updates (For Project Lead Approval)

No governance or rule files are edited in PR #1. Once approved, apply these updates consistently across `notes/` and `.claude/rules/` / `CLAUDE.md`:

1. **`notes/SCOPE.md`**:
   - **Trackers & post-tag scope (`L4-L5`, `L125-L149`)**: Cite `#1809` (`v0.2.0` migration contract) alongside `#140` (`v0.1.0`) and `#727`/`#728` (continuation deferred trackers); move `v0.2.0` items (`Migration map, setup converter and extras tooling`) from future/not-in-`v0.1.0` framing to active `v0.2.0` scope aligned with `#1809` decisions (note G4 release-following dropped per `#1809`; TOML `schema = "spyres-config/1"`; `FrozenControls` + `override_control`; Rust/Python extras skeletons with no Fortran bridge; `examples/extras/`).
   - **Remove stale hand-typed status prose (`L70-L99`, `L104-L111`)**: Remove or mark historical snapshot the hand-typed `"Status today"` `module_hex` (`21/21`, `307,667/307,667`) and `106/106` numbers (`L70-L99`) in favor of `case_table.md` and the live dashboard (`#174`), update `"Until GYRE and ADIPLS are ported..."` (`L108-L111`) since both are ported in `crates/spyres-{gyre,adipls}`, and fix repeated `(#866, #866)` at `L64-L65`.
   - **Terminology consistency (`L20`, `L159-L165`)**: Harmonize `"exact"` vs `"strict"` in the `"Run settings from v0.3.0"` table (`L159-L165`) so it matches `"strict"` / `"fast"` across crates, CLI (`--numerics-mode strict|fast`), and user docs (or explicitly state `"strict"` is renamed/aliased in `v0.3.0`), and clarify pure-Rust `crlibm` in `spyres-math` with `spyres-crlibm-sys` as test-only C oracle.
2. **`notes/README.md`**:
   - Update `L7` (`SCOPE.md` covers `v0.1.0` and the `v0.2.0`+ release contract) and `L11` (point active work to `#140` (`v0.1.0`) and `#1809` (`v0.2.0`), and deferred issues to `#169` / `#727`).
3. **`CLAUDE.md` & `.claude/rules/`**:
   - Update `CLAUDE.md` (`L3`, `L7`, `L14`, `L20`, `L38`, `L52`): (a) replace pre-`v0.1.0` `"target for v0.1.0"` phrasing and `#140`-only start guidance with `v0.2.0` (`#1809`) map/converter/contract upkeep requirements; (b) reflect pure-Rust `crlibm` in `spyres-math` (`spyres-crlibm-sys` is `[dev-dependencies]` C oracle only, zero `unsafe` in shipped runtime crates); (c) remove stale note on `docs/benchmarks/` once stale pages are archived/removed.
   - Update `.claude/rules/docs-upkeep.md` (`L12`, `L20-L36`, `L43-L45`, `L53`): add `v0.2.0` `"MESA to SPYRES"` map pages, `Migrating from MESA`, and `docs/design/settings-contract.md` to the Code-to-Documentation mapping table, update the generated benchmark page list (`L45`) once stale pages are retired, and enforce `<= 25`-word bullet/prose readability checks on `docs/reference/api/*.md`.
   - Update `.claude/rules/verification-and-governance.md` (`L13`, `L20`, `L21`, `L32`, `L40`): reflect `#1809` (`v0.2.0`), pure-Rust `crlibm` vs test-only `spyres-crlibm-sys`, `#1904` / `photo_restart` gap handling in `known-gaps.md` / `_collect`, and continuation deferred trackers (`#727`).

---

## 7. Open Questions for the Project Lead (`PR #2` Sign-Off)

1. **Top-level nav tab split**: Prefer a separate **`Migrate from MESA`** tab alongside **`MESA to SPYRES`** (`#1823`) and **`Guides`**, OR merge `Migrating from MESA` (`#1842`) + `Settings & Conflict Contract` (`#1810`) into the top of **`Guides`** so top-level tab count stays compact?
2. **Stale `#146`/`#168` benchmark pages (`overview.md`, `kernel-scorecards.md`, `evolution-profiling.md`) & orphaned `wave*_benchmark_*` figure scripts**: Remove them cleanly from `docs/benchmarks/` and `mkdocs.yml` (keeping historical `notes/audit/evolution_profile_26_4_1.md` or archiving it too), OR keep stripped-down `docs/benchmarks/` pages with freshly measured `v0.1.0`/`v0.2.0` captures?
3. **`notes/SCOPE.md` arithmetic label (`L159`) & `v0.1.0` completion edits**: Confirm whether `"exact"` in `"Run settings from v0.3.0"` should change to `"strict"` everywhere (matching CLI/crates), and approve rewriting the static `"Status today"` table (`L70-L99`) and `GYRE`/`ADIPLS` future-tense lines (`L108-L111`).
4. **Legacy `"golden"` / `"parity"` symbol names in `src/spyres/testing/` (`golden.py`, `dt_pt_golden.rs`, `*_parity.rs`)**: For `docs/reference/api/internal-testing-bench.md` and `docs/benchmarks/tolerance-and-discrepancy-ledger.md`, rewrite surrounding prose + docstrings now and keep Python/Rust symbol names until a dedicated cleanup, OR also alias/rename `spyres.testing.compare.golden`?
