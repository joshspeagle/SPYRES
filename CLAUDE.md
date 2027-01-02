# CLAUDE.md

`SPYRES` computes the lives of stars in Safe Rust, with a Python front end and a derived JAX layer. It starts from [MESA (Modules for Experiments in Stellar Astrophysics)](https://github.com/MESAHub/mesa) release `26.4.1`.

## What this project is for

**All of the physics we want out of MESA, but better.** (Project lead, 2027-01-02. Read this before choosing work, judging a result or proposing to leave something out.)

1. **Physics is the end.** Numerical methods are a means to implement it.
2. **MESA's way of doing a piece of physics is a means too.** It is our default and our yardstick, not the goal. Where there are strong reasons for a superior option, build it.
3. **Missing physics gets built.** A physical effect that MESA offers is included unless a specific reason against it is recorded. "No test case uses it" is not a reason.
4. **A departure from MESA needs a justification.** Numerics may depart more freely. Physics needs stronger reasons: a source, an exact solution, conservation, or a converged answer.
5. **Agreement with MESA is a check.** A difference has to be explained. Neither agreeing nor differing shows by itself that an answer is right.
6. **When aims collide:** correct physics first, then robustness, then speed at equal accuracy.

Before starting a task, name the physical effect or the finish line in [`notes/SCOPE.md`](notes/SCOPE.md) that it serves. This section is about the new engine; the frozen engine copies MESA exactly (rule 2 below).

## Two engines

- **`mesa-26.4.1` (frozen)**: a verified, bit-identical port, released as `v0.1.0` and `v0.2.0`. It changes only by `frozen-fix` pull requests.
- **`spyres` (active work, `v0.3.0`)**: a new, faster engine in `crates/spyres-next-*`, built on the `lab/` branches (`#804`, `#2205`). The purpose above is its purpose.

This page is the map. Detail lives in one place each:

| Document | Holds |
| :--- | :--- |
| [`notes/SCOPE.md`](notes/SCOPE.md) | Goals, scope, what each release must do |
| [`docs/design/spyres-engine-v030.md`](docs/design/spyres-engine-v030.md) | How the new engine works and how it is judged |
| [`.claude/rules/verification-and-governance.md`](.claude/rules/verification-and-governance.md) | Binding rules on evidence, passing, known gaps, the freeze and departures; tags say which engine each binds |
| [`.claude/rules/docs-upkeep.md`](.claude/rules/docs-upkeep.md) | Which documentation page follows which code |

There are no other plan, status or rule files; do not add one. Progress is reported only by generated tables (`notes/audit/case_table.md` and the dashboard, `#174`).

## Before you start

1. Take work from the sub-issues of [`#2205`](https://github.com/joshspeagle/SPYRES/issues/2205) (new engine) or [`#1809`](https://github.com/joshspeagle/SPYRES/issues/1809) (migration contract). Trackers are grouped under [`#725`](https://github.com/joshspeagle/SPYRES/issues/725) (work), [`#726`](https://github.com/joshspeagle/SPYRES/issues/726) (parity) and [`#727`](https://github.com/joshspeagle/SPYRES/issues/727) (deferred); open a continuation when one reaches 95 sub-issues.
2. Agents on the shared development machine also read `.coordination/README.md` first (git-ignored): current plan, compute slots, messages.
3. One issue, one branch (`<issue>-<slug>`), one pull request. Check a finding against both `SPYRES` and MESA `26.4.1` before changing code.

## Rules that matter everywhere

1. **Order of priorities.** Correct physics first, then robustness and clarity, then speed. Accuracy is never traded for speed.
2. **Frozen engine.** Reproduce MESA `26.4.1` exactly, bugs included, in its order of operations, citing `<module>/private/<file>.f90:<line>`. No option flags beyond the numerics mode (`strict` or `fast`). Improvements go to the deferred register (`#727`) and to the new engine.
3. **New engine.** Have every physical effect MESA has, in MESA's form unless there is a better one: a bug fixed, or a more accurate, faster or more robust method. Label every departure `physics` or `numerics`; a physics one needs the stronger evidence. Score what follows MESA against MESA's own resolution spread. Judge what leaves it by its own converged answer, conservation and exact solutions. Record each departure in the migration map; the project lead approves them in batches (`#2206`).
4. **Never manufacture a pass.** Do not loosen a tolerance, change an expected value, cap steps, ignore a test, clamp a state, add a fallback, widen a band or branch on a case name. Library crates contain no case names.
5. **Fail loudly.** An unknown control, unsupported option or missing table is an error, never a silent default.
6. **Declare what fails.** Every known failure, `#[ignore]` and `xfail(strict=True)` has an entry in `benchmarks/history_harness/known_gaps.toml` with an open issue.
7. **Say only what was measured.** Do not write "verified", "parity", "golden", "green" or "complete" about anything not measured against real MESA in that pull request, and never "parity" about the new engine. State what was not checked. No speedup is claimed without a comparison at equal accuracy.
8. **Expected values have a source.** A changed literal states its old value, new value and independent source in the commit body. Numbers SPYRES produced itself are "regression snapshots".
9. **Safe Rust.** Every crate forbids `unsafe` except `spyres-crlibm-sys` (and, on lab branches only, `spyres-next-gpu-sys`). Physics crates call `spyres-math` or `spyres-next-num`, never platform `exp`, `ln` or `mul_add`.
10. **Rust is canonical.** JAX is derived and never an oracle for MESA. The JAX `star`, `binary` and `astero` files are frozen until `v0.5.0` (`#166`).
11. **Migration map.** A change to a control, column, hook or departure updates [`benchmarks/migration_map/`](benchmarks/migration_map/README.md) in the same pull request. Every pull request carries a `Map-Impact:` line (`none` or `<fragment>: <summary>`).

## Layout

| Path | Role |
| :--- | :--- |
| `crates/` | Rust workspace; `spyres-py` is the Python bridge. The frozen crates are listed in the governance rules, §4 |
| `crates/spyres-next-*` | The new engine, on `lab/` branches; a crate reaches `main` only by a graduation pull request |
| `src/spyres/` | Python front end and derived JAX layer |
| `tests/`, `benchmarks/` | Python tests; harnesses, Fortran MESA comparators, migration map, gap ledger |
| `docs/`, `notes/` | Documentation site; scope and generated reports |

## Commands

```bash
# data
spyres data fetch --include-test-inputs && spyres data verify --include-test-inputs
# Rust
cargo test --workspace --exclude spyres-py --release
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --exclude spyres-py
# Python and documentation
pytest
ruff check src tests && ruff format --check --line-length 80 src tests && mypy --strict src tests
mkdocs build --strict
# gates
python -m spyres.testing.harness.known_gaps_gate --fail-on-imperative-skips
python -m spyres.testing.probes.module_hex_gate --check-summary
python scripts/check_strict_determinism.py
spyres map check
# one case, locally or on hosted runners
spyres trace star <case> --out <out_dir>
gh workflow run case-run.yml --ref <branch> -f cases="star/high_z" -f mode=compare
```

Hosted CI on the pull request is the gate (`#1280`); `bash scripts/verify_ci.sh` mirrors it locally. The other `spyres harness`, `dashboard`, `convert`, `map` and `extras` commands are described by `spyres <command> --help`. Local limits are one full campaign at a time, `--jobs 2 --max-rss-gb 5.5 --timeout-sec 600` (`#382`).

## Commits, pull requests and style

- Commit bodies say what changed by module, the MESA `file:line`, and what was run. Keep the native git author, add the agent's `Co-Authored-By:` trailer, and end agent-written GitHub text with `---` and the agent's attribution line.
- Everything committed or posted is public: no machine paths, hostnames or private names. Record non-obvious choices in the maintainers' decision log and cite the GitHub issue.
- An issue closes on evidence: each criterion links to a CI run, a generated file or a `file:line`; anything unmet moves to a named open issue.
- Use `float64` and explicit random generators. Document array shapes and units (CGS or solar) in Google-style docstrings. Files of 400 lines or fewer are a guide, not a limit. Avoid em-dashes in prose.
