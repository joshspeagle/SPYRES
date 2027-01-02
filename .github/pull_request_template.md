Closes #

Map-Impact: <!-- none | <fragment>: <added/updated/removed rows> -->

## Purpose

<!-- Which physical effect, or which finish line in notes/SCOPE.md, does this serve? Departure from MESA: none | numerics | physics (say what shows it is right). -->

## Scope

<!-- Summarize the modules, files, and decisions (cite the GitHub issue) implemented in this PR. -->

## Checks

<!-- Unit tests, doctests, hypothesis/proptest fuzzing, ruff, mypy, cargo test, cargo clippy, and golden parity verification. -->
- [ ] `spyres map check` and `spyres map regenerate --check --mesa-dir <MESA_DIR>` pass when controls, columns, hooks, fields, routines, or `benchmarks/migration_map/` change.
- [ ] `crates/spyres-*` contains zero test-case names (`#148`); custom extras live in user Cargo crates or test-side code (`#2002`).
- [ ] State plainly what was **not** checked against MESA `26.4.1`.

## Decisions

<!-- Log any non-obvious implementation choices made during this PR (Decision, Why, Alternatives Rejected). -->

## Reviews

<!-- Code simplification and multi-angle code review results, fixes applied, and responses to any remaining items. -->
