# Public Python Extras API (`spyres.extras`)

`spyres.extras` provides the public Python base classes, read-only state-field view protocol, `hooks.toml` method mapping, and validated `pkg.mod:factory` handler loader for `#2003`, mirroring the frozen Rust extras traits (`StarExtras`, `BinaryExtras`, `AsteroExtras` / `AsteroCaseHooks`) in [Rust Extras API Reference](../rust-extras-api.md) (`#1833`, `c197de63c`).

The design rationale, 133-row `hooks.toml` mapping, settled post-`#1833` decisions, and adapter reconciliation notes are recorded in [Python Extras API (`v0.2.0`, `#2003`)](../../design/python-extras-api.md).

---

## Status

`#1827` (`ca227656d`, `spyres-config/1` intake) and `#1833` (`c197de63c`, frozen Rust extras traits) are merged on `main`. This package provides the public pure-Python base classes, `FieldReadable` protocol, `HOOK_REGISTRY`, and validated `load_handler` API. Remaining `#2003` follow-up work covers runtime wiring in `spyres run` (`#1828`), migrating `tests/case_extras/` onto `spyres.extras`, populating `python_name` in `benchmarks/migration_map/hooks.toml` (once `#2056` lands), and adding the negative-control failing-handler gate.

---

## Shared Types & Read-Only Field View (`spyres.extras.types`)

::: spyres.extras.types

---

## Single-Star Base Class (`spyres.extras.star`)

::: spyres.extras.star

---

## Coupled-Binary Base Class (`spyres.extras.binary`)

::: spyres.extras.binary

---

## Asteroseismic Search Base Class (`spyres.extras.astero`)

::: spyres.extras.astero

---

## Handler Spec Loader & Validation (`spyres.extras.loader`)

::: spyres.extras.loader

---

## Hook Registry (`spyres.extras.registry`)

::: spyres.extras.registry
