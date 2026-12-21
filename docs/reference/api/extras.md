# Public Python Extras API (`spyres.extras`)

`spyres.extras` provides the public Python base classes, read-only state-field view protocol, proposed `hooks.toml` method mapping, and validated `pkg.mod:factory` handler loader introduced as a draft skeleton for `#2003`.

The design rationale, proposed 133-row `hooks.toml` mapping, and open reconciliation questions against the live PyO3 adapters are recorded in [Python Extras API (`v0.2.0`, `#2003`)](../../design/python-extras-api.md).

---

## Status

This module is currently a pure-Python draft skeleton. Runtime wiring in `spyres run` (`#1828`), adaptation of the `106` `tests/case_extras/` handlers, population of `python_name` in `benchmarks/migration_map/hooks.toml`, and final signature alignment follow the trait freeze (`#1833`).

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

## Proposed Hook Registry (`spyres.extras.registry`)

::: spyres.extras.registry
