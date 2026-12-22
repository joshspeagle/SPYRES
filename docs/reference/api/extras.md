# Public Python Extras API (`spyres.extras`)

`spyres.extras` provides the public Python base classes, read-only state-field view protocol, `hooks.toml` method mapping, and validated `pkg.mod:factory` handler loader for `#2003`, mirroring the frozen Rust extras traits (`StarExtras`, `BinaryExtras`, `AsteroExtras` / `AsteroCaseHooks`) in [Rust Extras API Reference](../rust-extras-api.md) (`#1833`, `c197de63c`).

The design rationale, 133-row `hooks.toml` mapping, settled post-`#1833` decisions, and adapter reconciliation notes are recorded in [Python Extras API (`v0.2.0`, `#2003`)](../../design/python-extras-api.md).

---

## Status

`#1827` (`ca227656d`, `spyres-config/1` intake) and `#1833` (`c197de63c`, frozen Rust extras traits) are merged on `main`. This package provides the public pure-Python base classes, `FieldReadable` protocol, `HOOK_REGISTRY`, `hook_is_active` override probe, and validated `load_handler` API.

Key contract updates in `#2003` part 2:

- `AsteroExtras` inherits `StarExtras` and defines only the four astero-only callbacks (`set_param`, `set_constraint_value`, `other_adipls_mode_info`, `other_after_get_chi2`), while inheriting shared lifecycle and column hooks (`extras_controls`, `extras_startup`, `extras_check_model`, `extras_finish_step`, `extras_after_evolve`, `extra_history_columns`, `extra_profile_columns`).
- `spyres.extras.hook_is_active(handler, name)` mirrors the `crates/spyres-py` adapter probe: for `StarExtras`, `BinaryExtras`, and `AsteroExtras` instances (checking `AsteroExtras` before `StarExtras`), base-declared hooks are active only when overridden on the subclass or present in `handler.__dict__`; non-subclass duck-typed objects and side-channel attributes absent from the base class keep `hasattr` semantics.
- `StarExtras.extras_after_evolve` is annotated `-> AfterEvolveResult` (still returning `None`; single-star runners ignore the return value while astero search runners inspect optional termination directives).
- `StarExtras.other_remove_surface` is annotated `-> int | None` (still returning `0`).
- `StarExtras.other_mesh_delta_coeff_factor` accepts `current: Sequence[float] | None` (matching the list passed by `PyOtherMeshDeltaCoeffFactorHook`).

All `67` concrete `tests/case_extras/` handlers now inherit their suite base class (`53` `StarExtras`, `5` `BinaryExtras`, `9` `AsteroExtras`). Remaining `#2003` follow-up work covers runtime wiring in `spyres run` (`#1828`) and populating `python_name` in `benchmarks/migration_map/hooks.toml` (once `#2056` lands).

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
