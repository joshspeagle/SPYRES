# MESA to SPYRES

This section tracks the mapping from MESA `26.4.1` controls, columns, hooks, fields, and routines to their SPYRES counterparts (`#1823`).

The canonical machine-readable TOML fragments live under `benchmarks/migration_map/` in the repository. Validate the fragments locally with:

```bash
spyres map check
```

Per-kind searchable lookup pages for controls, history and profile columns, extras hooks, model fields, and routines are tracked under `#1823`. For active setup and configuration rules, see [Settings & Conflict Contract](../design/settings-contract.md) and the [Guides](../guides/index.md).
