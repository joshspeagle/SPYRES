# I/O, Schemas & Diagnostic Plotting (`schema`, `data`, `plotting`)

This page covers the configuration schema and Fortran `&namelist` parser (`spyres.schema`), the `.safetensors` memory-mapped data loader and `SHA-256` manifest checker (`spyres.data`), and the publication-styled diagnostic plotting suite (`spyres.plotting`). Internal reference comparators and benchmark harnesses live on [Internal Testing & Benchmarks](internal-testing-bench.md).

For hands-on guides, see [Inlists & Models](../../guides/inlists-and-models.md) and [Plotting](../../guides/plotting.md).

---

## Quick Usage Example

```python
from spyres.data import manifest
from spyres.schema import namelist

# Parse an inline Fortran &namelist block into typed NamelistBlock records
blocks = namelist.parse_namelist_text(
    """
&star_job
  create_pre_main_sequence_model = .false.
/
&controls
  initial_mass = 1.0d0
  initial_z = 0.02d0
  mixing_length_alpha = 2.0d0
/
"""
)
catalog = manifest.load_default_manifest()
print(
    f"block={blocks[1].name}, {blocks[1].assignments[0].name}={blocks[1].assignments[0].value}, "
    f"manifest entries={len(catalog)}"
)
```

---

## Declarative `.defaults` & Fortran `inlist` Schemas (`spyres.schema`)

`spyres.schema` parses upstream MESA `<pkg>/defaults/*.defaults` and `*_columns.list` files into typed control registries and validates Fortran `&namelist` (`inlist`) files (including `1.0d0` exponents, `.true.`/`.false.` booleans, array subscripts `xa_central_lower_limit_species(1)`, and recursive `read_extra_*_inlist` chains).

::: spyres.schema.defaults

::: spyres.schema.namelist

---

## `.safetensors` Data Loader, Manifest, Release Bundles & Converters (`spyres.data`)

`spyres.data` checks archive and per-file `SHA-256` checksums against `manifest.toml`, `bundles.toml`, and `bundle_hashes/*.sha256.tsv` (`spyres data fetch`, `spyres data verify`, rejecting unexpected files inside read-only `$SPYRES_DATA_DIR`), isolates versioned runtime-derived caches under `$SPYRES_CACHE_DIR/v1` (`resolve_cache_dir`, `SPYRES_DISABLE_RUNTIME_CACHE`, `spyres data clean-cache`), memory-maps 64-byte-aligned `.safetensors` physics tables directly from the OS page cache, and converts built-in ASCII MESA tables (`lodders03.data`, `isotopes.data`, and `helm_table.dat`) into `.safetensors` (while full-grid `data-v1` binary bundles are built offline via `make data-bundles`).

::: spyres.data.manifest

::: spyres.data.fetch

::: spyres.data.verify

::: spyres.data.cli

::: spyres.data.loader

::: spyres.data.converters

---

## Publication-Styled Diagnostic Plotting (`spyres.plotting`)

`spyres.plotting` replaces Fortran MESA's legacy X11/PGPLOT `PGSTAR` and `PGBINARY` subsystems with composable, colorblind-safe Matplotlib figure builders for Hertzsprung-Russell (`plot_hr_diagram`), $T_c$ versus $\rho_c$ (`plot_tc_rhoc_diagram`), Kippenhahn convective/burning history (`plot_kippenhahn`), asteroseismic propagation diagrams (`plot_propagation_diagram`), binary RLOF evolution (`plot_binary_evolution`), and asteroseismic échelle and separation-ratio diagrams (`plot_echelle_diagram`, `plot_separation_ratios`).

::: spyres.plotting.style

::: spyres.plotting.stellar_plots

::: spyres.plotting.astero_binary_plots

::: spyres.plotting.kippenhahn

::: spyres.plotting.live

::: spyres.plotting.cli

::: spyres.plotting.compare

::: spyres.plotting.compare.case

::: spyres.plotting.pgstar

::: spyres.plotting.pgstar.trho_power

::: spyres.plotting.pgstar.abundance_mixing

::: spyres.plotting.pgstar.summary

::: spyres.plotting.pgstar.text

::: spyres.plotting.pgstar.dynamo_astero

::: spyres.plotting.pgstar.rti

::: spyres.plotting.pgstar.cmd

::: spyres.plotting.pgstar.nucleosyn

::: spyres.plotting.pgstar.tracks

::: spyres.plotting.pgstar.grid

::: spyres.plotting.pgstar.case

::: spyres.plotting.pgstar.coverage

::: spyres.plotting.pgbinary

::: spyres.plotting.pgbinary.orbit_summary

::: spyres.plotting.pgbinary.panels

---

## MESA-to-SPYRES Migration Map (`spyres.migrate`)

`spyres.migrate` defines the canonical TOML fragment schema for MESA-to-SPYRES migration maps, wires MESA `26.4.1` routine rows from `routine_table` with open deferred-register issues attached from the offline `github_snapshot.json` (`spyres.migrate.routines`), searches entries across MESA, Python, Rust, and routine identifiers (`spyres.migrate.lookup`, `MigrationMap.lookup`, `spyres map lookup`), regenerates repo-derived and optional `--mesa-dir` columns while preserving hand-edited fields (`spyres.migrate.regenerate`, `spyres map regenerate [--check]`), validates fragment stores, source citations, and Rust symbol targets (`spyres map check`), provides a pure-Python provenance-tracking MESA inlist and stage resolver (`spyres map resolve`), evaluates declarative Class 2/3 conflict, inertness, and policy rules (`spyres.migrate.conflict_rules`), converts resolved MESA work directories to validated `spyres-config/1` TOML with companion provenance sidecars (`spyres convert resolve`), enforces `--strict-config`, `--strict-notes`, `acknowledge`, and `spyres-run-record/1` emission (`spyres.migrate.policy`), analyzes Fortran extras files for custom routines, `other_*` hook bindings, and `s%`/`b%` field reads and writes (`spyres map analyze-extras`), and generates dual-language Rust and Python extras skeletons (`spyres.migrate.extras_skeleton`, `spyres extras skeleton`).

::: spyres.migrate.schema

::: spyres.migrate.routines

::: spyres.migrate.lookup

::: spyres.migrate.regenerate

::: spyres.migrate.store

::: spyres.migrate.check

::: spyres.migrate.resolver

::: spyres.migrate.conflict_rules

::: spyres.migrate.convert

::: spyres.migrate.policy

::: spyres.migrate.extras_analyzer

::: spyres.migrate.extras_skeleton

::: spyres.migrate.cli

---

## Native Config Execution (`spyres.run`)

`spyres.run` implements the user-facing `spyres run <config_or_work_dir>` command (`#1828`), executing `spyres-config/1` TOML files or auto-converted MESA `26.4.1` work directories across `star`, `rsp`, `binary`, and `astero` without importing `spyres.testing`, enforcing fail-closed Fortran stub and missing Rust handler checks, loading Python `pkg.mod:factory` extras via `spyres.extras.loader`, and applying `[policy]` warning disclosure on `run_record.json`.

::: spyres.run
