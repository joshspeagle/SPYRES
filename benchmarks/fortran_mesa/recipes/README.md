# Declarative Oracle Recipes (`MESA 26.4.1`)

This directory holds declarative TOML recipe manifests describing how SPYRES
oracle reference files and release-bundle captures are generated from upstream
`MESA 26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`).
One manifest per file (`<id>.toml`) avoids merge conflicts across parallel
module lanes and provides the machine-checkable recipe inventory for clean-tree
regeneration (`B4`).

## Schema (`schema_version = 1`)

Each `<id>.toml` file defines top-level `schema_version = 1`, one `[recipe]`
table whose `id` matches the filename stem `<id>`, and an optional `[recipe.env]`
table of string environment overrides.

| Field | Required | Meaning |
| :--- | :--- | :--- |
| `id` | yes | Unique identifier (`[a-z0-9][a-z0-9_-]*`) matching `<id>.toml`. |
| `kind` | yes | Method: `driver`, `replay`, `tap`, `suite`, or `checksum`. |
| `description` | yes | Concise summary of the oracle scope and upstream call target. |
| `modules` | yes | Non-empty list of MESA module names covered by the recipe. |
| `mesa_version` | yes | `"r26.4.1"` or `"26.4.1"`. |
| `mesa_git_commit` | no | Upstream commit (must start with `c8c2026` when present). |
| `sdk_version` | conditional | Required when `requires_mesa = true` and `kind != "checksum"`. |
| `math_backend` | conditional | Required for `driver`, `replay`, and `tap` (e.g. `"CRMATH"`). |
| `fflags` | no | Reference compiler flag summary when relevant. |
| `workdir` | yes | Repository-relative working directory (or `"."`). |
| `requires_mesa` | no | Boolean (`true` by default). |
| `pristine_mesa_safe` | yes | Must be `true`; `$MESA_DIR` is never mutated in place. |
| `deterministic` | no | Boolean (`true` by default). |
| `sources` | yes | Non-empty list of committed generator sources, Makefiles, patches, or scripts. |
| `upstream_inputs` | no | `$MESA_DIR`-relative inputs or `test_suite` cases read at run time. |
| `legacy_recipes` | no | Pre-existing Makefile or script paths represented by this recipe. |
| `commands` | yes | Non-empty shell commands parameterized by `${MESA_DIR}`, `${MESASDK_ROOT}`, and `${SCRATCH_DIR}`. |
| `outputs` | conditional | Committed repository-relative outputs in allowed reference areas. |
| `bundle_outputs` | conditional | Bundle patterns `<bundle>:<pattern>` under `MESA_ORIGIN_BUNDLES`. |
| `probe_manifest` | no | Replay only: relative `.toml` path to the declarative `probes.toml` manifest. |
| `probe_families` | no | Replay only (requires `probe_manifest`): subset of probe `family` tags used. |
| `[recipe.env]` | no | Deterministic runtime environment variables (e.g. `OMP_NUM_THREADS = "1"`). |

Every recipe must declare at least one `outputs` entry or `bundle_outputs`
entry, and no two recipes may claim the same repository output path. Local
machine paths are forbidden in every string field.

## Replay Probe Manifest Schema (`probes.toml`)

Declarative `replay` recipes may link to a probe manifest (canonical location
`benchmarks/fortran_mesa/replay/probes.toml`) shared with `replay_patch.py` and
`spyres-replay`. When present at that path, `_oracle_recipes.validate_recipes`
validates it automatically alongside recipe manifests.

- Top level: `version = 1`, non-empty `marker` (for example `"SPYRES_REPLAY"`),
  `context` schema string, non-empty `key_fields` list, positive integer
  `max_line_len`, and a non-empty `[[probes]]` array.
- `[[probes]]`: unique non-empty `family`, `kind` (`"kernel"` or
  `"compare_only"`), integer `rank` in `0..255`, non-empty `key_fields` subset
  of the schema fields, and `schema` holding whitespace-separated
  `<name>:<type>` tokens (`i`, `l`, `s`, `r`, `a`, `v`, `iv`, `sv`).
- Optional `[probes.config]`: `fields` list of `{ name, type [, count] }`
  with config scalar types `i`, `l`, `r`, or `s` and optional positive `count`.
- Optional `[probes.element_labels.<field>]`: `kind = "named"` (`names = [...]`)
  or `kind = "grouped"` (`groups = [...]` and `group_label = "..."`).
- Optional `[probes.fortran]`: `file`, `subroutine`, `call_mode` (`"wrapper"`
  or `"explicit"`), and non-empty `sites` list where each item defines an
  integer `id`.
- `[recipe]` linkage: `probe_manifest` and `probe_families` are accepted only
  on `kind = "replay"` recipes, `probe_families` requires `probe_manifest`, and
  every named family must exist in the manifest.

## Oracle Ladder Kinds

- `driver`: Standalone Fortran program compiled against `$MESA_DIR` libraries.
- `replay`: Instrumented MESA overlay capture consumed by `spyres-replay`.
- `tap`: Write-statement overlay, `-Wl,--wrap` linker tap, or `LD_PRELOAD` tap.
- `suite`: Bounded or full unmodified MESA `test_suite` execution.
- `checksum`: Deterministic table digest extraction from upstream `$MESA_DIR/data/`.

## Taxonomy Integration & Verification

An `[[tests.oracles]]` entry in `benchmarks/dashboard/test_taxonomy/` may name
a declarative manifest as `recipe = "benchmarks/fortran_mesa/recipes/<id>.toml"`.
`_oracle_provenance` validates the manifest schema, verifies `sources` and
`workdir`, enforces `pristine_mesa_safe = true` and path hygiene, and checks
that the claim's `reference` is covered by `outputs` or `bundle_outputs`. Legacy
non-TOML `recipe` paths remain supported for existing entries.

Validate all committed recipe manifests from the repository root:

```bash
python -m spyres.testing.inventory._oracle_provenance --repo-root . --check-recipes
```
