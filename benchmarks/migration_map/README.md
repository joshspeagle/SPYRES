# MESA 26.4.1 to SPYRES Migration Map (`#1817`)

This directory holds the split TOML fragments defining the authoritative
mapping from MESA `26.4.1` controls, history/profile columns, hooks, state
fields, and routines to their SPYRES Rust and Python counterparts
(`docs/design/settings-contract.md`, `#1810`).

## 1. Directory Layout and Fragment Conventions

Standard fragment files live directly under `benchmarks/migration_map/`:

| Fragment | Required Row `kind` / Table | Purpose |
|---|---|---|
| `controls.toml` | `[[rows]]` with `kind = "control"` | Namelist parameters (`&controls`, `&star_job`, `&eos`, `&kap`, `&colors`, `&binary_job`, `&binary_controls`, `&astero_search_controls`, `&pgstar`, `&pgbinary`) |
| `columns.toml` | `[[rows]]` with `kind = "column"` | History and profile output columns (`history_columns.list`, `profile_columns.list`, `binary_history_columns.list`) |
| `hooks.toml` | `[[rows]]` with `kind = "hook"` | User callbacks (`run_star_extras`, `run_binary_extras`, `other_*`) |
| `fields.toml` | `[[rows]]` with `kind = "field"` | State derived-type fields (`Star_Info` / `s% ...`, `Binary_Info` / `b% ...`) |
| `routines.toml` | `[[rows]]` with `kind = "routine"` | Upstream Fortran subroutines and functions |
| `internal_writes.toml` | `[[internal_writes]]` (`V2-S4`, `#1814`) | MESA-internal runtime `s% <ctrl> =` / `b% <ctrl> =` write sites outside `ctrls_io` |

Sharded fragment stems using a standard prefix (such as `controls_star.toml` or
`routines_kap.toml`) enforce the same `kind` constraint as the base stem. Custom
fragment stems outside the standard prefixes may hold valid `[[rows]]` of any
allowed `kind`. Subdirectories and non-TOML files other than `README.md` are
rejected.

## 2. Top-Level Fragment Structure

Every `*.toml` fragment uses version `1` and must declare `schema_version = 1`
together with `rows` (`[[rows]]` or `rows = []`) and/or `internal_writes`
(`[[internal_writes]]` or `internal_writes = []`). Unknown top-level keys are
rejected loudly.

```toml
schema_version = 1

[[rows]]
kind = "control"
namelist = "controls"
mesa_name = "initial_mass"
mesa_source = "star/defaults/controls.defaults:36"
rust_target = "crates/spyres-star/src/controls/mod.rs::StarControls::initial_mass"
python_name = ""
status = "ported"
transform = "identity"
evidence = "crates/spyres-star/src/controls/mod.rs"
issues = []
```

## 3. Allowed `kind` Values

Each `[[rows]]` entry must set `kind` to one of five canonical values:

- `control`: Namelist control parameter (`namelist` required).
- `column`: History or profile column identifier or directive.
- `hook`: Overridable user callback or `other_*` physics hook.
- `field`: Runtime state struct field.
- `routine`: Upstream Fortran procedure.

## 4. Allowed `status` Values and Per-Status Rules

Aligned with `docs/design/settings-contract.md`, every `status` must be one of
eight canonical values:

| Status | Meaning | `rust_target` | `transform` | `evidence` | `issues` |
|---|---|---|---|---|---|
| `ported` | Implemented in SPYRES with upstream-equivalent semantics (includes hooks whose Rust runtime behavior is complete even if trait signatures or Python bindings are not yet frozen, `#1833`) | required | required | required | optional |
| `partial` | Implemented with missing upstream MESA runtime behavior, modes, subscripts, types, or wiring (never merely an unfrozen API; name the missing behavior in `notes`) | required | required | required | required (`>= 1`) |
| `inert_unless_enabled` | Implemented in SPYRES, inert unless a parent gate holds (`CFG-INERT-001/002`) | required | required | required | optional |
| `headless_plotting` | Interactive PGPLOT/GUI plotting item omitted in headless runs (`CFG-INERT-004`) | optional | optional | required | optional |
| `unused` | Declared upstream or in inventory without runtime effect (`CFG-INERT-004`) | optional | optional | required | optional |
| `unimplemented` | Not yet implemented in SPYRES (`CFG-INERT-004`) | optional | optional | optional | required (`>= 1`) |
| `deferred` | Intentionally deferred (`v0.3.0+` unpin or out-of-scope tracking) | optional | optional | optional | required (`>= 1`) |
| `not_applicable` | Upstream-only artifact outside SPYRES runtime scope | optional | optional | required | optional |

Whenever `rust_target` is non-empty (regardless of `status`), it must resolve to
an existing Rust file and symbol under `crates/*/src/`. Whenever `issues` is
non-empty, every element must match the tracker grammar.

## 5. Entry Fields and Uniqueness Keys

### `[[rows]]` Fields

- **Required on every row:** `kind`, `mesa_name`, `mesa_source`, `rust_target`,
  `python_name`, `status`, `transform`, `evidence`, `issues`.
- **Required for `kind = "control"` (forbidden non-empty otherwise):**
  `namelist` (lowercase Fortran namelist identifier matching
  `^[a-z_][a-z0-9_]*$`, without leading `&`).
- **Optional:** `read_when` (predicate string used by `V2-M1` / `CFG-INERT-*`),
  `notes` (free-text clarification).
- **Unknown fields:** Rejected loudly (strict allowlist).

**Identity keys:**
- For `kind = "control"`: `(kind, namelist.lower(), mesa_name.lower())`.
- For `column`, `hook`, `field`, `routine`: `(kind, mesa_name.lower())`.

Duplicate identity keys within a fragment or across fragments fail validation.

### `[[internal_writes]]` Fields (`V2-S4` Compatibility)

Reserved for `#1814` runtime internal-write cataloguing (`CFG-RTW-003`):

- **Required:** `site_id`, `namelist`, `mesa_name`, `mesa_source`,
  `rust_target`, `status`, `trigger`, `evidence`, `issues`.
- **Optional:** `notes`.
- **Identity key:** `site_id.lower()` (unique across all fragments).

## 6. Citation and Issue Grammars

- **`mesa_source`:** Normalized relative POSIX path with a MESA package prefix
  and 1-based line or inclusive line range:
  `<mesa_subdir>/...:<line>` or `<mesa_subdir>/...:<line_start>-<line_end>`
  (where `1 <= line_start <= line_end`; cannot begin with `crates/` or `src/`).
- **`rust_target`:** Empty string `""` (when optional for the status), or
  `crates/<crate>/src/<rel>.rs` with optional `:<line[-end]>` and/or
  `::<Symbol>[::<Member>...]` (each symbol segment must match
  `[A-Za-z_][A-Za-z0-9_]*` and exist in the comment/string-stripped Rust file).
- **`issues`:** List of GitHub issue tags matching `#NNN` or `owner/repo#NNN`
  with positive integer `NNN` and no duplicates within a row.

## 7. Validation Command

Run the fail-closed validator across all fragments:

```bash
spyres map check
spyres map check --map-dir benchmarks/migration_map --repo-root . --json
```

Exit status is `0` when all fragments pass and `1` (with diagnostics on
`stderr`) on any schema, duplicate, grammar, or target resolution failure.
