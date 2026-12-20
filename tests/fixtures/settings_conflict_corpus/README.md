# SPYRES Settings & Conflict Corpus (`#1812`)

Synthetic MESA `26.4.1` work-directory corpus validating the `v0.2.0` settings
and conflict contract (`docs/design/settings-contract.md`, `#1810`). Every
fixture is self-contained, minimal, and isolated so downstream packages can
evaluate individual rules without unintended cross-rule noise.

## Directory Layout

```text
tests/fixtures/settings_conflict_corpus/
  README.md
  manifest.toml
  <case_id>/
    expected.toml
    inlist                 # or inlist_part1 / inlist_part2 + rn, or inlist1 / inlist2
    ...                    # optional extra inlists, .mod snippets, spyres.toml, overrides
```

## Corpus Index & Coverage

The corpus contains 21 cases:

- **Class 1 (`CFG-OVR-*`):** `cfg_ovr_001_repeated_scalar`,
  `cfg_ovr_002_nested_include`, `cfg_ovr_003_array_slice_override`,
  `cfg_ovr_004_cli_override_toml`.
- **Class 2 (`CFG-INERT-*`):** `cfg_inert_001_gated_type2_opacity`,
  `cfg_inert_002_shadowed_accretion_mode`,
  `cfg_inert_003_ignored_initial_z_on_mod_load`,
  `cfg_inert_004_headless_pgstar`.
- **Class 3 (`CFG-INCON-*`):** `cfg_incon_001_initial_z_vs_zbase`,
  `cfg_incon_002_initial_mass_vs_mod`,
  `cfg_incon_003_competing_rotation_targets`,
  `cfg_incon_004_initial_y_vs_mod`,
  `cfg_incon_005_inverted_blend_bounds` (`severity = "error"`,
  `expected_exit_code = 1`),
  `cfg_incon_005_binary_zbase_mismatch`.
- **Class 4 (`CFG-STAGE-*`):** `cfg_stage_001_control_change_across_stages`,
  `cfg_stage_002_stage_model_handoff_ambiguity`.
- **Class 5 (`CFG-RTW-*`):** `cfg_rtw_001_star_job_set_irradiation`,
  `cfg_rtw_002_extras_and_override_control`,
  `cfg_rtw_003_mesa_internal_max_timestep`.
- **Policy & Baseline Cases:** `clean_strict_pass` (zero warnings, exit 0 under
  `--strict-config`) and `stale_ack` (`CFG-POLICY-001`, non-zero exit under
  `--strict-config` when an acknowledged ID does not trigger).

## Schema Reference

### `manifest.toml`

- Top-level fields: `schema` (`"spyres-settings-conflict-corpus/1"`),
  `mesa_release` (`"26.4.1"`), `contract_doc`, `issue`.
- `[[cases]]` entries:
  - `id`: Case identifier matching the subdirectory name.
  - `path`: Directory name relative to the corpus root.
  - `warning_class`: One of `overwrite`, `inert`, `inconsistent`, `stage`,
    `runtime_write`, `clean`, or `policy`.
  - `target_rule`: Primary rule code (`CFG-...`) or `"NONE"` for clean pass.
  - `expected_file`: Path to `<case_id>/expected.toml` relative to corpus root.
  - `consumers`: List of downstream work packages (`V2-S1`, `V2-S3`, `V2-S5`,
    `V2-S6`).

### `<case_id>/expected.toml`

- Case metadata: `id`, `warning_class`, `description`, `runner_kind` (`"star"`,
  `"binary"`, or `"multi_stage"`), `entry_path`, `strict_config` (`bool`),
  `acknowledge` (`list[str]`), `expected_exit_code` (`int`).
- `[[expected_warnings]]` (full, exact list of warnings emitted by the
  fixture; downstream suites `V2-S1`, `V2-S3`, `V2-S5`, and `V2-S6` assert exact
  warning ID sets, not subset membership, so multi-rule side effects such as
  `CFG-INERT-001:kap.Zbase` in `cfg_inert_001`, `CFG-INERT-003` and
  `CFG-RTW-001` in `cfg_incon_003`, and `star_job` `CFG-STAGE-001` target
  transitions in `cfg_stage_001`/`cfg_stage_002` are explicitly enumerated):
  - `id`: Rule code (for example `"CFG-OVR-001"`).
  - `subject`: Canonical scoped subject (`<namelist>.<key>`, `<id1>+<id2>`,
    `<stage_from>-><stage_to>:<target>`, or `<namelist>.<key>@<site_id>`).
    Note: MESA namelists are case-insensitive; `subject` uses canonical MESA
    `.defaults` casing (for example `kap.Zbase`).
  - `warning_code`: Exact `"<id>:<subject>"`.
  - `severity`: `"error"`, `"warn"`, or `"note"`.
  - `effective_value`: Typed resolved value or structured comparison table.
  - `sources`: List of `{ loc = "<relpath>:<line>", file = "<relpath>",
    line = <int>, key = "<token>", text = "<exact substring>" }` pointing to
    lines inside the fixture directory.
  - `upstream_ref`: Cited MESA `26.4.1` `path:line` reference (or contract
    reference for policy-only rules).
- `[[expected_provenance]]` (required on overwrite/provenance cases):
  - `key`, `namelist`, optional `subscript`, `effective_value`, and ordered
    `writes` list (`seq`, `stage_id`, `kind`, `value`, `loc`, `file`, `line`).

## Downstream Consumption

- **`V2-S1` (`#1811`, Provenance-Tracking Resolver):** Consumes `CFG-OVR-001..004`
  and `CFG-STAGE-001..002` (plus `clean_strict_pass`) to assert DFS
  `read_extra_*_inlist` ordering, `#562` leading-element array-slot resolution,
  ordered `[[expected_provenance]]` write histories, and multi-stage diffs.
- **`V2-S3` (`#1813`, Inert & Consistency Rules):** Consumes `CFG-INERT-001..004`
  and `CFG-INCON-001..005` (plus `clean_strict_pass`) to assert `"read when"`
  gating diagnostics, `.mod` header consistency checks, and binary cross-star
  checks against MESA `26.4.1` source sites.
- **`V2-S5` (`#1815`, Run-Time Write Recording):** Consumes `CFG-RTW-001..003`
  (including `CFG-RTW-001` in `cfg_incon_003_competing_rotation_targets`)
  to assert `star_job` dispatch writes (`model_number = 0`), `extras` /
  `override_control` mutations on `FrozenControls`, and `note`-severity
  MESA-internal control writes while keeping strict numerics bit-identical.
- **`V2-S6` (`#1816`, Policy & Acknowledgements):** Consumes all 21 cases to
  assert default `warn` continuation, `--strict-config` promotion of
  unacknowledged `warn` entries, `note` non-blocking under `--strict-config`,
  `CFG-POLICY-001` failure on `stale_ack`, and `spyres-run-record/1` output.
