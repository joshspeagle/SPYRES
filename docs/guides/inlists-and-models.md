# Inlists, Models, and Data

MESA workflows organize stellar evolution around `inlist` chains, multi-stage `./rn` scripts, `.mod` files, and `LOGS/` tables. `SPYRES` parses those upstream inputs directly and emits matching ASCII logs and models.

## Parse `inlist` Bundles and Validate Schemas

Upstream `inlist` files often chain shared settings with `read_extra_star_job_inlist(1..5)` and `read_extra_controls_inlist(1..5)`. `star.parse_inlist_bundle` resolves the full chain in upstream precedence order into a Python dictionary.

- **Strict control validation:** By default, `parse_inlist_bundle` fails on unknown or unsupported keys. To bypass unported keys during exploration, pass `allow_unsupported_controls=True`.
- **Headless plotting keys:** Valid `&pgstar`, `&pgbinary`, and `&astero_pgstar_controls` keys pass validation and act as no-ops during evolution. Misspelled plotting keys still fail.
- **Standalone namelist checks:** Use `schema.defaults` and `schema.namelist` to validate Fortran literals (`1.0d-4`, `.true.`, array subscripts) against a `.defaults` file.

See [Defaults](../reference/defaults.md) and [Warnings](../reference/warnings.md) for control behavior details.

```python
import pathlib
import tempfile
from spyres import schema, star

# 1. Resolve a multi-file recursive MESA inlist bundle
with tempfile.TemporaryDirectory() as tmpdir:
    root = pathlib.Path(tmpdir)
    (root / "inlist").write_text(
        "&star_job\n"
        "  read_extra_star_job_inlist1 = .true.\n"
        "  extra_star_job_inlist1_name = 'inlist_core'\n"
        "/\n"
        "&controls\n"
        "  read_extra_controls_inlist1 = .true.\n"
        "  extra_controls_inlist1_name = 'inlist_core'\n"
        "/\n"
    )
    (root / "inlist_core").write_text(
        "&star_job\n"
        "  change_net = .true.\n"
        "  new_net_name = 'approx21.net'\n"
        "  save_model_when_terminate = .true.\n"
        "  save_model_filename = 'tams.mod'\n"
        "/\n"
        "&controls\n"
        "  initial_mass = 2.5d0\n"
        "  initial_z = 0.014d0\n"
        "  max_model_number = 50\n"
        "/\n"
    )
    bundle = star.parse_inlist_bundle(str(root / "inlist"))
    print(
        f"Resolved bundle: M={bundle['initial_mass']} Msun, Z={bundle['initial_z']}, "
        f"net={bundle['new_net_name']!r}, save_to={bundle['save_model_filename']!r}"
    )

# 2. Validate custom namelist assignments against a typed .defaults schema
defaults_spec = schema.defaults.parse_defaults_text("""
initial_mass = 1.0d0
initial_z = 0.02d0
mixing_length_alpha = 2.0d0
use_ledoux_criterion = .false.
""")
blocks = schema.namelist.parse_namelist_text("""
&controls
  initial_mass = 3.0d0
  mixing_length_alpha = 1.85d0
  use_ledoux_criterion = .true.
/
""")
validated = schema.namelist.validate_namelist_block(blocks[0], defaults_spec)
print("Validated controls:", validated)
```

!!! note "Known difference: unquoted strings in `&astero_search_controls`"
    String controls in this namelist need quotes. MESA also reads an unquoted
    token such as `search_type = 3` as a string; `SPYRES` stops with an error
    that names the control ([#2247](https://github.com/joshspeagle/SPYRES/issues/2247)).

## Run Multi-Stage `./rn` Cases

Many MESA `test_suite` scripts chain `do_one <inlist> <final_mod>` calls across evolutionary stages. When `MESA_SKIP_OPTIONAL=t` is set, MESA skips optional early stages and loads shipped `.mod` checkpoints.

To extract the ordered stage list, call `star.parse_rn_stages` with `skip_optional=True`. To run all stages in memory, call `star.run_test_suite_case`.

```python
import pathlib
import tempfile
from spyres import star

with tempfile.TemporaryDirectory() as tmpdir:
    case_dir = pathlib.Path(tmpdir) / "two_stage_case"
    case_dir.mkdir()

    # Stage 1: Evolve 1 Msun ZAMS for 2 steps and save stage1.mod
    (case_dir / "inlist_stage1").write_text(
        "&star_job\n"
        "  save_model_when_terminate = .true.\n"
        "  save_model_filename = 'stage1.mod'\n"
        "/\n"
        "&kap\n"
        "  zbase = 0.02d0\n"
        "/\n"
        "&controls\n"
        "  initial_mass = 1.0d0\n"
        "  initial_z = 0.02d0\n"
        "  max_model_number = 2\n"
        "/\n"
    )
    # Stage 2: Load stage1.mod and evolve 2 additional steps
    (case_dir / "inlist_stage2").write_text(
        "&star_job\n"
        "  load_saved_model = .true.\n"
        "  load_model_filename = 'stage1.mod'\n"
        "  save_model_when_terminate = .true.\n"
        "  save_model_filename = 'final.mod'\n"
        "/\n"
        "&kap\n"
        "  zbase = 0.02d0\n"
        "/\n"
        "&controls\n"
        "  max_model_number = 4\n"
        "/\n"
    )
    (case_dir / "rn").write_text(
        "#!/usr/bin/env bash\n"
        "do_one inlist_stage1 stage1.mod\n"
        "do_one inlist_stage2 final.mod\n"
    )

    stages = star.parse_rn_stages(str(case_dir), skip_optional=True)
    summary = star.run_test_suite_case(
        str(case_dir),
        skip_optional=True,
        max_steps_per_stage=2,
        verify_restart=True,
    )
    print(f"Stages parsed: {stages}")
    print(
        f"Case '{summary['case_name']}': total_steps={summary['total_steps']}, "
        f"Newton_iters={summary['total_newton_iterations']}, "
        f"photo_restart_verified={summary['photo_restart_verified']}"
    )
```

## Export `.mod`, `LOGS/`, `GYRE`/`FGONG`, and Internal `.photo` Checkpoints

`SPYRES` indexes shells from `k = 0` at the photosphere (`q = 1`) to `k = nz - 1` at the center. This matches MESA's `1..nz` ordering without reversing arrays.

- **`LOGS/` files:** `spyres trace` and Rust stage drivers (`run_test_suite_case_with_logs`, `run_binary_test_suite_case_with_logs`) emit MESA-formatted `history.data`, `profileN.data`, `profiles.index`, and `binary_history.data` files. Call `model.to_profile_str()` to format a profile snapshot directly in Python.
- **ASCII `.mod` files:** `to_mod_str`, `from_mod_str`, `write_mod_file`, and `from_mod_file` read and write MESA model files. The reader checks local directory networks before built-in networks.
- **Comparing `.mod` files:** To inspect byte-level and `binary64` differences between two models, run `spyres diff mod <a.mod> <b.mod>`. Exit code `0` means byte-identical, `2` means differences exist, and `1` indicates an error.
- **Binary `.photo` buffers and MESA `.photo` compatibility:** `to_photo_bytes`, `from_photo_bytes`, and `verify_photo_restart` store internal `FMPHOTO2` `v31` snapshots tagged with `numerics_mode` (mismatched `"strict"` or `"fast"` tags fail on load). `photo_mesa` (`read_star_photo`, `mesa_star_photo_bytes`, `trace_star_photo_restart`, and `output_star_photo` layout in `photos/`) also provides binary read/write compatibility with Fortran MESA `26.4.1` star `.photo` checkpoints (`STAR_DEF_VERSION = 17`).

```python
import pathlib
import tempfile
import numpy as np
from spyres import star

model = star.StarModel.from_zams(initial_mass=1.0, initial_z=0.02)
model.evolve(max_steps=2, use_bcyclic=True)

# 1. Round-trip through an ASCII .mod file
mod_text = model.to_mod_str()
reloaded_mod = star.StarModel.from_mod_str(mod_text)
max_dlnt = float(np.max(np.abs(np.asarray(model.ln_t) - np.asarray(reloaded_mod.ln_t))))

with tempfile.TemporaryDirectory() as tmpdir:
    mod_path = pathlib.Path(tmpdir) / "1m_evolved.mod"
    model.write_mod_file(mod_path)
    from_disk = star.StarModel.from_mod_file(mod_path)

# 2. Round-trip through an internal binary photo and compare continuation hashes
photo_bytes = model.to_photo_bytes()
restored_photo = star.StarModel.from_photo_bytes(photo_bytes, eval_hydro=True)
assert np.array_equal(np.asarray(model.ln_t), np.asarray(restored_photo.ln_t))

hash_cont, hash_rest = model.verify_photo_restart(n_steps=2)
print(
    f"ASCII .mod max |d(lnT)| = {max_dlnt:.2e}, photo size = {len(photo_bytes)} bytes, "
    f"restart hashes: continuous={hash_cont:#x}, restored={hash_rest:#x}"
)
```

For oscillation codes, `StarModel` also exports `GYRE` and `FGONG` structural profiles directly:

```python
from spyres import star

puls_model = star.StarModel.from_zams(initial_mass=1.0, initial_z=0.02)
gyre_txt = puls_model.to_gyre_str(add_center_point=True)
fgong_txt = puls_model.to_fgong_str(add_center_point=True)
print(f"Exported GYRE ({len(gyre_txt)} chars) and FGONG ({len(fgong_txt)} chars)")
```

## Manage Data Bundles and `.safetensors` Tables

EOS tables, opacity tables, and MESA `26.4.1` reference bundles are managed through `spyres data`:

- **Download data bundles:** Run `spyres data fetch` for physics tables, and add `--include-test-inputs` to trace upstream cases.
- **Check data integrity:** Run `spyres data verify` to check unpacked files against per-file `SHA-256` manifests.
- **Clear derived caches:** Run `spyres data clean-cache` or set `SPYRES_DISABLE_RUNTIME_CACHE=1` to bypass cached 4D EOS spline envelopes.

For custom lookup tables, `spyres.data.loader` saves and loads 64-byte-aligned `.safetensors` bundles with `SHA-256` checks:

```python
import pathlib
import tempfile
import numpy as np
from spyres.data import loader, manifest

# 1. Inspect the default SHA-256 table manifest
default_tables = manifest.load_default_manifest()
for name, art in default_tables.items():
    print(f"{name}: {art.filename} ({art.size_bytes} bytes, tensors={art.tensors})")

# 2. Save, check SHA-256, and load a custom float64 .safetensors bundle
with tempfile.TemporaryDirectory() as tmpdir:
    bundle_path = pathlib.Path(tmpdir) / "custom_table.safetensors"
    tensors = {
        "log_t_grid": np.linspace(3.5, 8.5, 51, dtype=np.float64),
        "log_rho_grid": np.linspace(-8.0, 6.0, 29, dtype=np.float64),
    }
    sha256_hex = loader.save_safetensors_bundle(
        bundle_path,
        tensors,
        metadata={"source": "SPYRES tutorial", "units": "CGS"},
    )
    loaded = loader.load_safetensors_bundle(
        bundle_path,
        expected_sha256=sha256_hex,
        required_tensors=("log_t_grid", "log_rho_grid"),
    )
    print(
        f"Checked SHA-256={sha256_hex[:16]}..., "
        f"loaded shapes={[v.shape for v in loaded.tensors.values()]}"
    )
```

## Run Cases and Comparison Harnesses

Use `spyres trace` to stream `LOGS/history.data` or `binary_history.data` for an individual case:

```bash
spyres trace star 1.3M_ms_high_Z --out ./run_out --respect-intervals --timeout-sec 600 --max-rss-gb 6.0 --allow-unsupported-controls
spyres trace binary jdot_gr_check --out ./bin_out --respect-intervals --timeout-sec 600 --max-rss-gb 6.0 --allow-unsupported-controls
spyres trace astero surface_effects --out ./astero_out --respect-intervals --allow-unsupported-controls --extras-factory tests.case_extras:resolve_case_extras
```

- **Run from a checkout or pass a directory:** Resolving a case by name reads `benchmarks/history_harness/case_manifest.toml`. Otherwise pass a path to the case directory.
- **Supply astero search hooks:** For astero search cases (`fast_newuoa`, `fast_simplex`, `fast_scan_grid`, `fast_from_file`, `example_astero`), pass `--extras-factory tests.case_extras:resolve_case_extras`.
- **Match MESA cadence:** Pass `--respect-intervals` to apply `history_interval`. Omit it to record every accepted step.
- **Avoid diagnostic contamination:** Passing `--allow-unsupported-controls` creates a diagnostic run that cannot earn a `pass` or `tolerance pass` verdict.

To check reference status or run guarded multi-case campaigns against MESA `26.4.1`, invoke `spyres harness`:

```bash
spyres harness table --check
spyres harness run --preset pr-ci --markdown-out case_table.md --json-out case_table.json --gate
spyres harness run --preset passes --budget-from-baseline --wall-times-json previous_report.json --jobs 2 --gate
spyres harness run --cases star/high_z star/hot_cool_wind --early-stop-on-divergence
spyres harness run --preset all --numerics-mode strict --jobs 2 --timeout-sec 600 --short-budget-sec 120 --max-rss-gb 5.5 --update-baseline benchmarks/history_harness/baseline_run_26_4_1.json --gate
spyres harness run --preset all --shard 1/8 --step-cap-factor 1.5 --timeout-sec 3000 --deadline-sec 17100 --json-out shard_1.json
spyres harness merge shard_*.json --markdown-out case_table.md --json-out case_table.json --save-baseline baseline_candidate.json --gate
```

- **Select a preset:** Pass `--preset pr-ci` for CI checks. Use `--preset canary` or `--preset passes` for passing subsets.
- **Stop runaway cases early:** Pass `--early-stop-on-divergence` to stop divergent `star` runs. Pass `--step-cap-factor` to cap step overruns.
- **Split long campaigns:** Pass `--shard I/N` across workers and combine results with `spyres harness merge`.
- **Check exact policy and verdicts:** See [Validation](../how-it-works/validation.md), [Progress Dashboard](../benchmarks/progress-dashboard.md), [Known Gaps](../benchmarks/known-gaps.md), and [Case Status History](../benchmarks/case-status-history.md). For divergence debugging, see [Troubleshooting](troubleshooting.md).
