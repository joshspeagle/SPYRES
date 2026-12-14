# Window-test snapshot capture and planning (`#684` W1)

* **MESA version:** `r26.4.1` (`c8c202662922a22b3efefa824473ad615c623afd`)
* **SDK / compiler:** `x86_64-linux-26.6.1` (`gfortran 15.2.0`, `CRMATH`)
* **Rules:** the window-test rules of `#684` (rules v3): start points (rule 2,
  point 1 as in rule 2.1 below), window length `W` (rule 3), and the snapshot
  checks of rules 4.2, 4.3 and 4.3a (`auto_extend_net` net changes)
* **Point 1 (rule 2.1):** the stage's start model `m0`, after its `star_job`
  actions (relax included) and before its first step. A stage that loads the
  previous stage's saved model with no relax action starts from that file
  (`<case>_<stage>_loaded.mod`); every other stage starts from a snapshot
  written at `m0` by the overlay's hook mode 1 (`<case>_<stage>_<m0>.mod`)

## 1. Pass 1: Plan candidate start points

```bash
python scripts/windows/plan_windows.py --plan-only \
    --mesa-dir "$MESA_DIR" --spec-dir <spec-dir>
```

Uses CRC32 of `"star/<case>/<stage>"` to draw start points (`<= 60` models:
point 1 only; otherwise point 1, `25%`/`50%`/`75%` shifted `±5%`, and `95%`).

## 2. Build overlay and capture snapshots & clocks

```bash
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
LIBRARY_PATH="$SDK_SYSDEPS_LIB" \
python benchmarks/fortran_mesa/stepdumps/run_stepdumps.py \
    --mesa-dir "$MESA_DIR" --mesasdk-root "$MESASDK_ROOT" \
    --scratch <overlay-scratch> --out <clock-out> \
    --snapshots --snapshot-spec-dir <spec-dir> \
    --snapshot-dir <snapshot-dir> \
    --jobs 4 --timeout-sec 14400
```

`LIBRARY_PATH` names a `libz` the SDK can link against (`$SDK_SYSDEPS_LIB`).
Snapshots `<case>_<stage>_<model>.mod` remain in `<snapshot-dir>` on local
scratch outside git (packed later in W3). After each case finishes, remove its
unkept Pass-1 snapshots while keeping all post-deduplication ``.mod`` files:

```bash
python scripts/windows/plan_windows.py \
    --prune-case <case> \
    --clock-dir <clock-out>/star \
    --snapshot-dir <snapshot-dir>
```

### 2.1 Point-1 snapshots at `m0` (rule 2.1)

The overlay writes a requested `(stage, m0)` snapshot at hook mode 1, before
the stage's first step, and with `--snapshot-copy-loaded` copies each stage's
loaded model out of the case work directory as `<case>_<stage>_loaded.mod`.
`--snapshot-stop-when-done` ends a run once no request for the current or a
later stage is left, so a rerun for point-1 snapshots alone stops at the last
stage it needs. Its clocks are partial; Pass 2 takes clocks from the full run
only.

```bash
LIBRARY_PATH="$SDK_SYSDEPS_LIB" \
python benchmarks/fortran_mesa/stepdumps/run_stepdumps.py \
    --mesa-dir "$MESA_DIR" --mesasdk-root "$MESASDK_ROOT" \
    --scratch <overlay-scratch> --reuse-overlay --out <m0-clock-out> \
    --snapshots --snapshot-spec-dir <m0-spec-dir> \
    --snapshot-dir <m0-snapshot-dir> \
    --snapshot-stop-when-done --snapshot-copy-loaded \
    --jobs 2 --cases star/<case> ...
```

Each `<m0-spec-dir>/<case>.spec` lists `<stage> <m0>` for its stages. Adding
the next model `<stage> <m0 + 1>`, which the full run already wrote, checks
that the rerun reproduces the full run byte for byte.

## 3. Pass 2: Generate and verify `windows_e2e.toml`

Pass 2 needs `--mesa-dir` (Rule 4.3 reads the stage inlists). Repeat
`--snapshot-dir` to search several directories in order, for example the
full run's and the point-1 rerun's; a file in both must be identical.

```bash
python scripts/windows/plan_windows.py \
    --mesa-dir "$MESA_DIR" \
    --clock-dir <clock-out>/star \
    --snapshot-dir <snapshot-dir> --snapshot-dir <m0-snapshot-dir> \
    --write-toml --out benchmarks/history_harness/windows_e2e.toml

python scripts/windows/plan_windows.py --check \
    --mesa-dir "$MESA_DIR" \
    --clock-dir <clock-out>/star \
    --snapshot-dir <snapshot-dir> --snapshot-dir <m0-snapshot-dir> \
    --out benchmarks/history_harness/windows_e2e.toml
```

## 4. Window Inlist Builder and `run_star_extras` State Inventory (`#684` W2)

`scripts/windows/make_window_inlist.py` constructs per-window `inlist_window`
and `window_diff.txt` outputs (`build` and `dry-run` subcommands), and its
`extras-state` subcommand scans `star/test_suite/*/src/run_star_extras.f90` for
saved-state array references (`s% xtra`, `s% ixtra`, `s% lxtra` under Rule 5).
`scripts/windows/extras_state_cases.txt` records the verified 3-case inventory
(`accreted_material_j`, `make_co_wd`, `ppisn`).
