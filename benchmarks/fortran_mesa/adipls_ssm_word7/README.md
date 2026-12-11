# Word 7 of the ADIPLS short-summary records (`#171`)

ADIPLS's `sigout` writes two 7-word records to the short-summary unit
`idsssm` (`adipls/adipack.c/adipls/sigout.c.d.f:363-366`): the model record
`ssmmod`, when the model changes, and the mode record `ssummm`, for every
mode. `setssm` (`adipls/adipack.c/adipls/setssm.n.d.f`) sets words 1 to 6 of
both arrays. Word 7 of each is never set. Both arrays are locals of `sigout`
without `save`, so word 7 holds whatever the stack slot last contained. All
the astero ADIPLS cases write these records, because their parameter files
set `idsssm = 15` (`ttt.adipls.ssm`).

This directory measures the bits MESA 26.4.1 writes there. The rule for
memory that upstream left holding values from earlier work (`#796`) is to
reproduce those values exactly when they are deterministic.

## Result

Word 7 is not deterministic. `ssmmod(7)` holds a stack address (in
`surface_effects`, `0x100` bytes above the start of `ssmmod` itself), which
changes from run to run under address-space layout randomization.
`ssummm(7)` changes between runs and also between calls within one run.
In the two plain runs, the first record of each kind in `ttt.adipls.ssm`
differs in every case:

| Case | `ssummm(7)`, plain1 | plain2 | `ssmmod(7)`, plain1 | plain2 |
| :--- | :--- | :--- | :--- | :--- |
| `astero_adipls` | `000000007768c001` | `0000000050adae01` | `00007ffcee55ac70` | `00007ffee0318ff0` |
| `example_astero` | `000000005ccd7101` | `0000000073904201` | `00007ffc7d68ce40` | `00007fff5baa6cc0` |
| `fast_scan_grid` | `0000000065dabd01` | `000000005c69ad01` | `00007ffe2af80d40` | `00007ffe28514130` |
| `fast_simplex` | `0000000048022901` | `000000007a06e001` | `00007ffef543e4c0` | `00007ffeeac53880` |
| `surface_effects` | `000000004685cb01` | `000000007a836d01` | `00007ffc74e01bb0` | `00007ffc77e13330` |

`word7.tsv` lists every distinct word-7 value of every run (two plain runs,
`plain1` and `plain2`, and one run with the tap, `tap1`) over the five astero
cases that call ADIPLS, by source file and record kind, with the number of
records that hold it and the index of the first.

SPYRES therefore cannot reproduce word 7. By the project lead's decision it
writes `0` there in both records, and the artifact comparison masks word 7
(payload bytes 48 to 56) of every record of `ttt.adipls.ssm` and `fort.15`
(`#171`, Deferred bug #1654). Words 1 to 6 are compared exactly.

## Method

- `run_case.sh` runs one case from the pristine MESA 26.4.1 build exactly as
  `run` does (unmodified inlists, `MESA_SKIP_OPTIONAL=t`,
  `OMP_NUM_THREADS=4`), with no `LOAD_EXTRAS` objects, and keeps the case's
  working directory. Unit 15 is closed after every ADIPLS call
  (`adipls.c.d.f`, label 90) and is not reopened by name, so a run keeps the
  records of the first call in `ttt.adipls.ssm` and those of the last call in
  `fort.15`.
- With `tap`, the run preloads `ssm_write_tap.so` (`make`), which
  interposes libgfortran's `_gfortran_transfer_array_write` and appends every
  array that `sigout` writes to `ssm_tap.txt` before passing it on. It sees
  every call. The interposer runs in frames below `sigout`'s, so it cannot
  change the contents of `sigout`'s own frame, and in the tapped run the
  records it logs agree bit for bit with those in the run's own files.
- `summarize.py` reads both sources and writes `word7.tsv`.

```bash
make
for c in surface_effects astero_adipls fast_scan_grid fast_simplex example_astero; do
    OUT="$SCRATCH_DIR/plain1" bash run_case.sh "$c"
    OUT="$SCRATCH_DIR/plain2" bash run_case.sh "$c"
    OUT="$SCRATCH_DIR/tap1" bash run_case.sh "$c" tap
done
python summarize.py "$SCRATCH_DIR/plain1" "$SCRATCH_DIR/plain2" \
    "$SCRATCH_DIR/tap1" > word7.tsv
```

MESA 26.4.1 (`c8c2026`) built with MESA SDK `x86_64-linux-26.6.1`
(GNU Fortran 15.2.0); ADIPLS is compiled with `-std=legacy -w` and no
optimization flag (`adipls/make/makefile_adipls`).
