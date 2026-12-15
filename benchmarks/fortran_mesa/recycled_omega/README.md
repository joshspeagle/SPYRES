# Recycled `omega` Reads in `binary/double_bh` (`#796`)

Upstream's `remesh` sets `s% nz = nz_new` and swaps the star's arrays with
those held in `other_star_info` (`star/private/adjust_mesh.f90:302-319`).
`adjust1_omega` then blends `i_rot` with `s% omega(k)` before it sets it
(`star/private/mesh_adjust.f90:2101-2103`,
`star/private/hydro_rotation.f90:317-336`), so past the previous remesh's mesh
it reads whatever an earlier, larger mesh left in the recycled storage. This
directory holds the measurement that `#796` cites: a MESA `26.4.1`
tap of those reads over the whole `binary/double_bh` run, the matching
SPYRES tap, and the comparison.

## Files

| File | Role |
| :--- | :--- |
| `mesa_omega_tap.patch` | Patch against MESA `26.4.1` `star/private/adjust_mesh.f90` and `star/private/mesh_adjust.f90` that adds the tap: module variables, `open`/`write`/`close` statements and an `!$omp critical` section around the write. No expression, branch or order of arithmetic of MESA changes. |
| `double_bh_omega_reads_mesa_26_4_1.txt` | MESA `26.4.1` tap of `binary/double_bh`, upstream inlists unmodified (SHA-256 of each in the header), run to upstream's termination. The `#` header records the MESA version, compiler, SDK and thread count of the run. |
| `flexmesa/double_bh_omega_reads_flexmesa_df0a589b.txt` | SPYRES measurement of the same run at commit `df0a589b` (strict numerics). It is a SPYRES output, not a MESA reference. |
| `compare_omega_reads.py` | Matches the two taps event by event and face by face (see its docstring). |
| `double_bh_x700_perturb_26_4_1.json` | MESA `26.4.1` `binary/double_bh` `x700` photo-restart `MALLOC_PERTURB_` invariance report, SHA-256 hashes, 0-diff row/col checks, and isolated tap hex trace (`#796`). |

`tests/physics/test_recycled_omega_reads.py` runs the comparison on these files and
checks the counts below.

## MESA tap records

`RESIZE id model nz_new size realloc heldnz hook rotation_flag` is written by
every `remesh` call just before `prv = s`:

- `size`: `size(c% omega)`, the capacity of the storage `other_star_info`
  hands the star (`-1` when there is none yet).
- `realloc`: `0` the storage is reused, `1` `nz_new > size`, `2` the star's
  first remesh (`other_star_info` not yet allocated, `alloc.f90:492-497`).
  Upstream reallocates when `max(prev_mesh_nz, nz_new) > size`
  (`alloc.f90:1453-1460`); the tap tests `nz_new` only, which is the same
  here: `size` is `2559` (the starting mesh's `2359` faces plus
  `nz_alloc_extra = 200`) at every remesh after the first, and no later mesh
  exceeds `1192` faces.
- `heldnz`: `nz_old` of this star's previous `remesh` call, the number of
  faces the recycled storage received at that swap.
- `hook`: `associated(s% binary_other_irot)`, the tidal deformation hook.

`UNSET id model k nz size realloc*1000+min(heldnz,999) omega_hex` is written
in `adjust1_omega`, after `j_rot(k)` is set and before
`update1_i_rot_from_xh` reads `s% omega(k)`, for every face `k > heldnz` (or
every face of a reallocated or fresh storage) of a remesh with the hook
attached. The faces of one remesh are not in `k` order (the loop is an OpenMP
loop). `omega_hex` is the IEEE-754 binary64 bit pattern in hexadecimal.

## SPYRES tap records

The SPYRES tap was a temporary set of print statements on commit
`df0a589b`; it was not committed and is described here instead. It printed at
the remesh call site of `omega_read_by_i_rot_blend` in
`execute_adjust_mesh_from_plan` (`crates/spyres-star/src/mesh_remap.rs`),
only while the tidal deformation hook was attached:

- `REMESH star model nz_new prev_nz_old storage_kind`, once per remesh after
  `RecycledOmegaStorage::swap_for_remesh`: the star index (1 or 2), the model
  number, the new face count, `nz_old` of the star's previous remesh, and the
  `IncomingOmegaStorage` variant (`Reused` at every line of this run).
- `READ star model k nz omega_hex`, for each 1-based face `k > prev_nz_old`:
  the value `RecycledOmegaStorage::read` returned, as a binary64 bit pattern,
  or `NONE` where the storage was never written.

## Results

```bash
python benchmarks/fortran_mesa/recycled_omega/compare_omega_reads.py \
    benchmarks/fortran_mesa/recycled_omega/double_bh_omega_reads_mesa_26_4_1.txt \
    benchmarks/fortran_mesa/recycled_omega/flexmesa/double_bh_omega_reads_flexmesa_df0a589b.txt \
    [--limit 145 | --whole-run]
```

| Window | Hooked remeshes (both stars) | MESA remeshes with stale reads | MESA stale faces | SPYRES faces equal bit for bit | Mismatched faces | SPYRES reads of never-written faces |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Through model 145 | 496 | 112 | 413 | 413 | 0 | 0 |
| Whole run | 2,114 MESA, 2,116 SPYRES | 876 | 4,157 | 469 | 3,688 | 0 |

The first stale read is star 1, model 7, faces 464 to 466 (face 465 reads
`3ED5D50E28784C57`). All 4,157 values MESA reads are finite, between
`5.2e-6` and `2.7e-4` rad/s. `#796` records, from the tracer's
history comparison (not held in this directory), that both stars' histories
equal MESA's bit for bit through model 145 and first differ at model 146; the
whole-run mismatches above therefore compare two different trajectories and
are not a test of the storage model. The whole-run row shows that SPYRES
never reads a face its storage has not held. Events are matched in order, star by star, because the
orbit-sync relax and the evolution reuse model numbers.

## Reproduce

The MESA tap: apply the patch to a private copy of a compiled MESA `26.4.1`
tree (for example the overlay that `benchmarks/fortran_mesa/stepdumps/run_stepdumps.py`
builds), rebuild `star` there (`./mk && ./export`), and run
`binary/double_bh` from that tree with `MESA_SKIP_OPTIONAL=t` to termination.
The tap appends to `omega_reads_tap.txt` in the case's working directory.
The build used MESA SDK `x86_64-linux-26.6.1` (`gfortran 15.2.0`, `CRMATH`)
with `OMP_NUM_THREADS=4`. That run's tree also carried other write-only
diagnostic taps (the step-dump patch with its window closed, and taps writing
to other files); the committed patch holds only the hunks behind this file.

## Photo-restart MALLOC_PERTURB_ evidence (x700)

In addition to the cold-start recycled-`omega` tap above, MESA `26.4.1`
(`r26.4.1`, MESA SDK `x86_64-linux-26.6.1`, `gfortran 15.2.0`,
`OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`, `MESA_SKIP_OPTIONAL=t`) was run
continuously on `binary/test_suite/double_bh` (`1..1022`) and restarted from
the saved `x700` photo set (`photos/{b,1,2}_x700`) under three allocator fill
modes in `double_bh_x700_perturb_26_4_1.json` (`#796`):

- **`unperturbed`** (`MALLOC_PERTURB_` unset): `701..1022` (`322` binary steps,
  wall `2:18.33`, peak RSS `2287872` kB), `Terminate due to helium depletion`.
- **`perturb90`** (`MALLOC_PERTURB_=90`, heap bytes `0xA5`, fill
  `0xA5A5A5A5A5A5A5A5`): `701..1022` (`322` binary steps, wall `2:29.30`,
  peak RSS `2306272` kB), `Terminate due to helium depletion`.
- **`perturb170`** (`MALLOC_PERTURB_=170`, heap bytes `0x55`, fill
  `0x5555555555555555`): `701..1022` (`322` binary steps, wall `2:25.89`,
  peak RSS `2305500` kB), `Terminate due to helium depletion`.

All three restarts produce **0 stderr bytes**, identical `final.mod` bytes
(SHA-256 `63058a13b65d8f66b622a0b8454225e6b2b183007ce4cd5f113523ff88dfbd1a`,
`287396` B, byte-identical to both the `continuous` MESA `26.4.1` run and the
cached reference), identical history files across restarts (`binary_history.data`
`65` rows / `31` cols, `LOGS1/history.data` `187` rows / `195` cols,
`LOGS2/history.data` `322` rows / `195` cols), and **0 differing rows / 0
differing cells** against `continuous` for all `model_number >= 701`.

An isolated overlay tap (`adjust_mesh.f90:315`, `mesh_adjust.f90:2097`,
`hydro_rotation.f90:331`) confirms that MESA `26.4.1` *does* read
uninitialized `s% omega(k)` inside `adjust1_omega` on step `701`
(`realloc = 2`, `heldnz = -1`, freshly allocated array) and step `702`
(`realloc = 0`, uninitialized tail faces `k > heldnz` above `585` on Star 2 and
`579` on Star 1): `00007A082FA04270` / `3F289DB9F78DB1ED` (`unset`),
`A5A5A5A5A5A5A5A5` (`=90`), and `5555555555555555` (`=170`). MESA's
`synchronicity` clamps NaN/negative/0/extreme `omega_in` into `f_sync in [0, 1]`,
`adjust1_omega` overwrites `s% omega(k) = j_rot/i_rot`, and three pre-solver
`set_rotation_info` / `use_xh_to_update_i_rot` calls execute a Picard fixed-point
contraction (`~1e-4` per pass) that collapses every initial perturbation bit-for-bit
(for example Star 2 `k = 586` converges to `omega = 3F28F9FA4F39F431`,
`i_rot = 439012E886055BCB` before step `701`'s solver and `3F29199CC8EE17B1` /
`43AFFEDC39DD31AA` after step `702`'s remesh). SPYRES matches this `x700 -> 1022`
trajectory bit-for-bit (`double_bh` `x700` outcome A; `#796`, `#1780`) by supplying `0.0` (an internal
fill override in tests confirms bit-identical contraction across `0.0`,
`0xA5A5A5A5A5A5A5A5`, and `0x5555555555555555`) strictly for `FirstAllocation`
and `Reused` remesh tail faces while `model.aux.tidal_deformation.is_some()`.

Reproduce from a clean `$MESA_DIR/binary/test_suite/double_bh` copy (`./mk &&
./rn` for continuous reference, then three copies preserving `photos/{b,1,2}_x700`
and clearing logs before `./re x700` with `MALLOC_PERTURB_` unset, `90`, and
`170`). Raw counts, SHA-256 digests, 0-diff tables, and Picard hex traces are
recorded in `benchmarks/fortran_mesa/recycled_omega/double_bh_x700_perturb_26_4_1.json`.
