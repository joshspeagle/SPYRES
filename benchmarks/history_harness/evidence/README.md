# Heap-Uninitialized MESA 26.4.1 Artifact Mask Evidence

This directory stores reproducible upstream measurements justifying
`mesa_text_table` entries in `benchmarks/history_harness/artifact_masks.toml`.

## `mesa_text_table_heap_uninit_26_4_1.json`

Two-byte glibc allocator perturbation runs (`MALLOC_PERTURB_=90` -> heap fill
byte `0xA5`, formatted float64 `-2.4983353906949635E-127`; and
`MALLOC_PERTURB_=170` -> heap fill byte `0x55`, formatted float64
`1.1945305291614955E+103`), alongside unperturbed baseline runs on pristine MESA
`26.4.1` (`GNU Fortran (GCC) 15.2.0`, MESA SDK `x86_64-linux-26.6.1`, glibc
`2.39`), isolate the exact unset profile cells:

- `#1770` (`star/ccsn_IIp`, `LOGS_part1/profile1.data` at model `300`, `nz = 1171`,
  and `LOGS_part1/profile2.data` at model `529`, `nz = 1164`): `dudt_RTI` at zone
  `1` is never written because `inlist_shock_part1:45` enables
  `use_fixed_vsurf_outer_BC = .true.` with `RTI_flag = .true.`. Every other cell
  in all 183 columns and preceding stages is bit-identical across runs.
- `#1771` (`star/ppisn`, `LOGS/prehydro_prof001.data` at model `2099`, `nz = 1274`):
  `flux_limit_R` and `flux_limit_lambda` across zones `2..nz` (`2..1274`) contain
  stale malloc heap values because `extras_start_step` reads `inlist_hydro_on`
  and writes `prehydro_prof001.data` before any solver step executes
  `do1_alt_dlnT_dm_eqn`. Zone `1` (`0.0` and `1.0`) and all other 120 columns
  match bit-for-bit across runs.

Recursive inspection of `star/`, `binary/`, and `astero/` confirms upstream MESA
never reads any of these uninitialized entries outside profile formatting.
