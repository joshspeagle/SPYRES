# MESA 26.4.1 R2 Wide-Grid & Loader/Cache Ionization Oracle Generator

This directory contains `gen_ionization_r2_oracles.f90`, a standalone Fortran
driver linked against built MESA `26.4.1` (`libionization.a` + `CRMATH`) that
emits IEEE-754 binary64 `Z16.16` hex reference vectors
(`mesa_26_4_1_ionization_r2_oracles.tsv`) for Phase B Round 2-A (#1559, #1100).

## Coverage

- Loader, table-metadata, cache, and initialization routines (`Init_ion_tables`,
  `ion_read_sizes`, `check_for_error_in_ion_data`, `Load_ion_Table`,
  `Load_ion_Table::do_read`, `Load_ion_Table::read_one`, `Load1_ion_Table`,
  `Load1_ion_Table::Check_ion_Interpolation_Data`, `Load1_ion_Table::failed`,
  `Read_ion_Cache`, `Make_ion_Interpolation_Data`,
  `Get_ion_Table_Filenames{,::setstr}`, `ionization_init`):
  - Real `Z1_suffix = ""` MESA `data/ionization_data` load with `use_cache = .false.`,
    followed by cold `.bin` cache write and warm `Read_ion_Cache` reload across all
    22 `(iz, ix)` tables, emitting exact `ion_tbl` coefficients and `eval_ionization`
    parity checks proving `cold == warm`.
  - Isolated synthetic 22-table directories exercising `Z1_suffix = ""`, `"_CO_0"`,
    `"_CO_1"`, custom `file_prefix = "cust"`, `D` exponents, `NaN`/`+/-Inf`/`-0.0`
    sanitization in `Check_ion_Interpolation_Data`, `Read_ion_Cache` header match vs
    rejection at the `1d-6` tolerance (`9.99999999e-7` vs `1.000001e-6`), and
    `Load1_ion_Table::failed` on truncated ASCII blocks.
- Wide evaluation & IEEE-754 edge sweeps (`+0.0`, `-0.0`, subnormals `5e-324`,
  `+/-tiny` `1e-308`, `+/-huge` `1e308`, `+/-Inf`, `qNaN`, `nNaN` where MESA permits)
  across `Locate_logQ`, `Locate_logT`, `Do_ion_Interpolations`,
  `Get_ion_XTable_Results`, `Get_ion_for_X`, `Get_ion_ZResults{,::do_interp2}`,
  `Get_ion_Results`, `eval_ionization`, `chi_info`, `chi_effective`,
  `charge_of_Fe56_in_He4`, and `eval_charge_of_Fe56_in_He4`.

## Regeneration & Isolation

```bash
source $MESASDK_ROOT/bin/mesasdk_init.sh
make -C benchmarks/fortran_mesa/ionization_r2_oracles generate
make -C benchmarks/fortran_mesa/ionization_r2_oracles clean
```

All `.bin` caches and synthetic `.data` files stay confined to `build/scratch/`
under `MESA_TEMP_CACHES_DISABLE=1`; `$MESA_DIR/data` is never modified.
