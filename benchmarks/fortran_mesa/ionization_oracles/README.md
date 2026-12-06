# MESA 26.4.1 `ionization` Oracle Generator (`libionization.a`)

This directory contains the standalone Fortran generator (`gen_ionization_oracles.f90`),
build file (`Makefile`), and committed IEEE-754 binary64 hex + status reference table
(`mesa_26_4_1_ionization_oracles.tsv`) generated against compiled MESA `26.4.1`
(`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`) with `MESA SDK` and `CRMATH`.

## Scope

Captures 0-ULP reference vectors across:

- `ion_tables_eval.f90` (`Locate_logQ`, `Locate_logT`, `Do_ion_Interpolations`,
  `Get_ion_XTable_Results`, `Get_ion_for_X`, `Get_ion_ZResults`,
  `Get_ion_ZResults::do_interp2`, `Get_ion_Results`)
- `mod_ionization.f90` (`chi_info`, `chi_effective`, `do_load`,
  `do_load::openfile`, `do_load::load_table_summary`, `create_interpolants`,
  `charge_of_Fe56_in_He4`)
- `ionization_lib.f90` (`ionization_init`, `eval_ionization`,
  `eval_charge_of_Fe56_in_He4`)
- `ion_tables_load.f90` (`Init_ion_tables`, `Get_ion_Table_Filenames`,
  `Get_ion_Table_Filenames::setstr`, `ion_read_sizes`, `Load_ion_Table`,
  `Load1_ion_Table`, `Load1_ion_Table::Check_ion_Interpolation_Data`,
  `Make_ion_Interpolation_Data`, `check_for_error_in_ion_data`)

## Regeneration

From this directory, with `MESASDK_ROOT` and a built `MESA_DIR` set:

```bash
make MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk all generate clean
```

`$MESA_DIR` is opened read-only; synthetic ASCII test tables used to probe
loader and spline NaN-zeroing edge cases are staged inside `build/scratch_mesa/`
and removed by `make clean`.
