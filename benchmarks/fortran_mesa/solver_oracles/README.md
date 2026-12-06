# MESA 26.4.1 `star_bcyclic` & `solver_support` Reference Oracles

This directory contains the standalone Fortran generator (`gen_solver_oracles.f90`), build recipe (`Makefile`), and committed IEEE-754 double-precision reference table (`mesa_26_4_1_solver_oracles.tsv`) captured directly against compiled MESA release `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`) with `MESA SDK x86_64-linux-26.6.1` (`gfortran 15.2.0`, `CRMATH`).

## Regenerating the Oracles

With `MESASDK_ROOT` pointing to the MESA SDK and `MESA_DIR` pointing to a built MESA `26.4.1` tree:

```bash
make -C benchmarks/fortran_mesa/solver_oracles MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk all generate clean
```

## Coverage

- `bcyclic_dgesvx_*`, `bcyclic_lu_*`: `star_bcyclic::bcyclic_factor` and reusable `star_bcyclic::bcyclic_solve` across multi-level cyclic reduction (`nz = 1, 5, 7, 17`), `use_DGESVX_in_bcyclic`, `use_equilibration_in_DGESVX` (`EQUED='N'/'R'/'C'/'B'`), `report_min_rcond_from_DGESXV`, and two RHS vectors per factorization.
- `set_vars_*`: `solver_support::eval_equations` -> `set_solver_vars` -> `set_vars_for_solver` (`set1`, `check1_chem`, `edit_lnR`), pinning nominal updates, `#901` SSE2 `NaN -> 1.0` mass-fraction clamp, `Tlim_bad_Xsum`, and storing `lnT`/`T`/`dxh_lnT` prior to `hydro_mtx_*` domain exits.
