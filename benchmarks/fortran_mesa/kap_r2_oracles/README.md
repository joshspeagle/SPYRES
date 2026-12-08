# MESA 26.4.1 `kap` Round 2 Wide-Grid Parity Oracle Driver

This directory contains the standalone MESA `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`) Fortran oracle driver (`gen_kap_r2_oracles.f90`), sample namelist inputs (`inlist_r2_sample`, `inlist_r2_extra`), isolated `Makefile`, and generated IEEE-754 hex reference table (`mesa_26_4_1_kap_r2_oracles.tsv`).

## Regenerating

With `MESASDK_ROOT` initialized (`source "$MESASDK_ROOT/bin/mesasdk_init.sh"`) and `MESA_DIR` pointing to a built MESA `26.4.1` checkout:

```bash
make -C benchmarks/fortran_mesa/kap_r2_oracles MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk clean generate clean
```

During `generate`, the `Makefile` creates a read-only symlink mirror of `$MESA_DIR/data` in `build/mesa_root/data` with an empty `kap_data/cache` and points `MESA_CACHES_DIR` to `build/caches` with `MESA_TEMP_CACHES_DISABLE=1`, so the upstream `$MESA_DIR/data` tree is never modified. The final `clean` target removes `build/`.

## Coverage

All floating-point oracle payloads are formatted verbatim as 64-bit (`Z16.16`) or 32-bit (`Z8.8`) IEEE-754 hex bit patterns:

1. `OTHER`: `other_compton_opacity`, `other_elect_cond_opacity`, and `other_radiative_opacity` null hook routines across `0`, `-0.0`, `tiny`, and `huge`.
2. `KAP_DEF_*` and `CTRL_*`: `kap_def_init`, `kap_init` (including idempotent re-init), `alloc_kap_handle_using_inlist`, `read_namelist`, `read_controls_file`, `set_default_controls`, `store_controls`, `write_namelist`, `set_controls_for_writing`, `get_kap_controls`, `set_kap_controls`, `kap_get_control_namelist`, `kap_set_control_namelist`.
3. `COND`: `init_potekhin`, `do_electron_conduction_potekhin` (`get1`), and `do_electron_conduction_blouin` across `0`, `-0.0`, boundary, high-`Zbar`, high-`logRho`, and high-`logT` regimes.
4. `LOAD_FIX`, `LOAD_CO`, `DX_LOOKUP`, `DO_INTERP`: bundled fixed-metal options `1..5`, bundled `lowT` fixed options `3..6`, Type 2 CO options `1..3`, cache reload checks, `get_dX_lookup`, and direct `Do_Kap_Interpolations` stencils.
5. `FIXED`, `CO`, `BLEND_HT`, `AESOPUS`, `KAPCN`: `Get1_kap_fixed_metal_Results` (linear/cubic X & Z, Type 1 + Freedman11/FA05 lowT), `Get1_kap_CO_Results` (`dXC`/`dXO` `-0.0`, negative clamp, midline/triangle/quad/rescale, all 3 CO abundances), `get_kap_Results_blend_T` / `get_kap_highT_Results`, `kap_aesopus_init` / `AESOPUS_get`, and `kapCN_init` / `kapCN_get`.
6. `CUBIC_INT`, `INTERP_KAP`: `cubic_interpolator` (`initialize`, `add_point`, `solve_matrix`, `evaluate`, `evaluate_deriv`) and `op_eval_mombarg::interpolate_kappa` across Cartesian and perturbed 4x4 stencils.
7. `OP_PARAMS`, `OP_ARGS*`, `OP_FUNS`, `OP_FMH`, `OP_FDETA`, `OP_FDF1F2`, `OP_SOLVE`, `OP_BRCKR`, `OP_IMESH`, `OP_MSH`, `OP_COMMON_*`, `OP_EV_*`, `OP_SCREEN2`, `EVAL_OP_EV`, `OP_MONO_GET_KAP`, `KAP_GET_OP_MONO`, `OP_OSC_*`, `EVAL_ALT_OP`, `OP_ALT_GET_KAP`, `OP_RAD_*`, `EVAL_OP_RAD`, `OP_MONO_GET_RAD`: full `op_common`, `op_ev`, `op_osc`, `op_radacc`, `op_eval`, and `kap_lib` OP monochromatic pipelines executed deterministically on a compact synthetic `op_def` frequency/grid fixture (`NTOT = 200`).

The `14` external multi-GB `#286` OP bundle loaders and `op_eval_mombarg` / `op_dload` grid evaluators remain intentionally covered in the ignored `#286` parity suite rather than lightweight CI grids.
