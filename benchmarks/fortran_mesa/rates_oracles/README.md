# MESA 26.4.1 Nuclear Reaction Rates (`rates`) Reference Oracles (`#161`)

This directory contains the standalone Fortran generators (`gen_rates_oracles.f90` and `gen_rates_extended_oracles.f90`), build recipe (`Makefile`), and committed IEEE-754 double-precision reference tables (`mesa_26_4_1_rates_oracles.tsv` and `mesa_26_4_1_rates_extended_oracles.tsv`) captured directly against compiled MESA release `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`) with `MESA SDK x86_64-linux-26.6.1` (`gfortran 15.2.0`, `CRMATH 1.2` / `crlibm 1.0beta4`).

## Regenerating the Oracles

With `MESASDK_ROOT` pointing to the MESA SDK and `MESA_DIR` pointing to a built MESA `26.4.1` tree:

```bash
make -C benchmarks/fortran_mesa/rates_oracles MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk generate clean
```

## Coverage

- **`screen`**: Salpeter (1954), extended `fxt_screen5` (weak, `xlgfac >= 0.77` crossover, strong, and neutral-reactant regimes), Chugunov et al. (2007), and `no_screening` with exact `(scor, dscor_dT, dscor_dRho)`.
- **`coulomb`**: All four `which_mui_coulomb` models (`None`, `DGC1973`, `I1993`, `PCR2009`) and all three `which_vs_coulomb` models (`None`, `ThomasFermi`, `Itoh2002`) with `(mu1, mu2, dmu_eV, vs)`.
- **`reaclib`**: Direct `reaclib_eval` forward and detailed-balance reverse evaluations `(lambda, dlambda_dlnT, rlambda, drlambda_dlnT)` across `r_h2_pg_he3`, `r_c12_ag_o16`, `r_he4_he4_he4_to_c12`, `r_fe54_pg_co55`, `r_p31_pa_si28`, and `'w'`-flag `r_c11_wk_b11` edge temperatures (`0.01`, `1e-4`, `NaN`, `+Inf`, `-Inf`, `-0.0`, `+0.0`), spanning `T_9 < 0.1`, interior `0.1 <= T_9 <= 10.0`, and `T_9 > 10.0` partition-function extrapolation (`indx = npart - 1`).
- **`raw_rate`, `options`, & `pycno`**: Analytic `ratelib` rates (`rpp_to_he3`, `rc12ap_to_o16`, `r_c12_to_he4_he4_he4`, `r1212`, `r1616`, `ro16gp_aux`), `screening_option` / `is_weak_reaction` predicates, and Fushiki & Lamb (1987) `eval_FL_epsnuc_3alf` across pycnonuclear and strong-screening regimes.
- **`weak`**: Full 9-component `(lambda, dlambda_dlnT, dlambda_dlnRho, Q, dQ_dlnT, dQ_dlnRho, Qneu, dQneu_dlnT, dQneu_dlnRho)` outputs across `weaklib`, `eval_weak_reaction_info` low-T `weak_lowT_rate` blending (`Z < 26` and `Z >= 26`), `Suzuki2016` interior points, and out-of-bounds `Suzuki2016 -> weaklib` fallback.
- **`reaction_parameters`** (`gen_reaction_parameters_oracle.f90`, `mesa_26_4_1_reaction_parameters_oracle.tsv`, `#1301`): the 317 rows of `reaction_Name`, `reaction_categories`, `reaction_ye_rho_exponents`, `reaction_inputs`, `reaction_outputs`, `reaction_screening_info`, `weak_reaction_info`, `std_reaction_Qs`, `std_reaction_neuQs`, `weak_lowT_rate` and `reaction_Info` that `read_reaction_parameters` leaves after `rates_init` on `reactions.list`.
- **`weaklib_setup`** (`gen_weaklib_setup_oracle.f90`, `mesa_26_4_1_weaklib_setup_oracle.tsv`, `#1301`): `data(1:4, :, :, 1:3)` of a `weaklib_rate_table` before and after `%setup` for both values of `weak_bicubic`, and the six `%interpolate` outputs at four points with `weak_bicubic` true and false, on a 6 by 5 grid.
- **`reaclib_extract`** (`gen_reaclib_extract_oracle.f90`, `mesa_26_4_1_reaclib_extract_oracle.tsv`, `#1301`): the `reaclib` record arrays `do_read_reaclib` parses and the `reaclib_rates` arrays `extract_rates_from_reaclib` builds, as left by `rates_init` on the 578-record REACLIB excerpt `crates/spyres-rates/tests/data/reaclib_excerpt` (provenance in `tests/data/README.md`).
- **`rates_state`** (`gen_rates_state_oracle.f90`, `mesa_26_4_1_rates_state_oracle.tsv`, `make state`, `#1616`): the `rates_def` state a full `rates_init` builds from the fixture `crates/spyres-rates/tests/data/rates_state/rates_data` (run through a MESA tree whose `data/rates_data` is that fixture): every `reaction_*` array and `get_rates_reaction_id` of each name, `weak_info.list`, the weak table names, ids, dictionary lookups and full `data(1:4,:,:,:)` of the first two and last two tables, the `reaclib_rates` table with `reaclib_index`/`reaclib_reverse` lookups, and the `compute_rev_ratio` output (`weak_mask`, `inverse_coefficients`, `inverse_exp`, `inverse_part`). The same run writes MESA's `jina_reaclib.bin` and `weakreactions.bin`, copied to `crates/spyres-rates/tests/data/rates_state/mesa_cache/`.
