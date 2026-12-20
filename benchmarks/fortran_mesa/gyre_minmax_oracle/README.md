# GYRE MAX/MIN Operand-Order Rows (`#1301`)

`gen_gyre_minmax_oracle.f90` calls the public interfaces of the pristine MESA `26.4.1` GYRE build (`grid_t(gr_base, x_i, x_o)`, `ext_rt` `max` and `min`, `deriv(x, f, 'MONO')`) with NaN, signed zeros and infinities, and writes the exact output bits. `crates/spyres-gyre/tests/gyre/minmax_oracle.rs` compares every row bit for bit.

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
export PATH=$MESASDK_ROOT/bin:$PATH
cd benchmarks/fortran_mesa/gyre_minmax_oracle
make MESA_DIR=/path/to/mesa-26.04.1 OUT_DIR=/path/to/scratch generate
```

The rows file holds 100 `GRID_NEST`, 64 `EXT_MAX`, 64 `EXT_MIN`, 200 `DERIV_MONO`, 324 `SCALE_RT`, 648 `SCALE_CT`, 600 `EXPAND_C` and 648 `EXPAND_CT` records. The `EXPAND_CT` rows (`#1455`) put NaN, infinite and signed-zero parts in the tabulated `f` values of `expand_bracket_c_` with negative and zero tolerances; they show that the operand order of `max(abs(f_a), abs(f_b))` cannot be observed, because a NaN `abs(f)` needs a NaN part, which makes `abs(f_a - f_b)` NaN as well. The operand orders in `crates/spyres-gyre/src/grid.rs` (`fmax`, `fmin`) and the sites that deviate from it were read from the reference objects (`wave_m.o`, `context_m.o`, `freq_context_m.o`, `mesa_file_m.o`, `evol_model_m.o`, `ext_real_m.o`, `tidal_coeff_m.o`, `root_m.o`, `deriv_m.o`).
