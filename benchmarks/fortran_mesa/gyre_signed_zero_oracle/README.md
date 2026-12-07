# GYRE Signed-Zero Rows (`#1301`)

`gen_gyre_signed_zero_oracle.f90` calls the public interfaces of the pristine MESA `26.4.1` GYRE build and writes the exact output bits. `crates/spyres-gyre/tests/gyre/signed_zero_oracle.rs` compares every row bit for bit (a Rust NaN is accepted where MESA returns a NaN, because arithmetic NaN payloads are unspecified in Rust).

| Section | Reference call | Upstream |
| :-- | :-- | :-- |
| `EIG2_R`, `EIG2_C` | `eigen_decompose` for 2 x 2 matrices with entries from `{+0, -0, 1, -1, 2, -0.5, 3}` (real) or `{+0, -0, 1, -1}` (complex) | `linalg_m.fypp:371,374,378` and the `SUM` normalisation |
| `MAGNUS_R`, `MAGNUS_C` | `magnus_diff_rt/_ct%build` with `MAGNUS_GL2` on a constant equations type (so `dOmega = A`) | `magnus_diff_m.fypp:199` |
| `EXT_EXP` | `exp(ext_rt)` for NaN, infinite, huge and ordinary arguments | `ext_real_m.fypp:622-642` (`FLOOR` at `:633`) |
| `EXT_ARITH` | `ext_rt` `+ - * /` with exponents that overflow the default integer | `ext_real_m.fypp:304,337` and neighbours |

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
export PATH=$MESASDK_ROOT/bin:$PATH
cd benchmarks/fortran_mesa/gyre_signed_zero_oracle
make MESA_DIR=/path/to/mesa-26.04.1 OUT_DIR=/path/to/scratch generate
```

The rows file holds 2401 `EIG2_R`, 9363 `EIG2_C`, 2401 `MAGNUS_R`, 9363 `MAGNUS_C`, 12 `EXT_EXP` and 784 `EXT_ARITH` records. The `nad_diff_m.fypp:184` form (`exp(ext_ct(-SUM(lambda, MASK)*dx))`) and the `nad_bound_m.fypp:755` form are not driver rows (they need a full nonadiabatic equations type); they were read from `nad_diff_m.o` `build` and `nad_bound_m.o` `build_decomp_o_`.
