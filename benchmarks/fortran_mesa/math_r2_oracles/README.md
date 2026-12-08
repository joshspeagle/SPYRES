# MESA 26.4.1 `math` R2 Wide Bit-Exact Oracle Driver (`#1555`)

Standalone Fortran driver linked against MESA `26.4.1` `libmath.a` (`CRMATH`
backend) and `libgcc` soft-fp `real(qp)` (`binary128`). Emits exact IEEE-754
`Z16.16` / `Z32.32` hexadecimal vectors and `math_io` formatted strings into
`mesa_26_4_1_math_r2_oracles.tsv` covering:

- `math_lib` (`CRMATH`): `math_init`, `safe_sqrt`, `safe_log`, `safe_log10`,
  `exp10`, `pow` (`pow_i_`, `pow_r_`) across `±0`, `±subnormals`, `±huge`,
  `±Inf`, `±qNaN`, `sNaN`, and floor/threshold boundaries.
- `math_pown`: `powm1`, `pow2`..`pow8` across full edge values.
- `pre_z(1..=1000)` (`precompute_some_zs`): all 33 precomputed `f64` powers per
  integer `z`.
- `math_io`: `double_to_str` (including `-fno-sign-zero`, `ROUND='COMPATIBLE'`
  decimal ties, subnormals, `10^±100` transitions, and seeded 64-bit random
  inputs), `str_to_double`, and `str_to_vector`.
- `real(qp)` (`binary128` `#1541`): `+`, `-`, `*`, `/`, `powi`, `neg`, `abs`,
  `from_f64`, `to_f64` over finite, subnormal, `±Inf`, and single/dual
  `qNaN`/`sNaN` `_FP_CHOOSENAN` pairs.

## Regenerate

```bash
make MESA_DIR=/path/to/mesa-26.04.1 MESASDK_ROOT=/path/to/mesasdk all generate clean
```
