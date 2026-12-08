# MESA 26.4.1 EOS Round 2-A Oracle Reference Vectors

This directory generates bit-exact IEEE-754 `Z16.16` hexadecimal reference
vectors directly against compiled upstream MESA `26.4.1` (`libeos.a`) for
issue `#1529` (tracking `#1100`), closing the remaining non-`oracle_exact`
routines across `eos` over wide parameter grids, every option toggle, every
tabulated EOS slice/cache path, inverse solvers, `eos_ctrls_io`, and IEEE edge
inputs (`+0`, `-0`, `±tiny`, `±huge`, `±Inf`, `NaN`).

## Regeneration

Initialize `MESASDK_ROOT`, point `MESA_DIR` to a built MESA `26.4.1` tree, and
run:

```bash
make MESA_DIR=/path/to/mesa-26.04.1 MESASDK_ROOT=/path/to/mesasdk all generate clean
```

`generate` constructs an isolated `build/mesa_root` + `build/caches` +
`build/scratch_io` sandbox so pristine `$MESA_DIR/data` is never modified
(including `eosPC_support_data/cache/` and `eosDT_data/cache/`).
