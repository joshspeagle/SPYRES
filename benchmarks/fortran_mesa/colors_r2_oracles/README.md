# MESA 26.4.1 `colors` Phase B R2-A Wide IEEE-754 Oracle Driver

Standalone Fortran driver that links against MESA 26.4.1 (`libcolors.a`,
`libmath.a`, `libutils.a`, `libconst.a`, CRMATH) and emits `Z16.16`
little-endian IEEE-754 binary64 hex reference vectors across every `colors`
option, atmosphere/filter table, file/cube interpolation path, `ES14.6` CSV
formatting path, and floating-point edge regime (`±0.0`, subnormals, `±tiny`,
`±huge`, `±Inf`, `NaN`).

## Regeneration

With `MESASDK_ROOT` initialized and `MESA_DIR` set to a built MESA 26.4.1
tree:

```sh
make -C benchmarks/fortran_mesa/colors_r2_oracles MESA_DIR="$MESA_DIR" all generate clean
```

All generated CSV checks use the temporary relative directory `_tmp_sed_out` and
unlink their temporary files before exit without touching `$MESA_DIR`.
