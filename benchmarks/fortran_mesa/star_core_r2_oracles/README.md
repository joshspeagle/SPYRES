# MESA 26.4.1 `star` Core R2 Oracle Driver

This directory generates bit-exact IEEE-754 big-endian hexadecimal (`Z16.16`)
reference vectors from MESA release `26.4.1` for the `star` core shard (`#1592`):
- `star/private/star_private_def.f90` (`star_private_def_init`, `stardata_init`)
- `star/private/star_utils.f90` public utility routines
- `star/other/other_*.f90` callable default and null hook routines
- `star/public/star_lib.f90` queries, setters, namelist I/O, abundance utilities,
  shell removal, and relaxation guards
- `star/job/test_suite_extras.inc` and `star/job/gyre_in_mesa_extras_finish_step.inc`

## Regeneration

```bash
make MESA_DIR=/path/to/mesa-26.04.1 MESASDK_ROOT=/path/to/mesasdk all generate clean
```

The `generate` target builds an isolated scratch `MESA_DIR` and scratch cache tree
under `build/` so neither `$(MESA_DIR)/data` nor any gcov overlay directory is
modified during execution. `make clean` removes `build/` completely.
