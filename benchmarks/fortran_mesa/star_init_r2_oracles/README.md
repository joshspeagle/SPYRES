# MESA 26.4.1 `star__init` Round-2 Oracles (`#1590`)

Standalone Fortran driver linked against `MESA 26.4.1` (`libstar.a`, CRMATH,
SDK `x86_64-linux-26.6.1`) emitting `Z16.16` IEEE-754 big-endian hexadecimal
(64-bit `real(dp)` and 128-bit `real(qp)`) reference vectors across `star__init`:

- `mass_utils_eps_cases.inc`: `mass_utils` (`real(qp)`), `adjust_mass`, `eps_mdot`
- `mesh_cases.inc`: `mesh_functions`, `adjust_mesh_support`, `mesh_plan`, `adjust_mesh`, `mesh_adjust`, `adjust_mesh_split_merge`
- `init_models_cases.inc`: `create_initial_model`, `pre_ms_model`, `init_model`, `init`
- `adjust_xyz_net_cases.inc`: `adjust_xyz`, `adjust_net`, `run_star_support::extend_net`
- `remove_shells_cases.inc`: `remove_shells` center/surface excision and fallback
- `set_flags_cases.inc`: `set_flags` variable column insert/remove toggles
- `relax_support_cases.inc`: `relax` and `run_star_support`

## Regenerate

```bash
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make MESA_DIR=/path/to/mesa-26.4.1 MESASDK_ROOT="$MESASDK_ROOT" all generate clean
```

Nothing is written into `$MESA_DIR/data`: `generate` links read-only data files
into a scratch `MESA_DIR` under `build/m` with empty private `cache/` dirs and
runs inside `build/r`.
