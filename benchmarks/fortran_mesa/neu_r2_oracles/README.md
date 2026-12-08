# MESA 26.4.1 Round-2 `neu` Grid Oracles (`#1560`)

Generates bit-exact IEEE-754 `Z16.16` reference vectors directly against
compiled MESA `26.4.1` (`libneu.a` + `mod_neu.mod` + `CRMATH`) across all 13
applicable routines in `neu/private/mod_neu.f90` and `neu/public/neu_lib.f90`:

- `mod_neu::ifermi12` (`IFERMI12`)
- `mod_neu::zfermim12` (`ZFERMIM12`)
- `mod_neu::set_inputs` (`SET_INPUTS`)
- `mod_neu::pair_neu` (`RATE` / `PAIR_NEU`)
- `mod_neu::plas_neu` (`RATE` / `PLAS_NEU`)
- `mod_neu::phot_neu` (`RATE` / `PHOT_NEU`)
- `mod_neu::brem_neu_weak_degen` (`RATE` / `BREM_NEU_WEAK_DEGEN`)
- `mod_neu::brem_neu_liquid_metal` (`RATE` / `BREM_NEU_LIQUID_METAL`)
- `mod_neu::brem_neu` (`RATE` / `BREM_NEU`)
- `mod_neu::reco_neu` (`RATE` / `RECO_NEU`)
- `neu_lib::neu_get`, `mod_neu::neutrinos`, `mod_neu::neutrinos::store` (`NEU_FULL`)

## Regenerating

```bash
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make MESA_DIR="$MESA_DIR" MESASDK_ROOT="$MESASDK_ROOT" all generate clean
```

Output is written to `mesa_26_4_1_neu_r2_oracles.tsv` and never modifies
`$MESA_DIR`.
