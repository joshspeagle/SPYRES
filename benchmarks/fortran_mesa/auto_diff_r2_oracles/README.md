# MESA `26.4.1` `auto_diff` Round-2 Grid Oracles (`#1523`)

IEEE-754 binary64 `Z16.16` bit-exact reference vectors generated from upstream MESA `26.4.1` (`libauto_diff.a` + `CRMATH`) across all eight `auto_diff` derived types and `support_functions`:

- `mesa_26_4_1_auto_diff_r2_oracles.tsv`: `1var_order1`, `2var_order1`, `4var_order1`, `15var_order1`, `star_order1`, `2var_order2`, `2var_order3`, and `support_functions` (`9` functions, excluding undefined `int_int_pow(0, < 0)`; excludes `2var_o3::acosh` seed `16` (`0.25 < 1` out-of-domain)).
- `mesa_26_4_1_auto_diff_tdc_r2_oracles.tsv`: `auto_diff_real_tdc` (excludes `cospi` Inf seeds `13..14` and NaN seeds `15..16` where GCC vectorizes `-pi * d1Array(1:32)` with `mulpd(-pi)` vs scalar `xorpd` tail on lane `33` at `cospi_self+0x60e0/0x6125`).

Regenerate with `MESASDK_ROOT` initialized and `MESA_DIR` set to a built MESA `26.4.1` checkout:

```sh
make MESA_DIR="$MESA_DIR" MESASDK_ROOT="$MESASDK_ROOT" all generate clean
```
