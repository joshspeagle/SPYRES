# gfortran `d18.10` Oracle for the RSP Map Writer

MESA `26.4.1` writes `map.data` in `add_to_map` (`star/private/rsp.f90:543-548`)
with two edit descriptors and no substitution of bad values:

```fortran
write(io,'(d18.10,1x,i4)',advance='no') FASE, k
write(io,'(1x,d18.10)',advance='no') get_profile_val(s,map_ids(n),k)
```

`gen_rsp_map_d18_10_oracle.f90` writes 40 binary64 values through exactly
these descriptors. Each row of `expected.txt` holds the value's IEEE-754 bits
as 16 hex digits, a space, then the bytes the two descriptors write, with the
row number in the `i4` field. No MESA routine is called: the oracle is the
formatted output of the MESA SDK compiler (GNU Fortran 15.2.0, SDK
`x86_64-linux-26.6.1`), built with the flags MESA compiles `star` with
(`utils/makefile_header:131-132,158`). `-fno-sign-zero` is the flag that
matters: it makes `-0` print as `0.0000000000D+00`.

What the rows show:

- a finite value is `0.` and ten digits, correctly rounded with ties to even
  (rows 15 and 16), then `D+ee` or `D-ee` for exponents up to 99 and `+eee` or
  `-eee` with no letter beyond (rows 17-19, 22, 24-31);
- zero of either sign is `0.0000000000D+00` (rows 2 and 3);
- a NaN of either sign is `NaN`, and infinities are `Infinity` and
  `-Infinity`, right-justified in 18 columns (rows 35-39).

The Rust writer (`crates/spyres-star/src/io/rsp_map.rs`) is checked against
every row by `d18_10_matches_gfortran_for_every_oracle_row`.

## Regenerate

```bash
MESASDK_ROOT=/path/to/mesasdk make -C benchmarks/fortran_mesa/rsp_map_d18_10_oracle run clean
```

`make check` compares a fresh run with `expected.txt` byte for byte.
