# Numeric library symbols imported by the MESA 26.4.1 reference build (`#1301`)

Which `libm`, `libquadmath`, `libgcc`, `libgfortran`, CRMATH and BLAS/LAPACK symbols the MESA `26.4.1` reference
objects call, how often per module, and what SPYRES uses for each. It is an inventory, not a port: nothing here
changes engine code.

## Files

| File | Content |
| :-- | :-- |
| `gen_inventory.py` | Generator: `python3 gen_inventory.py --mesa-dir <MESA tree> --sdk-dir <MESA SDK> --out .` (optional `--libm`, default the system `libm.so.6`) |
| `imports_raw.tsv` | One row per (symbol, module): sites in `lib/*.a` members, in stand-alone objects, in build-time preprocessor objects |
| `curated_status.tsv` | Hand-written status per symbol (SPYRES implementation, exactness, evidence or gap) |
| `inventory.tsv` | The two merged: one row per symbol |
| `gaps.tsv` | Symbols with status `NO PORT` or `UNVERIFIED`, ranked by sites in the library archives |

## Method

1. Every object in the reference tree (`**/*.o`; this covers the members of `lib/*.a` and the GYRE and ForUM
   build directories, plus any archive member without a loose object) is read with `objdump -r`.
2. A relocation against a symbol in a `.text*` section is one site. Direct calls and tail jumps (`PLT32`, `PC32`) and
   address-taking references (`GOTPCREL*`, absolute) are counted together. Symbols defined anywhere in the
   tree are dropped.
3. The remaining symbols are classified by the export tables of the libraries the reference executables load, found
   with `ldd` on a built star executable: the host `libm.so.6` (glibc 2.39, ifunc variants chosen at run time), the
   SDK `libgfortran.so.5` (GCC 15.2.0), `libquadmath`, `libgcc_s`, `libcrmath`/`libcrlibm` (CRMATH 1.2 over crlibm
   1.0beta4), and the SDK reference BLAS, LAPACK and LAPACK95.
4. `lib` means the object is a member of a `lib/*.a` archive that star, binary and astero link. `standalone` are
   test drivers and stand-alone ADIPLS programs, `preprocessor` are build-time tools (for example `kap/preprocessor`),
   neither of which the case runs execute.

Classes: `libm`, `libquadmath`, `libgcc-arith` (binary128 soft float and `__powidf2`), `libgfortran-num`
(`pow`, `matmul`), `libgfortran-realio` (formatted and namelist real I/O), `crmath` (the `__crmath_MOD_*`
wrappers that MESA's `math_lib` calls), and `blas-lapack`.

## Reading the status columns

`bit_exact_vs_linked_library` is what the repository's own evidence supports, quoted in `evidence_or_gap`. This task
re-ran none of it. `NO PORT` means no implementation was found by name in `crates/`. `UNVERIFIED` means an
implementation exists whose equality with the linked routine is not established. Entries naming open pull requests
(`#1356`, `#1383`) are not on `main` yet.

## Totals (121 symbols)

| Class | Symbols | Sites in lib archives |
| :-- | --: | --: |
| libgfortran-realio | 9 | 28,795 |
| libgcc-arith | 15 | 1,862 |
| crmath | 32 | 1,467 |
| libm | 21 | 242 |
| blas-lapack | 36 | 121 |
| libgfortran-num | 4 | 38 |
| libquadmath | 4 | 16 |

## Gaps, ranked by call sites in the library archives

| Rank | Symbol | Class | Sites in lib archives | By module | Status |
| --: | :-- | :-- | --: | :-- | :-- |
| 1 | `__crmath_MOD_log10_r_sp_` | crmath | 20 | star:18;gyre:2 | NO PORT |
| 2 | `log10f` | libm | 15 | binary:13;gyre:2 | NO PORT |
| 3 | `_gfortran_pow_r16_i4` | libgfortran-num | 9 | star:6;gyre:3 | UNVERIFIE |
| 4 | `sinq` | libquadmath | 6 | gyre:6 | NO PORT |
| 5 | `cosf` | libm | 5 | binary:5 | NO PORT |
| 6 | `cosq` | libquadmath | 5 | gyre:5 | NO PORT |
| 7 | `sinf` | libm | 4 | binary:4 | NO PORT |
| 8 | `zgbtrs_` | blas-lapack | 4 | gyre:3;mtx:1 | NO PORT |
| 9 | `atan2q` | libquadmath | 3 | gyre:3 | NO PORT |
| 10 | `dstevr_f95_` | blas-lapack | 3 | gyre:3 | NO PORT |
| 11 | `zgbtrf_` | blas-lapack | 3 | mtx:2;gyre:1 | NO PORT |
| 12 | `__crmath_MOD_atan_c_dp_` | crmath | 2 | gyre:2 | NO PORT |
| 13 | `sqrtq` | libquadmath | 2 | gyre:2 | NO PORT |
| 14 | `zgetrs_` | blas-lapack | 2 | gyre:1;mtx:1 | NO PORT |
| 15 | `dgesv1_f95_` | blas-lapack | 1 | gyre:1 | NO PORT |
| 16 | `dgtsv_` | blas-lapack | 1 | gyre:1 | NO PORT |
| 17 | `tgamma` | libm | 1 | gyre:1 | NO PORT |
| 18 | `zgesvx_` | blas-lapack | 1 | gyre:1 | NO PORT |
| 19 | `zgtsv_` | blas-lapack | 1 | gyre:1 | NO PORT |

Reading the ranking: none of these sit on a star history path with a number attached. The `log10_r_sp_`, `log10f`,
`sinf`, `cosf` sites are plotting and string formatting (`pgstar`, `pgbinary`, GYRE `string_m`). The
`libquadmath` and LAPACK95 sites belong to GYRE tides and TAR. The complex LAPACK routines (`zgbtrf`, `zgbtrs`,
`zgetrs`, `zgesvx`, `dgtsv`, `zgtsv`) are called from GYRE and `mtx` band paths and are the entries most likely to
matter for a GYRE case. `_gfortran_pow_r16_i4` (RSP in star, and GYRE) is the one `UNVERIFIED` item with a possible
numeric effect: `Quad::powi` follows `libgcc` `__powitf2`, while the call sites import the different libgfortran
routine, which handles a negative exponent by inverting the base first (to be read from the libgfortran source
before relying on it).

## Limits

- Counts are static relocation sites, not run-time call counts.
- Operations the compiler expands inline leave no import and are not listed (`sqrt`, `abs`, `floor`, integer and
  constant powers, `mod`, complex multiply).
- `libgfortran-realio` symbols convert between text and `real`; their status says only that no per-symbol oracle
  exists, since formatted artifacts are compared by the history harness.
- The `crmath` rows rest on the vendored crlibm provenance in `spyres-crlibm-sys` and the `function_mapping.toml`
  table; the SDK `libcrlibm.so` binary was not compared against the vendored build here.
- The `libm` rows assume the machine that runs a comparison loads the same glibc 2.39 and, for FMA variants, the
  same CPU path as the reference run.
