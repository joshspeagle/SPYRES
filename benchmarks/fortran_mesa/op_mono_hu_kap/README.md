# MESA 26.4.1 `'hu'` OP Mono Opacity References (`#286`)

`op_mono_method = 'hu'` (Hu et al. 2011, MNRAS 418) replaces or blends the standard opacity with a Rosseland mean computed from the OP4STARS 1.3 monochromatic cross sections. This directory records what MESA's own compiled routines return for a call sequence built on `star/radiative_levitation`, so that the SPYRES port can be checked bit for bit:

- the `'hu'` opacity in `kap` (`crates/spyres-kap/src/op_mono/hu.rs`), ported from `kap/public/kap_lib.f90:345-412, 533-562, 611-677`, `kap/private/op_eval.f90:257-391`, `kap/private/op_ev.f90`, `kap/private/op_common.f` and `kap/private/op_load.f:475-764`;
- the `'hu'` branch of `get_kap` in `star` (`crates/spyres-star/src/op_mono.rs`), ported from `star/private/kap_support.f90:319-411, 446-473`.

- **Release:** MESA `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`, Zenodo record `19722306`).
- **Build:** MESA SDK `x86_64-linux-26.6.1` (`gfortran 15.2.0`). The driver is compiled and linked with MESA's own flags and link line from `utils/makefile_header`, so it uses the built tree's `libkap.a` and `libstar.a`.
- **Data:** OP4STARS 1.3 (Zenodo record `4390522`), `mono` directory; the header records the SHA-256 of `OP4STARS_1.3.tar.xz`.

## Files

| File | Role |
| :--- | :--- |
| `make_calls.py`, `calls.tsv` | The call sequence: every cell of `star/radiative_levitation`'s starting model `sdb.mod` at its own state, every fourth cell again with an iron opacity factor of 1.75, 14 of the 51 points MESA's reference run reported as outside the OP density range (with two mixtures), 700 points from `np.random.default_rng(286)` over and past the OP domain, points at the `logT` limits of `xindex` and of the blend, and a mixture with trace species on both sides of `op_mono_min_X_to_include = 1d-10`. |
| `gen_hu_kap_oracle.f90`, `inlist_kap` | Runs the sequence through `kap_lib::get_op_mono_args`, `kap_lib::op_mono_get_kap`, `kap_lib::kap_get_op_mono`, `kap_support::frac_op_mono`, `kap_lib::kap_get` and `kap_support::get_kap` (on a bare `star_info` with the case's op_mono and `&kap` controls). |
| `Makefile` | Builds the driver and writes the reference. |
| `mesa_26_4_1_hu_kap_reference.tsv` | Per call: the element list, number fractions and factors; `op_mono_get_kap`'s `ierr`, `g1`, `gx1`, `gy1`; `kap_get_op_mono`'s `ierr`, `kap` and partials; the blend fraction with its partials; the standard opacity; and `get_kap`'s `ierr`, `kap` and partials. |

Reals are IEEE-754 bit patterns in hexadecimal. The header records the MESA version, SDK, compiler and archive checksum.

## Recipe

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
cd benchmarks/fortran_mesa/op_mono_hu_kap
make MESA_DIR=/path/to/mesa-26.04.1 calls
make MESA_DIR=/path/to/mesa-26.04.1 BUILD_DIR=<build> \
     MONO_DIR=/path/to/OP4STARS_1.3/mono ARCHIVE=/path/to/OP4STARS_1.3.tar.xz generate
```

The driver loads the text data (the default `CACHE` lies in a directory that does not exist, so `op_dload` neither reads nor writes a cache), holds about 1.4 GB and runs in about 10 s on one thread. Its standard output (`<build>/stdout.txt`) holds the lines MESA prints where an evaluation fails.

The SPYRES checks are `#[ignore]` (declared in `benchmarks/history_harness/known_gaps.toml` under `#286`), hold about 1.3 GB, and fail when the variable is unset:

```bash
export MESA_OP_MONO_DATA_PATH=/path/to/OP4STARS_1.3/mono
cargo test --release -p spyres-kap --test op_mono_hu_kap_286_test -- --ignored --nocapture
cargo test --release -p spyres-star --test op_mono_hu_get_kap_286_test -- --ignored --nocapture
```

## Notes on the reference

- Where `op_mono_get_kap` or `kap_get_op_mono` returns a nonzero `ierr`, its outputs are unset; the driver writes the zeros it stored before the call, and the tests compare only the `ierr`. The sequence reaches `ierr = 101` (`findne`: density out of range, 402 calls) and `ierr = 102` (`xindex`: `logT` outside 3.5-8, 99 calls).
- `get_kap` returns `ierr = 1` on every call where `kap_get_op_mono` failed and the blend fraction is positive (255 calls): it falls back to `beta = 0` but then tests `kap_op`, which `kap_get_op_mono` left unset and MESA's `-finit-real=snan` makes a NaN (`star/private/kap_support.f90:446-461`). SPYRES returns the same `ierr = 1` (a retry) there (`#286`, deferred `#918`).
- The lines `findne` and `eval_op_ev` print on a failure (`findne failed because density is out of range ...`, `Allowed range for logRho is ...`, `eval_op_ev failed in ...`) are reproduced by SPYRES on standard output, the stream MESA writes them to, in gfortran's list-directed form; the 642 distinct lines of this sequence match MESA's byte for byte.

## `#286`: `ierr = 1` after a failed `'hu'` evaluation (deferred `#918`)

This layer makes SPYRES return `ierr = 1` (a retry) where `get_kap` reads the unset `kap_op` after `kap_get_op_mono` fails, which is what MESA's build does. Without it, SPYRES would return an explicit error there (`#169`), and `star/radiative_levitation` stops at the first `findne` failure (model 24 in MESA's run). The `'mombarg'` failures (`#906`) flow into the same upstream block (`star/private/kap_support.f90:447-461`): both methods' `ierr` reaches the same `if (ierr /= 0)` and then `is_bad(kap_op)`. `#286` covers `'hu'` only; `'mombarg'` (`#906`) stays an explicit error.

Decision record text:

- **Decision:** after `kap_get_op_mono` (`'hu'`) returns a nonzero `ierr` without setting `kap`, `get_kap` returns `ierr = 1`, the value MESA's `-finit-real=snan` build reads. `get_kap` sets `beta = 0` inside the `beta > 0` block and then tests `is_bad(kap_op)` on the unset local (`:446-461`); under MESA's flags that local is a signalling NaN on every call. When `combine_rad_with_conduction` fails (`ierr = -1`), `kap_op` holds a value and the upstream tests decide as usual. All other unset reads stay explicit errors.
- **Why:** MESA's reference run of `star/radiative_levitation` takes 89 steps with 16 retries; its 51 `findne` density-range failures each lead to a retry. This oracle shows MESA's `get_kap` returning `ierr = 1` on all 255 calls where the OP evaluation failed with a positive blend fraction; SPYRES matches 255/255. An explicit error stops the case where MESA's result is known.
- **Alternatives rejected:** the explicit error (stops the case); the fallback to the standard opacity that the upstream comment describes (not what MESA does).
