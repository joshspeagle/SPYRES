// SPDX-License-Identifier: GPL-3.0-or-later
// Records the host glibc's `exp` and `pow` on a fixed set of inputs, for
// `crates/spyres-math/tests/glibc_exp_pow_vectors.rs` (#198).
//
// The vectors are the expected values for `spyres_math::glibc::{exp, pow}`,
// a transcription of glibc 2.39's `__exp_fma` and `__pow_fma` paths. They
// must be generated on x86_64 Linux with glibc 2.39 on a CPU with FMA and
// AVX2, where glibc's ifunc selects those paths; the program refuses to run
// anywhere else, and with `GLIBC_TUNABLES` set.
//
// Output:
//   * `[exp:explicit]`: `<x_hex16> <out_hex16>` for the edge cases below and
//     the first `EXPLICIT` stream inputs; `[pow:explicit]`:
//     `<x_hex16> <y_hex16> <out_hex16>` for every pair of edge values, then
//     the first `EXPLICIT` stream inputs.
//   * `[<fn>:digest]`: for each chunk of `CHUNK` consecutive stream inputs,
//     `<chunk_index> <count> <fnv1a64_hex16>`, the FNV-1a 64 digest of the
//     outputs' little-endian bit patterns, for `COUNT` inputs in total.
// The input streams are SplitMix64 from `SEED`, mapped to eight input classes
// by index (`exp_input()`, `pow_input()`), using integer operations only, so
// the Rust test regenerates them exactly.
//
// Build and run (no optimisation, `-fno-builtin`, calls through volatile
// pointers, so nothing is folded at compile time or inlined):
//   gcc -O0 -fno-builtin -o gen_glibc_exp_pow_vectors gen_glibc_exp_pow_vectors.c -lm
//   ./gen_glibc_exp_pow_vectors "$(ldd --version | head -n 1)" > glibc_exp_pow_vectors.txt
#include <gnu/libc-version.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SEED UINT64_C(0x2604010000000199)
#define COUNT 10000000
#define CHUNK 1000000
#define EXPLICIT 8192

static uint64_t sm_state;
static uint64_t splitmix64(void) {
  uint64_t z = (sm_state += UINT64_C(0x9e3779b97f4a7c15));
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31);
}

// A bit pattern in [lo, hi) with the sign bit from `s`.
static uint64_t span(uint64_t u, uint64_t lo, uint64_t hi, uint64_t s) {
  return (lo + u % (hi - lo)) | (s & UINT64_C(0x8000000000000000));
}

// exp classes: every bit pattern; |x| in [2^-54, 512) (main path); |x| in
// [512, 1024) (overflow and subnormal results); x in [-745.2, -708)
// (subnormal results); |x| < 2^-54; |x| in [2^-30, 1); |x| in [1, 64);
// positive x in [700, 710).
static uint64_t exp_input(uint64_t i, uint64_t u) {
  switch (i % 8) {
    case 0: return u;
    case 1: return span(u, UINT64_C(0x3c90000000000000), UINT64_C(0x4080000000000000), u << 63);
    case 2: return span(u, UINT64_C(0x4080000000000000), UINT64_C(0x4090000000000000), u << 63);
    case 3: return span(u, UINT64_C(0x408620a2d0000000), UINT64_C(0x4087499999999999), ~UINT64_C(0));
    case 4: return span(u, 0, UINT64_C(0x3c90000000000000), u << 63);
    case 5: return span(u, UINT64_C(0x3e10000000000000), UINT64_C(0x3ff0000000000000), u << 63);
    case 6: return span(u, UINT64_C(0x3ff0000000000000), UINT64_C(0x4050000000000000), u << 63);
    default: return span(u, UINT64_C(0x4085e00000000000), UINT64_C(0x408630a3d70a3d71), 0);
  }
}

static const uint64_t POW_EDGE[] = {
    UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000),
    UINT64_C(0x0000000000000001), UINT64_C(0x8000000000000001),
    UINT64_C(0x000fffffffffffff), UINT64_C(0x0010000000000000),
    UINT64_C(0x7fefffffffffffff), UINT64_C(0xffefffffffffffff),
    UINT64_C(0x7ff0000000000000), UINT64_C(0xfff0000000000000),
    UINT64_C(0x7ff8000000000000), UINT64_C(0xfff8000000000013),
    UINT64_C(0x7ff0000000000001), UINT64_C(0x3ff0000000000000),
    UINT64_C(0xbff0000000000000), UINT64_C(0x3fefffffffffffff),
    UINT64_C(0x3ff0000000000001), UINT64_C(0x4000000000000000),
    UINT64_C(0xc000000000000000), UINT64_C(0x4008000000000000),
    UINT64_C(0xc008000000000000), UINT64_C(0x3fe0000000000000),
    UINT64_C(0x3fd0000000000000), UINT64_C(0x3ff8000000000000),
    UINT64_C(0x4024000000000000), UINT64_C(0x3bd0000000000000),
    UINT64_C(0xbbd0000000000000), UINT64_C(0x43e0000000000000),
    UINT64_C(0xc3e0000000000000), UINT64_C(0x4340000000000000),
    UINT64_C(0x4330000000000001), UINT64_C(0x408f400000000000),
    UINT64_C(0xc08f400000000000),
    // the 3 MESA 26.4.1 intrinsic_pow vectors that crlibm RN misses
    UINT64_C(0x41227f42fb003ed7), UINT64_C(0x403f000000000000),
    UINT64_C(0x43220a0c843a23d7), UINT64_C(0x402557613734b79c),
    UINT64_C(0x3f65119f9a5f94e1), UINT64_C(0xc000acecb305b6c8),
};
#define N_POW_EDGE (sizeof POW_EDGE / sizeof POW_EDGE[0])

// pow classes: every pair of bit patterns; positive normal x with |y| in
// [2^-10, 8]; x in [1e-10, 1e10) with y = 0.25 and with y = 1.5; x = 10 with
// |y| in [2^-20, 32); x in [0.5, 2) with |y| in [2^-10, 1024); negative
// normal x with an integer y in [-100, 100] or a non-integer |y| < 8; edge
// values for one or both arguments.
static void pow_input(uint64_t i, uint64_t u1, uint64_t u2, uint64_t *x,
                      uint64_t *y) {
  switch (i % 8) {
    case 0: *x = u1; *y = u2; return;
    case 1:
      *x = span(u1, UINT64_C(0x0010000000000000), UINT64_C(0x7ff0000000000000), 0);
      *y = span(u2, UINT64_C(0x3f50000000000000), UINT64_C(0x4020000000000001), u2 << 63);
      return;
    case 2:
      *x = span(u1, UINT64_C(0x3ddb7cdfd9d7bdbb), UINT64_C(0x4202a05f20000000), 0);
      *y = UINT64_C(0x3fd0000000000000);
      return;
    case 3:
      *x = span(u1, UINT64_C(0x3ddb7cdfd9d7bdbb), UINT64_C(0x4202a05f20000000), 0);
      *y = UINT64_C(0x3ff8000000000000);
      return;
    case 4:
      *x = UINT64_C(0x4024000000000000);
      *y = span(u2, UINT64_C(0x3eb0000000000000), UINT64_C(0x4040000000000000), u2 << 63);
      return;
    case 5:
      *x = span(u1, UINT64_C(0x3fe0000000000000), UINT64_C(0x4000000000000000), 0);
      *y = span(u2, UINT64_C(0x3f50000000000000), UINT64_C(0x4090000000000000), u2 << 63);
      return;
    case 6: {
      *x = span(u1, UINT64_C(0x0010000000000000), UINT64_C(0x7ff0000000000000), ~UINT64_C(0));
      if (u2 & 1) {
        double d = (double)((int64_t)((u2 >> 1) % 201) - 100);
        memcpy(y, &d, sizeof d);
      } else {
        *y = span(u2 >> 1, UINT64_C(0x3f50000000000000), UINT64_C(0x4020000000000000), u2 << 62);
      }
      return;
    }
    default:
      *x = (u1 & 1) ? POW_EDGE[(u1 >> 1) % N_POW_EDGE] : u1;
      *y = (u2 & 1) ? POW_EDGE[(u2 >> 1) % N_POW_EDGE] : u2;
      if (!(u1 & 1) && !(u2 & 1)) *x = POW_EDGE[(u1 >> 1) % N_POW_EDGE];
      return;
  }
}

static const uint64_t EXP_EDGE[] = {
    UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000),
    UINT64_C(0x0000000000000001), UINT64_C(0x8000000000000001),
    UINT64_C(0x3c8fffffffffffff), UINT64_C(0x3c90000000000000),
    UINT64_C(0xbc90000000000000), UINT64_C(0x3ff0000000000000),
    UINT64_C(0xbff0000000000000), UINT64_C(0x407fffffffffffff),
    UINT64_C(0x4080000000000000), UINT64_C(0xc080000000000000),
    UINT64_C(0x408fffffffffffff), UINT64_C(0x4090000000000000),
    UINT64_C(0xc090000000000000), UINT64_C(0x40862e42fefa39ef),
    UINT64_C(0x40862e42fefa39f0), UINT64_C(0xc086232bdd7abcd2),
    UINT64_C(0xc086232bdd7abcd3), UINT64_C(0xc0874910d52d3051),
    UINT64_C(0xc0874910d52d3052), UINT64_C(0xc086240000000000),
    UINT64_C(0x7fefffffffffffff), UINT64_C(0xffefffffffffffff),
    UINT64_C(0x7ff0000000000000), UINT64_C(0xfff0000000000000),
    UINT64_C(0x7ff8000000000000), UINT64_C(0xfff8000000000013),
    UINT64_C(0x7ff0000000000001), UINT64_C(0xfff0000000000001),
};

typedef double (*fn1_t)(double);
typedef double (*fn2_t)(double, double);
static fn1_t volatile fn_exp = exp;
static fn2_t volatile fn_pow = pow;

static uint64_t bits(double x) {
  uint64_t b;
  memcpy(&b, &x, sizeof b);
  return b;
}
static double dbl(uint64_t b) {
  double x;
  memcpy(&x, &b, sizeof x);
  return x;
}

static uint64_t fnv(uint64_t h, uint64_t y) {
  for (int k = 0; k < 8; k++) {
    h ^= (y >> (8 * k)) & 0xff;
    h *= UINT64_C(0x100000001b3);
  }
  return h;
}

static void exp_section(void) {
  printf("[exp:explicit]\n");
  for (size_t j = 0; j < sizeof EXP_EDGE / sizeof EXP_EDGE[0]; j++)
    printf("%016" PRIX64 " %016" PRIX64 "\n", EXP_EDGE[j],
           bits(fn_exp(dbl(EXP_EDGE[j]))));
  sm_state = SEED;
  for (uint64_t i = 0; i < EXPLICIT; i++) {
    uint64_t x = exp_input(i, splitmix64());
    printf("%016" PRIX64 " %016" PRIX64 "\n", x, bits(fn_exp(dbl(x))));
  }
  printf("[exp:digest]\n");
  sm_state = SEED;
  uint64_t h = 0;
  for (uint64_t i = 0; i < COUNT; i++) {
    if (i % CHUNK == 0) h = UINT64_C(0xcbf29ce484222325);
    h = fnv(h, bits(fn_exp(dbl(exp_input(i, splitmix64())))));
    if (i % CHUNK == CHUNK - 1)
      printf("%" PRIu64 " %d %016" PRIX64 "\n", i / CHUNK, CHUNK, h);
  }
}

static void pow_section(void) {
  printf("[pow:explicit]\n");
  for (size_t a = 0; a < N_POW_EDGE; a++)
    for (size_t b = 0; b < N_POW_EDGE; b++)
      printf("%016" PRIX64 " %016" PRIX64 " %016" PRIX64 "\n", POW_EDGE[a],
             POW_EDGE[b], bits(fn_pow(dbl(POW_EDGE[a]), dbl(POW_EDGE[b]))));
  sm_state = SEED;
  for (uint64_t i = 0; i < EXPLICIT; i++) {
    uint64_t u1 = splitmix64(), u2 = splitmix64(), x, y;
    pow_input(i, u1, u2, &x, &y);
    printf("%016" PRIX64 " %016" PRIX64 " %016" PRIX64 "\n", x, y,
           bits(fn_pow(dbl(x), dbl(y))));
  }
  printf("[pow:digest]\n");
  sm_state = SEED;
  uint64_t h = 0;
  for (uint64_t i = 0; i < COUNT; i++) {
    if (i % CHUNK == 0) h = UINT64_C(0xcbf29ce484222325);
    uint64_t u1 = splitmix64(), u2 = splitmix64(), x, y;
    pow_input(i, u1, u2, &x, &y);
    h = fnv(h, bits(fn_pow(dbl(x), dbl(y))));
    if (i % CHUNK == CHUNK - 1)
      printf("%" PRIu64 " %d %016" PRIX64 "\n", i / CHUNK, CHUNK, h);
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s \"<ldd --version first line>\"\n", argv[0]);
    return 2;
  }
  __builtin_cpu_init();
  if (!(__builtin_cpu_supports("fma") && __builtin_cpu_supports("avx2"))) {
    fprintf(stderr, "CPU lacks FMA or AVX2: glibc would not select the FMA paths\n");
    return 1;
  }
  if (getenv("GLIBC_TUNABLES") != NULL) {
    fprintf(stderr, "GLIBC_TUNABLES is set; unset it\n");
    return 1;
  }
  if (strcmp(gnu_get_libc_version(), "2.39") != 0) {
    fprintf(stderr, "glibc %s, expected 2.39\n", gnu_get_libc_version());
    return 1;
  }
#if !defined(__x86_64__) || !defined(__linux__)
  fprintf(stderr, "x86_64 Linux only\n");
  return 1;
#endif
  printf("# Host glibc exp/pow vectors for spyres_math::glibc (#198)\n");
  printf("# generator: gen_glibc_exp_pow_vectors.c (gcc -O0 -fno-builtin)\n");
  printf("# host: x86_64 Linux, %s\n", argv[1]);
  printf("# glibc_version: %s (%s)\n", gnu_get_libc_version(),
         gnu_get_libc_release());
  printf("# cpu_path: FMA+AVX2 (ifunc selects __exp_fma and __pow_fma)\n");
  printf("# symbols: exp@GLIBC_2.29, pow@GLIBC_2.29\n");
  printf("# seed: 0x%016" PRIX64 "\n", SEED);
  printf("# count: %d\n", COUNT);
  printf("# chunk: %d\n", CHUNK);
  printf("# explicit_stream: %d\n", EXPLICIT);
  printf("# format_explicit_exp: <x_hex16> <output_hex16>\n");
  printf("# format_explicit_pow: <x_hex16> <y_hex16> <output_hex16>\n");
  printf("# format_digest: <chunk> <count> <fnv1a64_le_bytes_hex16>\n");
  exp_section();
  pow_section();
  return 0;
}
