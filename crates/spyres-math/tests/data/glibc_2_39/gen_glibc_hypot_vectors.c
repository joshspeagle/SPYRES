// SPDX-License-Identifier: GPL-3.0-or-later
// Records the host glibc's `hypot` (matching `cabs`) on a fixed set of inputs,
// for `crates/spyres-math/tests/glibc_hypot_vectors.rs` (#823, #198).
//
// The vectors are the expected values for `spyres_math::glibc::hypot`, a
// transcription of glibc 2.39's `cabs@@GLIBC_2.2.5 -> __hypot_finite@GLIBC_2.15`
// path (no FMA/AVX2 ifunc variant on x86_64 Linux).
//
// Build and run (no optimisation, `-fno-builtin`, calls through volatile
// pointers, so nothing is folded at compile time or inlined):
//   gcc -O0 -fno-builtin -o gen_glibc_hypot_vectors gen_glibc_hypot_vectors.c -lm
//   ./gen_glibc_hypot_vectors "$(ldd --version | head -n 1)" > glibc_hypot_vectors.txt
#include <complex.h>
#include <gnu/libc-version.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SEED UINT64_C(0x2604010000000823)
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

static uint64_t span(uint64_t u, uint64_t lo, uint64_t hi, uint64_t s) {
  return (lo + u % (hi - lo)) | (s & UINT64_C(0x8000000000000000));
}

static void hypot_input(uint64_t i, uint64_t u1, uint64_t u2, uint64_t *x,
                        uint64_t *y) {
  switch (i % 8) {
    case 0:
      *x = u1;
      *y = u2;
      break;
    case 1:
      *x = span(u1, UINT64_C(0x0010000000000000), UINT64_C(0x7ff0000000000000),
                u1);
      *y = span(u2, UINT64_C(0x0010000000000000), UINT64_C(0x7ff0000000000000),
                u2);
      break;
    case 2:
      *x = span(u1, UINT64_C(0x3eb0000000000000), UINT64_C(0x4130000000000000),
                u1);
      *y = span(u2, UINT64_C(0x3eb0000000000000), UINT64_C(0x4130000000000000),
                u2);
      break;
    case 3:
      *x = span(u1, UINT64_C(0x5fd0000000000000), UINT64_C(0x7ff0000000000000),
                u1);
      *y = span(u2, UINT64_C(0x5a00000000000000), UINT64_C(0x7ff0000000000000),
                u2);
      break;
    case 4:
      *x = span(u1, UINT64_C(0x0000000000000000), UINT64_C(0x2360000000000000),
                u1 << 63);
      *y = span(u2, UINT64_C(0x0000000000000000), UINT64_C(0x2360000000000000),
                u2 << 62);
      break;
    case 5:
      *x = span(u1, UINT64_C(0x3fc0000000000000), UINT64_C(0x4020000000000000),
                u1);
      *y = span(u2, UINT64_C(0x3fc0000000000000), UINT64_C(0x4020000000000000),
                u2);
      break;
    case 6:
      *x = span(u1, UINT64_C(0x3ff0000000000000), UINT64_C(0x4370000000000000),
                u1);
      *y = span(u2, UINT64_C(0x3c70000000000000), UINT64_C(0x3ff0000000000000),
                u2);
      break;
    default:
      *x = span(u1, UINT64_C(0x3fe0000000000000), UINT64_C(0x7ff0000000000000),
                u1);
      *y = u2 & UINT64_C(0x800fffffffffffff);
      break;
  }
}

static const uint64_t HYPOT_EDGE[] = {
    UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000),
    UINT64_C(0x0000000000000001), UINT64_C(0x8000000000000001),
    UINT64_C(0x000fffffffffffff), UINT64_C(0x0010000000000000),
    UINT64_C(0x233fffffffffffff), UINT64_C(0x2340000000000000),
    UINT64_C(0x2340000000000001), UINT64_C(0x3c90000000000000),
    UINT64_C(0x3fefffffffffffff), UINT64_C(0x3ff0000000000000),
    UINT64_C(0x4000000000000000), UINT64_C(0x4350000000000000),
    UINT64_C(0x5fdfffffffffffff), UINT64_C(0x5fe0000000000000),
    UINT64_C(0x5fe0000000000001), UINT64_C(0x7fefffffffffffff),
    UINT64_C(0xffefffffffffffff), UINT64_C(0x7ff0000000000000),
    UINT64_C(0xfff0000000000000), UINT64_C(0x7ff8000000000000),
    UINT64_C(0xfff8000000000013), UINT64_C(0x7ff0000000000001),
    UINT64_C(0xfff0000000000001),
};
#define N_HYPOT_EDGE (sizeof HYPOT_EDGE / sizeof HYPOT_EDGE[0])

typedef double (*hypot_fn_t)(double, double);
static hypot_fn_t volatile fn_hypot = hypot;
typedef double (*cabs_fn_t)(double _Complex);
static cabs_fn_t volatile fn_cabs = cabs;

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

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s \"<ldd --version first line>\"\n", argv[0]);
    return 2;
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
  printf("# Host glibc hypot/cabs vectors for spyres_math::glibc (#823)\n");
  printf("# generator: gen_glibc_hypot_vectors.c (gcc -O0 -fno-builtin)\n");
  printf("# host: x86_64 Linux, %s\n", argv[1]);
  printf("# glibc_version: %s (%s)\n", gnu_get_libc_version(),
         gnu_get_libc_release());
  printf("# cpu_path: SSE2 (__hypot_finite@GLIBC_2.15 via cabs@@GLIBC_2.2.5)\n");
  printf("# symbols: cabs@GLIBC_2.2.5, hypot@GLIBC_2.35\n");
  printf("# seed: 0x%016" PRIX64 "\n", SEED);
  printf("# count: %d\n", COUNT);
  printf("# chunk: %d\n", CHUNK);
  printf("# explicit_stream: %d\n", EXPLICIT);
  printf("# format_explicit: <x_hex16> <y_hex16> <output_hex16>\n");
  printf("# format_digest: <chunk> <count> <fnv1a64_le_bytes_hex16>\n");

  printf("[hypot:explicit]\n");
  for (size_t a = 0; a < N_HYPOT_EDGE; a++) {
    for (size_t b = 0; b < N_HYPOT_EDGE; b++) {
      double x = dbl(HYPOT_EDGE[a]), y = dbl(HYPOT_EDGE[b]);
      uint64_t hb = bits(fn_hypot(x, y));
      uint64_t cb = bits(fn_cabs(CMPLX(x, y)));
      if (hb != cb) {
        fprintf(stderr, "cabs/hypot mismatch at edge (%zu, %zu)\n", a, b);
        return 1;
      }
      printf("%016" PRIX64 " %016" PRIX64 " %016" PRIX64 "\n",
             HYPOT_EDGE[a], HYPOT_EDGE[b], cb);
    }
  }
  sm_state = SEED;
  for (uint64_t i = 0; i < EXPLICIT; i++) {
    uint64_t u1 = splitmix64(), u2 = splitmix64(), x, y;
    hypot_input(i, u1, u2, &x, &y);
    uint64_t hb = bits(fn_hypot(dbl(x), dbl(y)));
    uint64_t cb = bits(fn_cabs(CMPLX(dbl(x), dbl(y))));
    if (hb != cb) {
      fprintf(stderr, "cabs/hypot mismatch at stream %" PRIu64 "\n", i);
      return 1;
    }
    printf("%016" PRIX64 " %016" PRIX64 " %016" PRIX64 "\n", x, y, cb);
  }

  printf("[hypot:digest]\n");
  sm_state = SEED;
  uint64_t h = 0;
  for (uint64_t i = 0; i < COUNT; i++) {
    if (i % CHUNK == 0) h = UINT64_C(0xcbf29ce484222325);
    uint64_t u1 = splitmix64(), u2 = splitmix64(), x, y;
    hypot_input(i, u1, u2, &x, &y);
    h = fnv(h, bits(fn_hypot(dbl(x), dbl(y))));
    if (i % CHUNK == CHUNK - 1)
      printf("%" PRIu64 " %d %016" PRIX64 "\n", i / CHUNK, CHUNK, h);
  }
  return 0;
}
